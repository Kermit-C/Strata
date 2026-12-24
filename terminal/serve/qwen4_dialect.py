"""Qwen4-35B-A3B's chat protocol, as serve needs it (the template is tests/data/qwen4/chat_template.jinja = tokenizer-compat/chat_template.jinja of the HF repo).

What differs from the Qwen3.8-Flash-Next template serve already knows (checked by tools/qwen4_tok_intake.py against the reference encoder and the owner's BF16
transcripts: every prompt token count equal, 8 turns up to 55,708 tokens):

  * Effort words are `xhigh`, `high`, `low`, `off` (default `high`).  The template writes `Reasoning effort is set to <word>.` as the whole system header and raises on
    anything else: `medium` and `max` are errors, and `enable_thinking=false` with a level other than `off` (or `enable_thinking=true` with `off`) is an error.
    Flash-Next's map sends `high` to `xhigh` and `medium` to `medium`: both are wrong here (`EFFORT` below is the Qwen4 map).
  * Thinking ON ends the generation prompt with `<think>` (no newline), OFF with `<think></think>`.  History turns are `<think>REASONING</think>CONTENT` with no newlines;
    with `reasoning_effort` off and no reasoning the turn is `<think></think>CONTENT`.
  * `preserve_thinking` (default true) keeps the reasoning of earlier turns; false keeps only the reasoning on and after the last user turn.
  * Tool calls are the Qwen3-coder XML serve's OutputParser already reads (`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`);
    a tool result is its own turn `<|im_start|>tool\\n...\\n<|im_end|>`, not a user turn with `<tool_response>`.
  * Stop ids: <|im_end|> 248046 and <|endoftext|> 248044.  Sampling defaults: thinking temperature 1.0 / top_p 0.95 / top_k 20; non-thinking 0.7 / 0.8 / 20 with presence penalty 1.5.
"""
from __future__ import annotations

import json
import os

SIGNATURE = "Reasoning effort is set to"            # the system header every Qwen4 prompt starts with (template source)
EFFORTS = ("xhigh", "high", "low", "off")
EOS_IDS = (248046, 248044)                          # <|im_end|>, <|endoftext|>
THINK_ID, THINK_END_ID = 248068, 248069
TOOL_CALL_ID, TOOL_CALL_END_ID = 248058, 248059
SAMPLING_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
SAMPLING_NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}

#: a client's word -> the template's `reasoning_effort` (None: thinking off)
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def is_qwen4_template(source: str) -> bool:
    """True for the Qwen4 template: the effort header and the Qwen3-coder tool-call form together."""
    return SIGNATURE in source and "<function={function-name}>" in source


def effort_kwargs(value) -> dict:
    """A client's reasoning effort -> the template kwargs.  Off is `enable_thinking=False` (the template maps it to `off`)."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use off, low, high or xhigh")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def template_kwargs(kwargs: dict) -> dict:
    """Request kwargs (possibly raw `chat_template_kwargs`) made safe for the template: an unknown or conflicting pair would make it raise.
    `reasoning_effort: off` becomes `enable_thinking: False`; `enable_thinking: False` wins over a level; `medium` / `max` are mapped like a client word."""
    out = dict(kwargs or {})
    eff = out.get("reasoning_effort")
    if eff is not None:
        key = str(eff).strip().lower()
        level = EFFORT.get(key, "high")
        if level is None:
            out.pop("reasoning_effort")
            out["enable_thinking"] = False
        else:
            out["reasoning_effort"] = level
    if out.get("enable_thinking") is False:
        out.pop("reasoning_effort", None)
    elif out.get("enable_thinking") is True and out.get("reasoning_effort") == "off":
        out.pop("reasoning_effort")
    return out


def thinking_enabled(kwargs: dict) -> bool:
    """Does the rendered generation prompt end inside `<think>` (the parser then starts in reasoning)?  Off is `enable_thinking=False` or `reasoning_effort='off'`."""
    kw = kwargs or {}
    return kw.get("enable_thinking") is not False and str(kw.get("reasoning_effort")).lower() != "off"


BUDGET_BY_EFFORT = {
    "low": 256,
    "medium": 768,
    "high": 1536,
    "xhigh": 4096,
    "max": 4096,
    "maximum": 4096,
}
_BUDGET_CANONICAL_TIER = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "maximum": "xhigh",
}
_PIN_OFF_VALUES = frozenset(("", "0", "false", "no", "off"))
_PIN_HEADER_MAP = {
    "1": "high",
    "true": "high",
    "yes": "high",
    "on": "high",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "maximum": "xhigh",
}
_ORIG_HEADER = "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}"


def pinned_effort_level() -> str | None:
    """Opt-in (`STRATA_QWEN4_PIN_EFFORT`): target header level (`low` | `high` | `xhigh`), or `None` when disabled.

    `1`/`true`/`high`/`medium` -> `high`; `low` -> `low`; `xhigh`/`max`/`maximum` -> `xhigh`; unset/`0`/`off`/`false` -> disabled.
    """
    raw = os.environ.get("STRATA_QWEN4_PIN_EFFORT")
    if raw is None:
        return None
    key = raw.strip().lower()
    if key in _PIN_OFF_VALUES:
        return None
    level = _PIN_HEADER_MAP.get(key)
    if level is None:
        raise ValueError(f"invalid STRATA_QWEN4_PIN_EFFORT={raw!r}: use 0/off, 1/high, low, or xhigh")
    return level


def pin_effort_enabled() -> bool:
    """Opt-in (`STRATA_QWEN4_PIN_EFFORT`): keep Qwen4's top system header constant across effort tiers."""
    return pinned_effort_level() is not None


def pinned_template(source: str) -> str | None:
    """Pin Qwen4's top system header so dynamic effort transitions preserve 100% of the KV cache prefix."""
    level = pinned_effort_level()
    if level is None or _ORIG_HEADER not in source:
        return None
    pinned_header = "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to " + level + ".' -}}"
    return source.replace(_ORIG_HEADER, pinned_header, 1)


def _parse_budget_int(value, raw: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: budget must be a non-negative integer")
    if isinstance(value, int):
        n = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: empty budget value")
        try:
            n = int(text)
        except ValueError:
            raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: expected non-negative integer, got {value!r}") from None
    else:
        raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: expected non-negative integer, got {value!r}")
    if n < 0:
        raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: budget must be >= 0, got {n}")
    return n


def pinned_budgets() -> dict[str, int]:
    """Effective tier -> thinking budget table under `STRATA_QWEN4_PIN_EFFORT`.

    Defaults to `BUDGET_BY_EFFORT`. Optional `STRATA_QWEN4_PIN_BUDGETS` overrides it:
      - single non-negative integer (e.g. `0` for uncapped, or `1024` for all active tiers);
      - comma-separated `tier=N` pairs (e.g. `low=512,medium=1024,high=0,xhigh=8192`);
      - JSON object (e.g. `{"low": 512, "high": 0}`).
    """
    tiers = {
        "low": BUDGET_BY_EFFORT["low"],
        "medium": BUDGET_BY_EFFORT["medium"],
        "high": BUDGET_BY_EFFORT["high"],
        "xhigh": BUDGET_BY_EFFORT["xhigh"],
    }
    raw = os.environ.get("STRATA_QWEN4_PIN_BUDGETS")
    if raw is not None and raw.strip():
        text = raw.strip()
        if text.startswith("{"):
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as e:
                raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: {e}") from None
            if not isinstance(obj, dict):
                raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: expected JSON object")
            for k, v in obj.items():
                tier = _BUDGET_CANONICAL_TIER.get(str(k).strip().lower())
                if tier is None:
                    raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: unknown tier {k!r} (use low, medium, high, xhigh)")
                tiers[tier] = _parse_budget_int(v, raw)
        elif "=" not in text and ":" not in text and "," not in text:
            n = _parse_budget_int(text, raw)
            for tier in tiers:
                tiers[tier] = n
        else:
            seen = False
            for part in text.split(","):
                item = part.strip()
                if not item:
                    continue
                sep = "=" if "=" in item else (":" if ":" in item else "")
                if not sep:
                    raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: expected tier=N, got {item!r}")
                k, v = item.split(sep, 1)
                tier = _BUDGET_CANONICAL_TIER.get(k.strip().lower())
                if tier is None:
                    raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: unknown tier {k.strip()!r} (use low, medium, high, xhigh)")
                tiers[tier] = _parse_budget_int(v, raw)
                seen = True
            if not seen:
                raise ValueError(f"invalid STRATA_QWEN4_PIN_BUDGETS={raw!r}: no budget entries found")
    return {
        "low": tiers["low"],
        "medium": tiers["medium"],
        "high": tiers["high"],
        "xhigh": tiers["xhigh"],
        "max": tiers["xhigh"],
        "maximum": tiers["xhigh"],
    }


def pinned_budget(effort) -> int:
    """Default thinking budget for an explicit client effort under `STRATA_QWEN4_PIN_EFFORT` (0: uncapped/off)."""
    if effort is None or effort is False:
        return 0
    key = str(effort).strip().lower()
    if key not in _BUDGET_CANONICAL_TIER:
        return 0
    return pinned_budgets()[key]
