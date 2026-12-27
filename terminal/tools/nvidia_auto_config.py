#!/usr/bin/env python3
"""Universal NVIDIA GPU auto-selector and config generator for Qwen4-35B-A3B.

Maps any NVIDIA GPU's VRAM tier and desktop/headless status to a recommended
Qwen4-35B-A3B quantization and minimal Strata run config. All SM-specific and
universal engine/ViT performance optimizations are auto-detected at runtime by
`strata` (apply_nv_auto_opt) and `strata-vision` (VitGpu::load), so the
generated config stays free of hand-tuned optimization env vars.

Examples:
    python3 terminal/tools/nvidia_auto_config.py --plan
    python3 terminal/tools/nvidia_auto_config.py --plan --vram-gib 24 --sm 8.9
    python3 terminal/tools/nvidia_auto_config.py --write-config strata.json \\
        --model-dir /data/models/qwen4 --engine /path/to/strata --vision-exe /path/to/strata-vision
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


DESKTOP_PROCESS_TOKENS = (
    "xorg",
    "xwayland",
    "gnome-shell",
    "kwin",
    "mutter",
    "sway",
    "hyprland",
    "dwm.exe",
    "csrss.exe",
    "explorer.exe",
)


@dataclasses.dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_mib: int
    cc_major: int
    cc_minor: int
    desktop_active: bool
    ram_gib: float | None = None

    @property
    def vram_gib(self) -> float:
        return self.vram_mib / 1024.0

    @property
    def sm(self) -> str:
        return f"sm_{self.cc_major}{self.cc_minor}"


@dataclasses.dataclass(frozen=True)
class TierPlan:
    tier_label: str
    primary_model: str
    alt_model: str
    expected_residency: str
    vision_gpu: bool
    max_context: int
    parallel: int
    spec: int
    vram_reserve_mib: int
    min_ram_gib: int
    ram_warning: str | None
    auto_opt_summary: list[str]


def _parse_sm(raw: str) -> tuple[int, int]:
    m = re.match(r"^\s*(?:sm_)?(\d+)\.?(\d+)\s*$", raw.strip())
    if not m:
        raise ValueError(f"cannot parse compute capability: {raw!r}")
    return int(m.group(1)), int(m.group(2))


def detect_host_ram_gib() -> float | None:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024.0 * 1024.0), 1)
    except OSError:
        pass
    return None


def detect_nvidia_gpu(device: int = 0) -> GpuInfo:
    """Query `nvidia-smi` for GPU name, total VRAM MiB, compute capability, and desktop usage."""
    cmd = [
        "nvidia-smi",
        f"--id={device}",
        "--query-gpu=name,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE).strip()
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        raise RuntimeError(f"unexpected nvidia-smi output: {first!r}")
    name = parts[0]
    vram_mib = int(float(parts[1]))
    cc_major, cc_minor = _parse_sm(parts[2])

    desktop = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    try:
        pout = subprocess.check_output(
            ["nvidia-smi", f"--id={device}", "--query-compute-apps=process_name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        gout = subprocess.check_output(
            ["nvidia-smi", f"--id={device}", "--query-accounted-apps=pid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        _ = gout
        # Also inspect full nvidia-smi process table for graphics (G) apps like Xorg/gnome-shell
        full = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL).lower()
        if any(tok in full for tok in DESKTOP_PROCESS_TOKENS):
            desktop = True
        elif any(tok in pout.lower() for tok in DESKTOP_PROCESS_TOKENS):
            desktop = True
    except (OSError, subprocess.CalledProcessError):
        pass

    return GpuInfo(
        name=name,
        vram_mib=vram_mib,
        cc_major=cc_major,
        cc_minor=cc_minor,
        desktop_active=desktop,
        ram_gib=detect_host_ram_gib(),
    )


def summarize_sm_auto_opt(gpu: GpuInfo, cudart_major: int | None = None) -> list[str]:
    """Describe what `strata` and `strata-vision` will automatically activate for this GPU."""
    cc = gpu.cc_major * 10 + gpu.cc_minor
    notes = [
        "Engine universal: PLE_MT + PARK_FAST_SYNC + KV_GROW_FREE_FIRST + MMQ_TIER_SORT + REFILL_ASYNC + SOLO_MERGE_FIRST + VISION_SHM",
    ]
    if gpu.cc_major == 12 and gpu.cc_minor == 0:
        if cudart_major is None or cudart_major >= 13:
            if gpu.vram_gib > 20.0:
                notes.append("Engine sm_120 (CUDA 13+, >20 GiB): PF_MXFP8 + PF_MXFP8_MOE (hardware FP8 dense+MoE) + KQP_CUDA")
            else:
                notes.append("Engine sm_120 (CUDA 13+, <=20 GiB): PF_MXFP8_MOE + PF_DENSE_MODE=native_i8 + KQP_CUDA")
        else:
            notes.append("Engine sm_120 (CUDA 12.x): PF_DENSE_MODE=native_i8 + KQP_CUDA (upgrade to CUDA 13.x to unlock MXFP8)")
    elif gpu.cc_major >= 8:
        kqp = " + KQP_CUDA (if >=28 SMs)" if cc in (86, 89, 120) else " (KQP_CUDA skipped on datacenter SM)"
        notes.append(f"Engine {gpu.sm}: PF_DENSE_MODE=native_i8{kqp}")
    else:
        notes.append(f"Engine {gpu.sm}: universal prefill/decode defaults (dense INT8 requires sm_80+)")

    if cc >= 75:
        if cc in (86, 89, 120, 121):
            notes.append(f"ViT {gpu.sm}: CUDA FlashAttention (FA_F16ACC) + GEMM_F16ACC + GPU_PREP + FULL_BATCH + CUBLASLT + VIT_BATCH + SHM")
        elif gpu.cc_major >= 8:
            notes.append(f"ViT {gpu.sm}: CUDA FlashAttention (FP32-acc) + GPU_PREP + FULL_BATCH + CUBLASLT + VIT_BATCH + SHM")
        else:
            notes.append(f"ViT {gpu.sm}: CUDA FlashAttention (WMMA FP32-acc) + GPU_PREP + FULL_BATCH + CUBLASLT + VIT_BATCH + SHM")
    else:
        notes.append(f"ViT {gpu.sm}: baseline CUDA ViT + Linux SHM/parallel WebP")
    return notes


def plan_for_gpu(
    gpu: GpuInfo,
    *,
    prefer_quality: bool = False,
    parallel: int | None = None,
    max_context: int | None = None,
    cudart_major: int | None = None,
) -> TierPlan:
    """Pure VRAM-tier -> Qwen4-35B-A3B model and runtime plan."""
    vram = gpu.vram_gib
    reserve = 512 if gpu.desktop_active else 256

    if vram >= 44.0:
        tier = ">=48 GB"
        primary = "UD-Q5_K_XL" if prefer_quality else "UD-Q4_K_XL"
        alt = "UD-Q4_K_XL" if prefer_quality else "UD-Q5_K_XL"
        residency = "100%"
        vision_gpu = True
        def_ctx = 147456
        def_par = 2
        min_ram = 32
    elif vram >= 29.0:
        tier = "32 GB"
        primary = "UD-Q4_K_XL"
        alt = "UD-Q4_K_M"
        residency = "100%"
        vision_gpu = True
        def_ctx = 147456
        def_par = 2
        min_ram = 32
    elif vram >= 21.5:
        tier = "24 GB"
        primary = "UD-Q4_K_M" if prefer_quality else "UD-IQ4_XS"
        alt = "UD-IQ4_XS" if prefer_quality else "UD-Q4_K_M"
        residency = "~88-92% (UD-Q4_K_M)" if prefer_quality else "100% (UD-IQ4_XS)"
        vision_gpu = True
        def_ctx = 147456
        def_par = 1
        min_ram = 48 if prefer_quality else 32
    elif vram >= 14.5:
        tier = "16 GB"
        primary = "UD-IQ4_XS"
        alt = "GSQ-RCO-IQ3_XXS"
        residency = "~58% (UD-IQ4_XS) / ~85% (GSQ-RCO-IQ3_XXS)"
        vision_gpu = True
        def_ctx = 147456
        def_par = 1
        min_ram = 48
    elif vram >= 11.0:
        tier = "12 GB"
        primary = "UD-IQ3_XXS"
        alt = "GSQ-RCO-IQ2_S"
        residency = "~55-75%"
        vision_gpu = not gpu.desktop_active
        def_ctx = 131072
        def_par = 1
        min_ram = 48
    else:
        tier = "8-10 GB"
        primary = "GSQ-RCO-IQ2_S"
        alt = "UD-IQ3_XXS"
        residency = "~25-50%"
        vision_gpu = False
        def_ctx = 65536
        def_par = 1
        min_ram = 48

    eff_par = max(1, int(parallel)) if parallel is not None else def_par
    eff_ctx = int(max_context) if max_context is not None else def_ctx
    spec = 3 if eff_par > 1 else 4

    ram_warning = None
    if gpu.ram_gib is not None and gpu.ram_gib < min_ram:
        ram_warning = (
            f"Host RAM is {gpu.ram_gib:.1f} GiB (recommended >= {min_ram} GiB for {primary} PLE + cold experts); "
            f"expect extra SSD paging on lower RAM."
        )

    return TierPlan(
        tier_label=tier,
        primary_model=primary,
        alt_model=alt,
        expected_residency=residency,
        vision_gpu=vision_gpu,
        max_context=eff_ctx,
        parallel=eff_par,
        spec=spec,
        vram_reserve_mib=reserve,
        min_ram_gib=min_ram,
        ram_warning=ram_warning,
        auto_opt_summary=summarize_sm_auto_opt(gpu, cudart_major=cudart_major),
    )


def build_strata_config(
    plan: TierPlan,
    *,
    engine: str,
    model_dir: str,
    trunk_gguf: str,
    pack_dir: str,
    ple_gguf: str,
    tokenizer_dir: str,
    chat_template: str | None = None,
    expert_profile: str | None = None,
    mtp_dir: str | None = None,
    vision_exe: str | None = None,
    mmproj_gguf: str | None = None,
    log_path: str | None = None,
    port: int = 8888,
    host: str = "0.0.0.0",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Build a minimal Strata run config JSON relying on engine/ViT SM auto-defaults."""
    args: list[str] = [
        "--pack", pack_dir,
        "--native", trunk_gguf,
        "--native-dense-gguf", trunk_gguf,
        "--ple-gguf", ple_gguf,
    ]
    if expert_profile:
        args += ["--expert-profile", expert_profile]
    args += [
        "--ple-io", "ram",
        "--expert-cache", "auto",
        "--kv-grow",
        "--prefill", "4096",
        "--kv", "int8",
    ]
    if vision_exe and mmproj_gguf:
        args += ["--vision"]
    if mtp_dir:
        args += ["--mtp", mtp_dir, "--spec", str(plan.spec)]
    args += [
        "--max-context", str(plan.max_context),
        "--conversation-cache-mib", "4096",
        "--vram-reserve-mib", str(plan.vram_reserve_mib),
    ]
    if plan.parallel > 1:
        args += ["--batch", str(plan.parallel)]

    # Only non-auto behavioral / functional env vars are emitted here; all SM performance
    # flags are auto-configured by `strata` and `strata-vision` at startup.
    env: dict[str, str] = {
        "STRATA_VIT_RESIZE": "stretch",
        "STRATA_VISION_MAX_TOKENS": "2048",
    }
    if plan.parallel > 1:
        env["STRATA_BATCH_MTP"] = "1"

    cfg: dict[str, Any] = {
        "exe": engine,
        "model_name": f"Qwen4-35B-A3B-{plan.primary_model}",
        "family": "qwen4",
        "backend": "cuda",
        "gpu": 0,
        "host": host,
        "port": port,
        "parallel": plan.parallel,
        "open_browser": False,
        "tokenizer": tokenizer_dir,
        "args": args,
        "env": env,
    }
    if chat_template:
        cfg["chat_template"] = chat_template
    if log_path:
        cfg["log"] = log_path
    if api_key:
        cfg["api_key"] = api_key
    if vision_exe and mmproj_gguf:
        cfg["vision"] = {
            "exe": vision_exe,
            "mmproj": mmproj_gguf,
            "model": trunk_gguf,
            "gpu": plan.vision_gpu,
            "max_tokens": 2048,
        }
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Auto-plan Qwen4-35B-A3B deployment for any NVIDIA GPU.")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index for nvidia-smi (default: 0)")
    ap.add_argument("--vram-gib", type=float, default=None, help="Override GPU VRAM in GiB (offline planning)")
    ap.add_argument("--sm", type=str, default=None, help="Override compute capability, e.g. 8.9 or 12.0")
    ap.add_argument("--ram-gib", type=float, default=None, help="Override host RAM in GiB")
    ap.add_argument("--desktop", action="store_true", help="Force desktop mode (--vram-reserve-mib 512)")
    ap.add_argument("--headless", action="store_true", help="Force headless mode (--vram-reserve-mib 256)")
    ap.add_argument("--prefer-quality", action="store_true", help="Prefer higher quality model on 24GB/48GB+ tiers")
    ap.add_argument("--parallel", type=int, default=None, help="Override parallel slots")
    ap.add_argument("--max-context", type=int, default=None, help="Override max context tokens")
    ap.add_argument("--cudart-major", type=int, default=None, help="Override CUDA toolkit major version (12 or 13)")
    ap.add_argument("--plan", action="store_true", help="Print plan and exit without writing files")
    ap.add_argument("--json", action="store_true", help="Output plan as JSON")
    ap.add_argument("--write-config", type=str, default=None, help="Write Strata run config JSON to this path")
    ap.add_argument("--engine", type=str, default="strata", help="Path to strata binary")
    ap.add_argument("--vision-exe", type=str, default=None, help="Path to strata-vision binary")
    ap.add_argument("--model-dir", type=str, default=".", help="Model directory")
    ap.add_argument("--trunk-gguf", type=str, default=None, help="Path to split trunk40 GGUF")
    ap.add_argument("--pack-dir", type=str, default=None, help="Path to pack directory")
    ap.add_argument("--ple-gguf", type=str, default=None, help="Path to shard 2 PLE GGUF")
    ap.add_argument("--tokenizer-dir", type=str, default=None, help="Path to tokenizer directory")
    ap.add_argument("--mtp-dir", type=str, default=None, help="Path to native MTP runtime directory")
    ap.add_argument("--mmproj-gguf", type=str, default=None, help="Path to mmproj-BF16.gguf")
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--api-key", type=str, default=None)
    ns = ap.parse_args(argv)

    if ns.vram_gib is not None or ns.sm is not None:
        maj, mn = _parse_sm(ns.sm or "8.9")
        vram_mib = int(round((ns.vram_gib if ns.vram_gib is not None else 16.0) * 1024))
        desktop = True if ns.desktop else (False if ns.headless else False)
        gpu = GpuInfo(
            name=f"NVIDIA sm_{maj}{mn} ({vram_mib} MiB)",
            vram_mib=vram_mib,
            cc_major=maj,
            cc_minor=mn,
            desktop_active=desktop,
            ram_gib=ns.ram_gib if ns.ram_gib is not None else detect_host_ram_gib(),
        )
    else:
        gpu = detect_nvidia_gpu(ns.device)
        if ns.desktop:
            gpu = dataclasses.replace(gpu, desktop_active=True)
        elif ns.headless:
            gpu = dataclasses.replace(gpu, desktop_active=False)
        if ns.ram_gib is not None:
            gpu = dataclasses.replace(gpu, ram_gib=ns.ram_gib)

    plan = plan_for_gpu(
        gpu,
        prefer_quality=ns.prefer_quality,
        parallel=ns.parallel,
        max_context=ns.max_context,
        cudart_major=ns.cudart_major,
    )

    if ns.write_config:
        mdir = Path(ns.model_dir)
        cfg = build_strata_config(
            plan,
            engine=ns.engine,
            model_dir=str(mdir),
            trunk_gguf=ns.trunk_gguf or str(mdir / f"Qwen4-35B-A3B-{plan.primary_model}-trunk40.gguf"),
            pack_dir=ns.pack_dir or str(mdir / "pack"),
            ple_gguf=ns.ple_gguf or str(mdir / f"Qwen4-35B-A3B-{plan.primary_model}-00002-of-00002.gguf"),
            tokenizer_dir=ns.tokenizer_dir or str(mdir / "tokenizer"),
            mtp_dir=ns.mtp_dir,
            vision_exe=ns.vision_exe,
            mmproj_gguf=ns.mmproj_gguf,
            port=ns.port,
            host=ns.host,
            api_key=ns.api_key,
        )
        out_path = Path(ns.write_config)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote Strata config to {out_path}")

    if ns.json:
        print(json.dumps({"gpu": dataclasses.asdict(gpu), "plan": dataclasses.asdict(plan)}, indent=2))
        return 0

    print(f"GPU:            {gpu.name} ({gpu.vram_gib:.1f} GiB, {gpu.sm}, {'desktop' if gpu.desktop_active else 'headless'})")
    if gpu.ram_gib is not None:
        print(f"Host RAM:       {gpu.ram_gib:.1f} GiB (tier recommends >= {plan.min_ram_gib} GiB)")
    print(f"VRAM Tier:      {plan.tier_label}")
    print(f"Model Pick:     {plan.primary_model} (alt: {plan.alt_model})")
    print(f"Residency Est.: {plan.expected_residency}")
    print(f"Runtime Args:   --kv int8 --kv-grow --max-context {plan.max_context} --vram-reserve-mib {plan.vram_reserve_mib} --spec {plan.spec}"
          + (f" --batch {plan.parallel}" if plan.parallel > 1 else ""))
    print(f"Vision:         {'GPU' if plan.vision_gpu else 'CPU (saves ~1.1 GiB VRAM for experts)'}")
    print("Auto-Opt (zero manual perf env needed; STRATA_AUTO_OPT=0 disables):")
    for line in plan.auto_opt_summary:
        print(f"  - {line}")
    if plan.ram_warning:
        print(f"WARNING:        {plan.ram_warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
