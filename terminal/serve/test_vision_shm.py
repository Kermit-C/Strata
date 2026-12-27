"""Tests for opt-in POSIX SHM zero-disk transport, ENCRGB protocol, and fast WebP decoding.

    PYTHONPATH=terminal python3 -m unittest terminal/serve/test_vision_shm.py -v
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate

try:
    from PIL import Image
except ImportError:
    Image = None

ROOT = Path(__file__).resolve().parents[1]


def make_png(w=16, h=12, color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def make_webp(w=32, h=24, *, lossless=True, rgba=False) -> tuple[bytes, bytes, tuple[int, int]]:
    if rgba:
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        im.putpixel((0, 0), (10, 20, 30, 255))
        im.putpixel((1, 0), (100, 150, 200, 128))
        expected = Image.new("RGB", (w, h), (255, 255, 255))
        expected.paste(im, mask=im.split()[-1])
        expected_rgb = expected.tobytes()
    else:
        im = Image.new("RGB", (w, h))
        for y in range(h):
            for x in range(w):
                im.putpixel((x, y), ((x * 7) % 256, (y * 11) % 256, ((x + y) * 5) % 256))
        expected_rgb = im.tobytes()
    buf = io.BytesIO()
    im.save(buf, format="WEBP", lossless=lossless)
    return buf.getvalue(), expected_rgb, (w, h)


def make_rotated_jpeg(w=40, h=20, orientation=6) -> bytes:
    im = Image.new("RGB", (w, h), (200, 30, 30))
    im.putpixel((0, 0), (10, 220, 50))
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


class ProtocolPipe:
    """In-memory mock of strata-vision stdin/stdout supporting ENC, ENCRGB, and ENCBATCH."""

    def __init__(self, root: Path, *, fail_cmd: str | None = None):
        self.root = root
        self.fail_cmd = fail_cmd
        self.commands: list[str] = []
        self.received_rgb: list[tuple[bytes, int, int]] = []
        self.batches: list[list[str]] = []
        self._answers: list[str] = []
        self._in_batch: list[str] | None = None
        self._batch_expect = 0

    def _finish_batch(self) -> None:
        sub_lines = self._in_batch or []
        self._in_batch = None
        self._batch_expect = 0
        self.batches.append(list(sub_lines))
        if self.fail_cmd == "ENCBATCH":
            self._answers.append("ERR injected batch failure\n")
            return
        ok_lines: list[str] = []
        for idx, sub in enumerate(sub_lines):
            parts = sub.split()
            if parts[0] == "RGB":
                _, rgb_name, w_s, h_s, out = parts
                w, h = int(w_s), int(h_s)
                rgb = (self.root / rgb_name).read_bytes()
                if len(rgb) != w * h * 3:
                    self._answers.append(f"ERR raw rgb size mismatch ({len(rgb)} != {w * h * 3})\n")
                    return
                self.received_rgb.append((rgb, w, h))
                (self.root / out).write_bytes(hashlib.sha256(rgb).digest())
                ok_lines.append(f"OK {4 + idx} 2 2 1\n")
            elif parts[0] == "IMG":
                _, image, out = parts
                raw = (self.root / image).read_bytes()
                (self.root / out).write_bytes(hashlib.sha256(raw).digest())
                ok_lines.append(f"OK {4 + idx} 2 2 1\n")
            else:
                self._answers.append(f"ERR unexpected batch item {parts[0]}\n")
                return
        self._answers.append(f"OKBATCH {len(sub_lines)}\n")
        self._answers.extend(ok_lines)

    def write(self, payload: str) -> None:
        for raw_line in payload.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if self._in_batch is not None:
                self._in_batch.append(line)
                if len(self._in_batch) == self._batch_expect:
                    self._finish_batch()
                continue
            self.commands.append(line)
            parts = line.split()
            cmd = parts[0]
            if cmd == "ENCBATCH":
                self._batch_expect = int(parts[1])
                self._in_batch = []
                continue
            if self.fail_cmd and cmd == self.fail_cmd:
                self._answers.append("ERR injected failure\n")
                continue
            if cmd == "ENC":
                _, image, out = parts
                raw = (self.root / image).read_bytes()
                (self.root / out).write_bytes(hashlib.sha256(raw).digest())
                self._answers.append("OK 4 2 2 1\n")
            elif cmd == "ENCRGB":
                _, rgb_name, w_s, h_s, out = parts
                w, h = int(w_s), int(h_s)
                rgb = (self.root / rgb_name).read_bytes()
                if len(rgb) != w * h * 3:
                    self._answers.append(f"ERR raw rgb size mismatch ({len(rgb)} != {w * h * 3})\n")
                    continue
                self.received_rgb.append((rgb, w, h))
                (self.root / out).write_bytes(hashlib.sha256(rgb).digest())
                self._answers.append("OK 4 2 2 1\n")
            else:
                self._answers.append(f"ERR unexpected command {cmd}\n")

    def flush(self) -> None:
        pass

    def readline(self) -> str:
        return self._answers.pop(0) if self._answers else ""


class VisionShmEnvContract(unittest.TestCase):
    def test_env_flag_precedence_and_defaults(self):
        # Default ON on Linux, OFF on non-Linux when unset
        self.assertTrue(server.vision_shm_enabled({}, platform="linux"))
        self.assertFalse(server.vision_shm_enabled({}, platform="darwin"))
        self.assertFalse(server.vision_shm_enabled({}, platform="win32"))
        # Kill switches disable Linux auto default
        self.assertFalse(server.vision_shm_enabled({"STRATA_AUTO_OPT": "0"}, platform="linux"))
        self.assertFalse(server.vision_shm_enabled({"STRATA_DEFAULTS": "026"}, platform="linux"))
        self.assertFalse(server.vision_shm_enabled({"STRATA_VISION_FAST": "0"}, platform="linux"))
        # Explicit opt-in works on any platform
        self.assertTrue(server.vision_shm_enabled({"STRATA_VISION_FAST": "1"}, platform="darwin"))
        self.assertTrue(server.vision_shm_enabled({"STRATA_VISION_SHM": "1"}, platform="darwin"))
        # Explicit STRATA_VISION_SHM overrides STRATA_VISION_FAST in both directions.
        self.assertFalse(server.vision_shm_enabled({"STRATA_VISION_FAST": "1", "STRATA_VISION_SHM": "0"}, platform="linux"))
        self.assertFalse(server.vision_shm_enabled({"STRATA_VISION_FAST": "1", "STRATA_VISION_SHM": "false"}, platform="linux"))
        self.assertTrue(server.vision_shm_enabled({"STRATA_VISION_FAST": "0", "STRATA_VISION_SHM": "1"}, platform="linux"))
        # Blank STRATA_VISION_SHM is treated as unset and falls back to STRATA_VISION_FAST.
        self.assertTrue(server.vision_shm_enabled({"STRATA_VISION_FAST": "1", "STRATA_VISION_SHM": "   "}, platform="darwin"))
        self.assertFalse(server.vision_shm_enabled({"STRATA_VISION_FAST": "0", "STRATA_VISION_SHM": ""}, platform="linux"))

    def test_cache_max_env_parsing_and_init_wiring(self):
        self.assertEqual(server.Vision.cache_limit_from_env({}), 128)
        self.assertEqual(server.Vision.cache_limit_from_env({"STRATA_VISION_CACHE_MAX": "  "}), 128)
        self.assertEqual(server.Vision.cache_limit_from_env({"STRATA_VISION_CACHE_MAX": "256"}), 256)
        self.assertEqual(server.Vision.cache_limit_from_env({"STRATA_VISION_CACHE_MAX": " 512 "}), 512)
        for bad in ("0", "-1", "-64", "abc", "12.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                server.Vision.cache_limit_from_env({"STRATA_VISION_CACHE_MAX": bad})
        cfg = {"exe": "strata-vision", "mmproj": "m.gguf", "model": "t.gguf", "gpu": True}
        v = server.Vision(cfg, env={"STRATA_VISION_CACHE_MAX": "320"}, lazy=True)
        self.addCleanup(v.shutdown)
        self.assertEqual(v.cache_max, 320)


class VisionShmWorkDirAndEviction(unittest.TestCase):
    def test_work_dir_uses_shm_only_when_opt_in_and_space_available(self):
        with tempfile.TemporaryDirectory() as fake_shm:
            fake_shm_path = Path(fake_shm)
            # 1) use_shm=True with >= 512 MiB free -> created under fake_shm
            with mock.patch.object(server.Vision, "_shm_dir_ready", return_value=fake_shm_path):
                d = server.Vision.work_dir(use_shm=True)
                try:
                    self.assertEqual(d.parent, fake_shm_path)
                    self.assertTrue(d.name.startswith("strata-vision-"))
                finally:
                    d.rmdir()

            # 2) use_shm=False -> never calls _shm_dir_ready
            with mock.patch.object(server.Vision, "_shm_dir_ready",
                                   side_effect=AssertionError("must not touch /dev/shm when disabled")):
                d = server.Vision.work_dir(use_shm=False)
                try:
                    self.assertNotEqual(d.parent, fake_shm_path)
                finally:
                    d.rmdir()

            # 3) _shm_dir_ready returns None (e.g. < 512 MiB free or non-Linux) -> falls back cleanly
            with mock.patch.object(server.Vision, "_shm_dir_ready", return_value=None):
                d = server.Vision.work_dir(use_shm=True)
                try:
                    self.assertTrue(d.is_dir())
                    self.assertNotEqual(d.parent, fake_shm_path)
                finally:
                    d.rmdir()

    def test_shm_dir_ready_checks_512mib_threshold(self):
        usage_ok = SimpleNamespace(total=4 << 30, used=1 << 30, free=600 << 20)
        usage_low = SimpleNamespace(total=4 << 30, used=3900 << 20, free=200 << 20)
        with mock.patch.object(server.sys, "platform", "linux"), \
                mock.patch.object(Path, "is_dir", return_value=True), \
                mock.patch.object(os, "access", return_value=True):
            with mock.patch.object(server.shutil, "disk_usage", return_value=usage_ok):
                self.assertEqual(server.Vision._shm_dir_ready(), Path("/dev/shm"))
            with mock.patch.object(server.shutil, "disk_usage", return_value=usage_low):
                self.assertIsNone(server.Vision._shm_dir_ready())

    def test_shm_low_space_evicts_oldest_unpinned_while_respecting_pins(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches = root, threading.RLock(), {}, 0
            v.cache_max = 128
            v.use_shm = True
            v._dir_on_shm = True
            v.stopped = False
            paths = []
            for i in range(4):
                p = root / f"k{i}.sve"
                p.write_bytes(b"x" * 16)
                v.cache[f"k{i}"] = (p, 1)
                paths.append(p)

            # Pin k0 so it cannot be evicted even under low /dev/shm space.
            pinned = v.pin_files([paths[0]])
            free_seq = iter([
                SimpleNamespace(free=100 << 20),   # triggers eviction of k1
                SimpleNamespace(free=100 << 20),   # triggers eviction of k2
                SimpleNamespace(free=600 << 20),   # space recovered -> stop evicting
            ])
            with mock.patch.object(server.shutil, "disk_usage", side_effect=lambda _: next(free_seq)):
                with v.lock:
                    v._trim_cache()

            self.assertIn("k0", v.cache)
            self.assertTrue(paths[0].exists())
            self.assertNotIn("k1", v.cache)
            self.assertFalse(paths[1].exists())
            self.assertNotIn("k2", v.cache)
            self.assertFalse(paths[2].exists())
            self.assertIn("k3", v.cache)
            self.assertTrue(paths[3].exists())
            v.unpin_files(pinned)

    def test_ready_line_parses_encrgb_and_encbatch_capabilities_backward_compatibly(self):
        for line, want_reader, want_encrgb, want_encbatch in (
            ("READY 2560 own encrgb=1 encbatch=1\n", "own", True, True),
            ("READY 2560 own encrgb=1\n", "own", True, False),
            ("READY 2560 own\n", "own", False, False),
            ("READY 2560 mtmd\n", "mtmd", False, False),
            ("READY 2048\n", None, False, False),
        ):
            with self.subTest(line=line.strip()), tempfile.TemporaryDirectory() as d:
                v = server.Vision.__new__(server.Vision)
                v.dir = Path(d)
                v.spawn = (["strata-vision"], None, None)
                v.lock = threading.RLock()
                v.cache = {}
                v.stopped = True
                v.supports_encrgb = False
                v.supports_encbatch = False
                fake_proc = SimpleNamespace(
                    stdout=io.StringIO(line),
                    stdin=io.StringIO(),
                    poll=lambda: None,
                    kill=lambda: None,
                )
                with mock.patch.object(server, "popen", return_value=fake_proc):
                    v._start_reader()
                self.assertEqual(v.reader, want_reader)
                self.assertEqual(v.supports_encrgb, want_encrgb)
                self.assertEqual(v.supports_encbatch, want_encbatch)

    def test_shutdown_removes_work_dir(self):
        with tempfile.TemporaryDirectory() as parent:
            work = Path(parent) / "strata-vision-shm-test"
            work.mkdir()
            (work / "abc.sve").write_bytes(b"data")
            v = server.Vision.__new__(server.Vision)
            v.dir = work
            v.proc = None
            v.stopped = True
            v.shutdown()
            self.assertFalse(work.exists())


@unittest.skipIf(Image is None, "Pillow is not installed")
class VisionEncRgbFastPath(unittest.TestCase):
    @contextlib.contextmanager
    def vision(self, *, use_shm: bool, supports_encrgb: bool, fail_cmd: str | None = None):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches = root, threading.RLock(), {}, 0
            v.cache_max = 64
            v.stopped = False
            v.use_shm = use_shm
            v._dir_on_shm = False
            v.supports_encrgb = supports_encrgb
            pipe = ProtocolPipe(root, fail_cmd=fail_cmd)
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            yield v, pipe

    def test_webp_uses_encrgb_skips_normalize_and_caches_by_raw_key(self):
        raw_webp, expected_rgb, (w, h) = make_webp(32, 24, lossless=True, rgba=False)
        raw_key = hashlib.sha256(raw_webp).hexdigest()[:32]
        with self.vision(use_shm=True, supports_encrgb=True) as (v, pipe):
            with mock.patch.object(v, "normalize", side_effect=AssertionError("normalize() must not run on ENCRGB fast path")):
                path1, tok1 = v.encode(raw_webp)
                self.assertEqual(tok1, 4)
                self.assertEqual(path1.stem, raw_key)
                self.assertEqual(len(pipe.commands), 1)
                self.assertTrue(pipe.commands[0].startswith(f"ENCRGB {raw_key}.rgb {w} {h} {raw_key}.sve"))
                self.assertEqual(len(pipe.received_rgb), 1)
                self.assertEqual(pipe.received_rgb[0], (expected_rgb, w, h))
                # Temp .rgb file must be unlinked after encode.
                self.assertEqual(list(v.dir.glob("*.rgb")), [])
                # Cache hit via all_cached() and encode() skips decode_rgb and encoder.
                with mock.patch.object(v, "decode_rgb", side_effect=AssertionError("decode_rgb must not run on cache hit")):
                    self.assertTrue(v.all_cached([raw_webp]))
                    self.assertEqual(v.encode(raw_webp), (path1, tok1))
                self.assertEqual(len(pipe.commands), 1)

    def test_rgba_webp_and_rotated_jpeg_match_pillow_pixels_over_encrgb(self):
        rgba_webp, expected_rgba_rgb, (rw, rh) = make_webp(12, 10, lossless=True, rgba=True)
        rot_jpeg = make_rotated_jpeg(40, 20, orientation=6)
        with self.vision(use_shm=True, supports_encrgb=True) as (v, pipe):
            with mock.patch.object(v, "normalize", side_effect=AssertionError("normalize() must not run")):
                v.encode(rgba_webp)
                v.encode(rot_jpeg)
            self.assertEqual(len(pipe.commands), 2)
            self.assertTrue(pipe.commands[0].startswith("ENCRGB "))
            self.assertTrue(pipe.commands[1].startswith("ENCRGB "))
            self.assertEqual(pipe.received_rgb[0], (expected_rgba_rgb, rw, rh))
            # Rotated 40x20 EXIF=6 becomes 20x40 upright.
            _, jw, jh = pipe.received_rgb[1]
            self.assertEqual((jw, jh), (20, 40))

    def test_passthrough_png_still_uses_enc_even_in_shm_mode(self):
        raw_png = make_png(16, 12)
        with self.vision(use_shm=True, supports_encrgb=True) as (v, pipe):
            v.encode(raw_png)
            self.assertEqual(len(pipe.commands), 1)
            self.assertTrue(pipe.commands[0].startswith("ENC "))
            self.assertEqual(list(v.dir.glob("*.img")), [])

    def test_fallback_to_enc_when_reader_lacks_encrgb(self):
        raw_webp, _, _ = make_webp(16, 12)
        with self.vision(use_shm=True, supports_encrgb=False) as (v, pipe):
            v.encode(raw_webp)
            self.assertEqual(len(pipe.commands), 1)
            self.assertTrue(pipe.commands[0].startswith("ENC "))

    def test_default_path_unchanged_when_shm_env_unset(self):
        raw_webp, _, _ = make_webp(16, 12)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_VISION_SHM", None)
            os.environ.pop("STRATA_VISION_FAST", None)
            with self.vision(use_shm=False, supports_encrgb=True) as (v, pipe):
                v.encode(raw_webp)
                self.assertEqual(len(pipe.commands), 1)
                self.assertTrue(pipe.commands[0].startswith("ENC "))

    def test_resolve_or_encode_all_elastic_start_and_dedup_with_encrgb(self):
        raw_webp, expected_rgb, (w, h) = make_webp(20, 16)
        with self.vision(use_shm=True, supports_encrgb=False) as (v, pipe):
            started = []

            def on_miss():
                started.append(1)
                # Simulate elastic strata-vision starting and reporting READY ... encrgb=1
                v.supports_encrgb = True

            with mock.patch.object(v, "normalize", side_effect=AssertionError("normalize() must not run")):
                res = v.resolve_or_encode_all([raw_webp, raw_webp], on_miss=on_miss)
            self.assertEqual(len(started), 1)
            self.assertEqual(len(pipe.commands), 1)
            self.assertTrue(pipe.commands[0].startswith("ENCRGB "))
            self.assertEqual(res[0], res[1])
            self.assertEqual(pipe.received_rgb[0], (expected_rgb, w, h))

    def test_resolve_or_encode_all_elastic_fallback_when_reader_old(self):
        raw_webp, _, _ = make_webp(20, 16)
        with self.vision(use_shm=True, supports_encrgb=False) as (v, pipe):
            # Elastic reader starts without encrgb=1 -> falls back cleanly to normalize() + ENC.
            res = v.resolve_or_encode_all([raw_webp, raw_webp], on_miss=lambda: None)
            self.assertEqual(len(pipe.commands), 1)
            self.assertTrue(pipe.commands[0].startswith("ENC "))
            self.assertEqual(res[0], res[1])

    def test_encrgb_error_unlinks_temp_rgb_file(self):
        raw_webp, _, _ = make_webp(16, 12)
        with self.vision(use_shm=True, supports_encrgb=True, fail_cmd="ENCRGB") as (v, pipe):
            with self.assertRaises(ValueError):
                v.encode(raw_webp)
            self.assertEqual(list(v.dir.glob("*.rgb")), [])

    def test_decode_rgb_enforces_format_allowlist(self):
        for fmt in ("PPM", "ICO", "TGA"):
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format=fmt)
            with self.subTest(fmt=fmt), self.assertRaises(ValueError):
                server.Vision.decode_rgb(buf.getvalue())

    def test_libwebp_fast_decoder_exactness_and_safe_fallbacks(self):
        # Non-WebP returns None
        self.assertIsNone(server._decode_webp_rgb(b"\x89PNG\r\n\x1a\n1234567890123456"))
        # Synthetic VP8X with EXIF flag (0x08) must return None so Pillow handles orientation.
        vp8x_exif = b"RIFF\x20\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00" + bytes([0x08]) + b"\x00" * 16
        self.assertIsNone(server._decode_webp_rgb(vp8x_exif))
        # Synthetic VP8X with Alpha flag (0x10) must return None so Pillow composites onto white.
        vp8x_alpha = b"RIFF\x20\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00" + bytes([0x10]) + b"\x00" * 16
        self.assertIsNone(server._decode_webp_rgb(vp8x_alpha))

        # If a compatible libwebp is present locally, verify pixel-exact RGB decoding.
        state = None
        for cand in ("libwebp.so.7", "/opt/homebrew/anaconda3/lib/libwebp.dylib", "/opt/homebrew/lib/libwebp.dylib"):
            state = server._load_libwebp(cand)
            if state is not None:
                break
        if state is None:
            self.skipTest("no compatible local libwebp shared library available")
        for lossless in (True, False):
            raw_webp, _, (w, h) = make_webp(32, 24, lossless=lossless, rgba=False)
            got = server._decode_webp_rgb(raw_webp, _state=state)
            self.assertIsNotNone(got)
            rgb, gw, gh = got
            self.assertEqual((gw, gh), (w, h))
            pil_rgb = Image.open(io.BytesIO(raw_webp)).convert("RGB").tobytes()
            self.assertEqual(rgb, pil_rgb)
        # RGBA WebP must return None so Pillow flattens alpha onto white.
        rgba_webp, _, _ = make_webp(12, 10, lossless=True, rgba=True)
        self.assertIsNone(server._decode_webp_rgb(rgba_webp, _state=state))


@unittest.skipIf(Image is None, "Pillow is not installed")
class VisionEncBatchAndPredecode(unittest.TestCase):
    @contextlib.contextmanager
    def vision(self, *, use_shm: bool = True, supports_encrgb: bool = True,
               supports_encbatch: bool = True, fail_cmd: str | None = None, env: dict | None = None):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches = root, threading.RLock(), {}, 0
            v.cache_max = 64
            v.stopped = False
            v.use_shm = use_shm
            v._dir_on_shm = False
            v.supports_encrgb = supports_encrgb
            v.supports_encbatch = supports_encbatch
            v.spawn = (["strata-vision"], None, env)
            pipe = ProtocolPipe(root, fail_cmd=fail_cmd)
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            yield v, pipe

    def test_encbatch_mixed_webp_png_and_duplicate_single_roundtrip(self):
        webp1, rgb1, (w1, h1) = make_webp(24, 16, lossless=True)
        png1 = make_png(16, 12, color=(5, 60, 180))
        webp2, rgb2, (w2, h2) = make_webp(32, 20, lossless=False)
        with self.vision() as (v, pipe):
            with mock.patch.object(v, "normalize", side_effect=AssertionError("normalize() must not run on ENCBATCH")):
                res = v.resolve_or_encode_all([webp1, png1, webp2, webp1])
            self.assertEqual(pipe.commands, ["ENCBATCH 3"])
            self.assertEqual(len(pipe.batches), 1)
            sub = pipe.batches[0]
            self.assertEqual(len(sub), 3)
            self.assertTrue(sub[0].startswith("RGB "))
            self.assertTrue(sub[1].startswith("IMG "))
            self.assertTrue(sub[2].startswith("RGB "))
            # Duplicate slot 3 maps to exact same (path, tokens) as slot 0.
            self.assertEqual(res[0], res[3])
            self.assertEqual(res[0][1], 4)
            self.assertEqual(res[1][1], 5)
            self.assertEqual(res[2][1], 6)
            self.assertEqual(pipe.received_rgb[0], (rgb1, w1, h1))
            self.assertEqual(pipe.received_rgb[1][1:], (w2, h2))
            self.assertEqual(res[0][0].read_bytes(), hashlib.sha256(rgb1).digest())
            self.assertEqual(res[1][0].read_bytes(), hashlib.sha256(png1).digest())
            # All temporary .rgb and .img files must be unlinked.
            self.assertEqual(list(v.dir.glob("*.rgb")), [])
            self.assertEqual(list(v.dir.glob("*.img")), [])
            # Second call is a 100% cache hit with zero encoder traffic.
            res2 = v.resolve_or_encode_all([webp1, png1, webp2, webp1])
            self.assertEqual(res2, res)
            self.assertEqual(len(pipe.commands), 1)

    def test_encbatch_error_cleans_up_all_temp_files(self):
        webp1, _, _ = make_webp(16, 12)
        png1 = make_png(16, 12)
        with self.vision(fail_cmd="ENCBATCH") as (v, pipe):
            with self.assertRaises(ValueError):
                v.resolve_or_encode_all([webp1, png1])
            self.assertEqual(list(v.dir.glob("*.rgb")), [])
            self.assertEqual(list(v.dir.glob("*.img")), [])

    def test_encbatch_fallback_when_absent_or_disabled_via_env(self):
        webp1, _, _ = make_webp(16, 12)
        webp2, _, _ = make_webp(20, 14)
        # 1) Older reader without encbatch=1 -> serial ENCRGB per image
        with self.vision(supports_encrgb=True, supports_encbatch=False) as (v, pipe):
            v.resolve_or_encode_all([webp1, webp2])
            self.assertEqual(len(pipe.commands), 2)
            self.assertTrue(all(c.startswith("ENCRGB ") for c in pipe.commands))
            self.assertEqual(list(v.dir.glob("*.rgb")), [])

        # 2) STRATA_VIT_BATCH=0 explicitly disables ENCBATCH -> serial ENCRGB per image
        with self.vision(supports_encrgb=True, supports_encbatch=True, env={"STRATA_VIT_BATCH": "0"}) as (v, pipe):
            v.resolve_or_encode_all([webp1, webp2])
            self.assertEqual(len(pipe.commands), 2)
            self.assertTrue(all(c.startswith("ENCRGB ") for c in pipe.commands))
            self.assertEqual(list(v.dir.glob("*.rgb")), [])

    def test_predecode_for_batch_overlaps_locked_vision_reuses_files_and_cleans_on_cancel(self):
        webp1, rgb1, (w1, h1) = make_webp(24, 16)
        webp2, rgb2, (w2, h2) = make_webp(28, 20)
        with self.vision() as (v, pipe):
            # 1) Pre-decode succeeds lock-free while another thread holds v.lock (simulating active ViT GPU work).
            locked = threading.Event()
            release = threading.Event()

            def hold_lock():
                with v.lock:
                    locked.set()
                    release.wait(3)

            holder = threading.Thread(target=hold_lock, daemon=True)
            holder.start()
            self.assertTrue(locked.wait(2))
            decode_calls = []
            real_decode = v.decode_rgb

            def spy_decode(data):
                decode_calls.append(len(data))
                return real_decode(data)

            try:
                with mock.patch.object(v, "decode_rgb", side_effect=spy_decode):
                    pre = v.predecode_for_batch([webp1, webp2])
            finally:
                release.set()
                holder.join(2)

            self.assertEqual(len(pre.items), 2)
            self.assertEqual(len(list(v.dir.glob("*.rgb"))), 2)
            # Reused inside resolve_or_encode_all without decoding again.
            with mock.patch.object(v, "decode_rgb", side_effect=AssertionError("must reuse predecoded .rgb")):
                try:
                    res = v.resolve_or_encode_all([webp1, webp2], predecoded=pre)
                finally:
                    pre.cleanup()
            self.assertEqual(pipe.commands, ["ENCBATCH 2"])
            self.assertEqual(len(res), 2)
            self.assertEqual(list(v.dir.glob("*.rgb")), [])

            # 2) Cancel mid-predecode cleans up any temp files created so far.
            webp3, _, _ = make_webp(18, 12)
            webp4, _, _ = make_webp(22, 14)
            cancel = threading.Event()
            seen = 0

            def cancel_on_decode(raw, raw_key, *, force_single_thread=False):
                item = server.Vision._decode_miss_to_item(v, raw, raw_key, force_single_thread=force_single_thread)
                cancel.set()
                return item

            with mock.patch.object(v, "_decode_miss_to_item", side_effect=cancel_on_decode):
                with self.assertRaises(server.ClientGone):
                    v.predecode_for_batch([webp3, webp4], cancel=cancel)
            self.assertEqual(list(v.dir.glob("*.rgb")), [])

    def test_service_prepare_end_to_end_uses_predecode_and_encbatch(self):
        import base64
        webp1, _, _ = make_webp(20, 16)
        webp2, _, _ = make_webp(24, 18)
        urls = [f"data:image/webp;base64,{base64.b64encode(b).decode('ascii')}" for b in (webp1, webp2)]
        with self.vision() as (v, pipe):
            tok = server.ByteTokenizer()
            eng = server.MockEngine(tok, "ok", max_context=131072)
            eng.info = {"sve_list": 1}
            svc = server.Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
            try:
                msgs = [{"role": "user", "content": [{"type": "image", "source": u} for u in urls]}]
                svc.prepare(msgs, None, {"enable_thinking": False})
                self.assertEqual(pipe.commands, ["ENCBATCH 2"])
                self.assertEqual(list(v.dir.glob("*.rgb")), [])
                self.assertIsNotNone(svc.embeddings.path)
                lines = svc.embeddings.path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(lines[0], "#SVELIST1")
                self.assertEqual(len(lines), 3)
            finally:
                svc.drop_embeddings()


if __name__ == "__main__":
    unittest.main()
