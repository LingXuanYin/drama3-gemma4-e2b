"""Behaviour tests for teacher/quantize_v2.py.

Seams: the CLI (run as a subprocess, so exit codes are real), the files it writes, and two in-process
calls (a changed clip grid; a crash injected into write_shard).

Expected values never come from the script. The fixtures are written by a minimal writer below (this
venv has no numpy, so safetensors.torch.save_file is unavailable). The stdlib parses headers and raw
bytes. The expert expectations are defined here, in plain Python: E4M3FN decode, block dequantisation
W[i][j] = fp8[i][j] * scale[i // 128][j // 128], and the per-group clip search as its definition states
it (the clip that minimises the error the loader will see). The output is checked against those
definitions, with tolerances only for float rounding, so a wrong sign, a flipped block or a missing
clip search turns a test red.

Run from the repo root:  python -m pytest -p no:cacheprovider teacher/tests/test_quantize_v2.py
"""
import ctypes
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open

SCRIPT = Path(__file__).resolve().parents[1] / "quantize_v2.py"
G = 128
HIDDEN, INTER, LAYERS, EXPERTS = 384, 256, 2, 3
PROJ_SHAPES = {"gate_proj": (INTER, HIDDEN), "up_proj": (INTER, HIDDEN), "down_proj": (HIDDEN, INTER)}  # (N, K)
SHARD_A, SHARD_B = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
SIDE_FILES = ["tokenizer.json", "chat_template.jinja", "LICENSE", "README.md", "codec.pth"]
_DT = {torch.bfloat16: "BF16", torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32"}


def write_safetensors(path, tensors):
    """Minimal safetensors writer: 8-byte LE header length, space-padded JSON header, raw bytes."""
    header, blobs, off = {}, [], 0
    for k, t in tensors.items():
        t = t.contiguous()
        b = ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())
        header[k] = {"dtype": _DT[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    header["__metadata__"] = {"format": "pt"}
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def expert_base(layer, expert, proj):
    return f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}"


def make_checkpoint(root, drop=None, seed=1234, cross_scale=1.0):
    """Two-shard fake FP8 checkpoint shaped like the real V2 layout.

    drop=(layer, expert, proj) leaves that expert's weight and scale out (count-mismatch case).
    The scale of layer-0 expert-0 gate_proj is written into shard B, away from its weight.
    seed changes the values only; the layout and sizes stay the same.
    cross_scale multiplies only that cross-shard scale, so shard A's own bytes are unchanged.
    """
    gen = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=gen)

    src = root / "src"
    src.mkdir(parents=True)
    shard_a, shard_b = {}, {}
    for layer in range(LAYERS):
        home = shard_a if layer == 0 else shard_b
        for expert in range(EXPERTS):
            for proj, (N, K) in PROJ_SHAPES.items():
                if drop == (layer, expert, proj):
                    continue
                base = expert_base(layer, expert, proj)
                home[base + ".weight"] = (rnd(N, K) * 1.5).clamp(-4, 4).to(torch.float8_e4m3fn)
                scale = (torch.rand(-(-N // G), -(-K // G), generator=gen) * 0.04 + 0.01).float()
                cross = (layer, expert, proj) == (0, 0, "gate_proj")
                if cross:
                    scale = scale * cross_scale
                (shard_b if cross else home)[base + ".weight_scale_inv"] = scale
        home[f"model.language_model.layers.{layer}.input_layernorm.weight"] = rnd(HIDDEN).bfloat16()
        home[f"model.language_model.layers.{layer}.mlp.gate.weight"] = rnd(EXPERTS, HIDDEN).bfloat16()
        home[f"model.language_model.layers.{layer}.mlp.shared_expert.gate_proj.weight"] = rnd(INTER, HIDDEN).bfloat16()
    shard_a["model.language_model.embed_tokens.weight"] = rnd(50, HIDDEN).bfloat16()
    shard_b["lm_head.weight"] = rnd(50, HIDDEN).bfloat16()

    weight_map, total = {}, 0
    for fname, tensors in ((SHARD_A, shard_a), (SHARD_B, shard_b)):
        write_safetensors(src / fname, tensors)
        for k, t in tensors.items():
            weight_map[k] = fname
            total += t.numel() * t.element_size()
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2), encoding="utf-8")
    config = {
        "architectures": ["FishOmniModel"],
        "dtype": "bfloat16",
        "text_config": {"hidden_size": HIDDEN, "moe_intermediate_size": INTER,
                        "num_hidden_layers": LAYERS, "num_experts": EXPERTS, "num_experts_per_tok": 2},
        "quantization_config": {"quant_method": "bsgemm-moe", "weight_block_size": [128, 128],
                                "activation_scheme": "dynamic"},
    }
    (src / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    side_files = {"tokenizer.json": b'{"version": "1.0"}', "chat_template.jinja": b"{{ messages }}",
                  "LICENSE": b"license text\n", "README.md": b"# fake\n", "codec.pth": bytes(range(256)) * 8}
    for name, data in side_files.items():
        (src / name).write_bytes(data)
    return src


def read_header(path):
    """Stdlib safetensors header parse: (header_len, tensors, metadata)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", {})
    return n, header, meta


def read_tensors(dst):
    """name -> (file name, dtype, shape) over every shard in dst."""
    out = {}
    for path in sorted(Path(dst).glob("*.safetensors")):
        _, header, _ = read_header(path)
        for k, v in header.items():
            out[k] = (path.name, v["dtype"], v["shape"])
    return out


def raw_tensor(path, name):
    n, header, _ = read_header(path)
    begin, end = header[name]["data_offsets"]
    with open(path, "rb") as f:
        f.seek(8 + n + begin)
        return f.read(end - begin)


def tensor_at(path, name):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def weight_map_of(d):
    with open(Path(d) / "model.safetensors.index.json", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def loader_view(qweight, scales):
    """What the moe_wna16 loader reads (gptq, sym): qweight.T viewed as bytes, low nibble = even k,
    minus 8, times the group scale. Re-derived from the loader semantics, not by inverting pack_gptq."""
    b = qweight.t().contiguous().view(torch.uint8)
    lo, hi = (b & 0xF).to(torch.int16), (b >> 4).to(torch.int16)
    q = torch.stack([lo, hi], -1).view(b.size(0), -1) - 8
    s = scales.t().float().repeat_interleave(G, 1)
    return q.float() * s


# ---- expectations defined here, in plain Python, never taken from the script ---------------------

def e4m3fn(b):
    """OCP E4M3FN decode of one byte, by definition: bias 7, no infinities, S.1111.111 is NaN."""
    s, e, m = b >> 7, (b >> 3) & 0xF, b & 7
    if e == 15 and m == 7:
        raise ValueError("NaN byte in the fixture")
    mag = (m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return -mag if s else mag


def fp16_round(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def clip_grid():
    """20 clip points from 1.0 down to 0.81 in equal steps."""
    return [1.0 - k * (1.0 - 0.81) / 19 for k in range(20)]


def best_clip(w):
    """The clip search as defined: for each clip c, s = amax * c / 7, q = clamp(round(w / s), -8, 7),
    and the error is the one the loader sees, sum((q * fp16(s) - w)^2). Returns the least error and
    the fp16 scale of every candidate."""
    amax = max(max(abs(x) for x in w), 1e-12)
    errs, scales = [], []
    for c in clip_grid():
        s = amax * c / 7.0
        q = [min(7, max(-8, round(x / s))) for x in w]
        s16 = fp16_round(s)
        scales.append(s16)
        errs.append(sum((qq * s16 - x) ** 2 for qq, x in zip(q, w)))
    return min(errs), scales


def source_expert(src, src_map, base):
    """(N, K, FP8 bytes, block scales as rows of floats) of one routed expert, read with the stdlib."""
    wfile, sfile = src / src_map[base + ".weight"], src / src_map[base + ".weight_scale_inv"]
    _, wh, _ = read_header(wfile)
    _, sh, _ = read_header(sfile)
    N, K = wh[base + ".weight"]["shape"]
    rows, cols = sh[base + ".weight_scale_inv"]["shape"]
    fp8 = raw_tensor(wfile, base + ".weight")
    flat = struct.unpack(f"<{rows * cols}f", raw_tensor(sfile, base + ".weight_scale_inv"))
    return N, K, fp8, [list(flat[r * cols:(r + 1) * cols]) for r in range(rows)]


def interpreter():
    """The interpreter that owns torch. On Windows venvs sys.executable can be the base Python."""
    exe = Path(sys.prefix) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    return str(exe) if exe.exists() else sys.executable


def run_cli(src, dst):
    return subprocess.run([interpreter(), str(SCRIPT), str(src), str(dst), "--threads", "2"],
                          capture_output=True, text=True, timeout=900)


def load_script():
    spec = importlib.util.spec_from_file_location("quantize_v2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class QuantizeV2(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def assert_same_tree(self, a, b):
        self.assertEqual(sorted(p.name for p in a.iterdir()), sorted(p.name for p in b.iterdir()))
        for p in a.iterdir():
            self.assertEqual((b / p.name).read_bytes(), p.read_bytes(), p.name)

    def test_expert_weights_become_packed_qweight_and_scales(self):
        src = make_checkpoint(self.root)
        dst = self.root / "dst"
        r = run_cli(src, dst)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(sorted(p.name for p in dst.glob("*.safetensors")), [SHARD_A, SHARD_B])
        tensors = read_tensors(dst)
        for layer in range(LAYERS):
            for expert in range(EXPERTS):
                for proj, (N, K) in PROJ_SHAPES.items():
                    base = expert_base(layer, expert, proj)
                    self.assertEqual(tensors[base + ".qweight"][1:], ("I32", [K // 8, N]))
                    self.assertEqual(tensors[base + ".scales"][1:], ("F16", [K // G, N]))
                    self.assertNotIn(base + ".weight", tensors)
                    self.assertNotIn(base + ".weight_scale_inv", tensors)

    def test_non_expert_tensors_are_byte_identical_and_side_files_copied(self):
        src = make_checkpoint(self.root)
        dst = self.root / "dst"
        r = run_cli(src, dst)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = read_tensors(dst)
        for fname in (SHARD_A, SHARD_B):
            _, header, _ = read_header(src / fname)
            for k, v in header.items():
                if ".mlp.experts." in k and (k.endswith(".weight") or k.endswith(".weight_scale_inv")):
                    continue
                self.assertEqual(out[k], (fname, v["dtype"], v["shape"]), k)
                self.assertEqual(raw_tensor(dst / fname, k), raw_tensor(src / fname, k), k)
        for name in SIDE_FILES:
            self.assertEqual((dst / name).read_bytes(), (src / name).read_bytes(), name)

    def test_expert_output_is_within_the_definition_of_rtn(self):
        src = make_checkpoint(self.root)
        dst = self.root / "dst"
        self.assertEqual(run_cli(src, dst).returncode, 0)
        src_map, out_map = weight_map_of(src), read_tensors(dst)
        for layer in range(LAYERS):
            for expert in range(EXPERTS):
                for proj in PROJ_SHAPES:
                    base = expert_base(layer, expert, proj)
                    N, K, fp8, scale = source_expert(src, src_map, base)
                    qw = tensor_at(dst / out_map[base + ".qweight"][0], base + ".qweight")
                    scl_t = tensor_at(dst / out_map[base + ".scales"][0], base + ".scales")
                    rec = loader_view(qw, scl_t).tolist()  # what the loader reconstructs
                    scl = scl_t.tolist()
                    # a few rows spread over the expert, every group of each row
                    for i in sorted({0, 1, N // 2, N - 1}):
                        for g in range(K // G):
                            cols = range(g * G, (g + 1) * G)
                            W = [e4m3fn(fp8[i * K + j]) * scale[i // 128][j // 128] for j in cols]
                            best, candidates = best_clip(W)
                            err = sum((rec[i][j] - w) ** 2 for j, w in zip(cols, W))
                            # the chosen clip must reach the least error; float rounding is the only slack
                            self.assertLessEqual(err, best * (1 + 1e-3) + 1e-12, (base, i, g))
                            s_out = scl[g][i]
                            self.assertTrue(any(abs(s_out - s) <= 1e-3 * s for s in candidates), (base, i, g))

    def test_shards_of_another_source_are_not_reused(self):
        src_a = make_checkpoint(self.root / "a", seed=1)
        src_b = make_checkpoint(self.root / "b", seed=2)  # same layout and sizes, different values
        dst, fresh = self.root / "dst", self.root / "fresh"
        self.assertEqual(run_cli(src_a, dst).returncode, 0)
        self.assertEqual(run_cli(src_b, dst).returncode, 0)
        self.assertEqual(run_cli(src_b, fresh).returncode, 0)
        self.assert_same_tree(fresh, dst)

    def test_shard_of_another_plan_is_rebuilt_even_with_the_same_source(self):
        src = make_checkpoint(self.root)
        dst, fresh = self.root / "dst", self.root / "fresh"
        self.assertEqual(run_cli(src, dst).returncode, 0)
        self.assertEqual(run_cli(src, fresh).returncode, 0)
        # same source and parameters, but this shard's header names one tensor differently,
        # as a plan from other code would (same length, so the file layout is untouched)
        old = "model.language_model.layers.0.input_layernorm.weight"
        with open(dst / SHARD_A, "r+b") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            header[old[:-1] + "T"] = header.pop(old)
            payload = json.dumps(header, separators=(",", ":")).encode()
            self.assertLessEqual(len(payload), n)
            f.seek(8)
            f.write(payload + b" " * (n - len(payload)))
        self.assertEqual(run_cli(src, dst).returncode, 0)
        self.assert_same_tree(fresh, dst)

    def test_shard_is_rebuilt_when_only_its_cross_shard_scale_changes(self):
        # shard A's output reads the scale of layer-0 expert-0 gate_proj, which lives in shard B
        src_a = make_checkpoint(self.root / "a")
        src_b = make_checkpoint(self.root / "b", cross_scale=2.0)
        self.assertEqual((src_a / SHARD_A).read_bytes(), (src_b / SHARD_A).read_bytes())
        self.assertNotEqual((src_a / SHARD_B).read_bytes(), (src_b / SHARD_B).read_bytes())
        dst, fresh = self.root / "dst", self.root / "fresh"
        self.assertEqual(run_cli(src_a, dst).returncode, 0)
        self.assertEqual(run_cli(src_b, dst).returncode, 0)
        self.assertEqual(run_cli(src_b, fresh).returncode, 0)
        self.assert_same_tree(fresh, dst)

    def test_changed_quantisation_parameters_force_a_rebuild(self):
        src = make_checkpoint(self.root)
        dst, fresh = self.root / "dst", self.root / "fresh"
        self.assertEqual(run_cli(src, dst).returncode, 0)
        changed = load_script()
        changed.CLIPS = torch.linspace(1.0, 0.85, 20)  # a different clip grid, same source
        changed.run(str(src), str(dst))
        reference = load_script()
        reference.CLIPS = torch.linspace(1.0, 0.85, 20)
        reference.run(str(src), str(fresh))
        self.assert_same_tree(fresh, dst)

    def test_interrupted_run_leaves_no_finished_looking_files(self):
        src = make_checkpoint(self.root)
        dst = self.root / "dst"
        self.assertEqual(run_cli(src, dst).returncode, 0)  # a finished checkpoint is in place
        crashing = load_script()

        def crash(*args, **kwargs):
            raise RuntimeError("simulated crash")

        crashing.write_shard = crash
        with self.assertRaises(RuntimeError):
            crashing.run(str(src), str(dst))
        for name in ("config.json", "model.safetensors.index.json", "quant_stats.json"):
            self.assertFalse((dst / name).exists(), name)

    def test_missing_index_or_config_is_a_clean_error(self):
        for i, name in enumerate(("model.safetensors.index.json", "config.json")):
            src = make_checkpoint(self.root / f"case{i}")
            (src / name).unlink()
            dst = self.root / f"dst{i}"
            r = run_cli(src, dst)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn(name, r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertFalse(dst.exists() and any(dst.iterdir()))

    def test_download_manifest_is_kept_under_a_source_name_and_never_stale(self):
        src = make_checkpoint(self.root)
        (src / "download_manifest.json").write_text('{"revision": "78e5ab7"}', encoding="utf-8")
        dst = self.root / "dst"
        self.assertEqual(run_cli(src, dst).returncode, 0)
        self.assertFalse((dst / "download_manifest.json").exists())
        self.assertEqual((dst / "source_download_manifest.json").read_bytes(),
                         (src / "download_manifest.json").read_bytes())
        # a later source without a manifest must not leave the old revision behind
        (src / "download_manifest.json").unlink()
        self.assertEqual(run_cli(src, dst).returncode, 0)
        self.assertFalse((dst / "source_download_manifest.json").exists())

    def test_config_and_index_describe_the_output(self):
        src = make_checkpoint(self.root)
        dst = self.root / "dst"
        self.assertEqual(run_cli(src, dst).returncode, 0)
        cfg_src = json.loads((src / "config.json").read_text(encoding="utf-8"))
        cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
        # the dense group is empty, so it is written with targets [] (same shape as the author's script)
        self.assertEqual(cfg["quantization_config"], {
            "quant_method": "drama3-int4", "bits": 4, "group_size": 128, "sym": True, "desc_act": False,
            "experts": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True},
            "dense": {"quant_method": "gptq_marlin", "bits": 4, "group_size": 128, "sym": True,
                      "desc_act": False, "targets": []}})
        self.assertEqual({k: v for k, v in cfg.items() if k != "quantization_config"},
                         {k: v for k, v in cfg_src.items() if k != "quantization_config"})
        idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
        out = read_tensors(dst)
        self.assertEqual(idx["weight_map"], {k: v[0] for k, v in out.items()})
        total = 0
        for path in dst.glob("*.safetensors"):
            _, header, _ = read_header(path)
            total += sum(v["data_offsets"][1] - v["data_offsets"][0] for v in header.values())
        self.assertEqual(idx["metadata"]["total_size"], total)

    def test_missing_expert_fails_before_writing_anything(self):
        src = make_checkpoint(self.root, drop=(1, 2, "up_proj"))
        dst = self.root / "dst"
        r = run_cli(src, dst)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("expected 18 routed experts", r.stderr)
        self.assertFalse(dst.exists() and any(dst.iterdir()))

    def test_missing_shard_fails_cleanly_before_writing_anything(self):
        src = make_checkpoint(self.root)
        (src / SHARD_B).unlink()
        dst = self.root / "dst"
        r = run_cli(src, dst)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("missing", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertFalse(dst.exists() and any(dst.iterdir()))

    def test_resume_skips_finished_shards_and_rebuilds_the_rest(self):
        src = make_checkpoint(self.root)
        full, dst = self.root / "full", self.root / "dst"
        self.assertEqual(run_cli(src, full).returncode, 0)
        self.assertEqual(run_cli(src, dst).returncode, 0)
        # an interrupted run: shard B never got renamed, its .part is left behind, index and config are gone
        (dst / SHARD_B).unlink()
        (dst / "model.safetensors.index.json").unlink()
        (dst / "config.json").unlink()
        (dst / (SHARD_B + ".part")).write_bytes(b"partial")
        (dst / (SHARD_A + ".part")).write_bytes(b"stale")
        a_mtime = (dst / SHARD_A).stat().st_mtime_ns
        r = run_cli(src, dst)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((dst / SHARD_A).stat().st_mtime_ns, a_mtime)  # finished shard skipped, not rewritten
        self.assertEqual(sorted(p.name for p in dst.iterdir()), sorted(p.name for p in full.iterdir()))
        for p in full.iterdir():
            self.assertEqual((dst / p.name).read_bytes(), p.read_bytes(), p.name)

    def test_quant_stats_counts_experts_and_reports_errors(self):
        src = make_checkpoint(self.root)
        dst = self.root / "dst"
        self.assertEqual(run_cli(src, dst).returncode, 0)
        stats = json.loads((dst / "quant_stats.json").read_text(encoding="utf-8"))
        ex = stats["experts"]
        n = LAYERS * EXPERTS
        self.assertEqual(ex["tensors"], n * 3)
        self.assertLess(ex["rel_err_max"], 0.12)
        self.assertLessEqual(ex["mean_rel_err"], ex["rel_err_max"])
        # byte counts recomputed from the fixture shapes: FP8 weight + fp32 scale in, qweight + fp16 scale out
        src_bytes = sum(N * K + -(-N // G) * -(-K // G) * 4 for N, K in PROJ_SHAPES.values()) * n
        int4_bytes = sum((K // 8) * N * 4 + (K // G) * N * 2 for N, K in PROJ_SHAPES.values()) * n
        self.assertEqual(ex["src_bytes"], src_bytes)
        self.assertEqual(ex["int4_bytes"], int4_bytes)
        self.assertEqual(stats["total_bytes"], sum(p.stat().st_size for p in dst.glob("*.safetensors")))


if __name__ == "__main__":
    unittest.main()
