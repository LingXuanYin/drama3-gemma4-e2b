"""Quantize Drama 3 V2: routed experts to int4 (RTN, G=128); every other tensor is copied byte for byte.

Each block-FP8 routed expert (weight + weight_scale_inv) becomes <base>.qweight int32 [K/8, N] and
<base>.scales fp16 [K/128, N], the layout SGLang's moe_wna16 kernel reads. Output shard i keeps the file
name of source shard i and is renamed into place only once complete. A finished shard is reused only if
the source files it is built from (itself, and every shard holding a scale it reads; full-file sha256)
and the quantisation parameters are unchanged since it was written.

  python teacher/quantize_v2.py SRC_DIR DST_DIR [--threads 8]
"""
import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time

import torch
from safetensors import safe_open

# Copied verbatim from D:\drama3_repo\.tmp\d3-teacher\int4fmt\quantize.py: G, CLIPS, QUANT_METHOD and
# EXPERT at lines 55-59, dequant_fp8 at 84, quant_rtn at 90, pack_gptq at 108.
# Keep them byte-for-byte: the expert numerics must match the author's expert path.
G = 128
CLIPS = torch.linspace(1.0, 0.81, 20)
QUANT_METHOD = "drama3-int4"
EXPERT = re.compile(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$")


def dequant_fp8(w, s):
    N, K = w.shape
    s = s.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)[:, :K]
    return w.float() * s.float()


def quant_rtn(W):
    """W [N, K] fp32 -> q uint8 [N, K] in 0..15 (offset 8), scales [N, K/G] fp32. Clip search per group."""
    N, K = W.shape
    Wg = W.view(N, K // G, G)
    amax = Wg.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_err = torch.full(amax.shape, float("inf"), device=W.device)
    best_s = amax / 7.0
    for c in CLIPS.tolist():
        s = amax * c / 7.0
        q = (Wg / s).round().clamp(-8, 7)
        err = ((q * s - Wg) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    q = (Wg / best_s).round().clamp(-8, 7) + 8
    return q.view(N, K).to(torch.uint8), best_s.squeeze(-1)


def pack_gptq(q):
    """q uint8 [N, K] (0..15) -> qweight int32 [K/8, N]: value k sits at bits 4*(k%8) of word k//8."""
    N, K = q.shape
    qt = q.t().contiguous().view(K // 8, 8, N).to(torch.int64)
    word = torch.zeros(K // 8, N, dtype=torch.int64, device=q.device)
    for j in range(8):
        word |= qt[:, j, :] << (4 * j)
    return (word - (word >= 2**31).to(torch.int64) * 2**32).to(torch.int32)


# ---- File handling and the per-shard loop ----

FORMAT_VERSION = 1  # bump when the packing or the numerics change; a resumed shard must match it
HEADER_SLACK = 1 << 16  # room reserved for __metadata__, which is written after the tensor data
COPY_CHUNK = 64 << 20
SKIP_SUFFIX = (".safetensors", ".incomplete", ".part", ".lock")
NOT_COPIED = ("config.json", "model.safetensors.index.json", "quant_stats.json")
RENAMED = {"download_manifest.json": "source_download_manifest.json"}  # downstream reads the source revision
# Outputs removed before any shard is written; the run rewrites the first three, the manifest comes
# back only if the source still has one, and the identity file has to be written again.
STALE = ("config.json", "model.safetensors.index.json", "quant_stats.json", "source_download_manifest.json",
         "teacher_identity.json")  # written afterwards by teacher.identity; it names the old weights
EXPERT_Q = re.compile(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.qweight$")


class QuantError(Exception):
    pass


def _pad8(n):
    return (n + 7) // 8 * 8


def load_json_file(path, what):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise QuantError(f"{what} not found in SRC_DIR ({path})") from None
    except ValueError as e:
        raise QuantError(f"{what} is not valid JSON ({path}): {e}") from None


def read_header(path):
    """Stdlib safetensors header read. Refuses a file whose size is not what its header declares.

    Returns (data_start, header, metadata); data_start is the byte offset where tensor data begins.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise QuantError(f"{path}: too short to be a safetensors file")
        n = struct.unpack("<Q", raw)[0]
        if n > size:
            raise QuantError(f"{path}: header length {n} exceeds the file size {size}")
        try:
            header = json.loads(f.read(n))
        except ValueError:
            raise QuantError(f"{path}: safetensors header is not valid JSON") from None
    meta = header.pop("__metadata__", {})
    end = max((v["data_offsets"][1] for v in header.values()), default=0)
    if 8 + n + end != size:
        raise QuantError(f"{path}: {size} bytes on disk, header declares {8 + n + end} "
                         "(truncated, or still downloading)")
    return 8 + n, header, meta


def file_sha256(path):
    """Size and full-file sha256 of one source file, read in chunks."""
    digest, size = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(COPY_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return {"size": size, "sha256": digest.hexdigest()}


def shard_sources(fn, units):
    """Source files output shard fn reads: itself, and the shard holding each scale its experts use."""
    names = {fn}
    for u in units:
        if u["kind"] == "expert":
            names.add(u["scale_file"])
    return sorted(names)


def source_fingerprint(src, names, memo):
    """Identity of the source files one output shard is built from, plus the quantisation parameters.

    Every file is hashed in full: the FP8 bytes, the scales and the headers all feed the output. memo holds
    one hash per file for the whole run, so a file shared by two shards is read once.
    """
    sources = []
    for fn in names:
        if fn not in memo:
            memo[fn] = file_sha256(os.path.join(src, fn))
        sources.append({"file": fn, **memo[fn]})
    return {"format_version": FORMAT_VERSION, "group_size": G, "clips": CLIPS.tolist(),
            "method": QUANT_METHOD, "sources": sources}


def raw_bytes(t):
    t = t.contiguous()
    return ctypes.string_at(t.data_ptr(), t.numel() * t.element_size()) if t.numel() else b""


def copy_range(sf, out, start, nbytes):
    sf.seek(start)
    left = nbytes
    while left:
        chunk = sf.read(min(COPY_CHUNK, left))
        if not chunk:
            raise QuantError("unexpected end of file while copying a tensor")
        out.write(chunk)
        left -= len(chunk)


class Reader:
    """Lazily opened safe_open handles for one shard; all closed together so Windows can rename."""

    def __init__(self, src):
        self.src = src
        self.stack = contextlib.ExitStack()
        self.handles = {}

    def get(self, fname, name):
        if fname not in self.handles:
            path = os.path.join(self.src, fname)
            self.handles[fname] = self.stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        return self.handles[fname].get_tensor(name)

    def close(self):
        self.stack.close()
        self.handles.clear()


def convert_expert(reader, u):
    """(qweight, scales, rel_err, src_bytes) for one routed expert, through the author's expert path.

    rel_err is the author's measure: ||dequant(q) - W|| / ||W|| with W the FP8-dequantised weight and
    the fp32 scales of quant_rtn. src_bytes is the FP8 weight plus its fp32 scale, as the author counts.
    """
    w8 = reader.get(u["weight_file"], u["weight"])
    s = reader.get(u["scale_file"], u["scale"])
    W = dequant_fp8(w8, s)
    q, sc = quant_rtn(W)
    rec = (q.float() - 8) * sc.repeat_interleave(G, 1)
    rel = ((rec - W).norm() / W.norm().clamp_min(1e-12)).item()
    return pack_gptq(q), sc.t().contiguous().half(), rel, w8.numel() + s.numel() * 4


def plan_shards(weight_map, headers):
    """Output units per source shard, in source key order.

    A routed expert is one unit that yields <base>.qweight and <base>.scales (its scale may sit in
    another shard). A copy unit is one source tensor, copied byte for byte. Any FP8 tensor that is not
    a routed expert, and any scale without its FP8 weight, stops the run: nothing else is handled.
    """
    experts = {}
    for fn, (_, header, _) in headers.items():
        for k, v in header.items():
            if not EXPERT.search(k):
                continue
            if v["dtype"] != "F8_E4M3":
                raise QuantError(f"{k}: routed expert is {v['dtype']}, expected F8_E4M3")
            sk = k + "_scale_inv"
            sfile = weight_map.get(sk)
            if sfile is None or sk not in headers[sfile][1]:
                raise QuantError(f"{k}: its {sk} is missing from the source")
            N, K = v["shape"]
            if K % G:
                raise QuantError(f"{k}: K={K} is not divisible by {G}")
            want = [math.ceil(N / 128), math.ceil(K / 128)]
            if headers[sfile][1][sk]["shape"] != want:
                raise QuantError(f"{sk}: shape {headers[sfile][1][sk]['shape']}, expected {want}")
            experts[k] = {"weight_file": fn, "weight": k, "scale_file": sfile, "scale": sk,
                          "base": k[: -len(".weight")], "N": N, "K": K}
    units = {}
    for fn, (_, header, _) in headers.items():
        out = []
        for k in sorted(header):
            v = header[k]
            if k in experts:
                out.append({"kind": "expert", **experts[k]})
            elif k.endswith("_scale_inv"):
                if k[: -len("_scale_inv")] not in experts:
                    raise QuantError(f"{k}: a scale with no routed-expert FP8 weight")
            elif v["dtype"].startswith("F8"):
                raise QuantError(f"{k}: FP8 outside the routed experts is not handled")
            else:
                begin, end = v["data_offsets"]
                out.append({"kind": "copy", "name": k, "dtype": v["dtype"], "shape": v["shape"],
                            "begin": begin, "nbytes": end - begin})
        units[fn] = out
    return units


def finished_shard_stats(path, header, reserved, data_bytes, fingerprint):
    """Stats of a finished shard for this plan, this source and these parameters, else None (rewrite)."""
    if not os.path.isfile(path) or os.path.getsize(path) != 8 + reserved + data_bytes:
        return None
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n != reserved:
            return None
        got = json.loads(f.read(n))
    meta = got.pop("__metadata__", {})
    if got != header or "drama3_quant" not in meta or "drama3_source" not in meta:
        return None
    if json.loads(meta["drama3_source"]) != fingerprint:
        return None
    return json.loads(meta["drama3_quant"])


def write_shard(src, dst, fn, data_start, units, t0, fingerprint):
    """Write one output shard: data first, header last (its length is reserved up front), then rename.

    Returns (tensors as (name, file, nbytes), per-shard stats). A shard that is already complete for
    this plan, this source and these parameters is kept, and its stats are read back from its header.
    """
    entries = []
    for u in units:
        if u["kind"] == "expert":
            N, K = u["N"], u["K"]
            entries.append((u["base"] + ".qweight", "I32", [K // 8, N], (K // 8) * N * 4))
            entries.append((u["base"] + ".scales", "F16", [K // G, N], (K // G) * N * 2))
        else:
            entries.append((u["name"], u["dtype"], u["shape"], u["nbytes"]))
    header, off = {}, 0
    for name, dtype, shape, nbytes in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    out_entries = [(name, fn, nbytes) for name, _, _, nbytes in entries]
    reserved = _pad8(len(json.dumps(header, separators=(",", ":"))) + HEADER_SLACK)
    final, part = os.path.join(dst, fn), os.path.join(dst, fn + ".part")
    done = finished_shard_stats(final, header, reserved, off, fingerprint)
    if done is not None:
        if os.path.exists(part):
            os.remove(part)
        print(f"[{time.time() - t0:6.0f}s] {fn} already complete, skipped", flush=True)
        return out_entries, done
    st_e = {"tensors": 0, "rel_err_sum": 0.0, "rel_err_max": 0.0, "src_bytes": 0, "int4_bytes": 0}
    st_c = {"tensors": 0, "bytes": 0}
    reader = Reader(src)
    try:
        with open(os.path.join(src, fn), "rb") as sf, open(part, "wb") as out:
            out.write(bytes(8 + reserved))
            for u in units:
                if u["kind"] == "expert":
                    qw, scl, rel, src_bytes = convert_expert(reader, u)
                    out.write(raw_bytes(qw))
                    out.write(raw_bytes(scl))
                    st_e["tensors"] += 1
                    st_e["rel_err_sum"] += rel
                    st_e["rel_err_max"] = max(st_e["rel_err_max"], rel)
                    st_e["src_bytes"] += src_bytes
                    st_e["int4_bytes"] += qw.numel() * 4 + scl.numel() * 2
                else:
                    copy_range(sf, out, data_start + u["begin"], u["nbytes"])
                    st_c["tensors"] += 1
                    st_c["bytes"] += u["nbytes"]
            stats = {"experts": st_e, "copied": st_c}
            header["__metadata__"] = {"format": "pt", "drama3_quant": json.dumps(stats, sort_keys=True),
                                      "drama3_source": json.dumps(fingerprint, sort_keys=True)}
            hj = json.dumps(header, separators=(",", ":")).encode()
            if len(hj) > reserved:
                raise QuantError(f"{fn}: header {len(hj)} bytes overflows the reserved {reserved}")
            out.seek(0)
            out.write(struct.pack("<Q", reserved))
            out.write(hj + b" " * (reserved - len(hj)))
            out.flush()
            os.fsync(out.fileno())
        os.replace(part, final)
    finally:
        reader.close()
    mean = st_e["rel_err_sum"] / max(1, st_e["tensors"])
    print(f"[{time.time() - t0:6.0f}s] {fn} done: {st_e['tensors']} routed experts, "
          f"mean rel err {mean:.4f}, {st_c['tensors']} copied tensors", flush=True)
    return out_entries, stats


def aggregate(per_shard):
    ex = {"tensors": 0, "rel_err_sum": 0.0, "rel_err_max": 0.0, "src_bytes": 0, "int4_bytes": 0}
    cp = {"tensors": 0, "bytes": 0}
    for st in per_shard:
        for k in ("tensors", "src_bytes", "int4_bytes"):
            ex[k] += st["experts"][k]
        ex["rel_err_sum"] += st["experts"]["rel_err_sum"]
        ex["rel_err_max"] = max(ex["rel_err_max"], st["experts"]["rel_err_max"])
        for k in ("tensors", "bytes"):
            cp[k] += st["copied"][k]
    ex["mean_rel_err"] = ex["rel_err_sum"] / max(1, ex["tensors"])
    return {"experts": ex, "copied": cp}


def write_json_atomic(path, obj):
    part = path + ".part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(part, path)


def write_config(dst, cfg):
    cfg = dict(cfg)
    # The quantization_config the author's script writes when its dense group is empty (targets: []).
    cfg["quantization_config"] = {
        "quant_method": QUANT_METHOD, "bits": 4, "group_size": G, "sym": True, "desc_act": False,
        "experts": {"quant_method": "gptq", "bits": 4, "group_size": G, "sym": True},
        "dense": {"quant_method": "gptq_marlin", "bits": 4, "group_size": G, "sym": True,
                  "desc_act": False, "targets": []},
    }
    write_json_atomic(os.path.join(dst, "config.json"), cfg)


def write_index(dst, tensors):
    weight_map = {name: fn for name, fn, _ in tensors}
    total = sum(nbytes for _, _, nbytes in tensors)
    write_json_atomic(os.path.join(dst, "model.safetensors.index.json"),
                      {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))})


def copy_side_files(src, dst):
    """Non-safetensors files (tokenizer, chat template, codec, LICENSE, README, ...) are copied as they are.
    The download manifest is kept under a name that says where it came from."""
    for fn in sorted(os.listdir(src)):
        p = os.path.join(src, fn)
        if not os.path.isfile(p) or fn.endswith(SKIP_SUFFIX) or fn in NOT_COPIED:
            continue
        out_name = RENAMED.get(fn, fn)
        tmp = os.path.join(dst, out_name + ".part")
        shutil.copyfile(p, tmp)
        os.replace(tmp, os.path.join(dst, out_name))


def self_check(dst, files, expected):
    """Re-read the written shards: every routed expert is a qweight/scales pair, nothing FP8 or
    expert-shaped remains, and the pair count equals the count implied by config.json."""
    pairs, bad = 0, []
    for fn in files:
        _, header, _ = read_header(os.path.join(dst, fn))
        for k, v in header.items():
            if v["dtype"].startswith("F8") or k.endswith("_scale_inv") or EXPERT.search(k):
                bad.append(k)
            elif EXPERT_Q.search(k):
                pairs += 1
                if k[: -len(".qweight")] + ".scales" not in header:
                    bad.append(k[: -len(".qweight")] + ".scales")
    if pairs != expected or bad:
        raise QuantError(f"self-check failed: {pairs} routed experts in the output, config implies "
                         f"{expected}; leftovers: {bad[:5]}")


def expected_experts(cfg):
    """Routed-expert tensor count implied by config.json: layers x experts x (gate, up, down)."""
    tc = cfg.get("text_config", cfg)
    try:
        return tc["num_hidden_layers"] * tc["num_experts"] * 3
    except (KeyError, TypeError):
        raise QuantError("config.json lacks text_config.num_hidden_layers or num_experts, "
                         "which are needed to count the routed experts") from None


def run(src, dst):
    if os.path.realpath(src) == os.path.realpath(dst):
        raise QuantError("DST_DIR must differ from SRC_DIR")
    cfg = load_json_file(os.path.join(src, "config.json"), "config.json")
    expected = expected_experts(cfg)
    index = load_json_file(os.path.join(src, "model.safetensors.index.json"), "model.safetensors.index.json")
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        raise QuantError("model.safetensors.index.json has no weight_map")
    files = sorted(set(weight_map.values()))
    for fn in files:
        if not os.path.isfile(os.path.join(src, fn)):
            raise QuantError(f"{fn}: listed in the index but missing from {src}")
    headers = {fn: read_header(os.path.join(src, fn)) for fn in files}
    for k, fn in weight_map.items():
        if k not in headers[fn][1]:
            raise QuantError(f"{k}: the index says {fn}, which does not hold it")
    units = plan_shards(weight_map, headers)
    found = sum(1 for fn in units for u in units[fn] if u["kind"] == "expert")
    if found != expected:
        raise QuantError(f"expected {expected} routed experts (from config), found {found}")
    memo = {}
    fingerprints = {fn: source_fingerprint(src, shard_sources(fn, units[fn]), memo) for fn in files}
    os.makedirs(dst, exist_ok=True)
    for name in STALE:  # outputs of an earlier run must not look finished while this one is in progress
        p = os.path.join(dst, name)
        if os.path.exists(p):
            os.remove(p)
    t0 = time.time()
    tensors, per_shard = [], []
    for fn in files:
        entries, st = write_shard(src, dst, fn, headers[fn][0], units[fn], t0, fingerprints[fn])
        tensors += entries
        per_shard.append(st)
    copy_side_files(src, dst)
    self_check(dst, files, expected)
    write_config(dst, cfg)
    write_index(dst, tensors)
    stats = aggregate(per_shard)
    stats["expected_expert_tensors"] = expected
    stats["tensor_bytes"] = sum(nbytes for _, _, nbytes in tensors)
    stats["total_bytes"] = sum(os.path.getsize(os.path.join(dst, fn)) for fn in files)
    write_json_atomic(os.path.join(dst, "quant_stats.json"), stats)
    for name in os.listdir(dst):
        if name.endswith(".part"):  # left by an interrupted run; every finished file has been renamed
            os.remove(os.path.join(dst, name))
    ex = stats["experts"]
    print(f"done: {ex['tensors']} routed experts, mean rel err {ex['mean_rel_err']:.4f}, "
          f"max {ex['rel_err_max']:.4f}, {stats['total_bytes'] / 1e9:.2f} GB on disk", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Routed experts to int4 (RTN); other tensors copied as-is.")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--threads", type=int, default=8, help="torch CPU threads, 1..8 (default 8)")
    a = ap.parse_args(argv)
    threads = min(max(a.threads, 1), 8)
    torch.set_num_threads(threads)
    print(f"torch threads: {threads}", flush=True)
    try:
        run(a.src, a.dst)
    except QuantError as e:
        print(f"quantize_v2: {e}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
