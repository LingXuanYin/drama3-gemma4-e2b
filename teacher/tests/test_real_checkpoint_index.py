"""真实 checkpoint 的只读检查：不读权重，只读 config.json、model.safetensors.index.json 和各分片的文件头。

1. 每个键名都能映射到一个槽、每个槽都有键（plan_checkpoint，模块在 meta 设备上）；
2. 分片文件头里每个张量的 dtype 和形状与槽的期望一致；
3. 分片大小之和等于 index 的 total_size（下载完整）；
4. 按加载器的读取顺序模拟：稠密 int4 投影的 qweight 要等 scales 到齐才解包，等待中的字节数不超过约两个投影的量。
目录默认是 V1 的 D:/drama3_data/models/drama-3-int4，可用环境变量 D3_TEACHER_CKPT 指向别的目录（如 V2）。
index.json 不存在时整组跳过。
"""

import json
import math
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from teacher.load import build_modules, checkpoint_keys, plan_checkpoint, plain_config, read_quant_spec

REAL = Path(os.environ.get("D3_TEACHER_CKPT", "D:/drama3_data/models/drama-3-int4"))
INDEX = REAL / "model.safetensors.index.json"
DTYPE_BY_HEADER = {"BF16": torch.bfloat16, "F16": torch.float16, "I32": torch.int32, "F32": torch.float32}
ELEMENT_BYTES = {"BF16": 2, "F16": 2, "I32": 4, "F32": 4}

pytestmark = pytest.mark.skipif(not INDEX.is_file(), reason=f"{INDEX} not present yet")


def _index():
    return json.loads(INDEX.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def real_plan():
    data = json.loads((REAL / "config.json").read_text(encoding="utf-8"))
    spec = read_quant_spec(data)
    config = FishOmniConfig.from_dict(plain_config(data))
    backbone, audio_decoder, dense = build_modules(config, torch.bfloat16, checkpoint_keys(REAL), spec)
    return plan_checkpoint(backbone, audio_decoder, dense)


def test_every_real_key_maps_to_one_slot_and_every_slot_has_a_key(real_plan):
    weight_map = _index()["weight_map"]
    unknown = sorted(set(weight_map) - set(real_plan))
    missing = sorted(set(real_plan) - set(weight_map))
    assert not unknown, f"{len(unknown)} checkpoint keys have no slot, e.g. {unknown[:8]}"
    assert not missing, f"{len(missing)} slots have no checkpoint key, e.g. {missing[:8]}"


def test_real_shard_headers_match_planned_dtype_and_shape(real_plan):
    weight_map = _index()["weight_map"]
    bad = []
    for shard in sorted(set(weight_map.values())):
        path = REAL / shard
        assert path.is_file(), f"{shard} is listed in the index but missing on disk"
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():  # 只读文件头
                slot = real_plan[key]
                header_slice = f.get_slice(key)
                dtype = DTYPE_BY_HEADER.get(header_slice.get_dtype())
                shape = tuple(header_slice.get_shape())
                if dtype != slot.dtype or shape != slot.shape:
                    bad.append((key, header_slice.get_dtype(), shape, str(slot.dtype), slot.shape))
    assert not bad, f"{len(bad)} header mismatches, e.g. {bad[:5]}"


def _header_sizes(path: Path) -> tuple[int, int, int]:
    """只读文件头：(张量数据字节和, 文件大小, 张量个数)。safetensors 布局：8 字节小端头长 + JSON 头 + 数据区。"""
    with path.open("rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len))
    tensors = [info for name, info in header.items() if name != "__metadata__"]
    data_bytes = sum(info["data_offsets"][1] - info["data_offsets"][0] for info in tensors)
    return data_bytes, path.stat().st_size, len(tensors)


def test_index_total_size_is_tensor_bytes_or_file_bytes():
    """total_size 两种写法都认：分片里张量字节的和（V2 的量化脚本），或分片文件大小之和。
    只读文件头；另外确认头里的张量个数加起来等于 weight_map 的键数，没有漏掉的分片。"""
    index = _index()
    data_bytes = file_bytes = count = 0
    for name in sorted(set(index["weight_map"].values())):
        data, size, n = _header_sizes(REAL / name)
        data_bytes += data
        file_bytes += size
        count += n
    total = index["metadata"]["total_size"]
    assert count == len(index["weight_map"]), (count, len(index["weight_map"]))
    assert total in (data_bytes, file_bytes), (
        f"total_size {total} is neither tensor bytes {data_bytes} nor file bytes {file_bytes}"
    )


def test_pending_dense_pieces_stay_within_about_one_projection(real_plan):
    """按加载器的顺序（分片名排序，分片内 f.keys()）模拟：稠密投影的块等到两块到齐才解包，
    等待中的字节数峰值应当不超过约两个投影的量。只读文件头。"""
    weight_map = _index()["weight_map"]
    pieces: dict[str, dict[str, int]] = {}
    live = peak = largest = 0
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(REAL / shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                slot = real_plan[key]
                if slot.kind != "dense":
                    continue
                info = f.get_slice(key)
                nbytes = math.prod(info.get_shape()) * ELEMENT_BYTES[info.get_dtype()]
                group = pieces.setdefault(slot.module, {})
                group[slot.part] = nbytes
                live += nbytes
                peak = max(peak, live)
                if len(group) == 2:
                    projection = sum(group.values())
                    largest = max(largest, projection)
                    live -= projection
                    del pieces[slot.module]
    assert not pieces, f"dense projections left half-filled: {sorted(pieces)[:5]}"
    assert peak <= 2 * largest, f"pending {peak} B at once; one projection is {largest} B"
