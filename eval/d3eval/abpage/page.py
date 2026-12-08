"""盲听 A/B 页的输出：音频拷进页面目录，页面数据和卡片渲染，静态文件内联成一个 index.html。

输出目录：
  index.html          单文件，不引外部资源；双击就能在浏览器里开（file://）
  audio/<16位哈希>.wav  音频的拷贝，文件名是内容的哈希：看不出是哪个运行、哪一边
页面里只有卡片的显示内容（原文、参考、上一版、A/B 播放器）。揭晓用的对应关系（哪个运行是 A、模型名）
放在一个 JSON 数据块里：盲评时不显示，但看源码能看到。

覆盖：out 里已经有 index.html 而且 build_id 不一样（换了 seed、对调、换了音频）时拒绝，除非 force。
旧页里的评分只在旧页的浏览器本地存储里，新页看不到，所以要先导出。拒绝时什么都不写。
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from d3eval.abpage.select import AbpageError, Picked, Selection, display_labels, model_tag

STATIC = Path(__file__).with_name("static")
RESULT_FORMAT = "d3eval-abpage-results"
RESULT_VERSION = 1  # 新增的 chosen_run、runs[].model_tag 是可选字段：旧版导出照样能读
ABILITY_LABELS = {
    "voice_cloning": "声音克隆",
    "multi_speaker": "多角色",
    "continuation_edit": "续写编辑",
    "point_tag": "Point tag",
    "scoped_tag": "域标签",
    "directing": "导演与多轮修订",
    "multi_ref": "多参考克隆",
    "long_form": "长音频",
}
ABILITY_ORDER = ("voice_cloning", "multi_ref", "multi_speaker", "long_form", "continuation_edit", "point_tag",
                 "scoped_tag", "directing")
_SPEAKER_TAG = re.compile(r"<\|speaker:(\d+)\|>")
_TOKEN = re.compile(r"@@(TITLE|CSS|JS|DATA|TOTAL|BODY)@@")
_DATA_BLOCK = re.compile(r'<script id="abpage-data" type="application/json">(.*?)</script>', re.S)


def ability_order(ability: str) -> tuple[int, str]:
    """展示顺序的排序键：ABILITY_ORDER 里的按表排，其余的排在后面、按名字排。"""
    return (ABILITY_ORDER.index(ability) if ability in ABILITY_ORDER else len(ABILITY_ORDER), ability)


@dataclass(frozen=True)
class PageResult:
    index: Path
    audio_files: int
    build_id: str
    items: int
    replaced: str | None = None  # 覆盖掉的另一版页面的 build_id（只有 --force 覆盖时才有）


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def speaker_numbers(text: str) -> list[str]:
    """参考转写里出现过的 <|speaker:N|> 编号，按出现顺序去重。没有标签就是空。"""
    found: list[str] = []
    for number in _SPEAKER_TAG.findall(text or ""):
        if number not in found:
            found.append(number)
    return found


def _json_for_script(data: dict) -> str:
    """JSON 放进 <script> 里：< > & 和行分隔符转成 \\uXXXX，文字里的 </script> 不会提前结束脚本。"""
    text = json.dumps(data, ensure_ascii=False, sort_keys=True)
    text = text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    text = text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")  # 源码里用转义，不放字面字符
    return text


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.part-{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _existing_build_id(index: Path) -> str | None:
    """out 里已有 index.html 的 build_id：没有这个文件返回 None；存在但不是盲听页（读不出 build_id）返回 ""。"""
    if not index.exists():
        return None
    try:
        match = _DATA_BLOCK.search(index.read_text(encoding="utf-8"))
        data = json.loads(match.group(1)) if match else None
    except (OSError, ValueError):
        return ""
    build = data.get("build_id") if isinstance(data, dict) else None
    return build if isinstance(build, str) else ""


class _AudioCopies:
    """源 wav 的拷贝：按内容哈希命名（同样内容只存一份，同一个源文件只读一次）。
    先在内存里登记，页面确定、通过覆盖检查之后才由 flush 写进 audio/。"""

    def __init__(self) -> None:
        self._by_source: dict[Path, str] = {}
        self.data: dict[str, bytes] = {}

    def rel(self, source: Path) -> str:
        if source not in self._by_source:
            blob = Path(source).read_bytes()
            name = hashlib.sha256(blob).hexdigest()[:16] + ".wav"
            self.data[name] = blob
            self._by_source[source] = f"audio/{name}"
        return self._by_source[source]

    def flush(self, audio_dir: Path) -> None:
        audio_dir.mkdir(exist_ok=True)
        for name, blob in self.data.items():
            target = audio_dir / name
            if not target.exists():
                _write_atomic(target, blob)


def _clip_html(title: str, clip: dict, src: str, extra_attr: str = "") -> str:
    text = clip.get("text") or ""
    speakers = speaker_numbers(text)
    tag = f'<span class="spk">角色 {"、".join(speakers)}</span>' if speakers else ""
    return (
        '<div class="clip">'
        f'<div class="clip-head"><span class="clip-title">{_esc(title)}</span>{tag}</div>'
        f'<audio controls preload="none"{extra_attr} src="{_esc(src)}"></audio>'
        f'<div class="clip-text">{_esc(text)}</div>'
        "</div>"
    )


def _card_html(number: int, picked: Picked, a_src: str, b_src: str, copies: _AudioCopies) -> str:
    p = picked.pair
    refs = "".join(
        _clip_html(f"参考 {k}", clip, copies.rel(Path(clip["audio_path"])))
        for k, clip in enumerate(p.refs, start=1)
    ) or '<div class="none">（没有参考音频）</div>'
    own_prev = p.prev_b is not None  # 两边各自的上一版：跟着各自那一边放，不放公共块
    if p.prev and not own_prev:
        prev = "".join(
            _clip_html(f"上一版 {k}", clip, copies.rel(Path(clip["audio_path"])), " data-prev")
            for k, clip in enumerate(p.prev, start=1)
        )
        prev_block = f'<div class="block"><div class="block-title">上一版（续写编辑的上下文）</div>{prev}</div>'
    else:
        prev_block = ""
    if p.source is not None:
        src = p.source
        audio = (_clip_html("原录音", {"text": src.get("text")}, copies.rel(Path(src["audio_path"])), " data-source")
                 if src.get("audio_path") else f'<div class="clip-text">{_esc(src.get("text"))}</div>')
        edit = "；".join(part for part in (f"操作：{src['op']}" if src.get("op") else "",
                                          f"指令：{src['instruction']}" if src.get("instruction") else "") if part)
        edit_html = f'<div class="text" data-instruction>{_esc(edit)}</div>' if edit else ""
        source_block = (f'<div class="block"><div class="block-title">原录音（先听这条，再比 A/B 的拼接是否自然）</div>'
                        f"{edit_html}{audio}</div>")
    else:
        source_block = ""
    side_prev = {"A": "", "B": ""}
    if own_prev:
        a_prev, b_prev = (p.prev, p.prev_b) if picked.a_is_run_a else (p.prev_b, p.prev)
        for side, clips in (("A", a_prev), ("B", b_prev)):
            side_prev[side] = "".join(
                _clip_html(f"{side} 的上一版", clip, copies.rel(Path(clip["audio_path"])), " data-prev")
                for clip in clips
            )
    return f"""<article class="card" data-item="{_esc(p.id)}" data-ability="{_esc(p.ability)}">
<header class="card-head"><span class="ability">{_esc(ABILITY_LABELS.get(p.ability, p.ability))}</span><span class="no">第 {number} 条</span><span class="item-id">{_esc(p.id)}</span><span class="state" data-state>未评</span></header>
<div class="block"><div class="block-title">送给模型的原文</div><div class="text">{_esc(p.text)}</div></div>
{source_block}
<div class="block"><div class="block-title">参考音频</div>{refs}</div>
{prev_block}
<div class="sides">
<div class="side" data-side="A"><div class="side-label">A</div><audio controls preload="none" src="{_esc(a_src)}"></audio>{side_prev["A"]}</div>
<div class="side" data-side="B"><div class="side-label">B</div><audio controls preload="none" src="{_esc(b_src)}"></audio>{side_prev["B"]}</div>
</div>
<div class="pick" role="group" aria-label="评分">
<button type="button" data-pick="A">A 好</button>
<button type="button" data-pick="same">差不多</button>
<button type="button" data-pick="B">B 好</button>
</div>
<label class="note"><span>备注</span><textarea rows="1" data-note maxlength="500" placeholder="一句话，可以不写"></textarea></label>
<div class="reveal" data-reveal hidden></div>
</article>"""


def write_page(out: Path, sel: Selection, *, force: bool = False) -> PageResult:
    """把选好的条目写成 out/index.html 和 out/audio/。先把整页算出来（含 build_id），再和 out 里已有的页面比：
    不是同一版又没有 force 就拒绝、什么都不写；通过了才写音频，页面最后写。"""
    copies = _AudioCopies()
    label_a, label_b = display_labels(sel.run_a, sel.run_b)
    label_of = {sel.run_a.identity: label_a, sel.run_b.identity: label_b}
    runs = [
        {"run": side.identity, "model": label_of[side.identity], "model_tag": model_tag(side.info)}
        for side in sorted((sel.run_a, sel.run_b), key=lambda s: s.identity)  # 顺序只按路径，不表示 A/B
    ]

    by_ability: dict[str, list[Picked]] = {}
    for picked in sel.picked:
        by_ability.setdefault(picked.pair.ability, []).append(picked)

    items_data: list[dict] = []
    groups: list[str] = []
    number = 0  # 「第 k 条」按页面上的顺序编号：先按能力分组，组内保持抽样后打乱的顺序
    for ability in sorted(by_ability, key=ability_order):
        cards: list[str] = []
        for picked in by_ability[ability]:
            p = picked.pair
            if picked.a_is_run_a:
                a_wav, b_wav = p.a_wav, p.b_wav
                a_side, b_side = sel.run_a, sel.run_b
            else:
                a_wav, b_wav = p.b_wav, p.a_wav
                a_side, b_side = sel.run_b, sel.run_a
            items_data.append({
                "id": p.id,
                "ability": p.ability,
                "a_run": a_side.identity,
                "b_run": b_side.identity,
                "a_model": label_of[a_side.identity],
                "b_model": label_of[b_side.identity],
            })
            number += 1
            cards.append(_card_html(number, picked, copies.rel(a_wav), copies.rel(b_wav), copies))
        title = ABILITY_LABELS.get(ability, ability)
        groups.append(f'<section class="group"><h2>{_esc(title)} <span class="count">{len(cards)} 条</span></h2>\n'
                      + "\n".join(cards) + "\n</section>")
    body_html = "\n".join(groups)

    payload = {"runs": runs, "items": items_data}
    digest = hashlib.sha256((json.dumps(payload, ensure_ascii=False, sort_keys=True) + body_html)
                            .encode("utf-8")).hexdigest()
    build_id = digest[:16]
    data = {"build_id": build_id, **payload}

    template = (STATIC / "page.html").read_text(encoding="utf-8")
    values = {
        "TITLE": "盲听 A/B",
        "CSS": (STATIC / "page.css").read_text(encoding="utf-8"),
        "JS": (STATIC / "page.js").read_text(encoding="utf-8"),
        "DATA": f'<script id="abpage-data" type="application/json">{_json_for_script(data)}</script>',
        "TOTAL": str(len(items_data)),
        "BODY": body_html,
    }
    page = _TOKEN.sub(lambda m: values[m.group(1)], template)

    index = out / "index.html"
    existing = _existing_build_id(index)
    if existing is not None and existing != build_id and not force:
        if existing:
            raise AbpageError(
                f"{index} 已经是另一版页面（build {existing}，这次是 {build_id}）。那一版里的评分在这一版看不到，"
                "也导不出来。先在旧页点「导出结果」保存，再加 --force 覆盖（或者换一个 --out）。"
            )
        raise AbpageError(f"{index} 不是盲听页（读不出 build_id），没有覆盖。确认要覆盖，加 --force（或者换一个 --out）。")
    replaced = existing if existing and existing != build_id else None

    out.mkdir(parents=True, exist_ok=True)
    copies.flush(out / "audio")
    _write_atomic(index, page.encode("utf-8"))
    return PageResult(index=index, audio_files=len(copies.data), build_id=build_id, items=len(items_data),
                      replaced=replaced)
