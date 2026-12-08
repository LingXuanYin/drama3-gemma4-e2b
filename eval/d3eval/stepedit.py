"""Step-Audio-Edit benchmark, Chinese subset: data loading, label and tag tables, official judge prompts.

The files come from d3eval.stepedit_fetch into BENCH_DIR. Only lang == "zh" rows are used:
emotion 1000, style 1400, paralingustic 2000 (4400 items). Pure Python: no torch, no GPU.

Tables marked UNSURE are our own choice, not something the report or the benchmark states.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

BENCH_DIR = Path("D:/drama3_data/eval/benchmarks/step-audio-edit")
SETS_DIR = Path("D:/drama3_data/eval/sets/step-edit-zh")

LANG = "zh"
TASKS = ("emotion", "style", "paralinguistic")
TASK_FILES = {"emotion": "emotion.jsonl", "style": "style.jsonl", "paralinguistic": "paralingustic.jsonl"}
EXPECTED_ZH = {"emotion": 1000, "style": 1400, "paralinguistic": 2000}
# Row id prefix per task. Benchmark ids are not unique (style repeats each id 50 times), so requests get
# "<prefix>-<index in file>-i<iteration>" and keep the benchmark id in meta.bench_id.
PREFIX = {"emotion": "emo", "style": "sty", "paralinguistic": "pt"}
DATASET = "step-audio-edit-zh"

# teacher/native_sets.py SAMPLING, the values of the directing and infill probes.
SAMPLING = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}

EMOTION_TARGETS = ("happy", "angry", "sad", "surprised", "fear")
STYLE_TARGETS = ("child", "exaggerated", "recite", "generous", "act_coy", "older", "whisper")

# Target label -> English note wording used in "[<wording> versus previous]" (report Fig. 12 form).
# status "report": the wording appears in the report; "prompt": taken from the official judge prompt (gemini_prompt.json);
# "UNSURE": our translation, check before a real run.
NOTE: dict[str, tuple[str, str, str]] = {
    "happy": ("happier", "report", "report 5.6 line 1081: [happier versus previous]"),
    "angry": ("angrier", "prompt", "emotion label angry; comparative as in the report's [happier ...]"),
    "sad": ("sadder", "prompt", "emotion label sad"),
    "surprised": ("more surprised", "prompt", "emotion label surprised"),
    "fear": ("more fearful", "prompt", "emotion label fear"),
    # Style wordings follow the judge prompt's definitions (agy 12-02: align NOTE with gemini_prompt.json).
    "child": ("more like a real child speaking, spontaneous and unscripted", "prompt",
              "child (儿童): authentic child speaker, spontaneous, not reading-like"),
    "exaggerated": ("more dramatic and over-the-top", "prompt", "exaggerated (夸张): intentionally dramatic, over-the-top"),
    "recite": ("more expressive rhythmic recitation", "prompt", "recite (朗诵): rhythmic delivery, artistic interpretation"),
    "generous": ("bolder, heartier, and more forthright", "prompt", "generous (豪爽): genuinely bold, hearty"),
    "act_coy": ("more coquettish and cutesy, playfully pleading", "prompt", "act_cute (撒娇): intentional coquettish performance"),
    "older": ("older, with a naturally aged elderly voice", "prompt", "older (中老年): genuine vocal aging, not just slow"),
    "whisper": ("more breathy, close-mic ASMR whisper", "prompt", "whisper (ASMR): breathy, air-filled, audible breath"),
}

# Benchmark event label in gen_text -> point tag we write in the request text.
# Point tags are free natural language (report Appendix C, Table 10 "[tag] at a word position").
EVENT_TAG: dict[str, tuple[str, str, str]] = {
    "[Breathing]": ("[breath]", "prompt", "judge tag_map 呼吸声"),
    "[Laughter]": ("[laughs]", "report", "report line 429 and Table 10 line 1809 (tag form)"),
    "[Sigh]": ("[sighs]", "report", "report Table 10 line 1809 (tag form)"),
    # The tag is listed in report Table 10 line 1810, but which benchmark label it stands for is our choice.
    # The judge searches for the voiced syllable of these (tag_map: 惊讶声-哦!, 确认声-嗯 ...), so the tag keeps
    # it; point tags are free natural language (Appendix C). A bare [gasps] would leave the "oh/ah/wa" out.
    "[Uhm]": ("[hesitant uhm]", "prompt", "judge tag_map 犹豫声"),
    "[Surprise-oh]": ("[surprised oh]", "prompt", "judge tag_map 惊讶声-哦!"),
    "[Surprise-ah]": ("[surprised ah]", "prompt", "judge tag_map 惊讶声-啊!"),
    "[Surprise-wa]": ("[surprised wa]", "prompt", "judge tag_map 惊讶声-哇!"),
    "[Confirmation-en]": ("[affirming mm]", "prompt", "judge tag_map 确认声-嗯"),
    "[Question-ei]": ("[questioning ei]", "prompt", "judge tag_map 疑问声-诶?"),
    "[Dissatisfaction-hnn]": ("[dissatisfied hmph]", "prompt", "judge tag_map 不满声-哼"),
}

# Accepted in the style answers: the official script's aliases (get_gemini_emotion_style_acc.py L65).
STYLE_ALIAS = {"act_cute": "act_coy", "whisper (ASMR)": "whisper"}

_WEAK = "，,、"  # comma-like
_STRONG = "。！？!?."  # sentence-final


def _join_at_tag(before: str, after: str) -> str:
    """before + after where the tag was. If punctuation meets punctuation, keep one mark:
    "，。" -> "。", "？，" -> "？", "，，" -> "，". Two sentence-final marks are both kept."""
    if before and after and before[-1] in _WEAK + _STRONG and after[0] in _WEAK + _STRONG:
        if after[0] in _STRONG and before[-1] in _WEAK:
            before = before[:-1]
        elif before[-1] in _STRONG and after[0] in _WEAK:
            after = after[1:]
        elif before[-1] in _WEAK and after[0] in _WEAK:
            before = before[:-1]
    return before + after


def zh_rows(bench_dir: Path, task: str) -> list[dict[str, Any]]:
    """The zh rows of one task, in file order."""
    rows: list[dict[str, Any]] = []
    with open(Path(bench_dir) / "data" / TASK_FILES[task], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("lang") == LANG:
                    rows.append(row)
    return rows


def load_prompts(bench_dir: Path) -> dict[str, Any]:
    with open(Path(bench_dir) / "script" / "gemini_prompt.json", encoding="utf-8") as f:
        return json.load(f)


def split_event(gen_text: str, event: str) -> tuple[str, int]:
    """(text without the event tag, number of spoken characters before the tag).

    Spoken characters are str.isalnum() characters, as in teacher/native_sets.py. The tag and the spaces
    around it are dropped, and punctuation left touching is reduced to one mark (see _join_at_tag).
    """
    if gen_text.count(event) != 1:
        raise ValueError(f"expected exactly one {event} in {gen_text!r}")
    i = gen_text.index(event)
    before = gen_text[:i].rstrip(" ")
    after = gen_text[i + len(event):].lstrip(" ")
    base = _join_at_tag(before, after)
    n_before = sum(ch.isalnum() for ch in before)
    if sum(ch.isalnum() for ch in base) != sum(ch.isalnum() for ch in gen_text) - sum(ch.isalnum() for ch in event):
        raise ValueError(f"removing {event} changed the spoken characters of {gen_text!r}")
    return base, n_before


def point_text(gen_text: str, event: str) -> str:
    """gen_text with the benchmark event label replaced by our point tag."""
    if event not in EVENT_TAG:
        raise KeyError(f"no point tag for benchmark label {event}; add it to EVENT_TAG")
    return gen_text.replace(event, EVENT_TAG[event][0])


def note_text(target: str) -> str:
    """The bracketed relative note of a revision turn, e.g. [happier versus previous]."""
    if target not in NOTE:
        raise KeyError(f"no note wording for target {target}; add it to NOTE")
    return f"[{NOTE[target][0]} versus previous]"


def paralinguistic_judge_prompt(gen_text: str, prompts: dict[str, Any]) -> str:
    """Port of create_paralinguistic_prompt in gemini_infer.py (same checklist and translation).

    It runs on the benchmark gen_text, which still has the benchmark label, so the prompt is the same for
    the source take and the infill take of an item. Raises instead of returning None on a bad template.
    """
    template = prompts["paralinguistic"]["prompt_template"]
    tag_map = prompts["paralinguistic"]["tag_map"]
    checkpoints = []
    processed = gen_text.strip()
    for m in re.finditer(r"\[.*?\]", processed):
        tag = m.group(0)
        start = m.start()
        tag_display = tag_map.get(tag, tag)
        if start < 1:
            checkpoints.append(f"**在音频最开始处**，请立刻、主动地搜索 **{tag_display}**。")
        else:
            context = processed[max(0, start - 5):start].replace("\n", " ").strip()
            checkpoints.append(f"在 “...{context}” 这句话之后，请立刻、主动地搜索 **{tag_display}**。")
    if not checkpoints:
        checklist = "此音频没有特定的副语言标签需要检查。"
    else:
        checklist = "\n".join(f"  **考点 {i + 1}:** {c}" for i, c in enumerate(checkpoints))
    translated = gen_text
    for original, translated_tag in tag_map.items():
        translated = translated.replace(original, translated_tag)
    return template.format(translated_generated_text=translated, checklist_for_prompt=checklist)


def judge_spec(task: str, gen_text: str, prompts: dict[str, Any]) -> dict[str, Any]:
    """The official judge prompt for one row, verbatim (emotion, style) or built (paralinguistic)."""
    if task == "paralinguistic":
        return {"prompt": paralinguistic_judge_prompt(gen_text, prompts), "labels": None, "scale": [1, 2, 3]}
    spec = prompts[task]
    return {"prompt": spec["prompt"], "labels": list(spec["labels"]), "scale": None}
