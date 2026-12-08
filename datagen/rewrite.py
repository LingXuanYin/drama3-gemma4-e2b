"""Validate the rewrites a language model (written by someone else) hands back, and turn the
accepted ones into request rows.

Rules (the same tag regex as the scorer, d3eval/badcase/transcript.py):
  every type         one line (no line break); only Chinese characters and Chinese punctuation, plus the
                     characters the source itself has; no digit or Latin letter the source does not have.
  point_tag          1-3 bracket tags from POINT_TAGS; with the tags removed the text equals the source
                     text, spaces ignored (a space beside a tag does not count); the last tag is followed by
                     words to read (not the end of the text, not only punctuation).
  multi_speaker      every segment starts with <|speaker:N|>, N canonical and <= 15; the speakers used are
                     exactly 0..k-1 for the k asked for; no bracket tags; the total length is in the bucket;
                     the content follows the source (difflib ratio on the spoken characters: at least 0.6,
                     or 0.5 for a source of 20 characters or fewer); new characters are at most 40% of the
                     dialogue; every line ends with a sentence-final mark and does not start with a speaker
                     name.
  continuation_edit  exactly one changed span (replace, insert or delete) of at most EDIT_MAX_CHARS characters
                     and at most half the source; the change is not punctuation or spacing only, not only a
                     traditional/simplified swap, not a change that leaves the sentence's toneless pinyin the
                     same (a homophone or a tone-only change), and not only 的地得.

Accepted multi_speaker texts are written back in the canonical form "<|speaker:0|> ... <|speaker:1|> ...".
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import zhconv
from pypinyin import lazy_pinyin

from d3eval.runfiles import RunDir
from d3eval.tts import Clip

import topicfilter
from corpus import FINAL_MARK, FOREIGN_CHAR, SHORT_MAX, count_chars, normalize_key
from plan import (
    Plan,
    ability_meta,
    make_request_row,
    plan_request_rows,
    rewrite_tasks,
)

_POINT_TAG = re.compile(r"<\|[^|]*\|>|\[[^\]]*\]")
_BRACKET = re.compile(r"\[[^\[\]]*\]")
_ANY_ANGLE_TAG = re.compile(r"<\|[^|]*\|>")
_SPEAKER_TAG = re.compile(r"<\|speaker:([^|]*)\|>")
_SPEAKER_SPLIT = re.compile(r"(<\|speaker:[^|]*\|>)")
_TAG_AND_SPACES = re.compile(r"\s*(?:<\|[^|]*\|>|\[[^\]]*\])\s*")
_SPEAKER_NAME = re.compile(r"[^，。！？、；：,.!?;:\s]{1,6}[：:]")
_SPACES = re.compile(r" {2,}")
MAX_SEGMENTS = 8
MIN_SIMILARITY = 0.6
SHORT_SOURCE_SIMILARITY = 0.5  # a source of SHORT_MAX characters or fewer
MAX_ADDED_SHARE = 0.4  # new characters (not in the source) as a share of the dialogue


class RewriteRejected(ValueError):
    """A rewrite that does not meet the rule for its type. The message is the reason."""


def _collapse(text: str) -> str:
    return _SPACES.sub(" ", text).strip(" ")


def _nospace(text: str) -> str:
    return re.sub(r"\s+", "", text)


def strip_point_tags(text: str) -> str:
    """Text as the scorer would read it, minus the tags: runs of spaces collapsed to one."""
    return _collapse(_POINT_TAG.sub("", text))


def _core(text: str) -> str:
    """Spoken characters only: no whitespace, no punctuation, lower case, NFKC."""
    return re.sub(r"[\W_]+", "", normalize_key(text))


def _sound(text: str) -> list[str]:
    """The syllables of the spoken characters without tones (pypinyin's default style). Texts that read the same
    give the same list, whatever their characters."""
    return lazy_pinyin(_core(text))


def similarity_floor(source: str) -> float:
    """The lowest similarity a dialogue may have to its source. A short source may lose more of its
    words to the speakers, so it has a lower floor."""
    return SHORT_SOURCE_SIMILARITY if count_chars(source) <= SHORT_MAX else MIN_SIMILARITY


def validate_point_tag(task: dict, text: str) -> str:
    if "<|" in text:
        raise RewriteRejected("contains <|...|> markup; point tags are bracket tags only")
    tags = _BRACKET.findall(text)
    if text.count("[") != len(tags) or text.count("]") != len(tags):
        raise RewriteRejected("unbalanced square brackets")
    limits = task["constraints"]
    if not limits["tags_min"] <= len(tags) <= limits["tags_max"]:
        raise RewriteRejected(f"{len(tags)} point tags; need {limits['tags_min']}-{limits['tags_max']}")
    allowed = {tag.strip("[]") for tag in limits["allowed_tags"]}
    for tag in tags:
        if tag[1:-1] not in allowed:
            raise RewriteRejected(f"point tag {tag} is not in the allowed list")
    if _nospace(strip_point_tags(text)) != _nospace(task["source_text"]):
        raise RewriteRejected("with the tags removed the text differs from the source text")
    if tags:
        last_end = list(_BRACKET.finditer(text))[-1].end()
        if not _core(text[last_end:]):
            raise RewriteRejected("no words after the last point tag: the text ends there, or only punctuation "
                                  "follows it")
    return _collapse(text)


def _parse_segments(text: str) -> list[tuple[int, str]]:
    if "[" in text or "]" in text:
        raise RewriteRejected("multi-speaker texts carry no bracket tags")
    stripped = text.strip()
    if not stripped.startswith("<|speaker:"):
        raise RewriteRejected("the text must start with a <|speaker:N|> tag")
    for token in _ANY_ANGLE_TAG.findall(stripped):
        if not _SPEAKER_TAG.fullmatch(token):
            raise RewriteRejected(f"{token} is not a speaker tag")
    pieces = _SPEAKER_SPLIT.split(stripped)
    segments: list[tuple[int, str]] = []
    for index in range(1, len(pieces), 2):
        tag_digits = _SPEAKER_TAG.fullmatch(pieces[index]).group(1)
        if not tag_digits.isdigit() or str(int(tag_digits)) != tag_digits or int(tag_digits) > 15:
            raise RewriteRejected(f"speaker number {tag_digits!r} is not canonical 0-15")
        content = _collapse(pieces[index + 1].strip())
        if not content:
            raise RewriteRejected(f"speaker {tag_digits} has no line")
        segments.append((int(tag_digits), content))
    return segments


def validate_multi_speaker(task: dict, text: str) -> tuple[str, list[dict]]:
    limits = task["constraints"]
    source = task["source_text"]
    segments = _parse_segments(text)
    if len(segments) > MAX_SEGMENTS:
        raise RewriteRejected(f"{len(segments)} segments; at most {MAX_SEGMENTS}")
    used = sorted({n for n, _ in segments})
    wanted = list(range(limits["speakers"]))
    if used != wanted:
        raise RewriteRejected(f"speakers used {used}; need exactly {wanted} (contiguous from 0)")
    joined = "".join(content for _, content in segments)
    n = count_chars(joined)
    if not limits["min_chars"] <= n <= limits["max_chars"]:
        raise RewriteRejected(f"total length {n} outside {limits['min_chars']}-{limits['max_chars']}")
    floor = limits.get("min_role_chars")  # train only: every speaker says about two seconds at least
    if floor:
        for speaker in sorted({s for s, _ in segments}):
            chars = sum(count_chars(content) for s, content in segments if s == speaker)
            if chars < floor:
                raise RewriteRejected(f"speaker {speaker} has {chars} characters; each speaker needs at least {floor}")
    matcher = difflib.SequenceMatcher(None, _core(source), _core(joined), autojunk=False)
    similarity = matcher.ratio()
    floor = similarity_floor(source)
    if similarity < floor:
        raise RewriteRejected(f"content drifts from the source (similarity {similarity:.2f} < {floor})")
    dialogue = _core(joined)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    added = (len(dialogue) - matched) / len(dialogue) if dialogue else 1.0
    if added > MAX_ADDED_SHARE:
        raise RewriteRejected(f"new characters are {added:.0%} of the dialogue (at most {MAX_ADDED_SHARE:.0%}): "
                              f"it adds material the source does not have")
    canonical = " ".join(f"<|speaker:{n}|> {content}" for n, content in segments)
    return canonical, [{"speaker": n, "text": content} for n, content in segments]


def validate_continuation_edit(task: dict, text: str) -> tuple[str, dict]:
    if "<|" in text or "[" in text or "]" in text:
        raise RewriteRejected("the edited text carries markup; send plain text")
    source = task["source_text"]
    text = text.strip()
    if text == source:
        raise RewriteRejected("no change")
    i1, i2, j1, j2 = _single_span(source, text)
    before, after = source[i1:i2], text[j1:j2]
    max_chars = task["constraints"]["max_edit_chars"]
    limit = min(max_chars, count_chars(source) // 2)
    if len(before) > limit or len(after) > limit:
        raise RewriteRejected(f"changed span too long (removed {len(before)}, added {len(after)}; limit {limit}: "
                              f"at most {max_chars} characters and half of the source)")
    if not _core(before) and not _core(after):
        raise RewriteRejected("only punctuation or spacing changed")
    if zhconv.convert(before, "zh-hans") == zhconv.convert(after, "zh-hans"):
        raise RewriteRejected("only traditional and simplified forms changed: that is not an edit")
    if _sound(source) == _sound(text):
        raise RewriteRejected("the edit changes no sound: the sentence reads the same without tones "
                              "(a homophone, or a tone-only change)")
    if before and after and set(before + after) <= set("的地得"):
        raise RewriteRejected("only 的地得 changed: that is not an audible edit")
    # one changed place: a run of two or more characters kept inside the span means two places
    # (明天早上七 -> 今天早上八 keeps 天早上); a single shared character (高兴 -> 兴奋) is one word
    if any(block.size >= 2 for block in difflib.SequenceMatcher(None, before, after, autojunk=False)
           .get_matching_blocks()):
        raise RewriteRejected("two places changed, with kept characters between them: only one changed span")
    tag = ("replace" if before and after else "delete" if before else "insert")
    edit = {"op": tag, "start": i1, "end": i2, "before": before, "after": after}
    return text, edit


def _single_span(source: str, text: str) -> tuple[int, int, int, int]:
    """The one changed span: everything between the common prefix and the common suffix. Two words that
    share a character (高兴 -> 兴奋) are one span; two changes far apart make one span that is too long."""
    shortest = min(len(source), len(text))
    p = 0
    while p < shortest and source[p] == text[p]:
        p += 1
    s = 0
    while s < shortest - p and source[len(source) - 1 - s] == text[len(text) - 1 - s]:
        s += 1
    return p, len(source) - s, p, len(text) - s


@dataclass(frozen=True)
class Outcome:
    task_id: str
    type: str
    accepted: bool
    text: str | None
    reason: str | None = None
    detail: dict | None = None


def _unsourced_letters(text: str, source: str) -> set[str]:
    """Digits and Latin letters in the speech of text that the source text does not already contain."""
    speech = set(re.findall(r"[0-9a-z]", normalize_key(_POINT_TAG.sub("", text))))
    return speech - set(re.findall(r"[0-9a-z]", normalize_key(source)))


def _check_speech(source: str, speech: str) -> None:
    """The spoken characters of a rewrite: no digit or Latin letter the source lacks (the scorer compares
    digits as written and reads a Latin letter as not pure Chinese), and nothing outside Chinese text and
    Chinese punctuation unless the source has it too (spaces, line breaks and symbols included)."""
    leaked = _unsourced_letters(speech, source)
    if leaked:
        raise RewriteRejected(f"adds digits or Latin letters the source does not have "
                              f"({', '.join(sorted(leaked))}): write numbers in Chinese")
    own = set(source)
    odd = sorted({ch for ch in speech if FOREIGN_CHAR.match(ch) and ch not in own})
    if odd:
        raise RewriteRejected("characters outside Chinese text and Chinese punctuation: "
                              + " ".join(repr(ch) for ch in odd))


def _check_lines(segments: Sequence[dict]) -> None:
    """Each speaker says a whole sentence: the line ends with a sentence-final mark and does not begin with
    a speaker name (a script label, not speech)."""
    for seg in segments:
        content = seg["text"]
        if not FINAL_MARK.search(content):
            raise RewriteRejected(f"speaker {seg['speaker']}'s line does not end in a sentence-final mark "
                                  f"(。！？): each speaker needs a whole sentence")
        if _SPEAKER_NAME.match(content):
            raise RewriteRejected(f"speaker {seg['speaker']}'s line starts with a speaker name (甲：): "
                                  f"write the words only")


def validate(task: dict, text: str) -> Outcome:
    """Validate one rewrite text against its task. Never raises for a bad rewrite; returns Outcome."""
    kind = task["type"]
    try:
        if not isinstance(text, str) or not text.strip():
            raise RewriteRejected("empty rewrite")
        if "\n" in text or "\r" in text:
            raise RewriteRejected("a rewrite is one line: no line breaks")
        if kind == "point_tag":
            canonical = validate_point_tag(task, text)
            detail = {"tags": _BRACKET.findall(canonical)}
            speech = _TAG_AND_SPACES.sub("", canonical)
        elif kind == "multi_speaker":
            canonical, segments = validate_multi_speaker(task, text)
            detail = {"segments": segments}
            speech = "".join(s["text"] for s in segments)
        elif kind == "continuation_edit":
            canonical, edit = validate_continuation_edit(task, text)
            detail = {"edit": edit}
            speech = canonical
        else:
            raise RewriteRejected(f"unknown task type {kind!r}")
        _check_speech(task["source_text"], speech)
        if kind == "multi_speaker":
            _check_lines(detail["segments"])
    except RewriteRejected as exc:
        return Outcome(task["task_id"], kind, False, text if isinstance(text, str) else None, str(exc))
    return Outcome(task["task_id"], kind, True, canonical, None, detail)


def validate_task(task: dict, text: str) -> Outcome:
    """validate(), then the train-only topic filter: a task with topic_filter set rejects politics, sexual and
    violence words. Stats and eval tasks never carry the key, so for them this is validate() alone."""
    outcome = validate(task, text)
    if outcome.accepted and task.get("topic_filter"):
        flagged = topicfilter.flags(text)
        if flagged:
            return Outcome(outcome.task_id, outcome.type, False, text,
                           f"topic filter: {', '.join(flagged)} (train only)")
    return outcome


def read_rewrites(paths: Iterable[str | Path]) -> dict[str, str]:
    """task_id -> text. Later files override earlier ones (a retry file overrides the first pass).
    UTF-8, with or without a byte-order mark."""
    out: dict[str, str] = {}
    for path in paths:
        # split on \n only: str.splitlines() also breaks on U+2028, U+2029 and U+0085, which JSON leaves raw
        for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "task_id" not in row or "text" not in row:
                raise ValueError(f"{path}:{number}: a rewrite row needs task_id and text")
            out[row["task_id"]] = row["text"]
    return out


def _by_id(plan: Plan) -> dict[str, dict]:
    return {item["id"]: item for item in plan.items}


def apply_rewrites(plan: Plan, rewrites: dict[str, str]) -> dict:
    """Validate every task that has a rewrite. Returns the accepted rows, the rejected rows and the
    complete request set (voice cloning and continuation stage 1, plus accepted point tags and
    multi-speaker dialogues). Tasks without a rewrite are reported as missing, not as failures."""
    tasks = rewrite_tasks(plan)
    known = {t["task_id"] for t in tasks}
    unknown = sorted(set(rewrites) - known)
    if unknown:
        raise ValueError(f"rewrites for tasks not in this plan: {unknown[:10]}")
    items = _by_id(plan)
    accepted: list[dict] = []
    rejected: list[dict] = []
    missing: list[str] = []
    request_rows = list(plan_request_rows(plan))
    for task in tasks:
        if task["task_id"] not in rewrites:
            missing.append(task["task_id"])
            continue
        outcome = validate_task(task, rewrites[task["task_id"]])
        if not outcome.accepted:
            rejected.append({"task_id": outcome.task_id, "type": outcome.type,
                             "reason": outcome.reason, "text": outcome.text})
            continue
        item = items[task["task_id"]]
        accepted.append({"task_id": outcome.task_id, "type": outcome.type, "text": outcome.text,
                         **(outcome.detail or {})})
        if outcome.type == "point_tag":
            meta = ability_meta(plan, item, cer_text=outcome.text, tags=outcome.detail["tags"],
                                source_text=task["source_text"])
            request_rows.append(make_request_row(item["id"], outcome.text, item["refs"], meta))
        elif outcome.type == "multi_speaker":
            segments = outcome.detail["segments"]
            refs = item["refs"]  # refs[N] is the reference of speaker N; empty when the item has none
            text_refs = [f"<|speaker:{n}|> {r['text']}" for n, r in enumerate(refs)]
            speakers = [
                {"speaker": n, "ref_id": refs[n]["ref_id"] if refs else None}
                for n in range(item["speakers"])
            ]
            meta = ability_meta(
                plan, item,
                cer_text="".join(s["text"] for s in segments),
                speakers=speakers,
                segments=segments,
                source_text=task["source_text"],
            )
            request_rows.append(make_request_row(item["id"], outcome.text, refs, meta, text_refs=text_refs))
    return {
        "accepted": sorted(accepted, key=lambda r: r["task_id"]),
        "rejected": sorted(rejected, key=lambda r: r["task_id"]),
        "missing": sorted(missing),
        "requests": sorted(request_rows, key=lambda r: r["id"]),
    }


def accepted_edits(rows: Sequence[dict]) -> dict[str, dict]:
    """task_id -> {text, edit} for accepted continuation edits."""
    return {r["task_id"]: {"text": r["text"], "edit": r["edit"]}
            for r in rows if r["type"] == "continuation_edit"}


def stage_two_rows(
    run_dir: str | Path,
    edits: dict[str, dict],
    *,
    ids: set[str] | None = None,
    allow_length: bool = False,
    floor: bool = False,
) -> tuple[list[dict], dict, list[dict]]:
    """Stage-2 requests from a finished stage-1 run. Only stage-1 rows whose result is ok (and whose
    wav exists) are used. A stage-1 result that stopped at the length limit (finish_reason "length") is
    cut off mid-sentence, so it is left out unless allow_length. Returns (rows, skipped counts by reason,
    floor rows). With floor, the floor rows are the same requests without previous_takes and with
    meta control "floor": the control for a teacher that does not see the stage-1 take. They are built in the
    same pass, so both sets have the same members; without floor the list is empty."""
    run = Path(run_dir)
    rd = RunDir(run)
    latest = rd.latest_results()
    skipped: dict[str, int] = {}
    rows: list[dict] = []
    floor_rows: list[dict] = []

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for stage1 in sorted(rd.read_requests(), key=lambda r: r["id"]):
        meta = stage1.get("meta", {})
        if meta.get("ability") != "continuation_edit" or meta.get("stage") != 1:
            continue
        sid = stage1["id"]
        item_id = meta["item_id"]
        if ids is not None and sid not in ids and item_id not in ids:
            skip("not_selected")
            continue
        result = latest.get(sid)
        if result is None:
            skip("not_run")
            continue
        if result.get("status") != "ok":
            skip("stage1_failed")
            continue
        if result.get("finish_reason") == "length" and not allow_length:
            skip("stage1_finish_length")
            continue
        wav = rd.wav_path(sid)
        if not wav.is_file():
            skip("stage1_wav_missing")
            continue
        edit = edits.get(item_id)
        if edit is None:
            skip("no_accepted_edit")
            continue
        original = stage1["text"]
        new_meta = dict(meta)
        new_meta.update({
            "stage": 2,
            "stage1_id": sid,
            "cer_text": edit["text"],
            "original_text": original,
            "edited_text": edit["text"],
            "edit": edit["edit"],
        })
        rows.append(make_request_row(
            f"{item_id}-s2",
            edit["text"],
            stage1["references"],
            new_meta,
            previous_takes=[Clip(audio_path=wav.resolve(), text=original)],
        ))
        if floor:
            floor_rows.append(make_request_row(
                f"{item_id}-s2",
                edit["text"],
                stage1["references"],
                {**new_meta, "control": "floor"},
            ))
    return rows, skipped, floor_rows
