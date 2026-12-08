"""Reference voice pools for the request builder.

genshin   Genshin Impact Chinese voice clips: the pool-v1 folder (pool.jsonl, with audio/ next to it),
          made by datagen/tools/build_genshin_pool.py. A clip is dropped when its transcript holds one of
          { } < > # or a backslash (a game template slot, or a clip with two characters' lines in it),
          when it is longer than MAX_REF_SECONDS, when it has hardly any speech (MIN_CHARS_PER_SECOND), or
          when the acoustic scan rejected it (NOISY_CLIPS).
          A clip that is kept must have its audio file. The pool is read only.
zh        Seed-TTS-eval zh prompt wavs with their transcripts (eval-set audio: stats, eval and eval04 only;
          eval04 keeps only the prompts the acoustic screen passed, see load_zh_screen). Each prompt has its
          own speaker prefix (10002287-... is speaker 10002287), so distinct prompts are distinct voices.

Paths are absolute with forward slashes. The report returned by load_genshin_refs lists every dropped
clip with its reason, so the drops can be written next to the output.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from d3eval.badcase.thresholds import Thresholds
from d3eval.tts import wav_info

MAX_REF_SECONDS = 60.0
GENSHIN = "genshin"
ZH = "zh"
TEMPLATE_CHARS = "{}<>#\\"
# Clips that are mostly breaths, laughs, crying or long pauses make poor voice references: normal lines
# run at about 4 characters a second, and everything under this rate in pool-v1 was one of those.
MIN_CHARS_PER_SECOND = 1.5
# The teacher carries a reference's noise into what it generates, so clips that the badcase noise rule would
# reject are left out by file name. Measured 2026-11-29 by an acoustic scan of all 545 clips that passed the
# other rules (D:/drama3_data/eval/ref-pool-acoustic/scores.jsonl; thresholds in
# d3eval/badcase/thresholds.py). The 9 clips that only reach the soft tier stay.
NOISY_CLIPS = {
    "Qiqi_1f814e2195868aca.wav": "SNR 6.5 dB",
    "Mountain_Shaper_5c3b25c5702703ea.wav": "DNSMOS background 2.18",
    "Sara_9374c87cdc382196.wav": "DNSMOS background 2.48",
    "Nechca_57c819757cf75b9e.wav": "no speech frames found, so noise could not be judged",
}
# One character under two names in pool-v1 (in-game titles and unrevealed names). Counted as one, so a
# multi-speaker item never gets the same voice as two speakers. Merging a pair wrongly would only cost
# one choice, so pairs are merged without listening.
SPEAKER_ALIASES = {
    "The Knave": "Arlecchino",
    "#{REALNAME[ID(1)|HOSTONLY(true)]}": "Wanderer",
    "???": "Regrator",
    "Childe": "Tartaglia",
    "Marionette": "Sandrone",
    "Rächer of Solnari": "Rerir",
    "Story-Witch": "M",
}


@dataclass(frozen=True)
class Ref:
    ref_id: str
    source: str
    audio_path: str
    text: str
    duration_s: float | None
    speaker: str | None = None  # the character's name for genshin clips; None for zh prompts


def load_genshin_refs(pool_jsonl: str | Path) -> tuple[list[Ref], dict]:
    """The kept clips of the Genshin pool, in (character, file) order, and the report of the dropped ones.

    Each line of pool.jsonl is one object with file, speaker, text and dur (seconds)."""
    pool = Path(pool_jsonl)
    audio_dir = pool.parent / "audio"
    rows = [json.loads(line) for line in pool.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row["speaker"] = SPEAKER_ALIASES.get(row["speaker"], row["speaker"])
    rows.sort(key=lambda row: (row["speaker"], row["file"]))
    report: dict = {"pool": pool.as_posix(), "pool_lines": len(rows), "usable": 0, "speakers": 0,
                    "excluded": []}
    refs: list[Ref] = []
    for row in rows:
        ref_id = f"genshin-{Path(row['file']).stem}"
        bad = "".join(sorted({ch for ch in row["text"] if ch in TEMPLATE_CHARS}))
        if bad:
            reason = f"transcript has {bad}: a game template slot, or two characters in one clip"
        elif float(row["dur"]) > MAX_REF_SECONDS:
            reason = f"longer than {MAX_REF_SECONDS:g} s"
        elif sum(ch.isalnum() for ch in row["text"]) < MIN_CHARS_PER_SECOND * float(row["dur"]):
            reason = f"hardly any speech: under {MIN_CHARS_PER_SECOND:g} characters a second"
        elif row["file"] in NOISY_CLIPS:
            reason = f"rejected by the acoustic scan: {NOISY_CLIPS[row['file']]}"
        else:
            reason = None
        if reason is not None:
            report["excluded"].append({"id": ref_id, "speaker": row["speaker"], "reason": reason})
            continue
        audio = audio_dir / row["file"]
        if not audio.is_file():
            raise FileNotFoundError(f"genshin audio missing for {row['file']}: {audio}")
        refs.append(Ref(ref_id=ref_id, source=GENSHIN, audio_path=audio.as_posix(), text=row["text"],
                        duration_s=float(row["dur"]), speaker=row["speaker"]))
    report["usable"] = len(refs)
    report["speakers"] = len({r.speaker for r in refs})
    return refs, report


def load_zh_refs(seed_tts_root: str | Path) -> list[Ref]:
    """One reference per distinct prompt wav in zh/meta.lst (field 2 = prompt wav, field 1 = its text)."""
    zh = Path(seed_tts_root) / "zh"
    meta = zh / "meta.lst"
    if not meta.is_file():
        raise FileNotFoundError(f"Seed-TTS-eval zh meta not found: {meta}")
    seen: dict[str, Ref] = {}
    for line in meta.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split("|")]
        if len(fields) < 4:
            raise ValueError(f"{meta}: expected at least 4 '|' fields, got {len(fields)}")
        prompt_text, prompt_rel = fields[1], fields[2]
        if prompt_rel in seen:
            if seen[prompt_rel].text != prompt_text:
                raise ValueError(f"{meta}: prompt {prompt_rel} has two transcripts")
            continue
        audio = (zh / prompt_rel).resolve()
        if not audio.is_file():
            raise FileNotFoundError(f"Seed-TTS-eval prompt wav missing: {audio}")
        _, seconds = wav_info(audio.read_bytes())
        if seconds is not None and seconds > MAX_REF_SECONDS:
            continue
        seen[prompt_rel] = Ref(
            ref_id=f"zh-{Path(prompt_rel).stem}",
            source=ZH,
            audio_path=audio.as_posix(),
            text=prompt_text,
            duration_s=seconds,
        )
    refs = sorted(seen.values(), key=lambda r: r.ref_id)
    speakers = [r.ref_id.split("-", 1)[1].split("-")[0] for r in refs]
    if len(set(speakers)) != len(speakers):
        raise ValueError("two zh prompts share a speaker prefix; distinct prompts must be distinct voices")
    return refs


def load_zh_screen(path: str | Path) -> dict:
    """The acoustic screen of the zh prompts, written by datagen/tools/screen_zh_refs.py. A missing or malformed
    file is an error: a config that screens the prompts must not fall back to all of them."""
    screen_path = Path(path)
    if not screen_path.is_file():
        raise FileNotFoundError(f"zh reference screen not found: {screen_path} (eval04 needs it; "
                                f"datagen/tools/screen_zh_refs.py writes it)")
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    if not isinstance(screen, dict) or not isinstance(screen.get("passed"), list) \
            or not isinstance(screen.get("excluded"), list):
        raise ValueError(f"{screen_path}: not a zh reference screen (it needs the passed and excluded lists)")
    used, current = screen.get("thresholds"), Thresholds()
    if not isinstance(used, dict) or not used or any(getattr(current, k, None) != v for k, v in used.items()):
        raise ValueError(f"{screen_path}: screened with other thresholds than the current ones; rerun "
                         f"datagen/tools/screen_zh_refs.py")
    return screen


def apply_zh_screen(refs: list[Ref], screen: dict, screen_path: str | Path) -> tuple[list[Ref], dict]:
    """The prompts that passed the screen, and the counts. Every prompt must be in the screen, as passed or as
    excluded: one the scan never reached is an error, not a silent pass."""
    passed = set(screen["passed"])
    excluded = {row["ref_id"] for row in screen["excluded"]}
    both = sorted(passed & excluded)
    if both:
        raise ValueError(f"{screen_path}: {both[:3]} listed as both passed and excluded")
    unscreened = sorted(r.ref_id for r in refs if r.ref_id not in passed and r.ref_id not in excluded)
    if unscreened:
        raise ValueError(f"{len(unscreened)} zh references have no acoustic screen result (first: {unscreened[:3]}); "
                         f"the screen must cover the whole prompt set")
    kept = [r for r in refs if r.ref_id in passed]
    return kept, {"kept": len(kept), "dropped": len(refs) - len(kept)}
