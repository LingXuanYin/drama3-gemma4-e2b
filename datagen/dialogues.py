#!/usr/bin/env python3
"""Colloquial dialogue sources for the train set: LCCC-base (MIT) and KdConv (Apache-2.0).

    python datagen/dialogues.py build --lccc-dir D:/drama3_data/datagen/corpus/lccc \
        --kdconv-dir D:/drama3_data/datagen/corpus/kdconv \
        --pool D:/drama3_data/datagen/corpus/pool.jsonl \
        --seed-tts-root D:/drama3_data/eval/seed-tts-eval \
        --out D:/drama3_data/datagen/corpus/dialogues

Outputs under --out: dialogues.jsonl (one dialogue per line: its unit, its source and its turns, each turn
either a text or null when it was dropped) and manifest.json (pins, licences, the sampling rule, the source that
is not used and why, counts per source and reason). Train only: nothing here writes into the stats or eval pools.

Rules, in the order a turn goes through them:
  cleaning      LCCC: spaces between words removed (the rows are word-segmented), network speak (laughter runs,
                233) rejected, a character repeated four times or more rejected, runs of dots made one ellipsis;
                then the pool's sentence rules.
                KdConv: the pool's sentence rules as they are: Chinese characters and Chinese punctuation only, so
                digits and Latin letters are rejected; Chinese names and titles (in 《》) are kept.
  topic         topicfilter.flags: politics, sexual and violence turns are dropped.
  final mark    a turn that ends without 。！？ gets one, put before closing quotes: ？ after 吗 么 呢, otherwise 。
  length        a turn over 160 characters once marked is dropped (the long bucket's top).
  excluded      the text is a Seed-TTS-eval text (never in train), with or without its final mark.
  duplicate     the same normalized text is already in the pool, or earlier in this run, with or without its mark.
  overlap       the text and a stats or eval text share 8 or more characters of text, in either direction.
                Only the train turn is dropped; the stats and eval records are never touched.

A dialogue is one unit: a turn or a run of consecutive turns from it is used at most once per plan. The sources
are read KdConv first: where a turn of LCCC repeats one of KdConv, the LCCC copy is the duplicate.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import corpus  # noqa: E402
import topicfilter  # noqa: E402
from corpus import clean_sentence, normalize_key  # noqa: E402

OVERLAP_MIN_CHARS = corpus.OVERLAP_MIN_CHARS
MAX_TURN_CHARS = 160  # the long bucket's top; a turn longer than that is no single-sentence source
LCCC_FILES = {
    "lccc_base_train.jsonl.gz": "2162e0ed923fba62329cabf7e1493fbe59248afc94a62508e4abdea61e624627",
    "lccc_base_valid.jsonl.gz": "5cc27e7ac3447c5a31386178f82ff01cab56e27827445ef8d429809301491759",
    "lccc_base_test.jsonl.gz": "cf8757587bdb8f360cc94fc38baadf9e185bad65a26155527a8430c048676016",
}
LCCC_README_SHA256 = "51d1d953671afc7fd5c0294518372839581c40946f275cabd79e52b3e2ed616e"
LCCC_COMMIT = "5bd582fa28cd7143f2f9c852e08e23089d677c44"
# thu-coai/kdconv on hf-mirror.com, at the pinned commit: the nine dialogue files (film, music, travel; train,
# dev, test) and the README, whose front matter is the licence (apache-2.0)
KDCONV_COMMIT = "460c94a39c1498241b3c7e94a22be25e1489601e"
KDCONV_README_SHA256 = "cf0cf807a0c52b4018c121b5ded65adcdb0e70942120e6385dbcf35f06bb5654"
KDCONV_FILES = {
    "film/train.json": "b48a491c30ace856914c6863679ba5c8ea95d7e3a1734f45177f69afbcd88e74",
    "film/dev.json": "2f156d8d34bdd3eac31c196772156d36e017f8cb2255a2c312bd98e367ed363e",
    "film/test.json": "5ba2b79f9791bedbe5fe8a1bf5d7cbf277697743ee426ecd05459d9e28bcf21b",
    "music/train.json": "d5835bb6a61da0067ab2d0dc3ba90059f07cfa781a70206a8266ecafd22641ad",
    "music/dev.json": "ee34a4af167195db43fdcc910f8d125956222517f0572d248a069057493d557f",
    "music/test.json": "46f048c5db9dde45127cf6630b2fa06b685be369b71c5bc2dc3022d3f4bbad65",
    "travel/train.json": "b582a7171f8a7bb6b579bbf8d31a06cebd0966e520c95301a143b1629d20fb2f",
    "travel/dev.json": "8d1f31295888cf61eff398bab8aa042f7fccd04a088bd63c939f0b79625a9093",
    "travel/test.json": "730426b0997b8375c8477c7e658c0ec645fced6ab8d546adda114b21cf30faac",
}
# A source that was downloaded and is not used by the build. The reason stays in the manifest, so the decision
# can be read later. The files on disk are not read here.
NOT_USED_SOURCES = {
    "naturalconv": {
        "dataset": "xywang1/NaturalConv",
        "commit": "adb38574e8014ada1d8404247167582e76b22d05",
        "status": "not used",
        "reason": ("clause 4(b) forbids downloading the dataset from any source other than Tencent, and the official "
                   "download address is no longer available (reported by the coordinator, not re-checked here)"),
        "clause_4b": ("b. Download the Dataset or make the Dataset or any portion of the Dataset available from any "
                      "source other than Tencent"),
        "license_file": "LICENSE",
        "license_file_sha256": "b51724699c7602950328471609ef586995eb7ecb870a93bc45eea79cd1a9946e",
    },
}
DEFAULT_LCCC_SAMPLE_MOD = 4
RULES_VERSION = "6"  # 1: the first build; 2: LCCC repeats; 3: NaturalConv out, KdConv in, final marks on turns; 4: topic list widened; 5: topic list adds leaders, parties, dissidents, territories, killing and sex words; 6: 跳楼 and 当局 added, bare 政治家/政治人物 replaced by 国-compounds so dynastic bios stay

_NETSPEAK = re.compile(r"[哈呵嘿嘻嘤呜]{2,}|2+3{2,}")  # laughter runs, 233 and 2333: web chat, not speech
_REPEAT = re.compile(r"([^.。…])\1{3,}")  # a character four times or more in a row (圈圈圈圈, 啊啊啊啊): web speak;
# dots are left out, a run of them is made one ellipsis by _DOTS
_DOTS = re.compile(r"[.。]{2,}")
_WS = re.compile(r"\s+")
_CLOSING_QUOTES = "”’」』"  # the mark of a sentence goes inside these; a title mark 》 is part of the text
_QUESTION_ENDINGS = ("吗", "么", "呢")


# ---------- readers

def read_lccc(path: str | Path, sample_mod: int = 1) -> Iterator[tuple[str, list[str]]]:
    """(dialogue id, utterances) for each line of an lccc_base jsonl.gz. The id is the first 16 hex digits of the
    sha256 of the raw line; with sample_mod N only the lines whose id is 0 mod N are read (the sample is fixed by
    content, not by order). Each line is a JSON list of utterances."""
    with gzip.open(path, "rb") as f:
        for raw in f:
            digest = hashlib.sha256(raw).hexdigest()
            if int(digest[:8], 16) % sample_mod:
                continue
            yield digest[:16], json.loads(raw.decode("utf-8"))


def read_kdconv(path: str | Path, *, domain: str, split: str) -> Iterator[tuple[str, list[str]]]:
    """(dialogue id, utterances) from one KdConv file: a JSON list of {"name", "messages": [{"message", ...}]}.
    The name is the film, song or place the talk is about and is not text of the dialogue; a message's attrs are
    the knowledge it refers to, not speech. KdConv has no ids: the id is the domain, the split and the index."""
    with open(path, encoding="utf-8") as f:
        dialogues = json.load(f)
    for index, dialogue in enumerate(dialogues):
        yield f"{domain}-{split}-{index:04d}", [message["message"] for message in dialogue["messages"]]


def source_rows(lccc_dir: Path, kdconv_dir: Path, sample_mod: int) -> Iterator[tuple[str, str, list[str]]]:
    """Every dialogue as (source, dialogue id, utterances). KdConv first: its turns keep their place when a turn
    of LCCC repeats one of them (the dedupe keeps the first one it meets)."""
    for name in KDCONV_FILES:
        domain, split = name.split("/")[0], Path(name).stem
        for dialogue_id, utterances in read_kdconv(kdconv_dir / name, domain=domain, split=split):
            yield "kdconv", dialogue_id, utterances
    for name in LCCC_FILES:
        for dialogue_id, utterances in read_lccc(lccc_dir / name, sample_mod=sample_mod):
            yield "lccc", dialogue_id, utterances


# ---------- cleaning

def clean_lccc_turn(raw: str) -> tuple[str | None, str | None]:
    """(text, None) for a usable turn, (None, reason) otherwise. The text has no final mark yet (see
    fill_final_mark)."""
    text = _WS.sub("", raw)
    if not text:
        return None, "empty"
    if _NETSPEAK.search(text):
        return None, "netspeak"
    if _REPEAT.search(text):
        return None, "repeat"
    text = _DOTS.sub("…", text)
    cleaned = clean_sentence(text, min_chars=1, max_chars=MAX_TURN_CHARS)
    if cleaned is None:
        return None, "rule"
    return cleaned, None


def clean_kdconv_turn(raw: str) -> tuple[str | None, str | None]:
    """The pool's sentence rules as they are: digits, Latin letters and symbols are rejected, names and titles
    written in Chinese are kept. The text has no final mark yet (see fill_final_mark)."""
    cleaned = clean_sentence(raw, min_chars=1, max_chars=MAX_TURN_CHARS)
    if cleaned is None:
        return None, "rule"
    return cleaned, None


def fill_final_mark(text: str) -> str:
    """A turn that ends without 。！？ (closing quotes may follow the mark, as in corpus.FINAL_MARK) gets one, put
    before its closing quotes: ？ after 吗 么 呢, otherwise 。. Deterministic: the same text always gets the same
    mark, so the rule can be checked by reading the output."""
    if corpus.FINAL_MARK.search(text):
        return text
    body = text.rstrip(_CLOSING_QUOTES)
    mark = "？" if body.endswith(_QUESTION_ENDINGS) else "。"
    return body + mark + text[len(body):]


# ---------- the overlap guard

def _core(text: str) -> str:
    """Normalized text without punctuation, the way corpus.cross_split_overlaps compares it."""
    return corpus._NOT_CJK.sub("", normalize_key(text))


class GuardIndex:
    """Stats and eval texts, to keep train texts from overlapping them. A text whose core (the text without
    punctuation) has OVERLAP_MIN_CHARS or more characters conflicts when it sits inside a guard text or
    contains one; the same rule corpus.cross_split_overlaps applies inside the pool."""

    def __init__(self, texts: Iterable[str], min_chars: int = OVERLAP_MIN_CHARS) -> None:
        self.min = min_chars
        cores = sorted({c for c in (_core(t) for t in texts) if len(c) >= min_chars})
        self._heads: dict[str, list[str]] = {}  # first min chars -> guard cores starting with them
        self._grams: dict[str, list[str]] = {}  # every min-char run -> guard cores containing it
        for core in cores:
            self._heads.setdefault(core[:min_chars], []).append(core)
            for p in range(len(core) - min_chars + 1):
                self._grams.setdefault(core[p:p + min_chars], []).append(core)
        self.size = len(cores)

    def conflicts(self, text: str) -> bool:
        host = _core(text)
        if len(host) < self.min:
            return False
        # the candidate sits inside a guard text
        for guard in self._grams.get(host[:self.min], ()):
            if host in guard:
                return True
        # a guard text sits inside the candidate
        for p in range(len(host) - self.min + 1):
            for guard in self._heads.get(host[p:p + self.min], ()):
                if host.startswith(guard, p):
                    return True
        return False


# ---------- building

def build_dialogues(
    rows: Iterable[tuple[str, str, list[str]]],
    *,
    guard: GuardIndex,
    existing_keys: set[str],
    excluded: set[str],
    counts: Counter,
) -> Iterator[dict]:
    """rows: (source, dialogue id, utterances). Yields the dialogues that keep at least one usable turn."""
    seen: set[str] = set()
    for source, dialogue_id, utterances in rows:
        counts[f"dialogues_raw:{source}"] += 1
        clean = clean_lccc_turn if source == "lccc" else clean_kdconv_turn
        turns = []
        for raw in utterances:
            counts[f"turns_raw:{source}"] += 1
            text, reason = clean(raw)
            if text is not None:
                flagged = topicfilter.flags(text)
                if flagged:
                    text, reason = None, f"topic:{flagged[0]}"
            if text is not None:
                cleaned_key = normalize_key(text)
                text = fill_final_mark(text)
                if corpus.count_chars(text) > MAX_TURN_CHARS:
                    text, reason = None, "rule"
            if text is not None:
                # the cleaned text and the marked text are both checked: a sentence without its mark is still
                # the same sentence as the evaluation or pool text with it
                keys = {cleaned_key, normalize_key(text)}
                if any(key in excluded for key in keys):
                    text, reason = None, "excluded_eval_text"
                elif any(key in existing_keys or key in seen for key in keys):
                    text, reason = None, "duplicate"
                elif guard.conflicts(text):
                    text, reason = None, "overlap"
                else:
                    seen |= keys
            if text is None:
                counts[f"reason:{source}:{reason}"] += 1
            else:
                counts[f"usable:{source}"] += 1
            turns.append({"text": text, "reason": reason})
        if any(turn["text"] for turn in turns):
            counts[f"dialogues:{source}"] += 1
            yield {"unit": f"{source}:{dialogue_id}", "source": source, "turns": turns}


def write_dialogues(path: str | Path, dialogues: Iterable[dict]) -> int:
    """One line per dialogue: {"source", "turns": [text or null, ...], "unit"}. A null turn is one that was
    dropped; the reasons are counted in the manifest, not written per turn."""
    count = 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for dialogue in dialogues:
            row = {"unit": dialogue["unit"], "source": dialogue["source"],
                   "turns": [turn["text"] for turn in dialogue["turns"]]}
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _check_pins(directory: Path, pins: dict[str, str]) -> None:
    for name, expected in pins.items():
        actual = corpus.file_sha256(directory / name)
        if actual != expected:
            raise SystemExit(f"error: {directory / name} sha256 {actual} != pinned {expected}")


def cmd_build(args) -> int:
    lccc_dir, kdconv_dir = Path(args.lccc_dir), Path(args.kdconv_dir)
    _check_pins(lccc_dir, LCCC_FILES)
    _check_pins(kdconv_dir, KDCONV_FILES)
    if corpus.file_sha256(kdconv_dir / "README.md") != KDCONV_README_SHA256:
        raise SystemExit("error: KdConv README.md does not match the pinned file")
    pool = [json.loads(line) for line in Path(args.pool).read_text(encoding="utf-8").splitlines() if line.strip()]
    guards = [r["text"] for r in pool if r["split"] in ("stats", "eval")]
    existing_keys = {r["key"] for r in pool}
    excluded = corpus.load_seed_tts_exclusions(args.seed_tts_root)
    guard = GuardIndex(guards)

    out = Path(args.out)
    counts: Counter = Counter()
    written = write_dialogues(out / "dialogues.jsonl",
                              build_dialogues(source_rows(lccc_dir, kdconv_dir, args.lccc_sample_mod),
                                              guard=guard, existing_keys=existing_keys,
                                              excluded=excluded, counts=counts))
    manifest = {
        "scope": "train only",
        "rules_version": RULES_VERSION,
        "sources": {
            "lccc": {
                "dataset": "silver/lccc (lccc_base)",
                "commit": LCCC_COMMIT,
                "files": {name: {"sha256": sha} for name, sha in LCCC_FILES.items()},
                "readme_sha256": LCCC_README_SHA256,
                "license": "MIT (dataset card)",
                "sample": {"rule": "sha256 of the raw line; keep when the first 8 hex digits are 0 mod N",
                           "N": args.lccc_sample_mod},
            },
            "kdconv": {
                "dataset": "thu-coai/kdconv (hf-mirror.com)",
                "commit": KDCONV_COMMIT,
                "files": {name: {"sha256": sha} for name, sha in KDCONV_FILES.items()},
                "readme_sha256": KDCONV_README_SHA256,
                "license": "apache-2.0 (dataset card; README front matter)",
                "paper": "arXiv:2004.04100",
            },
        },
        "not_used": NOT_USED_SOURCES,
        "pool": {"path": Path(args.pool).as_posix(), "sha256": corpus.file_sha256(args.pool),
                 "guard_texts": len(guards), "existing_keys": len(existing_keys)},
        "guard_index_cores": guard.size,
        "counts": dict(sorted(counts.items())),
        "dialogues_written": written,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8", newline="\n")
    print(json.dumps({"dialogues_written": written, "counts": dict(sorted(counts.items()))},
                     ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python datagen/dialogues.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="read the pinned dialogue files and write dialogues.jsonl")
    build.add_argument("--lccc-dir", required=True)
    build.add_argument("--kdconv-dir", required=True)
    build.add_argument("--pool", required=True, help="the sentence pool (its stats and eval texts are guards)")
    build.add_argument("--seed-tts-root", required=True)
    build.add_argument("--out", required=True)
    build.add_argument("--lccc-sample-mod", type=int, default=DEFAULT_LCCC_SAMPLE_MOD)
    build.set_defaults(func=cmd_build)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
