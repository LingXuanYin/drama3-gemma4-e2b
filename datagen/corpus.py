#!/usr/bin/env python3
"""Sentence pool for the request builder: clean, bucket by length, split by content hash.

    python datagen/corpus.py --cv-dir <clone>/server/data/zh-CN --cv-repo <clone> \
        --wiki-parquet D:/drama3_data/datagen/corpus/wikipedia-zh/train-00002-of-00006.parquet \
        --wiki-sha256 ec8f6c0d... --wiki-hf-commit b04c8d1ceb2f5cd4588862100d08de323dccfbaa \
        --seed-tts-root D:/drama3_data/eval/seed-tts-eval \
        --out D:/drama3_data/datagen/corpus

Sources:
  common-voice  zh-CN sentence lists from the Common Voice repo (cn.txt, sentence-collector.txt);
                the repo documents them as CC0 (docs/submitting-bulk-sentences.md). Kept: 4..60 chars.
  wikipedia     Chinese Wikipedia paragraphs (wikimedia/wikipedia 20231101.zh, CC BY-SA 4.0), one
                shard. Kept: 61..160 chars (the long bucket; the teacher does not chunk long text).
                Its sentences must end with a sentence-final mark (no headings, no template blanks).
Every kept text is Chinese characters and Chinese punctuation only (see FOREIGN_CHAR).
Excluded before splitting: every text of the Seed-TTS-eval zh lists (meta.lst = test-zh,
hardcase.lst = test-hard, non_para_reconstruct_meta.lst), matched on the normalized key.
Across splits: a text of 8 or more characters that sits inside a text of another split is dropped
(cross_split_overlaps), so no split contains another split's text.

Outputs under --out: pool.jsonl (one sentence per line, sorted by key) and manifest.json (sources
with their pins, licenses, counts per source/bucket/split).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import zhconv

SHORT_MAX = 20
MID_MAX = 60
LONG_MAX = 160
CV_MIN, CV_MAX = 4, MID_MAX
WIKI_MIN, WIKI_MAX = MID_MAX + 1, LONG_MAX
BUCKETS = ("le20", "21-60", "gt60")
SPLITS = ("eval", "stats", "train")
DEFAULT_SHARES = {"eval": 0.2, "stats": 0.3, "train": 0.5}
CV_SOURCE = "common-voice"
WIKI_SOURCE = "wikipedia"
CV_FILES = ("cn.txt", "sentence-collector.txt")
SEED_TTS_LISTS = ("meta.lst", "hardcase.lst", "non_para_reconstruct_meta.lst")
OVERLAP_MIN_CHARS = 8  # shorter texts are common phrases; they are not checked for overlap

_WS = re.compile(r"\s+")
_TAG = re.compile(r"<\|[^|]*\|>|\[[^\]]*\]")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_NOT_CJK = re.compile(r"[^\u3400-\u4dbf\u4e00-\u9fff]")
# The pool holds Chinese text only: CJK ideographs, the zero numeral 〇 and the punctuation below.
# Every other character is foreign (kana, hangul, Greek, Cyrillic, Latin, digits, symbols, ASCII
# punctuation, spaces, zero-width and control characters, private use). A rewrite may also use the
# characters its source uses (datagen/rewrite.py).
_ZH_PUNCT = "，。、；：？！“”‘’《》「」『』…—·"
FOREIGN_CHAR = re.compile(r"[^\u3400-\u4dbf\u4e00-\u9fff\u3007" + re.escape(_ZH_PUNCT) + "]")
# keyboard punctuation is written as the Chinese mark it stands for; the rest of the ASCII set is foreign
_CHINESE_PUNCT = str.maketrans({",": "，", ".": "。", "?": "？", "!": "！", ":": "：", ";": "；"})
# a Wikipedia sentence ends with a sentence-final mark, optionally followed by closing quotes
FINAL_MARK = re.compile(r"[。！？][”’」』》]*$")
_REPEATED_PUNCT = re.compile(r"([，。！？、；：])\1")
# template blanks: a pair of quotation or title marks with nothing between, a separator next to a stop
# ("：。", "，。") or to another separator ("、，"), a 由 left before a separator or stop with the name gone
# ("是由、及所"; ordinary words that end in 由 are excluded by the character before it: 自由 理由 缘由
# 以…为由 路由 源由 之由 所由 无由 ...; names such as 真由 are excluded too, which is a known loss), and
# a verb whose subject was a link that is gone ("由执导，" "由担任" "由主演")
_EMPTY_PAIR = re.compile(r"《》|“”|‘’|「」|『』")
_BLANK_TRACE = re.compile(
    r"[，、；：][。！？]|[。！？][，、；：]|[，、；：]{2}"
    r"|(?<![自理缘事来任藉借经原根因案起情为路源之所无])由[，、；：。！？]"
    r"|由(?:执导|担任|主演|出演|饰演)"
)
# a value the template had and the dump lost: a 为 or a 于 with nothing after it, at a stop or a comma. The
# words that end in these and are complete are kept: 行为 认为 作为 妄为 胡作非为 所作所为 为所欲为 无所不为
# 尽力而为 (the character before 为 is one of 行 认 作 妄 非 而 所 无 有 不 欲), 单于 (a title), 淳于 (a surname
# and a place), 在于， 终于， (a clause follows). A 由其所属的 with its noun gone (负责 straight after it) and
# 于处 before 进行 are the same loss.
_STRIPPED_VALUE = re.compile(
    r"(?<![行认作妄非而所无有不欲])为[。！？，、；：]"
    r"|(?<![单在终淳])于[。！？，、；：]"
    r"|由其所属的(?=[负，。、；：！？])"
    r"|于处(?=进行|[，。、；：！？])"
    r"|(?:数量|人口)为人[。！？，、；：]"  # 人口数量为人。: the count is gone and 为人 is left (5,029 pool records at build10)
)
_DANGLING = "，、；："  # a sentence that ends on one of these is cut off mid-clause
# a sentence cannot start with a closing or separating mark: that is the tail of the sentence before
_LEADING_STRAY = frozenset("，、。；：！？”’」』》—…·")
_PAIRED_MARKS = (("“", "”"), ("‘", "’"), ("《", "》"), ("「", "」"), ("『", "』"))


def normalize_key(text: str) -> str:
    """Content key: NFKC, no whitespace, lower case. Used for dedupe, exclusion and the split hash."""
    return _WS.sub("", unicodedata.normalize("NFKC", text)).lower()


def count_chars(text: str) -> int:
    """Length used for buckets: characters without whitespace and without point tags."""
    return len(_WS.sub("", _TAG.sub("", text)))


def bucket_of(text: str) -> str | None:
    n = count_chars(text)
    if n <= SHORT_MAX:
        return "le20"
    if n <= MID_MAX:
        return "21-60"
    if n <= LONG_MAX:
        return "gt60"
    return None


def split_of(text: str, shares: dict[str, float] = DEFAULT_SHARES) -> str:
    """Fixed split by the hash of the normalized sentence: the same text always lands in one split."""
    digest = hashlib.sha256(normalize_key(text).encode("utf-8")).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    edge = 0.0
    for name in SPLITS:
        edge += shares[name]
        if u < edge:
            return name
    return SPLITS[-1]


def clean_sentence(raw: str, *, min_chars: int = CV_MIN, max_chars: int = CV_MAX,
                   final_mark: bool = False) -> str | None:
    """Return the cleaned sentence, or None when it is not fit to be read aloud.

    Simplified Chinese (zhconv) made of Chinese characters and Chinese punctuation only; no link,
    formula, markup, bracketed aside, list residue, control or private-use character, repeated
    punctuation, template blank (an empty quotation or title mark, a separator beside a stop), a stray
    leading mark, a dangling comma, or an unbalanced quote or title mark. final_mark asks for a
    sentence-final mark at the end (Wikipedia text). Length between min_chars and max_chars.
    """
    text = raw.replace("\r", "").strip()
    if not text or "\n" in text:
        return None
    if not min_chars - 2 <= count_chars(text) <= max_chars + 2:
        return None  # cheap pre-check before zhconv; the exact length test runs after conversion
    text = zhconv.convert(text, "zh-hans").translate(_CHINESE_PUNCT)
    if FOREIGN_CHAR.search(text) or _REPEATED_PUNCT.search(text):
        return None
    if _EMPTY_PAIR.search(text) or _BLANK_TRACE.search(text) or _STRIPPED_VALUE.search(text):
        return None
    cjk = len(_CJK.findall(text))
    if cjk < 4 or cjk / len(text) < 0.6:
        return None
    if text[-1] in _DANGLING or text[0] in _LEADING_STRAY:
        return None
    if any(text.count(open_) != text.count(close) for open_, close in _PAIRED_MARKS):
        return None  # a quote or title mark opened in the sentence before, or closed in the one after
    if final_mark and not FINAL_MARK.search(text):
        return None
    n = count_chars(text)
    if n < min_chars or n > max_chars:
        return None
    return text


def read_text_lines(path: str | Path) -> list[str]:
    """Lines of a UTF-8 text file (BOM and CRLF tolerated), empty lines dropped."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return [line for line in text.splitlines() if line.strip()]


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_wiki_paragraphs(path: str | Path, batch_size: int = 2048) -> Iterator[str]:
    """Paragraphs (non-empty lines) of the `text` column of a wikimedia/wikipedia parquet shard."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    # one reader thread: this machine's CPU limit for the job is 8 threads, and pyarrow's default pool
    # would use every core. Batch order does not depend on the thread count.
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["text"], use_threads=False):
        for value in batch.column(0).to_pylist():
            if not value:
                continue
            for paragraph in value.split("\n"):
                if paragraph.strip():
                    yield paragraph.strip()


def load_seed_tts_exclusions(seed_tts_root: str | Path) -> set[str]:
    """Normalized infer texts of every Seed-TTS-eval zh list. Missing list -> error (fail closed)."""
    zh = Path(seed_tts_root) / "zh"
    keys: set[str] = set()
    for name in SEED_TTS_LISTS:
        path = zh / name
        if not path.is_file():
            raise FileNotFoundError(f"Seed-TTS-eval list missing, cannot build exclusions: {path}")
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = [f.strip() for f in line.split("|")]
            if len(fields) < 4:
                raise ValueError(f"{path}: expected at least 4 '|' fields, got {len(fields)}")
            keys.add(normalize_key(fields[3]))
    return keys


@dataclass
class Pool:
    records: list[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)


_SENTENCE_END = re.compile(r"(?<=[。！？!?])")


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph after each sentence-final mark. Pieces keep their final mark."""
    return [p.strip() for p in _SENTENCE_END.split(paragraph) if p.strip()]


def cross_split_overlaps(records: Sequence[dict], min_chars: int = OVERLAP_MIN_CHARS) -> set[int]:
    """Indexes of the records to drop: a text (without punctuation, min_chars or more characters) that
    sits word for word inside a text of another split. Afterwards no split contains another split's text.

    Each text is found through its first min_chars characters, so the scan is linear in the size of
    the pool (no pairwise comparison)."""
    cores = [_NOT_CJK.sub("", r["key"]) for r in records]
    by_head: dict[str, list[int]] = {}
    for i, core in enumerate(cores):
        if len(core) >= min_chars:
            by_head.setdefault(core[:min_chars], []).append(i)
    dropped: set[int] = set()
    for j, host in enumerate(cores):
        split = records[j]["split"]
        for p in range(len(host) - min_chars + 1):
            for i in by_head.get(host[p:p + min_chars], ()):
                if i not in dropped and records[i]["split"] != split and host.startswith(cores[i], p):
                    dropped.add(i)
    return dropped


def build_pool(
    *,
    cv_lines: Iterable[str],
    wiki_paragraphs: Iterable[str],
    excluded: set[str],
    shares: dict[str, float] = DEFAULT_SHARES,
) -> Pool:
    """Records for the request builder.

    Common Voice lines are records of their own (kind line, 4..60 chars).
    A Wikipedia paragraph gives one long record (kind paragraph, 61..160 chars) and one record per
    sentence of 4..60 chars (kind sentence). All of them share the paragraph's unit, so a builder
    that uses one unit at most once never puts two pieces of one paragraph into the same run.
    Every record of a unit lands in the same split, because the split hashes the unit. Texts that sit
    inside a text of another split are dropped afterwards (cross_split_overlaps).
    """
    pool = Pool()
    seen: set[str] = set()

    def offer(*, source: str, kind: str, unit: str, text: str) -> None:
        key = normalize_key(text)
        if key in excluded:
            pool.counts["excluded_eval_text"] += 1
            return
        if key in seen:
            pool.counts["duplicate"] += 1
            return
        seen.add(key)
        pool.records.append(
            {
                "key": key,
                "text": text,
                "source": source,
                "kind": kind,
                "unit": unit,
                "bucket": bucket_of(text),
                "split": split_of(unit, shares),
            }
        )

    for raw in cv_lines:
        pool.counts["raw_common-voice"] += 1
        text = clean_sentence(raw, min_chars=CV_MIN, max_chars=CV_MAX)
        if text is None:
            pool.counts["rejected_common-voice"] += 1
            continue
        offer(source=CV_SOURCE, kind="line", unit=normalize_key(text), text=text)

    for raw in wiki_paragraphs:
        pool.counts["raw_wikipedia"] += 1
        unit = normalize_key(raw)
        paragraph = clean_sentence(raw, min_chars=WIKI_MIN, max_chars=WIKI_MAX, final_mark=True)
        if paragraph is None:
            pool.counts["rejected_wikipedia"] += 1
        else:
            offer(source=WIKI_SOURCE, kind="paragraph", unit=unit, text=paragraph)
        for piece in split_sentences(raw):
            sentence = clean_sentence(piece, min_chars=CV_MIN, max_chars=CV_MAX, final_mark=True)
            if sentence is None:
                pool.counts["rejected_wikipedia_sentence"] += 1
                continue
            offer(source=WIKI_SOURCE, kind="sentence", unit=unit, text=sentence)

    pool.records.sort(key=lambda r: r["key"])
    dropped = cross_split_overlaps(pool.records)
    for i in dropped:
        pool.counts[f"dropped_overlap_{pool.records[i]['source']}_{pool.records[i]['kind']}"] += 1
    pool.records = [r for i, r in enumerate(pool.records) if i not in dropped]
    for record in pool.records:
        pool.counts[f"kept_{record['source']}_{record['kind']}"] += 1
        pool.counts[f"{record['split']}_{record['bucket']}"] += 1
    return pool


def write_pool(path: str | Path, pool: Pool) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in pool.records]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(line + "\n" for line in lines))


def write_manifest(path: str | Path, pool: Pool, *, sources: dict, shares: dict[str, float]) -> None:
    doc = {
        "shares": shares,
        "sources": sources,
        "counts": dict(sorted(pool.counts.items())),
        "pool_size": len(pool.records),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _git_blob(repo: Path, rel: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", f"HEAD:{rel}"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _git_head(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def parse_shares(text: str) -> dict[str, float]:
    shares = {}
    for part in text.split(","):
        name, _, value = part.partition("=")
        if name not in SPLITS:
            raise argparse.ArgumentTypeError(f"unknown split {name!r}; use {SPLITS}")
        shares[name] = float(value)
    if set(shares) != set(SPLITS) or abs(sum(shares.values()) - 1.0) > 1e-9:
        raise argparse.ArgumentTypeError("need eval=, stats=, train= shares that sum to 1")
    return shares


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python datagen/corpus.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--cv-dir", type=Path, required=True, help="server/data/zh-CN of the Common Voice clone")
    p.add_argument("--cv-repo", type=Path, default=None, help="the clone itself (records commit and blob ids)")
    p.add_argument("--wiki-parquet", type=Path, required=True)
    p.add_argument("--wiki-sha256", default=None, help="expected sha256 of the shard; mismatch -> error")
    p.add_argument("--wiki-hf-commit", default=None,
                   help="the Hugging Face dataset commit the shard was read at (recorded in the manifest)")
    p.add_argument("--seed-tts-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shares", type=parse_shares, default=DEFAULT_SHARES,
                   help="default eval=0.2,stats=0.3,train=0.5")
    args = p.parse_args(argv)

    wiki_sha = file_sha256(args.wiki_parquet)
    if args.wiki_sha256 and wiki_sha != args.wiki_sha256:
        print(f"error: wiki shard sha256 {wiki_sha} != pinned {args.wiki_sha256}", file=sys.stderr)
        return 2

    cv_lines: list[str] = []
    cv_files: dict[str, dict] = {}
    for name in CV_FILES:
        path = args.cv_dir / name
        cv_lines.extend(read_text_lines(path))
        rel = f"server/data/zh-CN/{name}"
        cv_files[name] = {
            "sha256": file_sha256(path),
            "git_blob": _git_blob(args.cv_repo, rel) if args.cv_repo else None,
        }
    excluded = load_seed_tts_exclusions(args.seed_tts_root)
    wiki = iter_wiki_paragraphs(args.wiki_parquet)
    pool = build_pool(cv_lines=cv_lines, wiki_paragraphs=wiki, excluded=excluded, shares=args.shares)

    sources = {
        "common-voice": {
            "repo": "https://github.com/common-voice/common-voice",
            "commit": _git_head(args.cv_repo) if args.cv_repo else None,
            "files": cv_files,
            "license": "CC0 (sentence submissions must be CC0, docs/submitting-bulk-sentences.md)",
        },
        "wikipedia": {
            "dataset": "wikimedia/wikipedia",
            "config": "20231101.zh",
            "file": args.wiki_parquet.name,
            "sha256": wiki_sha,
            "hf_commit": args.wiki_hf_commit,
            "license": "CC BY-SA 4.0",
        },
        "excluded_seed_tts_lists": list(SEED_TTS_LISTS),
    }
    write_pool(args.out / "pool.jsonl", pool)
    write_manifest(args.out / "manifest.json", pool, sources=sources, shares=args.shares)
    print(json.dumps(dict(sorted(pool.counts.items())), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
