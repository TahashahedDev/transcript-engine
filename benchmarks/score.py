#!/usr/bin/env python3
"""
Word Error Rate scorer for Echo transcripts.

Deliberately dependency-free: benchmarking must not require installing anything
beyond what Echo already needs, or it will not get run. The Levenshtein table
below is the standard WER definition, not an approximation.

    WER = (substitutions + insertions + deletions) / reference_word_count

Normalisation strips casing and punctuation from both sides before scoring, so
a system is never penalised for punctuation style — punctuation quality is
rated separately (see README).
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# Speaker prefixes ("SPEAKER_00", "Sarah:") and markdown headers are transcript
# formatting, not spoken words, so they must not count as errors either way.
_SPEAKER_PREFIX = re.compile(r"^\s*(#+\s*)?[A-Z][\w .'-]{0,30}\s*:\s*", re.MULTILINE)
_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)
_WS = re.compile(r"\s+")


def normalise(text: str) -> list[str]:
    """Lowercase, strip punctuation and speaker labels, split into words."""
    text = unicodedata.normalize("NFKC", text)
    text = _SPEAKER_PREFIX.sub(" ", text)
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip().split()


@dataclass(frozen=True)
class Score:
    reference_words: int
    substitutions: int
    deletions: int
    insertions: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        if self.reference_words == 0:
            return float("nan")
        return self.errors / self.reference_words


def score(reference: str, hypothesis: str) -> Score:
    ref, hyp = normalise(reference), normalise(hypothesis)
    n, m = len(ref), len(hyp)

    # d[i][j] = edit distance between ref[:i] and hyp[:j]; back-pointers are
    # recovered by walking the table, so we can report the error breakdown
    # rather than only the total.
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j - 1], d[i - 1][j], d[i][j - 1])

    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and d[i][j] == d[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + 1:
            subs += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    return Score(reference_words=n, substitutions=subs, deletions=dels, insertions=ins)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _report(name: str, s: Score) -> None:
    print(
        f"{name:<34} WER {s.wer:6.2%}   "
        f"sub {s.substitutions:>5}  del {s.deletions:>5}  ins {s.insertions:>5}  "
        f"ref_words {s.reference_words:>6}"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path)
    p.add_argument("--hypothesis", type=Path)
    p.add_argument("--reference-dir", type=Path)
    p.add_argument("--hypothesis-dir", type=Path)
    a = p.parse_args()

    if a.reference and a.hypothesis:
        s = score(_read(a.reference), _read(a.hypothesis))
        _report(a.reference.stem, s)
        return 0

    if a.reference_dir and a.hypothesis_dir:
        refs = sorted(a.reference_dir.glob("*.txt"))
        if not refs:
            print(f"No .txt references found in {a.reference_dir}", file=sys.stderr)
            return 1
        total_err = total_ref = 0
        missing: list[str] = []
        for ref in refs:
            matches = list(a.hypothesis_dir.glob(f"{ref.stem}*.txt"))
            if not matches:
                missing.append(ref.stem)
                continue
            s = score(_read(ref), _read(matches[0]))
            _report(ref.stem, s)
            total_err += s.errors
            total_ref += s.reference_words
        if total_ref:
            print("-" * 78)
            print(f"{'AGGREGATE':<34} WER {total_err / total_ref:6.2%}   over {total_ref} words")
        for name in missing:
            print(f"  (no hypothesis found for {name})", file=sys.stderr)
        return 0

    # argparse.error() exits, so nothing after this line is reachable.
    p.error("give --reference and --hypothesis, or --reference-dir and --hypothesis-dir")


if __name__ == "__main__":
    raise SystemExit(main())
