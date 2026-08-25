# Echo evaluation harness

Methodology for measuring Echo's transcription **quality** and **speed** in a way
that stays comparable across runs, machines and models.

Nothing here runs automatically. It exists so that GPU validation produces
numbers that can be defended, rather than impressions.

---

## Why this exists

Echo currently has **no measured accuracy figure of any kind** — no WER, no
diarization error rate, no validated real-time factor. Claims like "Echo is
faster" or "Echo is as accurate as Whisper" cannot be made until this harness
has been run at least once.

The first number this produces may well be poor. Having it is the point.

---

## Layout

```
benchmarks/
  audio/        # your recordings — NOT committed
  references/   # ground-truth transcripts, one per recording — NOT committed
  results/      # generated scores and reports — NOT committed
  score.py      # WER scorer (no third-party dependencies)
```

`audio/`, `references/` and `results/` are git-ignored. **Do not commit
recordings or transcripts**: meeting audio is typically confidential, and
third-party datasets usually carry licence terms that forbid redistribution.

---

## Building an evaluation set

Aim for a small set that covers the conditions you actually care about, rather
than a large set of easy audio. Ten well-chosen recordings beat a hundred clean
ones.

| Condition | Why it matters |
|---|---|
| Clean two-speaker | Baseline. If this is bad, nothing else matters. |
| 3+ speakers | Diarization difficulty rises sharply with speaker count. |
| Overlapping speech | Known weak point for both ASR and diarization. |
| Domain vocabulary | Checks whether vocabulary profiles actually help. |
| Accented speech | Real meetings are not uniformly accented. |
| Noisy / far-field | Laptop mics and conference rooms are the normal case. |
| Long recording (45 min+) | Surfaces chunking, drift and memory behaviour. |

Good public starting points (check each licence before use):
LibriSpeech, AMI Meeting Corpus, VoxConverse, Common Voice.

### Reference transcript format

One `.txt` per recording, same basename as the audio:

```
benchmarks/audio/meeting_01.wav
benchmarks/references/meeting_01.txt
```

Write what was actually said, verbatim. Keep punctuation and casing natural —
`score.py` normalises both away before scoring, so they cannot inflate or
depress the word error rate.

For diarization scoring, use a speaker-attributed reference instead:

```
SPEAKER_A  Let's review the proposal.
SPEAKER_B  I agree.
```

Speaker labels need not match Echo's internal IDs — scoring maps them by best
overlap, because diarization labels are arbitrary by nature.

---

## What to measure

### Quality

| Metric | Meaning | How |
|---|---|---|
| **WER** | Word error rate: substitutions + insertions + deletions, over reference length | `score.py` |
| **Diarization accuracy** | Share of words attributed to the correct speaker | Manual or extended scorer — **not yet implemented** |
| **Punctuation / casing** | Readability of the raw transcript | Human rating, 1–5, same rater |
| **Terminology** | Domain terms transcribed correctly | Count hits/misses against a term list |
| **Timestamp accuracy** | Word timing drift against reference | Spot-check; drift grows with recording length |

WER of 0.10 means one word in ten is wrong. Below ~0.15 is usually readable;
below ~0.05 is strong for real meeting audio.

### Speed

Read these from the job's own `processing_report.json` — Echo already records
them per stage, so no separate timing is needed:

| Field | Meaning |
|---|---|
| `rtf` | Processing seconds per second of audio. Lower is better. |
| `x_realtime` | Inverse of `rtf`: "processed 6.1x faster than realtime". |
| `total_s` | Pipeline wall-clock, excluding upload. |
| `upload_s` | Upload only — depends on the network, not the machine. |
| `stages{}` | Per-stage duration and percentage. |

**Always report `rtf`, not raw elapsed time.** Elapsed time is meaningless
without the recording length attached.

---

## Running a comparison fairly

The comparison is only valid if every system sees identical input:

1. Same audio file, unmodified — no re-encoding for one system and not another.
2. Same language setting.
3. Same reference transcript and the same normalisation (use `score.py` for all).
4. Report the model and version for every system, including Echo's ASR model.
5. Run each system at least twice; report the median. First runs include model
   loading, which on short recordings can dominate everything else.

### Warm vs cold runs

Model loading was measured at **51% of total time on a 20-second job** (local
CPU run, models not preloaded). Benchmark with `TE_WARM_MODELS=1` so the models
are already resident, and record cold-start separately — otherwise short
recordings measure loading, not transcription.

---

## Usage

```bash
# Score one transcript against its reference
python benchmarks/score.py \
  --reference benchmarks/references/meeting_01.txt \
  --hypothesis outputs/<job_id>/meeting_01.transcript.txt

# Score a whole directory pair
python benchmarks/score.py \
  --reference-dir benchmarks/references \
  --hypothesis-dir benchmarks/results/echo_run_1
```

Record results in `benchmarks/results/` with the model, machine, date and commit
so a future run can be compared against this one.
