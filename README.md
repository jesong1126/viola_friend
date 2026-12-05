# Viola Friend

A research and prototyping project exploring a smart music stand for viola players. It combines audio-to-score alignment, automated page turning, and a user-study data analysis pipeline.

---

## Project Structure

```
viola_friend/
├── score.py                        # Reference score definition
├── synth_performance.py            # Synthetic performance audio generator
├── align.py                        # Audio-to-score alignment (online DTW)
├── performance.wav                 # Generated sample performance audio
├── alignment_plot.png              # Alignment path visualisation
├── viola-smart-stand-prototype.html  # Interactive UI prototype (browser)
│
├── analysis_data/
│   ├── violy_10.csv                # Real user-study ratings (n = 10)
│   ├── violy_simulated_30.csv      # Simulated ratings (n = 30, same distribution)
│   ├── analysis_violy_10.py        # Full analysis script
│   ├── violy_10_analysis.png       # Output charts
│   └── violy_analysis.py           # (reserved)
│
└── music_note_pdf/
    ├── Suzuki Viola School Vol. 1 (revised)
    ├── Suzuki Viola School Vol. 2
    ├── Suzuki Violin School Vol. 4
    └── Suzuki Violin School Vol. 5
```

---

## Components

### `score.py`
Defines the reference score as a flat list of note events. Each event carries pitch, frequency (A4 = 440 Hz, equal temperament), onset time, duration, section index, page index, mood tag, and tempo marking. Three sections are defined — Andante, Poco Più Mosso, Allegro — with a page break after section 1.

### `synth_performance.py`
Generates a synthetic `.wav` performance of the reference score with deliberate tempo drift per section (dragging in Andante, slightly rushed in Poco Più Mosso, under-tempo in Allegro). Each note is synthesized with four harmonics, a bow-like envelope, and light noise. The output is used to test the alignment pipeline against realistic timing variation.

### `align.py`
Audio-to-score alignment pipeline:
1. Extracts a monophonic pitch (f0) curve from audio using `librosa.pyin`, restricted to the viola's natural range (C3–E6).
2. Converts both the score and pitch curve into pitch-class feature vectors at a shared hop rate.
3. Runs an incremental (online) DTW — the alignment path extends frame by frame using a local search window, mirroring what a real-time on-device implementation would do.
4. Derives per-note performed onset times, running tempo ratio, and predicted page-turn trigger times with a lead-time buffer.

### `viola-smart-stand-prototype.html`
An interactive browser prototype of the smart stand UI. Displays scrolling sheet music with note highlighting, a tempo gauge, page-turn animation, and playback controls. Open directly in any modern browser — no server required.

---

## User Study Analysis

### Data
| File | Description |
|---|---|
| `violy_10.csv` | Ratings from 10 participants across 5 UI categories |
| `violy_simulated_30.csv` | Simulated ratings for 30 participants, matched to the real data's distributions |

**Categories rated (1–5 Likert scale):** Standard · Digital · Contrast · Layout · Color

### `analysis_violy_10.py`
A self-contained analysis script that also serves as a Python concepts reference. Sections:

| Section | What it does |
|---|---|
| Descriptive statistics | Mean, median, std dev, min, max per category |
| Per-participant averages | Individual scores with qualitative label (Poor / Fair / Good / Excellent) |
| Friedman test | Non-parametric repeated-measures test across all 5 categories |
| Post-hoc Wilcoxon | Pairwise signed-rank tests with Bonferroni correction |
| Spearman correlation | Inter-category rank correlation matrix |
| Charts | 6-panel figure: bar chart, box plots, heatmap, participant averages, p-value heatmap, significant-pair differences |

**Key findings from real data (n = 10):**
- Layout was the lowest-rated category (mean 1.60) with near-unanimous low scores.
- Color was the highest-rated (mean 3.40) but also the most polarising (σ = 1.43).
- Friedman test: χ² = 14.42, p = 0.006 — differences across categories are statistically significant.
- All pairs involving Layout show raw p < 0.05, though none clear the Bonferroni threshold (p < 0.005) at n = 10.

**Python concepts demonstrated in the script:**

| Concept | Where |
|---|---|
| Variables | `FILE_PATH`, `ALPHA`, `SCALE_MIN`, `neutral` |
| Data Types | `str`, `int`, `float`, `bool`, `list`, `dict` — labeled and printed |
| Lists | `categories`, `palette`, `avg_list`, list comprehensions |
| Loops | `for` over categories, participants, post-hoc pairs, nested heatmap loops |
| Functions | `section_header()`, `descriptive_stats()`, `friedman_test()`, `posthoc_wilcoxon()`, `rating_label()` |
| Lambda Functions | `bar_color`, `fmt_sig`, `round2` |
| Printing | `print()` with f-strings throughout |
| Libraries | `pandas`, `numpy`, `matplotlib`, `scipy.stats`, `itertools` |
| DataFrames | Load, slice, add columns, sort, display |
| Methods | `.mean()`, `.std()`, `.apply()`, `.corr()`, `.sort_values()`, `.idxmax()` |

---

## Setup

**Requirements:** Python 3.9+

```bash
pip install pandas numpy matplotlib scipy librosa soundfile
```

**Run the analysis:**
```bash
cd analysis_data
python3 analysis_violy_10.py
```
Output: `violy_10_analysis.png`

**Generate the synthetic performance:**
```bash
python3 synth_performance.py
```
Output: `performance.wav`

**Run the alignment:**
```bash
python3 align.py
```
Output: `alignment_plot.png`

**Open the UI prototype:**
```bash
open viola-smart-stand-prototype.html
```

---

## References

- Suzuki Viola School, Volumes 1–2 (Shinichi Suzuki)
- Suzuki Violin School, Volumes 4–5 (Shinichi Suzuki)
