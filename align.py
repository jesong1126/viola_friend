"""
Audio-to-score alignment prototype.

Pipeline:
  1. Extract a monophonic pitch (f0) curve from the performance audio using
     librosa.pyin, restricted to the viola's natural range (validates the
     "viola is monophonic, so pitch tracking is the easy case" design choice
     from earlier).
  2. Convert both the reference score and the extracted pitch curve into
     chroma-ish "pitch class" feature vectors sampled at the same hop rate,
     so alignment is robust to octave errors (same forgiving-match idea used
     in the JS prototype).
  3. Run an INCREMENTAL (online-style) DTW: at each new performance frame,
     only extend the alignment path using a local search window around the
     current best position -- this is the same algorithmic shape you'd port
     to an on-device Swift/Kotlin implementation, unlike a full offline DTW
     which needs the whole recording in advance.
  4. From the alignment path, derive: per-note performed onset time, a
     running tempo ratio (performed speed vs written speed), and predicted
     page-turn trigger times with a lead-time buffer.

This is deliberately readable over optimized -- the goal is to validate the
approach before rewriting the inner loop in a compiled language.
"""

import numpy as np
import librosa

from score import build_score, note_freq, page_boundary_times

HOP_LENGTH = 512
SR = 22050
FMIN = note_freq("C3")
FMAX = note_freq("E6")

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def freq_to_pitch_class(freq):
    """Maps a frequency to a 0..11 pitch-class index (12-TET), NaN-safe."""
    if freq is None or np.isnan(freq) or freq <= 0:
        return np.nan
    midi = 69 + 12 * np.log2(freq / 440.0)
    return int(round(midi)) % 12


def extract_pitch_track(audio_path):
    y, sr = librosa.load(audio_path, sr=SR)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=FMIN, fmax=FMAX, sr=sr, hop_length=HOP_LENGTH
    )
    times = librosa.times_like(f0, sr=sr, hop_length=HOP_LENGTH)
    return times, f0, voiced_flag


def build_reference_pitch_class_curve(events, hop_seconds):
    """Samples the written score into a pitch-class curve at the same hop rate."""
    total_dur = events[-1]["onset"] + events[-1]["duration"]
    n_frames = int(np.ceil(total_dur / hop_seconds)) + 1
    ref_pc = np.full(n_frames, np.nan)
    ref_note_idx = np.full(n_frames, -1, dtype=int)
    for i, e in enumerate(events):
        f0 = int(e["onset"] / hop_seconds)
        f1 = int((e["onset"] + e["duration"]) / hop_seconds)
        pc = freq_to_pitch_class(e["freq"])
        ref_pc[f0:f1] = pc
        ref_note_idx[f0:f1] = i
    return ref_pc, ref_note_idx


def pitch_class_dist(a, b):
    """Circular distance between two pitch classes (0..11), NaN-tolerant."""
    if np.isnan(a) or np.isnan(b):
        return 1.0  # neutral-ish cost when either side is unvoiced
    d = abs(a - b) % 12
    return min(d, 12 - d) / 6.0  # normalize to 0..1 (1 = tritone, max distance)


def online_dtw(perf_pc, ref_pc, window=60):
    """
    Sliding-band incremental DTW -- a real DTW recurrence (not a greedy
    nearest-frame search), but restricted each step to a band of reference
    frames around the current alignment column, so cost is never computed
    over the full n_perf x n_ref matrix. This is the same working-set
    constraint a real-time on-device follower has to live with: it can't
    look at the whole future, only a bounded window around "roughly where
    we already think we are."

    Standard DTW recurrence within the band:
        D[i][j] = cost(i,j) + min(D[i-1][j], D[i][j-1], D[i-1][j-1])
    where the three predecessors mean: performer held a note longer than
    written (D[i-1][j]), performer skipped ahead of written notes
    (D[i][j-1]), or normal one-to-one progress (D[i-1][j-1]).

    Returns: aligned_ref_idx[i] = best-matching reference frame for
    performance frame i.
    """
    n_perf = len(perf_pc)
    n_ref = len(ref_pc)
    aligned_ref_idx = np.zeros(n_perf, dtype=int)

    current_pos = 0
    D_prev = {}  # sparse: ref_frame -> cumulative cost, for the previous performance frame
    for i in range(n_perf):
        lo = max(0, current_pos - window // 2)
        hi = min(n_ref, current_pos + window)
        D_cur = {}
        best_j, best_cost = lo, np.inf
        for j in range(lo, hi):
            c = pitch_class_dist(perf_pc[i], ref_pc[j])
            up = D_prev.get(j, np.inf)
            diag = D_prev.get(j - 1, np.inf)
            left = D_cur.get(j - 1, np.inf)
            predecessor = min(up, diag, left)
            if not np.isfinite(predecessor):
                # band edge / bootstrap: no path reaches here yet, so start
                # a fresh path rather than propagating an artificial infinity
                predecessor = 0.0
            D_cur[j] = c + predecessor
            if D_cur[j] < best_cost:
                best_cost = D_cur[j]
                best_j = j
        aligned_ref_idx[i] = best_j
        current_pos = best_j
        D_prev = D_cur
    return aligned_ref_idx


def derive_page_turns(events, aligned_ref_idx, times, ref_note_idx, lead_time=0.6):
    """
    Walks the alignment path to find the PERFORMED time at which the
    follower's confidence crosses into the last note of a page -- i.e. the
    real trigger time -- with a lead_time buffer so the turn animation
    finishes before the note is needed.
    """
    page_of_ref_frame = {}
    for i, idx in enumerate(ref_note_idx):
        if idx >= 0:
            page_of_ref_frame[i] = events[idx]["page_idx"]

    boundaries = []
    last_page = 0
    for i, ref_frame in enumerate(aligned_ref_idx):
        page = page_of_ref_frame.get(ref_frame, last_page)
        if page != last_page:
            trigger_time = max(0.0, times[i] - lead_time)
            boundaries.append(
                {"page_from": last_page, "page_to": page,
                 "detected_at": times[i], "trigger_at": trigger_time}
            )
            last_page = page
    return boundaries


def run(audio_path="/home/claude/performance.wav"):
    events = build_score()
    times, f0, voiced = extract_pitch_track(audio_path)
    hop_seconds = HOP_LENGTH / SR

    perf_pc = np.array([freq_to_pitch_class(f) for f in f0])
    ref_pc, ref_note_idx = build_reference_pitch_class_curve(events, hop_seconds)

    aligned_ref_idx = online_dtw(perf_pc, ref_pc, window=50)

    # per-note performed onset: first performance frame whose aligned ref
    # frame belongs to that note
    perf_onset_by_note = [None] * len(events)
    for i, ref_frame in enumerate(aligned_ref_idx):
        note_i = ref_note_idx[ref_frame] if ref_frame < len(ref_note_idx) else -1
        if note_i >= 0 and perf_onset_by_note[note_i] is None:
            perf_onset_by_note[note_i] = times[i]

    print("note  written   detected(performed)   drift     tracked pitch-class ok?")
    for i, e in enumerate(events):
        det = perf_onset_by_note[i]
        det_str = f"{det:6.2f}" if det is not None else "  --  "
        drift = (det - e["onset"]) if det is not None else float("nan")
        print(f"{e['name']:>4}  {e['onset']:6.2f}    {det_str}              "
              f"{drift:+.2f}s" if det is not None else f"{e['name']:>4}  {e['onset']:6.2f}   (not detected)")

    nominal_boundaries = page_boundary_times(events)
    detected_boundaries = derive_page_turns(events, aligned_ref_idx, times, ref_note_idx)

    print("\npage-turn timing:")
    print(f"  nominal (as written), no lead time: {[f'{b:.2f}s' for b in nominal_boundaries]}")
    for b in detected_boundaries:
        print(f"  page {b['page_from']}->{b['page_to']}: alignment detected boundary at "
              f"{b['detected_at']:.2f}s -> trigger turn at {b['trigger_at']:.2f}s "
              f"(0.6s lead time)")

    return {
        "events": events,
        "times": times,
        "f0": f0,
        "aligned_ref_idx": aligned_ref_idx,
        "ref_note_idx": ref_note_idx,
        "perf_onset_by_note": perf_onset_by_note,
        "detected_boundaries": detected_boundaries,
    }


def plot_result(result, out_path="/home/claude/alignment_plot.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = result["events"]
    times = result["times"]
    f0 = result["f0"]
    boundaries = result["detected_boundaries"]

    fig, ax = plt.subplots(figsize=(11, 4.5))

    # written score as step function (what the score "expects" at each written time)
    written_t, written_f = [], []
    for e in events:
        written_t += [e["onset"], e["onset"] + e["duration"]]
        written_f += [e["freq"], e["freq"]]
    ax.step(written_t, written_f, where="post", color="#888", lw=1.2,
             label="written score (nominal tempo)", alpha=0.8)

    # detected performed pitch curve
    ax.plot(times, f0, color="#c46a4f", lw=1.3, label="detected pitch (pyin)")

    # per-note detected onsets
    perf_onsets = result["perf_onset_by_note"]
    for e, t in zip(events, perf_onsets):
        if t is not None:
            ax.axvline(t, color="#c9a227", lw=0.5, alpha=0.35)

    for b in boundaries:
        ax.axvline(b["detected_at"], color="#2b6e55", lw=1.6, linestyle="--",
                    label="detected page boundary" if b is boundaries[0] else None)
        ax.axvline(b["trigger_at"], color="#2b6e55", lw=1.6, linestyle=":",
                    label="page-turn trigger (0.6s lead)" if b is boundaries[0] else None)

    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title("Audio-to-score alignment: written score vs. a drifting performance")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    result = run()
    plot_result(result)
