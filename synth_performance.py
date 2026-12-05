"""
Generates a synthetic "performance" WAV of the reference score, deliberately
NOT played at the nominal tempo -- this is the whole point of the prototype:
prove alignment tracks a real player's tempo fluctuations, not a metronome.

Tempo drift model applied on top of the nominal score:
  - section 0 (andante):        performer drags, ends ~18% slower than written
  - section 1 (poco piu mosso): performer rushes back up, slightly ahead
  - section 2 (allegro):        performer is under tempo (common: allegro is hard)

Each note is synthesized as a bowed-string-ish tone: fundamental + a few
harmonics with slow amplitude envelope, plus light vibrato and a touch of
noise to stand in for bow noise. Not aiming for realism, just enough
spectral content that pyin has something real to track.
"""

import numpy as np
import soundfile as sf
from score import build_score, note_freq

SR = 22050


def tempo_scale_for_note(i, section_idx):
    """Returns a per-note duration multiplier simulating a real player's drift."""
    if section_idx == 0:
        # linear drift from 1.0x to 1.18x (dragging) across the 8 notes
        return 1.0 + 0.18 * (i / 7.0)
    elif section_idx == 1:
        # slightly rushed, settling
        return 0.93
    else:
        # allegro section played a bit under tempo (harder passage)
        return 1.12


def synth_note(freq, duration, sr=SR):
    # NOTE: an earlier version multiplied vibrato into each harmonic's phase
    # term directly (sin(2*pi*k*freq*vibrato(t)*t)) -- combined with 4
    # harmonics this created audible beating that confused pyin's pitch
    # tracker into oscillating between nearby frequencies every ~0.3s. Real
    # vibrato needs phase integration, not a naive multiply; simplest fix
    # for this prototype is to drop vibrato entirely, since it isn't needed
    # to validate the alignment algorithm.
    n = int(duration * sr)
    t = np.arange(n) / sr
    # a few harmonics roughly shaped like a bowed string
    sig = (
        1.00 * np.sin(2 * np.pi * freq * t)
        + 0.35 * np.sin(2 * np.pi * 2 * freq * t)
        + 0.15 * np.sin(2 * np.pi * 3 * freq * t)
        + 0.06 * np.sin(2 * np.pi * 4 * freq * t)
    )
    # slow attack/release envelope (bow-like, not plucked)
    env = np.ones(n)
    attack = int(0.08 * n)
    release = int(0.12 * n)
    env[:attack] = np.linspace(0, 1, attack)
    env[-release:] = np.linspace(1, 0, release)
    sig = sig * env
    sig += np.random.normal(0, 0.008, n)  # bow/breath noise
    return sig


def build_performance():
    events = build_score()
    audio = []
    perf_onsets = []  # actual (performed) onset time of each note, seconds
    t = 0.0
    for i, e in enumerate(events):
        idx_in_section = None
        # find position within its section for the drift model
        section_events = [ev for ev in events if ev["section_idx"] == e["section_idx"]]
        idx_in_section = section_events.index(e)
        scale = tempo_scale_for_note(idx_in_section, e["section_idx"])
        dur = e["duration"] * scale
        perf_onsets.append(t)
        audio.append(synth_note(e["freq"], dur))
        t += dur
    audio = np.concatenate(audio)
    audio = audio / np.max(np.abs(audio)) * 0.9
    return audio, perf_onsets, events


if __name__ == "__main__":
    audio, perf_onsets, events = build_performance()
    sf.write("/home/claude/performance.wav", audio, SR)
    print(f"Wrote performance.wav, {len(audio)/SR:.2f}s")
    print("\nAs-written vs actually-performed onset (sec):")
    for e, p in zip(events, perf_onsets):
        drift = p - e["onset"]
        print(f"  {e['name']:>3}  written={e['onset']:6.2f}  performed={p:6.2f}  "
              f"drift={drift:+.2f}s")
