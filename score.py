"""
Reference score definition for the audio-to-score alignment prototype.

This mirrors the viola excerpt used in the earlier JS mockup: three sections,
each with a mood tag (derived from key/tempo, not audio) and a tempo marking.
Frequencies use standard equal temperament (A4 = 440 Hz), natural notes only.
"""

import numpy as np

LETTER_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_freq(name: str) -> float:
    letter, octave = name[0], int(name[1:])
    midi = (octave + 1) * 12 + LETTER_SEMITONE[letter]
    return 440.0 * 2 ** ((midi - 69) / 12)


# tempo markings -> quarter-note BPM (nominal / "as written")
TEMPO_BPM = {
    "andante": 72,
    "poco piu mosso": 92,
    "allegro": 132,
}

SECTIONS = [
    {
        "mood": "wistful, slow",
        "tempo": "andante",
        "notes": ["A3", "C4", "E4", "D4", "C4", "B3", "A3", "C4"],
    },
    {
        "mood": "building, warmer",
        "tempo": "poco piu mosso",
        "notes": ["E4", "F4", "G4", "A4", "G4", "F4", "E4", "G4"],
    },
    {
        "mood": "bright, fast",
        "tempo": "allegro",
        "notes": ["G4", "A4", "B4", "C5", "B4", "A4", "G4", "E4", "C4"],
    },
]

# page breaks: page 0 = sections[0:2], page 1 = sections[2:3]  (matches the JS prototype)
PAGE_BREAKS = [2]  # index into SECTIONS where a new page starts


def build_score(quarter_note_duration=True):
    """
    Flattens SECTIONS into a list of note events with nominal onset/offset
    times in seconds, assuming each note is one quarter note at that
    section's tempo. Returns a list of dicts:
        {name, freq, onset, duration, section_idx, page_idx, mood, tempo}
    """
    events = []
    t = 0.0
    page_idx = 0
    section_starts_new_page = set(PAGE_BREAKS)

    for sec_idx, sec in enumerate(SECTIONS):
        if sec_idx in section_starts_new_page:
            page_idx += 1
        beat_dur = 60.0 / TEMPO_BPM[sec["tempo"]]
        for name in sec["notes"]:
            events.append(
                {
                    "name": name,
                    "freq": note_freq(name),
                    "onset": t,
                    "duration": beat_dur,
                    "section_idx": sec_idx,
                    "page_idx": page_idx,
                    "mood": sec["mood"],
                    "tempo": sec["tempo"],
                }
            )
            t += beat_dur
    return events


def page_boundary_times(events):
    """Nominal (as-written) time at which each page break occurs."""
    boundaries = []
    for i in range(1, len(events)):
        if events[i]["page_idx"] != events[i - 1]["page_idx"]:
            boundaries.append(events[i]["onset"])
    return boundaries


if __name__ == "__main__":
    ev = build_score()
    for e in ev:
        print(f"{e['onset']:6.2f}s  {e['name']:>3}  {e['freq']:7.2f} Hz  "
              f"page {e['page_idx']}  ({e['tempo']})")
    print("\nNominal page-turn times (as written):", page_boundary_times(ev))
