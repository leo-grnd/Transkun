"""
Score saved transcriptions against known notes.

    python tools/score.py                     # the reference
    python tools/score.py local/current       # the last run of compare_reference.py

Each audio file of the scored folder needs a MIDI file with the same name. The
shipped model does not extend notes with the pedal, so the known notes are not
extended either. "too short" is the share of the notes that last less than half of
their real length, and "too long" of those that last more than twice this length.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

import common

sys.path.insert(0, str(common.ROOT))

COLUMNS = [("note", "onset"),
           ("note+offset", "+offset"),
           ("note+velocity+offset", "+off+vel"),
           ("pedal64", "pedal"),
           ("pedal64+offset", "pedal+off")]


def scoreEvents(events, midiPath, begin=-float("inf"), end=float("inf")):
    """ only the events that start between begin and end are compared """
    from transkun.Data import Note, parseMIDIFile
    from transkun.Evaluation import compareTranscription

    truth = [n for n in parseMIDIFile(str(midiPath), extendSustainPedal=False) if begin <= n.start < end]
    # copied, because the evaluation may modify the notes
    estimated = [Note(*e) for e in events if begin <= e[0] < end]
    return compareTranscription(estimated, truth, splitPedal=True, computeDeviations=True)


def lengthErrors(events, midiPath):
    """
    returns the notes that last less than half of the real length, and those that last more than twice this length,
    in % of the notes found at the right time. Differences under 80 ms are not counted.
    """
    import mir_eval
    from transkun.Data import parseMIDIFile

    truth = [(n.start, n.end, n.pitch) for n in parseMIDIFile(str(midiPath), extendSustainPedal=False) if n.pitch > 0]
    found = [tuple(e[:3]) for e in events if e[2] > 0]
    onsets, foundOnsets = [np.array([n[0] for n in notes]) for notes in (truth, found)]
    hertz, foundHertz = [mir_eval.util.midi_to_hz(np.array([n[2] for n in notes])) for notes in (truth, found)]
    # only their beginnings are compared
    matched = mir_eval.transcription.match_notes(np.stack([onsets, onsets+1], 1), hertz,
                                                 np.stack([foundOnsets, foundOnsets+1], 1), foundHertz, offset_ratio=None)
    real, length = [np.array([notes[pair[i]][1]-notes[pair[i]][0] for pair in matched]) for i, notes in enumerate((truth, found))]
    return [100*np.mean((a > 2*b) & (a-b > 0.08)) for a, b in ((real, length), (length, real))]


def f1(metrics, key):
    return metrics[key][2]*100 if key in metrics else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="?", default=common.LOCAL/"reference", type=Path)
    parser.add_argument("--scored", default=common.LOCAL/"scored", type=Path, help="folder of audio and MIDI pairs")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    print("{:34s}".format("F1 (%)") + "".join("{:>11s}".format(title) for _, title in COLUMNS)
          + "{:>11s}{:>11s}   median onset error".format("too short", "too long"))
    rows = []
    for audio in common.findAudio([args.scored]):
        saved = args.results/"full"/(audio.stem+".json")
        if not saved.exists():
            print("{:34s} not transcribed yet".format(audio.stem))
            continue
        metrics = scoreEvents(common.load(saved)["events"], audio.with_suffix(".mid"))
        row = [f1(metrics, key) for key, _ in COLUMNS]+lengthErrors(common.load(saved)["events"], audio.with_suffix(".mid"))
        rows.append(row)
        error = np.median([d[1] for d in metrics["deviations"]])*1000
        print("{:34s}".format(audio.stem) + "".join("{:11.2f}".format(v) for v in row) + "   {:+.1f} ms".format(error))

    if rows:
        print("{:34s}".format("mean") + "".join("{:11.2f}".format(v) for v in np.nanmean(rows, axis=0)))


if __name__ == "__main__":
    main()
