"""
Notes that are probably longer than they have been found.

With the sustain pedal, or behind other instruments, the moment when a key is released is hard to hear, and some notes
are found much too short. The model knows when it hesitates: it gives a score to every possible end of a note.
"""
import bisect

import torch

# a note is doubtful when it has at least this chance of lasting twice as long as it has been found
DOUBT = 0.2

# the ends that are considered go up to this number of frames after the beginning, 6 s
MAX_FRAMES = 260

# a corrected note stops before the next note played near it: at this share of the time between them
MAX_SHARE = 0.8

# what "near" means, in semitones, and the notes of a chord, in seconds
NEAR = 12
CHORD = 0.03


@torch.no_grad()
def findMissingFrames(track, getScores, lastFrameIdx):
    """
    How many frames are probably missing at the end of each interval. 0 when its end is not doubtful.

    track -- the intervals of a pitch in order, as a list of (begin, end) in frames
    getScores -- a function of (begin, last) that gives the scores of the intervals [begin, begin+1] ... [begin, last]

    The beginning is known, and the interval ends before the next one of the same pitch, so the softmax of the scores
    is the probability of each end. The end given instead of a doubtful one is the median: it is as likely to
    be too late as too early.
    """
    result = []
    for i, (begin, end) in enumerate(track):
        length = end-begin
        limit = track[i+1][0] if i+1 < len(track) else lastFrameIdx
        limit = min(max(limit, end), begin+MAX_FRAMES)

        # not long enough before the limit to be twice as long. The intervals of a single frame have another score
        if length == 0 or limit < begin+2*length:
            result.append(0)
            continue

        p = torch.softmax(getScores(begin, limit).double(), dim = 0).cumsum(0)
        if 1-p[2*length-2] < DOUBT:
            result.append(0)
            continue

        median = int((p < 0.5).sum())+1
        result.append(max(median-length, 0))

    return result


def lengthenDoubtfulNotes(notes):
    """
    Give their likely end to the notes that have one, but not after the next note played near them.
    The notes given are modified.
    """
    ordered = sorted((n for n in notes if n.pitch > 0), key = lambda n: n.start)
    starts = [n.start for n in ordered]

    for n in ordered:
        if n.likelyEnd is None:
            continue

        length = n.likelyEnd-n.start
        for i in range(bisect.bisect_right(starts, n.start+CHORD), len(ordered)):
            available = MAX_SHARE*(starts[i]-n.start)
            if available >= length:
                break
            if abs(ordered[i].pitch-n.pitch) <= NEAR:
                length = available
                break

        n.end = max(n.end, n.start+length)
