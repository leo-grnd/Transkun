"""
Notes that are probably longer than they have been found: transcribe(..., lengthenShortNotes=True).
"""
import sys
from pathlib import Path

import pytest
import torch

from transkun import ModelTransformer
from transkun.Data import Note, writeMidi
from transkun.DoubtfulEnds import findMissingFrames, lengthenDoubtfulNotes
from transkun.Stitching import joinSegments

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"tools"))

from score import lengthErrors


def scoresOf(chances, begin=0):
    """ the scores that give these chances to the ends begin+1, begin+2... """
    def getScores(b, last):
        assert b == begin
        # adding the same number to all the scores does not change the chances
        return torch.log(torch.tensor(chances[:last-begin]))+5
    return getScores


def test_a_sure_end_is_kept():
    # found after 2 frames, and 90% sure of it
    assert findMissingFrames([(0, 2)], scoresOf([0.03, 0.9, 0.03, 0.02, 0.02]), 5) == [0]


def test_a_doubtful_end_is_replaced_by_the_median():
    # 0.3 for 1 frame, but it is as likely to be shorter as longer than 4 frames
    assert findMissingFrames([(0, 1)], scoresOf([0.3, 0.1, 0.05, 0.15, 0.2, 0.2]), 6) == [3]


def test_the_doubt_begins_at_twice_the_length():
    # 2 frames found. Together, the ends from 4 frames on have 15%, then 25%
    assert findMissingFrames([(0, 2)], scoresOf([0.05, 0.4, 0.4, 0.05, 0.1]), 5) == [0]
    assert findMissingFrames([(0, 2)], scoresOf([0.05, 0.4, 0.3, 0.05, 0.2]), 5) == [1]


def test_a_median_that_is_shorter_changes_nothing():
    assert findMissingFrames([(0, 3)], scoresOf([0.25, 0.25, 0.26, 0.01, 0.01, 0.01, 0.21]), 7) == [0]


def test_the_next_note_of_the_same_key_is_the_limit():
    chances = [0.2, 0.25, 0.1, 0.15, 0.15, 0.15]
    assert findMissingFrames([(0, 1)], scoresOf(chances), 6) == [2]
    # only the first 3 ends are possible
    assert findMissingFrames([(0, 1), (3, 3)], scoresOf(chances), 6) == [1, 0]
    # the next note begins at once
    assert findMissingFrames([(0, 1), (1, 1)], scoresOf(chances), 6) == [0, 0]


def test_intervals_of_a_single_frame_and_empty_tracks():
    assert findMissingFrames([(4, 4)], None, 10) == [0]
    assert findMissingFrames([], None, 10) == []


def doubtful(start, end, likelyEnd, pitch=60):
    note = Note(start, end, pitch, 80)
    note.likelyEnd = likelyEnd
    return note


def test_likely_end_is_used():
    notes = [doubtful(1.0, 1.05, 1.2), Note(2.0, 2.1, 60, 80)]
    lengthenDoubtfulNotes(notes)
    assert [n.end for n in notes] == [1.2, 2.1]


def test_a_note_stops_before_the_next_one_near_it():
    # 0.8 of the 0.25 s until the next note
    notes = [doubtful(1.0, 1.05, 1.9), Note(1.25, 1.5, 65, 80)]
    lengthenDoubtfulNotes(notes)
    assert notes[0].end == pytest.approx(1.2)


@pytest.mark.parametrize("other", [Note(1.02, 1.5, 64, 80), Note(1.25, 1.5, 73, 80), Note(1.25, 1.5, -64, 127)])
def test_chords_far_notes_and_pedals_are_not_the_next_note(other):
    notes = [doubtful(1.0, 1.05, 1.9), other]
    lengthenDoubtfulNotes(notes)
    assert notes[0].end == pytest.approx(1.9)


def test_a_note_is_never_made_shorter():
    notes = [doubtful(1.0, 1.24, 1.9), Note(1.25, 1.5, 65, 80)]
    lengthenDoubtfulNotes(notes)
    assert notes[0].end == 1.24


def test_the_likely_end_is_forgotten_when_the_next_segment_gives_the_end():
    first, rest = doubtful(1.0, 16.0, 17.0), Note(8.0, 18.0, 60, 80, hasOnset=False)
    first.hasOffset = False
    joined, = joinSegments([(0.0, [first]), (8.0, [rest])])
    assert joined.end == 18.0 and joined.likelyEnd is None


@pytest.fixture(scope="module")
def model():
    conf = ModelTransformer.ModelConfig()
    conf.baseSize, conf.nHead, conf.nLayers, conf.nExtraWins = 8, 2, 1, 1
    torch.manual_seed(0)
    model = ModelTransformer.TransKun(conf).eval()
    # otherwise it does not find any event
    model.scorer.map[0].weight.data *= 8
    return model


@torch.no_grad()
def test_only_the_ends_of_doubtful_notes_change(model):
    x = torch.randn(44100*20, 1, generator=torch.Generator().manual_seed(0))*0.1
    usual, corrected = model.transcribe(x), model.transcribe(x, lengthenShortNotes=True)

    assert [(n.start, n.pitch, n.velocity) for n in sorted(usual, key=lambda n: (n.start, n.pitch))] \
        == [(n.start, n.pitch, n.velocity) for n in sorted(corrected, key=lambda n: (n.start, n.pitch))]
    ends = {(n.start, n.pitch): n.end for n in usual}
    longer = [n for n in corrected if n.end != ends[n.start, n.pitch]]
    assert 0 < len(longer) < len(usual)
    assert all(n.pitch > 0 and n.end > ends[n.start, n.pitch] for n in longer)
    assert all(n.likelyEnd is None for n in usual)


@torch.no_grad()
def test_same_doubts_with_the_table_of_all_scores(model, monkeypatch):
    """ the table is used on a GPU """
    frames = torch.randn(2, 2, 100, model.windowSize, generator=torch.Generator().manual_seed(1))
    table = model.processFramesBatch(frames)
    first = model.transcribeFrames(frames, findLikelyEnds=True)[0]

    # another scaling leads to the table, which has been computed with the usual one
    monkeypatch.setattr(model.scorer, "lengthScaling", "other")
    monkeypatch.setattr(model, "processFramesBatch", lambda *args: table)
    second = model.transcribeFrames(frames, findLikelyEnds=True)[0]

    pack = lambda batch: [[(n.start, n.pitch, n.likelyEnd and round(n.likelyEnd, 4)) for n in notes] for notes in batch]
    assert pack(first) == pack(second)
    assert sum(n.likelyEnd is not None for notes in first for n in notes) > 5


def test_the_measure_of_the_lengths(tmp_path):
    # one second each, the last one at another time
    writeMidi([Note(2.0*i, 2.0*i+1, 60+i, 80) for i in range(5)]).write(str(tmp_path/"real.mid"))
    found = [[2.0*i, 2.0*i+length, 60+i, 80] for i, length in enumerate([0.4, 1.0, 0.6, 2.5])]+[[8.2, 8.3, 64, 80]]
    assert lengthErrors(found, tmp_path/"real.mid") == [25.0, 25.0]
