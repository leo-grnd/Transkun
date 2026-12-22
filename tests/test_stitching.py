"""
TransKun.transcribe() cuts the audio into overlapping segments and joins their
events. The network is replaced by scripted events, so only the joining is tested.
"""
from types import SimpleNamespace

import pytest
import torch

from transkun.Data import Note
from transkun.ModelTransformer import TransKun

FS = 44100
HOP = 1024
STEP = 345*HOP/FS        # the 8 s step, rounded up to whole frames
PAD = 8.0                # silence added before the audio
PEDAL = -64


def segmentStart(idx):
    return idx*STEP - PAD


def transcribeScripted(events, duration, **options):
    """
    events: {segment index: [(pitch, start, end, hasOnset, hasOffset)]}, in absolute time
    """
    seen = []

    def transcribeFrames(frames, **kwargs):
        idx = len(seen)
        seen.append(kwargs["forcedStartPos"])
        begin = segmentStart(idx)
        notes = [Note(start-begin, end-begin, pitch, 100, hasOnset, hasOffset)
                 for pitch, start, end, hasOnset, hasOffset in events.get(idx, [])]
        return [notes], [0, 0]

    model = SimpleNamespace(fs=FS, hopSize=HOP, windowSize=4096, targetMIDIPitch=[PEDAL, 60],
                            segmentHopSizeInSecond=8, segmentSizeInSecond=16,
                            transcribeFrames=transcribeFrames)
    result = TransKun.transcribe(model, torch.zeros(int(duration*FS), 1), **options)
    return [(n.pitch, round(n.start, 3), round(n.end, 3)) for n in result]


def test_segment_options_can_be_given_separately():
    event = (60, 1.0, 2.0, True, True)
    # the values that are not given come from the model: a hop of 8 s and a size of 16 s
    assert transcribeScripted({0: [event]}, 20, stepInSecond=8) == [event[:3]]
    assert transcribeScripted({0: [event]}, 20, segmentSizeInSecond=16) == [event[:3]]


@pytest.mark.parametrize("options", [{"stepInSecond": 20}, {"segmentSizeInSecond": 4}, {"stepInSecond": 0}])
def test_segment_options_must_be_consistent(options):
    with pytest.raises(ValueError, match="hop size"):
        transcribeScripted({}, 20, **options)


def test_events_get_absolute_times():
    assert transcribeScripted({0: [(60, 1.0, 2.0, True, True)], 2: [(60, 12.0, 13.0, True, True)]}, 20) \
        == [(60, 1.0, 2.0), (60, 12.0, 13.0)]


def test_event_seen_by_two_segments_is_kept_once():
    assert transcribeScripted({0: [(60, 5.0, 6.0, True, True)], 1: [(60, 5.0, 6.0, True, True)]}, 20) \
        == [(60, 5.0, 6.0)]


def test_event_continuing_in_the_next_segment_is_extended():
    end = segmentStart(1)+16
    assert transcribeScripted({1: [(60, 10.0, end, True, False)],
                               2: [(60, segmentStart(2), 18.5, False, True)]}, 30) \
        == [(60, 10.0, 18.5)]


def test_event_longer_than_a_segment_is_kept_whole():
    events = {1: [(PEDAL, 6.0, segmentStart(1)+16, True, False)]}
    for idx in (2, 3):
        events[idx] = [(PEDAL, segmentStart(idx), segmentStart(idx)+16, False, False)]
    events[4] = [(PEDAL, segmentStart(4), segmentStart(3)+16+2, False, True)]
    assert transcribeScripted(events, 60) == [(PEDAL, 6.0, round(segmentStart(3)+18, 3))]


@pytest.mark.xfail(strict=True, reason="a long event is lost when the next one starts before the segment edge (#42)")
def test_long_pedal_followed_by_another_press():
    # The numbers of the report. Segment 17 covers the release at 139.912 but does
    # not see it, so the event stays open until the edge of the segment (144.185).
    # Segment 18 finds the release, and a new press at 139.957.
    events = {17: [(PEDAL, 130.0, segmentStart(17)+16, True, False)],
              18: [(PEDAL, segmentStart(18), 139.912, False, True),
                   (PEDAL, 139.957, segmentStart(18)+16, True, False)],
              19: [(PEDAL, segmentStart(19), 150.0, False, True)]}
    result = transcribeScripted(events, 160)
    assert [n[:2] for n in result] == [(PEDAL, 130.0), (PEDAL, 139.957)]
    assert result[0][2] == 139.912
