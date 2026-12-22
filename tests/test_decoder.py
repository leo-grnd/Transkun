"""
The semi-CRF decoder must return the best set of non-overlapping intervals.
It is checked against a slow but simple search written independently.
"""
import pytest
import torch

from transkun.CRF import NeuralSemiCRFInterval


def randomScore(T, nBatch, seed, bias=0.0):
    gen = torch.Generator().manual_seed(seed)
    score = torch.randn(T, T, nBatch, generator=gen) + bias
    return score, torch.zeros(T-1, nBatch)


def bestTotal(score, start=0):
    """ the best total from frame start to the end. score: [end][begin] """
    T = len(score)
    best = [0.0]*T
    for t in range(T-1, start-1, -1):
        options = [0.0]
        if t < T-1:
            options = [best[t+1]] + [best[e]+score[e][t] for e in range(t+1, T)]
        best[t] = max(options) + max(score[t][t], 0.0)
    return best[start]


def totalOf(path, score):
    return sum(score[end][begin] for begin, end in path)


def assertValidPath(path, T, start=0):
    previous = start
    for begin, end in path:
        assert start <= begin <= end < T
        # intervals of a track may share a boundary frame, but never overlap
        assert begin >= previous
        previous = end
    assert len(set(path)) == len(path)


@pytest.mark.parametrize("T", [2, 3, 17, 60])
@pytest.mark.parametrize("bias", [-1.5, 0.0, 1.0])
def test_decode_is_optimal(T, bias):
    score, noise = randomScore(T, 5, seed=T, bias=bias)
    paths = NeuralSemiCRFInterval(score, noise).decode()

    assert len(paths) == 5
    for idx, path in enumerate(paths):
        table = score[:, :, idx].tolist()
        assertValidPath(path, T)
        assert totalOf(path, table) == pytest.approx(bestTotal(table), abs=1e-4)


def test_decode_from_a_start_position():
    T = 40
    starts = [0, 1, 20, 38, 39]
    score, noise = randomScore(T, len(starts), seed=1)
    paths = NeuralSemiCRFInterval(score, noise).decode(forcedStartPos=starts)

    for idx, (path, start) in enumerate(zip(paths, starts)):
        table = score[:, :, idx].tolist()
        assertValidPath(path, T, start)
        assert totalOf(path, table) == pytest.approx(bestTotal(table, start), abs=1e-4)


def test_decode_without_any_event():
    score = torch.full((30, 30, 3), -1.0)
    assert NeuralSemiCRFInterval(score, torch.zeros(29, 3)).decode() == [[], [], []]


def test_decode_known_intervals():
    score = torch.full((12, 12, 2), -1.0)
    # score: [end, begin, track]
    score[4, 0, 0] = 3.0
    score[9, 4, 0] = 3.0     # starts on the frame where the previous one ends
    score[6, 6, 1] = 2.0     # a single frame
    score[11, 11, 1] = 2.0   # the last frame alone
    paths = NeuralSemiCRFInterval(score, torch.zeros(11, 2)).decode()
    assert paths == [[(0, 4), (4, 9)], [(6, 6), (11, 11)]]


def test_ties_prefer_no_event():
    score = torch.zeros(10, 10, 1)
    assert NeuralSemiCRFInterval(score, torch.zeros(9, 1)).decode() == [[]]


def test_tracks_do_not_affect_each_other():
    score, noise = randomScore(35, 6, seed=3)
    together = NeuralSemiCRFInterval(score, noise).decode()
    alone = [NeuralSemiCRFInterval(score[:, :, i:i+1], noise[:, i:i+1]).decode()[0] for i in range(6)]
    assert together == alone
