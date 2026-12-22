"""
Parts of the model that do not need audio.
"""
import warnings
from pathlib import Path

import pytest
import torch

import transkun
from transkun.LayersTransformer import Backbone
from transkun.Util import melFilterBank

PRETRAINED = Path(transkun.__file__).parent/"pretrained"/"2.0.pt"


def test_mel_filters_match_the_checkpoint():
    stored = torch.load(PRETRAINED, map_location="cpu")["state_dict"]["framewiseFeatureExtractor.freq2mels"]
    computed = melFilterBank(2049, 30, 8000, 229, 44100)
    assert computed.shape == stored.shape
    # the filters go up to 1
    assert (computed-stored).abs().max() < 1e-4


def smallBackbone(useGradientCheckpoint):
    torch.manual_seed(0)
    return Backbone(inputSize=2, baseSize=8, posEmbedInitGamma=1, nHead=2, nLayers=2,
                    useGradientCheckpoint=useGradientCheckpoint)


def run(model, x):
    return model(x, outputIndices=torch.tensor([-64, 60, 61]))


def test_gradient_checkpoint_does_not_change_the_gradients():
    x = torch.randn(2, 20, 32, 2)
    gradients = []
    for useGradientCheckpoint in (True, False):
        model = smallBackbone(useGradientCheckpoint)
        model.train(useGradientCheckpoint)
        run(model, x).square().sum().backward()
        gradients.append({name: p.grad for name, p in model.named_parameters()})

    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        assert gradients[0][name] is not None, name
        assert torch.allclose(gradients[0][name], gradients[1][name], rtol=1e-4, atol=1e-6), name


@pytest.mark.parametrize("training", [True, False])
def test_no_warning_and_no_gradient_checkpoint_without_gradients(training, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("gradient checkpointing is useless here")

    model = smallBackbone(True).train(training)
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", unexpected)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run(model, torch.randn(1, 20, 32, 2)).shape == (1, 3, 20, 8)
