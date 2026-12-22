import sys
from pathlib import Path

import pytest
import torch

# test the code of this repository, not an installed copy
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def restoreGradients():
    """ the command transkun disables the gradients for the whole process """
    enabled = torch.is_grad_enabled()
    yield
    torch.set_grad_enabled(enabled)
