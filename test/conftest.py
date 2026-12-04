"""Select the existing CPU and CUDA oracle arms independently for verification tiers."""

import pytest
import torch


@pytest.fixture(params=("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)))
def device_name(request):
    """The device of one oracle arm; only the CUDA arm belongs to GPU verification."""
    return request.param


@pytest.fixture
def device(device_name) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device(device_name)
