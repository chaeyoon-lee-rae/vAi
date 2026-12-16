import os
from pathlib import Path

import pytest


def _env_dir(name):
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not set")
    return Path(value)


@pytest.fixture(scope="session")
def golden_dir():
    """The reference files: golden/<observation>/{vae,policy}.{fp32,bf16}.safetensors."""
    return _env_dir("LIGHTWAM_GOLDEN")


@pytest.fixture(scope="session")
def ckpt_dir():
    """The converted vAi weights."""
    return _env_dir("LIGHTWAM_CKPT")
