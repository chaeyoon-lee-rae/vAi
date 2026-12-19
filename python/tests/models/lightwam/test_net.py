import json

import numpy as np
import pytest

import pyvai
from tap_check import check_taps, load_reference

INPUTS = ("inImage", "inContext", "inState")

# As test_policy's: fp16 weights crash NVIDIA's shader compiler on SM 12.0 for several of
# the model's Linear shapes since the Linear changes after 4261cb8.
DTYPE = pyvai.Dtype.F32


def test_net_builds():
    cls = pyvai._pyvai.LightWAMNet
    assert cls._pyvai_io == (INPUTS, ("outActions",))
    cls()


@pytest.fixture(scope="module")
def net(ckpt_dir):
    net = pyvai._pyvai.LightWAMNet(w_default_dtype=DTYPE, o_default_dtype=DTYPE)
    net.load_weights(str(ckpt_dir / "l1ziang" / "libero_10"), str(ckpt_dir / "wan"))
    return net


def _observations(golden_dir):
    """Every observation with both halves of the reference: the image, and the rest."""
    obs = sorted(
        d
        for d in golden_dir.iterdir()
        if (d / "vae.fp32.safetensors").is_file() and (d / "policy.fp32.safetensors").is_file()
    )
    if not obs:
        pytest.skip(f"no <observation>/{{vae,policy}}.fp32.safetensors under {golden_dir}")
    return obs


def _run(net, obs):
    """The net's actions and the reference's on one observation."""
    want = load_reference(str(obs / "policy.fp32.safetensors"))
    want["inImage"] = load_reference(str(obs / "vae.fp32.safetensors"))["inImage"]
    inputs = {name: pyvai.Tensor.from_numpy(want[name].astype(np.float32), DTYPE) for name in INPUTS}
    out = net(**inputs)
    if not isinstance(out, dict):   # a net with one output returns the tensor alone
        out = {"outActions": out}
    return out, want


def test_net_matches_reference(net, golden_dir):
    # The original's own BF16-vs-FP32 drift, as test_policy's outActions.
    limit = json.loads((golden_dir / "policy.limits.json").read_text())["rel_max"]["outActions"]
    for obs in _observations(golden_dir):
        print(f"\n{obs.name}")
        got, want = _run(net, obs)
        check_taps(got, want, ["outActions"], {"outActions": limit})


def test_net_repeats_bit_for_bit(net, golden_dir):
    obs = _observations(golden_dir)[0]
    first = _run(net, obs)[0]["outActions"].to_numpy().copy()
    again = _run(net, obs)[0]["outActions"].to_numpy()
    np.testing.assert_array_equal(again, first)
