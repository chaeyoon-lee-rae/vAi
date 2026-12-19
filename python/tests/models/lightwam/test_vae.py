import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tap_check import check_taps, load_reference, measure, write_safetensors

import pyvai

# The outputs in execution order.
TAPS = ("tapConvIn", "tapDown0", "tapDown1", "tapDown2", "tapMiddle", "outLatent")


def test_vae_net_builds():
    cls = pyvai._pyvai.LightWAMVaeNet
    assert cls._pyvai_io == (("inImage",), TAPS)
    cls()


class WanEncoder:
    """Wan2.1's encoder over one frame as its code has it: causal 3D convolutions, the
    downsamplings' right and bottom padding. The weights are random, made as they are
    first used under the checkpoint's keys; dim is the first width."""

    MEAN = (-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508)
    MEAN += (0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921)
    STD = (2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743)
    STD += (3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160)

    def __init__(self, dim):
        self.dim = dim
        self.rng = np.random.default_rng(0)
        self.state = {}

    def param(self, key, shape, scale=1.0, mean=0.0):
        self.state[key] = (mean + scale * self.rng.standard_normal(shape)).astype(np.float32)
        return torch.from_numpy(self.state[key]).double()

    def conv(self, x, key, channels, kernel):
        shape = (channels, x.shape[1], *kernel)
        weight = self.param(key + ".weight", shape, scale=np.prod(shape[1:]) ** -0.5)
        bias = self.param(key + ".bias", (channels,), scale=0.1)
        t, h, w = kernel
        x = F.pad(x, (w // 2, w // 2, h // 2, h // 2, t - 1, 0))
        return F.conv3d(x, weight, bias)

    def down(self, x, key):
        c = x.shape[1]
        weight = self.param(key + ".weight", (c, c, 3, 3), scale=(9 * c) ** -0.5)
        bias = self.param(key + ".bias", (c,), scale=0.1)
        return F.conv2d(F.pad(x[:, :, 0], (0, 1, 0, 1)), weight, bias, stride=2)[:, :, None]

    def norm(self, x, key, ones):
        c = x.shape[1]
        gamma = self.param(key + ".gamma", (c, *ones), scale=0.2, mean=1.0)
        return F.normalize(x, dim=1) * c**0.5 * gamma.view(1, c, 1, 1, 1)

    def residual(self, x, key, channels):
        h = F.silu(self.norm(x, key + ".residual.0", (1, 1, 1)))
        h = self.conv(h, key + ".residual.2", channels, (3, 3, 3))
        h = F.silu(self.norm(h, key + ".residual.3", (1, 1, 1)))
        h = self.conv(h, key + ".residual.6", channels, (3, 3, 3))
        if x.shape[1] != channels:
            x = self.conv(x, key + ".shortcut", channels, (1, 1, 1))
        return x + h

    def attention(self, x, key):
        c = x.shape[1]
        h = self.norm(x, key + ".norm", (1, 1))

        def conv1x1(y, name, channels):
            weight = self.param(
                f"{key}.{name}.weight", (channels, y.shape[1], 1, 1), scale=y.shape[1] ** -0.5
            )
            return F.conv2d(y, weight, self.param(f"{key}.{name}.bias", (channels,), scale=0.1))

        qkv = conv1x1(h[:, :, 0], "to_qkv", 3 * c).flatten(2).transpose(1, 2)
        out = F.scaled_dot_product_attention(*qkv.chunk(3, dim=-1))
        out = out.transpose(1, 2).reshape(h[:, :, 0].shape)
        return x + conv1x1(out, "proj", c)[:, :, None]

    def __call__(self, image):
        taps = {}
        d = self.dim
        x = torch.from_numpy(image).double()[:, :, None]
        x = taps["tapConvIn"] = self.conv(x, "encoder.conv1", d, (3, 3, 3))
        index = 0
        for stage, channels in enumerate((d, 2 * d, 4 * d, 4 * d)):
            for _ in range(2):
                x = self.residual(x, f"encoder.downsamples.{index}", channels)
                index += 1
            if stage < 3:
                x = self.down(x, f"encoder.downsamples.{index}.resample.1")
                taps[f"tapDown{stage}"] = x
                index += 1
        x = self.residual(x, "encoder.middle.0", 4 * d)
        x = self.attention(x, "encoder.middle.1")
        x = taps["tapMiddle"] = self.residual(x, "encoder.middle.2", 4 * d)
        x = F.silu(self.norm(x, "encoder.head.0", (1, 1, 1)))
        x = self.conv(x, "encoder.head.2", 32, (3, 3, 3))
        mu = self.conv(x, "conv1", 32, (1, 1, 1))[:, :16]
        mean, std = (torch.tensor(v).double().view(1, 16, 1, 1, 1) for v in (self.MEAN, self.STD))
        taps["outLatent"] = (mu - mean) / std
        return {name: tap.numpy() for name, tap in taps.items()}


def test_vae_net_matches_wan_on_random_weights(tmp_path):
    """The graph and the loader against Wan's own arithmetic, on a small encoder."""
    image = np.random.default_rng(1).uniform(-1, 1, (1, 3, 32, 48)).astype(np.float32)
    wan = WanEncoder(dim=8)
    want = wan(image)
    write_safetensors(tmp_path / "model.safetensors", wan.state)

    f32 = pyvai.Dtype.F32
    net = pyvai._pyvai.LightWAMVaeNet(
        image_height=32, image_width=48, vae_dim=8, w_default_dtype=f32, o_default_dtype=f32
    )
    net.load_weights(str(tmp_path))
    got = net(inImage=pyvai.Tensor.from_numpy(image))
    # A device with cooperative matrices multiplies fp16 operands whatever the dtypes.
    check_taps(got, want, TAPS, dict.fromkeys(TAPS, 1e-2))


def _observations(golden_dir):
    """{observation: (fp32 values, bf16 values)} of the original encoder."""
    found = {
        path.parent.name: (
            load_reference(str(path)),
            load_reference(str(path.with_name("vae.bf16.safetensors"))),
        )
        for path in sorted(golden_dir.glob("*/vae.fp32.safetensors"))
    }
    assert found, f"no */vae.fp32.safetensors under {golden_dir}"
    return found


@pytest.mark.parametrize("dtype", ["F32", "F16"])
def test_vae_net_matches_the_reference(golden_dir, ckpt_dir, dtype):
    observations = _observations(golden_dir)
    # A shared reference holds the input and the latent alone; a local dump has the taps too.
    taps = [name for name in TAPS if all(name in fp32 for fp32, _ in observations.values())]
    assert "outLatent" in taps
    if dtype == "F32":
        # A device with cooperative matrices still multiplies fp16 operands.
        limits = dict.fromkeys(taps, 1e-3)
    else:
        # The original runs in bf16: its own drift from fp32, the worst of the observations.
        limits = {
            name: max(
                measure(bf16[name], fp32[name])["rel"] for fp32, bf16 in observations.values()
            )
            for name in taps
        }

    dtype = getattr(pyvai.Dtype, dtype)
    net = pyvai._pyvai.LightWAMVaeNet(w_default_dtype=dtype, o_default_dtype=dtype)
    net.load_weights(str(ckpt_dir / "wan"))

    def forward(image):
        out = net(inImage=pyvai.Tensor.from_numpy(image.astype(np.float32), dtype=dtype))
        return {name: out[name].to_numpy().copy() for name in TAPS}

    first = {}
    for name, (fp32, _) in observations.items():
        print(f"\n{name}")
        first[name] = forward(fp32["inImage"])
        check_taps(first[name], fp32, taps, limits)

    # Nothing carries over from one image to the next.
    for name, (fp32, _) in observations.items():
        again = forward(fp32["inImage"])
        for tap in TAPS:
            np.testing.assert_array_equal(again[tap], first[name][tap], err_msg=f"{name} {tap}")
