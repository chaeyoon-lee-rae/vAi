"""tap_check: the reference check the Light-WAM net tests call, on synthetic arrays."""

import json
import struct

import numpy as np
import pytest

from tap_check import check_taps, load_reference, measure

LIMIT = 1e-3


def _write_safetensors(path, tensors):
    """A minimal safetensors file of float32 tensors."""
    header, offset, blobs = {}, 0, []
    for name, array in tensors.items():
        blob = np.ascontiguousarray(array, dtype=np.float32).tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
        blobs.append(blob)
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def _taps(rng):
    return {"tapA": rng.standard_normal((4, 8)), "tapB": rng.standard_normal((2, 3, 5))}


def test_identical_outputs_pass(rng):
    want = _taps(rng)
    check_taps(dict(want), want, ["tapA", "tapB"], {"tapA": LIMIT, "tapB": LIMIT})


def test_fails_at_the_first_tap_off_the_reference(rng):
    want = _taps(rng)
    got = {"tapA": want["tapA"] + 1.0, "tapB": want["tapB"] + 1.0}
    with pytest.raises(AssertionError, match="tapA"):
        check_taps(got, want, ["tapA", "tapB"], {"tapA": LIMIT, "tapB": LIMIT})


def test_size_one_axes_may_differ(rng):
    want = rng.standard_normal((1, 16, 1, 7, 9))
    m = measure(want.reshape(16, 7, 9), want)
    assert m["max_abs"] == 0.0 and m["cos"] == pytest.approx(1.0)


def test_other_shape_mismatch_is_an_error(rng):
    with pytest.raises(ValueError, match="shape"):
        measure(rng.standard_normal((4, 8)), rng.standard_normal((8, 4)))


def test_nan_fails(rng):
    want = _taps(rng)
    got = dict(want, tapA=np.full_like(want["tapA"], np.nan))
    with pytest.raises(AssertionError, match="tapA"):
        check_taps(got, want, ["tapA"], {"tapA": LIMIT})


def test_relative_error_limit():
    want = {"tapA": np.array([1.0, -2.0, 4.0])}
    got = {"tapA": want["tapA"] + np.array([0.0, 0.0, 0.4])}
    check_taps(got, want, ["tapA"], {"tapA": 0.11})
    with pytest.raises(AssertionError, match="tapA"):
        check_taps(got, want, ["tapA"], {"tapA": 0.09})


def test_metrics(rng):
    want = np.array([1.0, -2.0, 4.0])
    m = measure(want + np.array([0.0, 0.0, 0.4]), want)
    assert m["max_abs"] == pytest.approx(0.4)
    assert m["rel"] == pytest.approx(0.1)
    assert m["rmse"] == pytest.approx(0.4 / np.sqrt(3))


def test_load_reference_maps_file_keys_to_net_names(tmp_path, rng):
    latent = rng.standard_normal((1, 16, 1, 7, 9)).astype(np.float32)
    path = tmp_path / "tensors.safetensors"
    _write_safetensors(path, {"vae.latent": latent, "input.image": latent[0, :3, 0]})
    want = load_reference(path, {"outLatent": "vae.latent"})
    assert list(want) == ["outLatent"]
    np.testing.assert_array_equal(want["outLatent"], latent)
