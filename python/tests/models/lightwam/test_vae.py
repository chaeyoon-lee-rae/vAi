import pyvai


def test_vae_net_builds():
    cls = pyvai._pyvai.LightWAMVaeNet
    assert cls._pyvai_io == (("inImage",), ("outLatent",))
    cls()
