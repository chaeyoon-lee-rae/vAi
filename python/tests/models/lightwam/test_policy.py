import pyvai


def test_policy_net_builds():
    cls = pyvai._pyvai.LightWAMPolicyNet
    assert cls._pyvai_io == (("inLatent", "inContext", "inState"), ("tapContext", "outActions"))
    cls()
