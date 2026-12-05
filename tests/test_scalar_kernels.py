"""Conformance: single-sample kernels == reference batch implementations.

The reference modules stay the single source of mathematical truth; the
single-sample kernels must match them to near machine precision over random inputs
and the documented edge cases (zero rotation, small-angle series switch,
near-pi rotations).
"""

import numpy as np
import pytest

from qnav.attitude import _scalar as sk
from qnav.attitude import quaternion as quat
from qnav.attitude import so3

RNG = np.random.default_rng(42)

EDGE_PHIS = [
    np.zeros(3),
    np.array([1e-12, 0.0, 0.0]),
    np.array([1e-9, -1e-9, 1e-9]),          # below the series switch
    np.array([2e-8, 0.0, 0.0]),             # just above the switch
    np.array([np.pi - 1e-7, 0.0, 0.0]),     # near pi
    np.array([0.0, 0.0, np.pi]),
]
RANDOM_PHIS = list(0.5 * np.pi * RNG.standard_normal((50, 3)))


@pytest.mark.parametrize("phi", EDGE_PHIS + RANDOM_PHIS)
def test_quat_exp(phi):
    np.testing.assert_allclose(sk.quat_exp(phi), quat.exp(phi), atol=1e-15)


@pytest.mark.parametrize("phi", EDGE_PHIS + RANDOM_PHIS)
def test_so3_exp(phi):
    np.testing.assert_allclose(sk.so3_exp(phi), so3.exp(phi), atol=1e-12)


@pytest.mark.parametrize("phi", EDGE_PHIS + RANDOM_PHIS)
def test_right_jacobian(phi):
    np.testing.assert_allclose(sk.right_jacobian(phi), so3.right_jacobian(phi),
                               atol=1e-12)


def test_quat_mul_and_rotations():
    for _ in range(50):
        q1 = quat.random((), rng=RNG)
        q2 = quat.random((), rng=RNG)
        v = RNG.standard_normal(3)
        np.testing.assert_allclose(sk.quat_mul(q1, q2), quat.mul(q1, q2), atol=1e-15)
        np.testing.assert_allclose(sk.quat_rotate_vector(q1, v),
                                   quat.rotate_vector(q1, v), atol=1e-13)
        np.testing.assert_allclose(sk.quat_rotate_frame(q1, v),
                                   quat.rotate_frame(q1, v), atol=1e-13)


def test_cross3_and_hat():
    for _ in range(20):
        a, b = RNG.standard_normal(3), RNG.standard_normal(3)
        np.testing.assert_allclose(sk.cross3(a, b), np.cross(a, b), atol=1e-15)
        np.testing.assert_allclose(sk.so3_hat(a), so3.hat(a), atol=0)
