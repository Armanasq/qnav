"""Single-sample kernels for estimator inner loops (internal).

The public modules (:mod:`qnav.attitude.quaternion`, :mod:`qnav.attitude.so3`)
are batch-general and validate/broadcast; that machinery dominates the cost
of a single 3-vector/quaternion operation (profiled: ``np.cross`` spends
~3x its arithmetic in ``moveaxis``). These kernels are the same mathematics
specialized to single samples: shape ``(3,)``/``(4,)`` float64 in, no
broadcasting, no validation — the callers (estimator inner loops) validate
at their public boundaries.

Every kernel is conformance-tested against its reference implementation over
random and edge-case inputs in ``tests/test_scalar_kernels.py`` — the
reference NumPy implementations remain the single source of mathematical
truth, and the two cannot silently diverge.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "cross3",
    "quat_exp",
    "quat_mul",
    "quat_rotate_frame",
    "quat_rotate_vector",
    "right_jacobian",
    "so3_exp",
    "so3_hat",
]

#: matches qnav.attitude.quaternion.SMALL_ANGLE / so3 series switch points
_SMALL = 1e-8


def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of two 3-vectors (no broadcasting)."""
    return np.array([
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ])


def so3_hat(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix of a 3-vector."""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two scalar-first quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_exp(phi: np.ndarray) -> np.ndarray:
    """Quaternion exponential of a rotation vector (series below 1e-8 rad)."""
    theta = np.sqrt(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2])
    half = 0.5 * theta
    if theta < _SMALL:
        k = 0.5 - half * half / 12.0     # sin(t/2)/t series
        return np.array([1.0 - half * half / 2.0,
                         k * phi[0], k * phi[1], k * phi[2]])
    k = np.sin(half) / theta
    return np.array([np.cos(half), k * phi[0], k * phi[1], k * phi[2]])


def quat_rotate_vector(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``R(q) v`` for a unit quaternion (Rodrigues via two cross products)."""
    w = q[0]
    u = q[1:]
    t = 2.0 * cross3(u, v)
    return v + w * t + cross3(u, t)


def quat_rotate_frame(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``R(q)ᵀ v`` for a unit quaternion."""
    w = q[0]
    u = q[1:]
    t = -2.0 * cross3(u, v)
    return v + w * t - cross3(u, t)


def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrix of a rotation vector (series near zero)."""
    theta2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]
    K = so3_hat(phi)
    if theta2 < _SMALL * _SMALL:
        # second-order series: I + K + K²/2 (exact to O(θ³))
        return np.eye(3) + K + 0.5 * (K @ K)
    theta = np.sqrt(theta2)
    a = np.sin(theta) / theta
    s_half = np.sin(0.5 * theta)
    b = 2.0 * s_half * s_half / theta2      # stable form of (1 - cos)/theta^2
    return np.eye(3) + a * K + b * (K @ K)


def right_jacobian(phi: np.ndarray) -> np.ndarray:
    """SO(3) right Jacobian ``Jr(φ)`` (series near zero)."""
    theta2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]
    K = so3_hat(phi)
    if theta2 < _SMALL * _SMALL:
        return np.eye(3) - 0.5 * K + (K @ K) / 6.0
    theta = np.sqrt(theta2)
    s_half = np.sin(0.5 * theta)
    a = 2.0 * s_half * s_half / theta2      # stable form of (1 - cos)/theta^2
    b = (theta - np.sin(theta)) / (theta2 * theta)
    return np.eye(3) - a * K + b * (K @ K)
