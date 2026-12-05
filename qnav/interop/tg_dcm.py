"""TG-DCM learned attitude estimator — ONNX inference adapter.

TG-DCM (target-gated direction-cosine regularization) is a 6-axis inertial
attitude network: a 2-layer GRU (hidden 200) over per-sample inputs
``[acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z, dt]`` (m/s², rad/s, s)
producing a scalar-first Hamilton quaternion ``q_world_body`` with a z-up
world frame — the same conventions as :mod:`qnav.validation.imu_datasets`.
6-axis data cannot observe absolute yaw, so the network's heading is a free
gauge: evaluate total attitude through heading-aligned metrics, or fuse only
the tilt information (see :meth:`TgDcm.tilt_direction`).

The runtime is ONNX (``pip install "qnav[tgdcm]"`` for onnxruntime). The
graph at ``qnav/TG-DCM/checkpoints/tg_dcm.onnx`` was exported from the
released EMA weights with the input normalization embedded and the GRU
hidden state exposed as an input/output pair, so one graph serves both batch
and streaming use. ONNX files contain no executable code. Torch is not
required at runtime. Numerical equivalence with the source weights and
accuracy against optical ground truth are pinned in
``tests/test_tg_dcm.py``.

Usage levels:

1. :meth:`TgDcm.predict` — one recording in, one quaternion sequence out.
2. :meth:`TgDcm.step` / :meth:`TgDcm.reset` — one sample at a time, hidden
   state carried on the instance (real-time pipelines; state is explicit,
   never global).
3. Fusion — feed :meth:`TgDcm.tilt_direction` of the prediction into a qnav
   estimator through ``update_direction``, so the network output receives
   the same gating, covariance, and health reporting as a physical sensor.

Model path resolution: ``$QNAV_TGDCM_MODEL``, else the in-repo default.
"""

from __future__ import annotations

import os
import pathlib
from typing import Optional

import numpy as np

from qnav._validate import ensure_positive_dt, ensure_shape, ensure_vector3

__all__ = ["TgDcm", "default_model"]

#: sequence chunk length for batch inference; the hidden state is carried
#: across chunks, so results do not depend on this value (bounds memory only)
_CHUNK = 4096

_HIDDEN_SHAPE = (2, 1, 200)


def _onnxruntime():
    try:
        import onnxruntime
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "TG-DCM inference requires onnxruntime: pip install 'qnav[tgdcm]'"
        ) from exc
    return onnxruntime


def default_model() -> pathlib.Path:
    """``$QNAV_TGDCM_MODEL`` or the ONNX graph shipped in the repository."""
    env = os.environ.get("QNAV_TGDCM_MODEL")
    if env:
        return pathlib.Path(env)
    return (pathlib.Path(__file__).resolve().parent.parent
            / "TG-DCM" / "checkpoints" / "tg_dcm.onnx")


class TgDcm:
    """Loaded TG-DCM network with explicit streaming state.

    Construct via :meth:`load`. One instance serves one stream; for
    concurrent streams create one instance per stream (the GRU hidden state
    lives on the instance).
    """

    def __init__(self, session: object, model_path: pathlib.Path,
                 epoch: Optional[int], reported_tilt_rmse_deg: Optional[float]) -> None:
        self._session = session
        self.model_path = model_path
        #: training epoch of the exported weights (graph metadata, may be None)
        self.epoch = epoch
        #: tilt RMSE [deg] recorded by the training run for these weights
        self.reported_tilt_rmse_deg = reported_tilt_rmse_deg
        self._h = np.zeros(_HIDDEN_SHAPE, dtype=np.float32)

    # -- loading -------------------------------------------------------------
    @classmethod
    def load(cls, path: os.PathLike | str | None = None) -> "TgDcm":
        """Create an inference session for a TG-DCM ONNX graph.

        The graph's input/output signature is checked before use; a file
        with a different signature is rejected with ``ValueError`` instead
        of failing later with a shape error mid-stream.
        """
        rt = _onnxruntime()
        model_path = pathlib.Path(path) if path is not None else default_model()
        if not model_path.exists():
            raise FileNotFoundError(
                f"TG-DCM model not found: {model_path} "
                "(set QNAV_TGDCM_MODEL or pass a path)")
        session = rt.InferenceSession(str(model_path),
                                      providers=["CPUExecutionProvider"])

        inputs = {i.name for i in session.get_inputs()}
        outputs = [o.name for o in session.get_outputs()]
        if inputs != {"x", "h0"} or outputs != ["q", "hn"]:
            raise ValueError(
                f"{model_path.name}: unexpected graph signature "
                f"(inputs {sorted(inputs)}, outputs {outputs}); expected "
                "x/h0 -> q/hn as exported by qnav's TG-DCM conversion")

        meta = session.get_modelmeta().custom_metadata_map
        epoch = int(meta["epoch"]) if "epoch" in meta else None
        tilt = (float(meta["reported_tilt_rmse_deg"])
                if "reported_tilt_rmse_deg" in meta else None)
        return cls(session, model_path, epoch=epoch, reported_tilt_rmse_deg=tilt)

    # -- inference -----------------------------------------------------------
    def predict(self, gyro: np.ndarray, accel: np.ndarray,
                dt: float | np.ndarray) -> np.ndarray:
        """Attitude inference over a full recording.

        ``gyro``/``accel``: (N, 3) [rad/s], [m/s² specific force];
        ``dt``: scalar or (N,) sample interval [s]. Returns (N, 4) unit
        quaternions ``q_world_body`` (w, x, y, z; z-up world; heading is a
        free gauge). Does not touch the streaming state.
        """
        x = self._features(gyro, accel, dt)
        h = np.zeros(_HIDDEN_SHAPE, dtype=np.float32)
        outs = []
        for s in range(0, x.shape[1], _CHUNK):
            q, h = self._session.run(  # type: ignore[attr-defined]
                ["q", "hn"], {"x": x[:, s:s + _CHUNK], "h0": h})
            outs.append(q[0])
        return _normalize_rows(np.concatenate(outs, axis=0).astype(np.float64))

    def step(self, gyro: np.ndarray, accel: np.ndarray, dt: float) -> np.ndarray:
        """One sample in, one quaternion out; hidden state carried between
        calls. :meth:`reset` starts a new stream."""
        w = ensure_vector3(gyro, "gyro")
        f = ensure_vector3(accel, "accel")
        d = ensure_positive_dt(dt)
        x = np.concatenate([f, w, [d]]).astype(np.float32).reshape(1, 1, 7)
        q, self._h = self._session.run(  # type: ignore[attr-defined]
            ["q", "hn"], {"x": x, "h0": self._h})
        return _normalize_rows(q[0].astype(np.float64))[0]

    def reset(self) -> None:
        """Clear the streaming hidden state (start of a new recording)."""
        self._h = np.zeros(_HIDDEN_SHAPE, dtype=np.float32)

    # -- fusion --------------------------------------------------------------
    @staticmethod
    def tilt_direction(q: np.ndarray) -> np.ndarray:
        """Body-frame up direction implied by a TG-DCM quaternion.

        ``R(q)ᵀ e3`` — the network's estimate of where "up" points in the
        body frame. This is the observable part of its output (yaw is a
        free gauge for 6-axis input) and the recommended fusion channel:
        feed it to ``update_direction([0, 0, 1], tilt_direction(q), ...)``
        on an ENU estimator alongside (or instead of) raw-accelerometer
        gravity aiding.

        Measured trade-off (see ``tests/test_tg_dcm.py``): on clean data the
        learned tilt outperforms gated accelerometer aiding by a small
        margin; but corruption entering the *network's input* (spikes,
        sensor faults) is absorbed into its recurrent state and emerges as
        a smooth bias that innovation gating cannot see. Screen the
        network's input stream (saturation/spike checks,
        :func:`qnav.filters.robust.detect_saturation`) rather than relying
        on the estimator gate alone. Accepts ``(4,)`` or ``(N, 4)``.
        """
        from qnav.attitude import quaternion as quat

        return quat.rotate_frame(q, np.array([0.0, 0.0, 1.0]))

    # -- internals -----------------------------------------------------------
    def _features(self, gyro: np.ndarray, accel: np.ndarray,
                  dt: float | np.ndarray) -> np.ndarray:
        w = ensure_shape(gyro, (-1, 3), "gyro")
        f = ensure_shape(accel, (-1, 3), "accel")
        if w.shape != f.shape:
            raise ValueError(f"gyro/accel shape mismatch: {w.shape} vs {f.shape}")
        n = w.shape[0]
        d = np.asarray(dt, dtype=float)
        if d.ndim == 0:
            d = np.full(n, ensure_positive_dt(float(d)))
        elif d.shape != (n,):
            raise ValueError(f"dt must be scalar or ({n},), got {d.shape}")
        if np.any(~np.isfinite(d)) or np.any(d <= 0):
            raise ValueError("dt must be finite and positive")
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(f))):
            raise ValueError("gyro/accel contain non-finite samples")
        feats = np.concatenate([f, w, d[:, None]], axis=1)  # order: acc, gyr, dt
        return feats.astype(np.float32)[None]


def _normalize_rows(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(n < 1e-9) or not np.all(np.isfinite(q)):
        raise RuntimeError("TG-DCM produced a degenerate quaternion — "
                           "input units are likely wrong (expect m/s², rad/s, s)")
    return q / n
