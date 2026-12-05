"""TG-DCM learned-attitude adapter: loading, inference, and fusion.

Runs only when PyTorch and the released checkpoint are available; the
accuracy assertions replay the real 40 s RepoIMU fixture and check the
network's yaw-invariant tilt output against optical ground truth (measured
0.24 deg on this trial; the published average across 559 sequences is
1.41 deg).
"""

import pathlib

import numpy as np
import pytest

onnxruntime = pytest.importorskip("onnxruntime")

from qnav.attitude import quaternion as quat  # noqa: E402
from qnav.filters import Eskf, GatePolicy  # noqa: E402
from qnav.interop.tg_dcm import TgDcm, default_model  # noqa: E402
from qnav.validation.imu_datasets import load_attitude_dataset  # noqa: E402
from qnav.validation.replay_eval import heading_aligned_errors, replay_attitude  # noqa: E402

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "repoimu_tstick_04_1_40s.npz"
UP = np.array([0.0, 0.0, 1.0])

needs_model = pytest.mark.skipif(
    not default_model().exists(),
    reason="TG-DCM ONNX model not present (set QNAV_TGDCM_MODEL)",
)


@pytest.fixture(scope="module")
def tg():
    return TgDcm.load()


@pytest.fixture(scope="module")
def ds():
    return load_attitude_dataset(FIXTURE)


@needs_model
class TestLoading:
    def test_loads_graph_with_metadata(self, tg):
        assert tg.epoch == 491
        assert tg.reported_tilt_rmse_deg == pytest.approx(1.413, abs=0.01)

    def test_missing_model_error(self):
        with pytest.raises(FileNotFoundError, match="QNAV_TGDCM_MODEL"):
            TgDcm.load("/nonexistent/tg_dcm.onnx")

    def test_wrong_graph_signature_rejected(self, tmp_path):
        """An ONNX file with a different signature must be refused up front."""
        import onnx
        from onnx import TensorProto, helper
        node = helper.make_node("Identity", ["a"], ["b"])
        graph = helper.make_graph(
            [node], "other",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1])])
        other = tmp_path / "other.onnx"
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10   # stay within the installed runtime's support
        onnx.save(model, str(other))
        with pytest.raises(ValueError, match="signature"):
            TgDcm.load(other)


@needs_model
class TestInference:
    def test_tilt_accuracy_on_real_fixture(self, tg, ds):
        q = tg.predict(ds.gyro, ds.accel, ds.dt)
        assert q.shape == (len(ds), 4)
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-6)
        _, tilt, _, _ = heading_aligned_errors(q, ds.q_ref, ds.valid)
        tilt_rmse = np.rad2deg(np.sqrt(np.mean(tilt**2)))
        assert tilt_rmse < 1.0                       # measured 0.24 deg

    def test_streaming_matches_batch(self, tg, ds):
        n = 300
        q_batch = tg.predict(ds.gyro[:n], ds.accel[:n], ds.dt)
        tg.reset()
        q_stream = np.stack([tg.step(ds.gyro[k], ds.accel[k], ds.dt)
                             for k in range(n)])
        np.testing.assert_allclose(q_stream, q_batch, atol=1e-5)

    def test_reset_restarts_the_stream(self, tg, ds):
        tg.reset()
        first = tg.step(ds.gyro[0], ds.accel[0], ds.dt)
        tg.step(ds.gyro[1], ds.accel[1], ds.dt)
        tg.reset()
        again = tg.step(ds.gyro[0], ds.accel[0], ds.dt)
        np.testing.assert_allclose(again, first, atol=1e-12)

    def test_input_validation(self, tg):
        with pytest.raises(ValueError):
            tg.predict(np.zeros((10, 3)), np.zeros((9, 3)), 0.01)
        with pytest.raises(ValueError):
            tg.predict(np.full((10, 3), np.nan), np.zeros((10, 3)), 0.01)
        with pytest.raises(ValueError):
            tg.step([0.0, 0.0, 0.0], [0.0, 0.0, 9.8], 0.0)


@needs_model
class TestFusion:
    """TG-DCM as a dynamics-robust tilt source for the classical ESKF."""

    def test_tilt_direction_geometry(self, tg, ds):
        q = tg.predict(ds.gyro[:500], ds.accel[:500], ds.dt)
        up_body = TgDcm.tilt_direction(q)
        # must agree with the ground truth's body-frame up direction
        up_true = np.stack([quat.rotate_frame(ds.q_ref[k], UP) for k in range(500)])
        ang = np.rad2deg(np.arccos(np.clip(np.sum(up_body * up_true, axis=1), -1, 1)))
        assert np.sqrt(np.mean(ang**2)) < 1.5

    def test_nn_aiding_matches_accel_on_clean_data(self, tg, ds):
        """On clean data the learned tilt is at least as accurate as gated
        raw-accelerometer aiding (measured 0.21 vs 0.28 deg on this trial)."""
        q0 = ds.q_ref[0]
        up_nn = TgDcm.tilt_direction(tg.predict(ds.gyro, ds.accel, ds.dt))

        def make(d):
            return Eskf(gyro_noise_density=0.005, gyro_bias_walk=1e-5, q0=q0,
                        nav_frame="ENU", gate=GatePolicy(confidence=0.999))

        r_accel = replay_attitude(ds, make, lambda f, d, k: f.update_direction(
            UP, ds.accel[k], sigma=0.05, sensor_id="accel"))
        r_nn = replay_attitude(ds, make, lambda f, d, k: f.update_direction(
            UP, up_nn[k], sigma=0.03, sensor_id="tg_dcm"))
        assert r_nn.tilt_rmse_deg <= r_accel.tilt_rmse_deg + 0.05
        assert r_nn.tilt_rmse_deg < 0.5

    def test_input_corruption_bypasses_gating_documented_caveat(self, tg, ds):
        """Regression pin for the documented caveat: corruption entering the
        network's *input* emerges as smooth bias the innovation gate cannot
        reject, whereas the classical accelerometer path rejects it at the
        gate. If this inverts, the docs must change."""
        rng = np.random.default_rng(3)
        spiked = ds.accel.copy()
        idx = rng.choice(len(ds), size=len(ds) // 20, replace=False)
        spiked[idx] += rng.choice([-1, 1], (idx.size, 3)) * 25.0

        q0 = ds.q_ref[0]
        up_nn = TgDcm.tilt_direction(tg.predict(ds.gyro, spiked, ds.dt))

        def make(d):
            return Eskf(gyro_noise_density=0.005, gyro_bias_walk=1e-5, q0=q0,
                        nav_frame="ENU", gate=GatePolicy(confidence=0.999))

        r_accel = replay_attitude(ds, make, lambda f, d, k: f.update_direction(
            UP, spiked[k], sigma=0.05, sensor_id="accel"))
        r_nn = replay_attitude(ds, make, lambda f, d, k: f.update_direction(
            UP, up_nn[k], sigma=0.03, sensor_id="tg_dcm"))
        assert r_accel.rejection_rate > 0.01        # the gate caught the spikes
        assert r_accel.tilt_rmse_deg < r_nn.tilt_rmse_deg
        assert r_nn.rejection_rate < r_accel.rejection_rate  # smooth bias slips through

    def test_fusion_keeps_estimator_contracts(self, tg, ds):
        """Fused through update_direction, TG-DCM gets gating/health/NIS like
        any other sensor — nothing bypasses the estimator contracts."""
        q_nn = tg.predict(ds.gyro, ds.accel, ds.dt)
        up_nn = TgDcm.tilt_direction(q_nn)
        f = Eskf(gyro_noise_density=0.005, gyro_bias_walk=1e-5, q0=ds.q_ref[0],
                 nav_frame="ENU", gate=GatePolicy())
        for k in range(400):
            f.predict(ds.gyro[k], ds.dt)
            f.update_direction(UP, up_nn[k], sigma=0.03, sensor_id="tg_dcm")
        assert "tg_dcm" in f.innovation_stats
        assert f.last_update is not None and f.last_update.sensor_id == "tg_dcm"
        assert f.health.name in ("HEALTHY", "UNOBSERVABLE")
