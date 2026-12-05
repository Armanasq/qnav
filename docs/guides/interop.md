# Interoperability

**Audience:** users bridging qnav to SciPy, tabular sensor logs, or the
TG-DCM learned attitude network. **Prerequisites:**
[conventions](../conventions.md) §1 (quaternion layout). **Outcome:** you
can move rotations and recordings across library boundaries without
convention loss, and you know what each optional dependency buys.

The core package stays NumPy-only. Everything in `qnav.interop` imports its
external dependency lazily and raises `ImportError` naming the extra when
it is missing:

```text
pip install "qnav[interop]"    # scipy + pandas
pip install "qnav[datasets]"   # h5py (benchmark HDF5 loaders)
pip install "qnav[tgdcm]"      # onnxruntime (TG-DCM inference)
```

ROS 2 and GTSAM adapters are deliberately absent: qnav does not ship
adapter code its CI cannot execute against the real packages.

## SciPy rotations

qnav stores quaternions scalar-first `[w, x, y, z]`; SciPy stores
scalar-last `[x, y, z, w]`. `qnav.interop.scipy_rotation` converts without
touching the physical rotation, and round-trips are deterministic under the
double cover (results are canonicalized to `w ≥ 0`):

```python
import numpy as np
from qnav.attitude import quaternion as quat
from qnav.interop.scipy_rotation import from_scipy, to_scipy

q = quat.exp(np.array([0.0, 0.0, np.pi / 3]))
rot = to_scipy(q)                        # scipy.spatial.transform.Rotation
v = np.array([1.0, 0.0, 0.0])
np.testing.assert_allclose(rot.apply(v), quat.rotate_vector(q, v), atol=1e-12)
np.testing.assert_allclose(from_scipy(rot), q, atol=1e-14)
```

`to_scipy` rejects non-unit quaternions instead of normalizing them — a
norm violation is an error signal, not a formatting problem.

## Tabular sensor logs

`qnav.interop.datasets` produces one validated shape, `ImuData`
(monotonic timestamps, `(N, 3)` gyro/accel, optional magnetometer), from
CSV (NumPy only — no pandas needed) or a pandas `DataFrame`. Column
positions and names are explicit parameters; qnav never guesses which
column is which. Rows with non-finite values are **rejected** unless
`drop_bad_rows=True`, and the drop count is reported on the result:

```python
import numpy as np
from pathlib import Path
from qnav.interop.datasets import load_imu_csv

path = Path("/tmp/qnav_doc_imu.csv")
path.write_text("t,gx,gy,gz,ax,ay,az\n"
                "0.00,0.1,0.0,0.0,0.0,0.0,-9.81\n"
                "0.01,0.1,0.0,0.0,0.0,0.0,-9.81\n")
d = load_imu_csv(path)                   # defaults match this column order
assert len(d) == 2 and d.dropped_rows == 0
```

## TG-DCM learned attitude

`qnav.interop.tg_dcm` runs the TG-DCM 6-axis attitude network (2-layer GRU,
yaw-invariant tilt supervision) from an ONNX graph exported from the
released EMA weights — input normalization embedded, GRU hidden state
exposed, no executable code in the model file, torch not required.
Equivalence with the source weights (5.7e-7) and accuracy against optical
ground truth (0.24° tilt RMSE on the RepoIMU fixture) are pinned in
`tests/test_tg_dcm.py`.

Three usage levels, one class:

```python
import numpy as np
from qnav.interop.tg_dcm import TgDcm, default_model

if default_model().exists():
    tg = TgDcm.load()
    # 1. batch: whole recording in, quaternion sequence out
    n = 50
    gyro = np.zeros((n, 3)); accel = np.tile([0.0, 0.0, 9.81], (n, 1))
    q_seq = tg.predict(gyro, accel, dt=0.01)

    # 2. streaming: explicit per-instance hidden state
    tg.reset()
    q_k = tg.step(gyro[0], accel[0], 0.01)

    # 3. fusion: the observable (tilt) channel into a classical estimator
    up_body = TgDcm.tilt_direction(q_k)   # feed to update_direction([0,0,1], ...)
    assert abs(np.linalg.norm(up_body) - 1) < 1e-9
```

### What to fuse, and why

Six-axis input cannot observe absolute yaw, so the network's heading is a
free gauge. Its *observable* output is tilt; `tilt_direction` extracts it as
a body-frame up vector to fuse through the standard gated update path —
where it receives NIS, gating, and health reporting like a physical sensor.

Measured trade-off (regression-pinned): on clean data the learned tilt
outperforms gated raw-accelerometer aiding by a small margin (0.21° vs
0.28° on the fixture). But corruption entering the **network's input** —
spikes, saturation — is absorbed into its recurrent state and emerges as a
smooth bias the innovation gate cannot see (2.8° vs the classical gated
path's 0.28° under injected spikes). Screen the network's input stream
(`qnav.filters.robust.detect_saturation`) rather than relying on the
estimator gate alone.

Model path resolution: `$QNAV_TGDCM_MODEL`, else the in-repo
`qnav/TG-DCM/checkpoints/tg_dcm.onnx`. `TgDcm.load` checks the graph's
input/output signature and refuses foreign ONNX files up front. The model
file ships in the repository, not in the wheel.
