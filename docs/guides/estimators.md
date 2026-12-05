# Estimator contracts and robustness

**Audience:** anyone fusing measurements through a qnav filter and anyone
monitoring one in operation. **Prerequisites:** the
[conventions](../conventions.md) for quaternion and error definitions.
**Outcome:** you can read every decision an estimator made, configure how it
rejects bad measurements, and recover it after a failure.

## Why contracts exist

A recursive estimator that only returns a state estimate hides the questions
an integrator has to answer: *did it use my measurement? why not? is its
covariance still meaningful? can I roll it back?* qnav answers these through
shared types in `qnav.filters.contracts` and a shared lifecycle in
`qnav.filters.base.EstimatorLifecycle`, implemented once and inherited by
every filter — the ten attitude filters, `LeftInvariantEskf`, and the
15-state `NavEskf` all report through the same objects.

## The measurement update, end to end

Every covariance-bearing update in qnav — attitude direction updates,
navigation position/velocity updates, all fourteen
[measurement models](navigation.md#measurement-models) — passes through one
kernel, `qnav.filters._kalman.gated_joseph_update`:

```mermaid
flowchart TD
    A[innovation ν, H, R] --> B["NIS = νᵀS⁻¹ν"]
    B --> C{gate?}
    C -- "no gate configured" --> F[Kalman update]
    C -- "NIS ≤ threshold" --> D[robust weight w]
    C -- "NIS > threshold, reject" --> R1[record rejection<br/>state untouched]
    C -- "NIS > threshold, inflate" --> D
    D --> E["R ← R / w"]
    E --> F
    F --> G[Joseph-form P update<br/>+ symmetrization]
    G --> H[error injection]
    H --> I[UpdateResult recorded]
    R1 --> I
```

The result of every call is an `UpdateResult` stored on the estimator:

```python
import numpy as np
from qnav.filters import Eskf, GatePolicy

f = Eskf(gyro_noise_density=0.005, nav_frame="NED",
         gate=GatePolicy(confidence=0.997, on_gate="reject"))
f.predict(np.zeros(3), 0.01)
f.update_gravity(np.array([0.0, 0.0, -9.81]), sigma=0.02)

r = f.last_update
assert r.accepted
assert r.innovation.shape == (3,)          # measured minus predicted
assert r.innovation_covariance.shape == (3, 3)
assert r.nis >= 0.0                        # chi-square(3) for a consistent filter
assert r.state_correction.shape == (6,)    # [dtheta, dbias] applied this update
assert r.sensor_id == "accel"
```

Per-sensor history accumulates in `innovation_stats` — counts, rejection
streaks, mean NIS, and a sliding NIS window used for divergence detection.

`Measurement` is the carrier for timestamped observations handed to the
[fusion pipeline](timing.md). It is deeply immutable: arrays are copied and
write-protected at construction, covariance must be symmetric positive
semidefinite, and `sequence_id` must be non-negative. A frozen dataclass
holding mutable arrays would not protect replay determinism; this one does.

## Gating and robust losses

`GatePolicy` is immutable and set at construction. Its fields compose:

| Field | Values | Effect |
|---|---|---|
| `confidence` | (0, 1), default 0.997 | chi-square gate threshold `chi2_quantile(dim, confidence)` |
| `on_gate` | `"reject"` (default) | NIS above threshold: state untouched, `rejection_reason="nis_gate"` |
| | `"inflate"` | NIS above threshold: measurement noise scaled by `nis/threshold`, update applied with reduced trust |
| `loss` | `"none"`, `"huber"`, `"cauchy"`, `"tukey"` | multiplicative de-weighting of *accepted* measurements from the per-axis Mahalanobis distance |
| `loss_scale` | positive float or `None` | tuning constant; `None` selects the 95%-efficiency defaults (1.345 / 2.385 / 4.685) |

`chi2_quantile` is exact for one and two degrees of freedom and uses the
Wilson–Hilferty approximation above (within ~1% at gating confidences) —
no SciPy dependency. Accuracy is pinned against reference values in
`tests/test_robust.py`.

The recorded `nis` is always the pre-inflation value tested against the
gate; `innovation_covariance` is the `S` actually used. With no gate
configured, behavior is a plain Kalman update — gating is strictly opt-in.

<figure markdown>
![Magnetometer NIS against the chi-square gate during an injected disturbance](../assets/figures/gating_nis_light.svg#only-light)
![Magnetometer NIS against the chi-square gate during an injected disturbance](../assets/figures/gating_nis_dark.svg#only-dark)
<figcaption>Real 40 s RepoIMU recording with a constant iron-disturbance
vector added to the magnetometer for 10 s (shaded). The disturbance pushes
the magnetometer NIS to ~5× the chi-square(3) gate and every sample in the
window is rejected (top); the gated filter's tilt error stays below 0.6°,
while the ungated filter reaches 7.7° during the disturbance and still
carries ~1.4° residual error ten seconds after it ends (bottom).
Regenerate with docs/.visualization_sources/fig_gating_nis.py.</figcaption>
</figure>

## Sensor quarantine

`SensorMonitor` adds hysteresis around a persistently failing sensor:

```mermaid
stateDiagram-v2
    [*] --> Active
    Active --> Quarantined: quarantine_after consecutive rejections
    Quarantined --> Quarantined: any rejection resets recovery count
    Quarantined --> Active: recover_after consecutive in-gate evaluations
```

While quarantined, measurements are still evaluated (innovation and NIS are
computed and recorded with `rejection_reason="quarantine"`) but never fused —
the monitor observes the sensor's recovery without letting it touch the
state. `timed_out(now)` additionally flags a sensor whose last sample is
older than a configured age; detection only, the response is the caller's.

```python
from qnav.filters import SensorMonitor

m = SensorMonitor(quarantine_after=2, recover_after=2, timeout=0.5)
assert m.note_measurement(False) is False   # rejection 1
assert m.note_measurement(False) is False   # rejection 2 -> quarantined
assert m.quarantined
assert m.note_measurement(True) is False    # evaluated, not fused (1 of 2)
assert m.note_measurement(True) is True     # released and fused
```

Attach monitors per measurement stream with `set_monitor(sensor_id, monitor)`
on `Eskf`, `LeftInvariantEskf`, or `NavEskf`.

## Health

The `health` property grades the estimator from its own records:

| State | Trigger (checked in this order) |
|---|---|
| `INVALID` | non-finite state, or covariance non-finite / asymmetric / indefinite |
| `INITIALIZING` | no measurement recorded yet |
| `DIVERGING` | any sensor's sliding-window mean NIS exceeds 5× its innovation dimension over ≥ 10 samples |
| `DEGRADED` | any sensor has ≥ 3 consecutive rejections |
| `UNOBSERVABLE` | (`Eskf`, `NavEskf`) all recently fused directions collinear within 5° — rotation about that axis is unconstrained |
| `HEALTHY` | none of the above |

Health is derived, never asserted: there is no code path that sets a flag to
mask degradation.

## Lifecycle: reset, snapshot, restore

Every estimator captures its as-constructed state automatically after
`__init__` completes:

```python
from qnav.filters import Eskf
import numpy as np

f = Eskf(gyro_noise_density=0.005)
f.predict(np.array([0.1, 0.0, 0.0]), 0.01)

snap = f.snapshot(timestamp=0.01)     # deep copy, type-tagged
f.predict(np.array([0.5, 0.0, 0.0]), 0.01)
f.restore(snap)                       # exact rollback

f.reset()                             # deterministic as-constructed state
assert f.health.name == "INITIALIZING"
```

`restore` refuses snapshots from a different estimator type. Snapshots are
what the [fusion pipeline](timing.md) uses for delayed-measurement replay,
so rollback exactness is load-bearing and tested.

## Recovery actions (`Eskf`)

When health degrades, the estimator exposes explicit recovery instead of
hidden self-repair:

- `inflate_covariance(factor, attitude_only=False)` — admit larger
  corrections from subsequent measurements.
- `reinitialize_from_vectors(f_body, m_body, m_ref, keep_bias=True)` —
  deterministic attitude re-solve (FQA), attitude covariance reset, bias
  preserved or reset, update history cleared. NED frames only; raises
  `NotImplementedError` for ENU.
- `restore(snapshot)` — rollback to a known-good state.

## Limits

- Gating protects against measurement outliers, not against corrupted
  *inputs to prediction* (a bad gyro stream biases the state between
  updates); screen inputs with `qnav.filters.robust.detect_saturation`.
- `DIVERGING` uses a fixed 5×dim window heuristic. It flags sustained
  mistuning; it is not a statistical test with a stated false-alarm rate —
  use `qnav.metrics.nees_bounds` offline for calibrated consistency checks.
- Quarantine counts consecutive gate outcomes; under `on_gate="inflate"`
  nothing is ever rejected, so monitors never trigger with that policy.
