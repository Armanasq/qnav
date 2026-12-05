# Sensor timing and the fusion pipeline

**Audience:** users feeding real, asynchronous sensor streams to an
estimator. **Prerequisites:** [estimator contracts](estimators.md)
(`Measurement`, snapshots). **Outcome:** you know exactly what
`FusionPipeline` does with a duplicate, a gap, a late measurement, and a
clock jump — and what it refuses to guess.

## The problem

Estimator APIs assume ordered, synchronized samples. Real streams are not:
sensors run at different rates, packets arrive late or twice, clocks jump.
`qnav.filters.pipeline.FusionPipeline` wraps one stepwise estimator and owns
these timing concerns, so the estimator's math stays free of them.

Every call returns a `ProcessReport` stating what was done (`applied`,
`action`, `reason`, `dt`, `replayed_events`, `gap`) — nothing is dropped
silently.

## Construction and configuration

```python
import numpy as np
from qnav.filters import Eskf, FusionPipeline, Measurement

est = Eskf(gyro_noise_density=0.005)
pipe = FusionPipeline(
    est,
    max_lag=0.5,              # seconds of state history kept for replay
    max_gap=0.1,              # gyro gaps above this are flagged (still propagated)
    discontinuity_tol=1e-9,   # backward time within this = duplicate; beyond = error
)
pipe.register_handler(
    "accel",
    lambda f, m: f.update_gravity(m.value, sigma=0.05,
                                  timestamp=m.timestamp, sensor_id=m.sensor_id),
)
```

Handlers define how each `sensor_id`'s measurements are fused; the
estimator's own gating and reporting apply unchanged. A measurement for an
unregistered sensor raises `KeyError` — routing is never guessed.

## Gyro path

`process_imu(omega, t)` derives `dt` from consecutive timestamps (variable
rates are the normal case, not an error):

| Input condition | Behavior |
|---|---|
| first sample | initializes the clock, no propagation (`action="init"`) |
| `t` increases | propagate with true `dt`; `gap=True` when `dt > max_gap` |
| `t` equal (within `discontinuity_tol`) | dropped as duplicate |
| `t` decreases beyond tolerance | raises `ClockDiscontinuityError` |

A large gap is propagated with the true `dt` — the covariance grows
accordingly — and flagged so the caller can decide whether that stream is
still trustworthy. The pipeline does not fabricate intermediate samples.

## Measurement path

`process_measurement(m: Measurement)` applies a per-sensor time offset
(`set_time_offset`, also the hook for online offset estimation), then:

```mermaid
flowchart TD
    A[Measurement] --> B{seen sensor_id + sequence_id?}
    B -- yes --> D1[drop: duplicate]
    B -- no --> C{t_meas vs window}
    C -- "older than max_lag / history" --> D2[drop: too_old]
    C -- "t_meas ≥ newest gyro time" --> E[apply at current state]
    C -- "inside history window" --> F[rollback to snapshot ≤ t_meas]
    F --> G[merge measurement into event log by time]
    G --> H[replay IMU + measurements in order]
```

Replay restores the estimator from a snapshot taken at each gyro step and
re-applies every subsequent event with the late measurement merged in at its
true time. The result is **bit-exact** with having received the measurement
in order — asserted, not assumed, by
`tests/test_pipeline.py::TestDelayedReplay::test_replay_equals_in_order_processing`.

```python
import numpy as np
from qnav.filters import Eskf, FusionPipeline, Measurement

pipe = FusionPipeline(Eskf(gyro_noise_density=0.005), max_lag=0.5)
pipe.register_handler(
    "accel",
    lambda f, m: f.update_gravity(m.value, sigma=0.05,
                                  timestamp=m.timestamp, sensor_id=m.sensor_id),
)
pipe.process_imu(np.zeros(3), 0.00)
for k in range(1, 11):
    pipe.process_imu(np.zeros(3), 0.01 * k)

late = Measurement(value=np.array([0.0, 0.0, -9.81]),
                   timestamp=0.05, sensor_id="accel", sequence_id=7)
r = pipe.process_measurement(late)      # arrived at t=0.10, stamped t=0.05
assert r.action == "replay" and r.replayed_events > 0
```

## Interpolation

`attitude_at(t)` returns the SLERP-interpolated attitude at any time inside
the history window — exact at snapshot times, geodesic between them, and an
error outside the window. Covariance is **not** interpolated: interpolating
`P` between correlated states has no defensible semantics, so the pipeline
does not offer it.

## Constraints and trade-offs

- History cost: one estimator snapshot per gyro sample within `max_lag`.
  For a 6-state ESKF at 400 Hz with `max_lag=0.5` that is 200 small deep
  copies — fine; for the 15-state filter at 1 kHz, budget it or shorten the
  lag.
- Duplicate detection keys on `(sensor_id, sequence_id)` over a bounded
  window (4096 entries). Streams without sequence numbers only get the
  gyro-timestamp duplicate check.
- Replay assumes handlers are deterministic functions of
  `(estimator, measurement)`; a handler with hidden state breaks the
  bit-exactness contract.
- A measurement stamped in the future (relative to the newest gyro sample)
  is applied at the current state, not deferred — the pipeline holds no
  measurement queue.
