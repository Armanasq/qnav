# Tutorial: the 15-state ESKF through a GNSS outage

**Objective:** run `NavEskf` on a full aided-inertial scenario — IMU
prediction at 100 Hz, GNSS position fixes at 1 Hz, a 30 s outage in the
middle — and read what the filter's covariance says about it.
**Prerequisites:** the [navigation guide](../guides/navigation.md) for the
state definition and measurement models. **Data:** *simulated.* This
tutorial uses a synthetic static scenario because it needs a truth
trajectory, controllable sensor errors, and a scriptable outage; every
error number below is against known truth, which no real dataset in the
repository provides for position.

## 1. The scenario

A stationary vehicle at 45° N, 100 m altitude. The IMU is MEMS-grade with
deliberately injected constant biases the filter does not know about —
2×10⁻⁴ rad/s on the x-gyro, 5×10⁻³ m/s² on the x-accelerometer — plus
white noise at the densities the filter *is* configured with. GNSS delivers
position at 1 Hz until t = 30 s, goes dark for 30 s, and returns at t = 60 s.

```python
import numpy as np
from qnav.attitude import quaternion as quat
from qnav.frames.earth import gravity_vector
from qnav.nav import NavEskf, NavState

LAT0, LON0, H0 = np.deg2rad(45.0), 0.0, 100.0
DT = 0.01

g_n = gravity_vector(LAT0, H0, frame="NED")     # [0, 0, +g], Somigliana
f_true = -g_n                                   # static, level: f_b = -g_n
bg = np.array([2e-4, 0.0, 0.0])                 # unknown gyro bias [rad/s]
ba = np.array([5e-3, 0.0, 0.0])                 # unknown accel bias [m/s^2]

f = NavEskf(
    NavState(q=quat.identity(), p=[LAT0, LON0, H0], frame="NED"),
    gyro_noise_density=0.002, accel_noise_density=0.02,
    gyro_bias_walk=1e-6, accel_bias_walk=1e-5,
)
print(f.state.frame, f.position_std)            # meters, from P
```

The truth trajectory is trivial (nothing moves), which is precisely the
point: every meter of position error the filter accumulates is sensor
error propagated through the mechanization, not unmodeled dynamics.

## 2. Run it

`GnssPosition` takes geodetic `[lat, lon, h]` for NED states; the
measurement noise is expressed in meters per component and converted
through the local Earth radii by the model:

```python
import numpy as np
from qnav.attitude import quaternion as quat
from qnav.frames.earth import gravity_vector, meridian_radius, transverse_radius
from qnav.nav import NavEskf, NavState
from qnav.nav.measurements import GnssPosition

LAT0, LON0, H0 = np.deg2rad(45.0), 0.0, 100.0
DT, T_END, OUTAGE = 0.01, 90.0, (30.0, 60.0)
rng = np.random.default_rng(7)

g_n = gravity_vector(LAT0, H0, frame="NED")
f_true = -g_n
bg, ba = np.array([2e-4, 0.0, 0.0]), np.array([5e-3, 0.0, 0.0])
M = float(meridian_radius(LAT0)) + H0
N = (float(transverse_radius(LAT0)) + H0) * np.cos(LAT0)

f = NavEskf(
    NavState(q=quat.identity(), p=[LAT0, LON0, H0], frame="NED"),
    gyro_noise_density=0.002, accel_noise_density=0.02,
    gyro_bias_walk=1e-6, accel_bias_walk=1e-5,
)

n = int(T_END / DT)
err_h = np.empty(n)
sig3 = np.empty(n)
for k in range(n):
    t = k * DT
    gyro = bg + 0.002 / np.sqrt(DT) * rng.standard_normal(3)
    accel = f_true + ba + 0.02 / np.sqrt(DT) * rng.standard_normal(3)
    f.predict(gyro, accel, DT)

    on_fix = abs(t - round(t)) < DT / 2 and t > 0 and not (OUTAGE[0] <= t < OUTAGE[1])
    if on_fix:
        meas = np.array([LAT0 + rng.normal(0, 1.5) / M,
                         LON0 + rng.normal(0, 1.5) / N,
                         H0 + rng.normal(0, 3.0)])
        f.update_measurement(GnssPosition(), meas,
                             sigma=np.array([1.5, 1.5, 3.0]), sensor_id="gnss")

    dlat, dlon = float(f.state.p[0]) - LAT0, float(f.state.p[1]) - LON0
    err_h[k] = np.hypot(dlat * M, dlon * N)
    sig3[k] = 3.0 * float(np.hypot(f.position_std[0], f.position_std[1]))

t_axis = np.arange(n) * DT
in_out = (t_axis >= OUTAGE[0]) & (t_axis < OUTAGE[1])
print(f"aided error   : {err_h[t_axis < 30].max():.2f} m max")
print(f"outage error  : {err_h[in_out].max():.1f} m max, "
      f"3-sigma reached {sig3[in_out].max():.0f} m")
print(f"post-recovery : {err_h[t_axis > 65].max():.2f} m max")
assert err_h[t_axis < 30].max() < 5.0
assert np.all(err_h[in_out] < sig3[in_out])      # honest covariance
assert err_h[t_axis > 65].max() < 5.0
```

<figure markdown>
![Horizontal position error and the filter 3-sigma envelope through a 30-second GNSS outage](../assets/figures/gnss_outage_light.svg#only-light)
![Horizontal position error and the filter 3-sigma envelope through a 30-second GNSS outage](../assets/figures/gnss_outage_dark.svg#only-dark)
<figcaption>The run above: while aided, error and envelope both sit at the
GNSS noise level; during the outage the error grows to ~100 m in 30 s —
ordinary MEMS free-inertial drift — and stays inside the filter's own
3σ envelope the whole way; the first fixes after recovery pull the state
back within seconds. Regenerate with
docs/.visualization_sources/fig_gnss_outage.py.</figcaption>
</figure>

## 3. Read the run

Three behaviors in that plot are the whole aided-INS story:

- **Aided, the envelope is flat.** GNSS bounds position error directly;
  the steady-state 3σ tracks the fix noise, not the IMU grade.
- **Unaided, error grows super-linearly.** The dominant term is the
  *unestimated part* of the accelerometer bias and the tilt error
  integrating twice into position. ~100 m in 30 s is the expected order
  for this sensor class; a tactical-grade IMU changes the constants, not
  the shape.
- **The envelope grows with the error.** `assert np.all(err_h < sig3)`
  is the operationally important property: the filter *knows* it is
  drifting. A consumer of `position_std` can decide when the estimate has
  degraded past usefulness — without ground truth.

## 4. What a static scenario hides

Honesty about the simulation's limits:

- **No observability stress.** Static + position fixes leaves yaw and the
  yaw gyro bias unobservable (`health` reports it; see the
  [navigation guide](../guides/navigation.md#observability-plainly)). A
  maneuvering trajectory would excite them — and also introduce
  trajectory-tracking errors this scenario deliberately excludes.
- **Biases are constants here.** Real biases walk and respond to
  temperature; that is what `gyro_bias_walk`/`accel_bias_walk` model, and
  the [noise-identification tutorial](noise_identification.md) is how you
  measure the inputs.
- **Outage recovery is gated reality.** The first fix after recovery has
  a large innovation. It passes the gate here because the covariance grew
  honestly during the outage — a filter with an overconfident P would
  *reject* the recovering fix. If you clamp or underestimate covariance,
  outage recovery is where it bites.

Longer outages, other aiding (baro, ZUPT, odometry): every model in the
[measurement table](../guides/navigation.md#measurement-models) plugs into
the same `update_measurement` call used above.
