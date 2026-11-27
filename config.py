"""Single source of truth for the comparison.

Section 1 holds the EXPERIMENT VARIABLES: the only values you change to
compare the controllers.  Every script reads them:
    run_local_lqr.py   balance, local-linearization LQR
    run_koopman.py     balance, Koopman LQR (one controller per observable set)
    run_tracking.py    tracking a letter, all controllers
Everything after section 1 is held FIXED across every comparison.

DFKI conventions (SymbolicDoublePendulum, formulas="UnderactuatedLecture"):
  * state  x = [q1, q2, dq1, dq2]
  * q1 = 0      -> link 1 hangs straight DOWN (potential = -r1*cos(q1))
  * q2          -> angle of link 2 RELATIVE to link 1
  * positive angles are counter-clockwise; tip 1 = (l1 sin q1, -l1 cos q1)
  * DFKI writes  M qdd + C qd - G + F = u,  i.e. DFKI's G = -g(q) in
    the notation M qdd + C qd + g(q) + F(qd) = u
  * F(qd) = b * qd + cf * atan(100 qd)
  * `inertia` is the link inertia about its JOINT axis
"""
import numpy as np

# =====================================================================
# 1. EXPERIMENT VARIABLES  (change these; both simulations follow)
# =====================================================================
# Every run starts at   x0 = x* + [dq1, dq2, v1, v2]   and is scored on
# whether it reaches x* (success) and at what cost J.  For a given
# condition, the two simulations differ ONLY in the controller.

# --- (a) Initial angles: Experiment 1 -------------------------------
# (dq1, dq2) on an N x N grid; every controller runs from every point.
MAP_N = 31                   # grid points per axis -> 31 x 31 = 961 starts
MAP_RANGE = np.pi            # dq1, dq2 in [-MAP_RANGE, MAP_RANGE] rad
# The maps are also summarized by distance of the start from upright,
# sqrt(dq1^2 + dq2^2): "is Koopman better close to the target or far away?"
DISTANCE_EDGES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5]   # rad, band edges

# --- (b) Observables: Experiment 2 ------------------------------------
# One Koopman controller per observable set z = psi(dx) = [dx ; extras]:
#   "poly1"  state only (= DMDc)                               N = 4
#   "poly2"  + all degree-2 products of the scaled error       N = 14
#   "poly3"  + all degree-3 products                           N = 34
#   "trig1"  + sin dq1, sin(dq1+dq2), sin dq2, 1 - cos dq2     N = 8
#   "trig2"  + trig1 + sin dq2 * qd_i qd_j, (1 - cos dq2) dq_i N = 13
# Local LQR has no observables (psi = dx, Taylor model).
# The comparison is local linearization vs trig Koopman (observables
# sin / cos terms of the equations of motion: gravity G(q), mass matrix M(q)).
#   trig1  the Koopman model under study
#   poly1  state only: data alone, no new observables.  Kept as a check: it
#          reproduces local LQR, so trig's gain comes from its observables
# poly2, poly3, trig2 are fitted for the prediction figure only.
OBSERVABLES = ["poly1", "trig1"]

# --- (c) Main condition (used by Experiments 1 and 2) -----------------
TORQUE_LIMIT_MAIN = [4.0, 1.0]   # N m; ideal plant only (holding torque is ~4.2 N m)
INIT_VELOCITY_MAIN = (0.0, 0.0)  # rad/s, (qd1, qd2) at t = 0

# --- (d) Robustness: change ONE variable at a time, rest at main ------
TORQUE_SCALE_SWEEP = [0.9, 1.1, 1.25]   # x the main torque limit
                                        # -> [3.6, 0.9], [4.4, 1.1], [5.0, 1.25] N m
INIT_VELOCITY_SWEEP = [(2.0, 0.0), (-2.0, 0.0), (0.0, 3.0), (3.0, -3.0)]  # rad/s

# --- (e) Model error: balance and tracking -----------------------------
# Physics-based designs (local LQR, TVLQR, inverse-dynamics feedforward)
# use a model whose link masses and inertias are scaled by this factor.
# The simulated plant and the Koopman training data keep the true masses,
# so this tests "physics model wrong, data right".
MODEL_ERROR_MAIN = 1.0                 # 1.0 = exact model
MODEL_ERROR_SWEEP = [0.8, 1.2]
# Which links the error is applied to:
#   "both"      both links scaled together.  Gravity and inertia scale alike,
#               so the linear model A_c is unchanged and only B_c -> B_c / s:
#               the same as a +-20% feedback gain, which LQR tolerates easily
#               (local LQR 88.6 / 90.8 / 95.5% at x0.8 / x1 / x1.2).
#   "elbow"     link 2 only (or "shoulder": link 1 only).  The mass RATIO is
#               wrong, so A_c itself changes: a wrong model SHAPE, the harder
#               test of "data vs physics".
MODEL_ERROR_LINKS = "elbow"

# --- (f) Plant change: BOTH experiments (balance and tracking) ---------
# The SIMULATED arm's link masses and inertias are scaled; every controller
# and the Koopman training data stay at the nominal plant, so all
# controllers are equally blind to the change.
PLANT_MASS_MAIN = 1.0                  # 1.0 = nominal arm
PLANT_MASS_SWEEP = [0.8, 1.2]          # -20% / +20% mass

# --- (g) Sensor noise level: BOTH experiments ---------------------------
# Measurement noise std on [q1, q2, qd1, qd2] = level x NOISE_BASE
# (NOISE_BASE: 14-bit encoder angles, numerically differentiated velocity).
# Noisy conditions always run in DFKI's simulator.
NOISE_BASE = [0.001, 0.001, 0.05, 0.05]   # rad, rad, rad/s, rad/s
NOISE_LEVEL_MAIN = 0.0                 # 0 = perfect measurement
NOISE_LEVEL_SWEEP = [1.0, 3.0]

# --- (i) Elbow link length: balance -----------------------------------------
# The SIMULATED arm's link 2 (length, centre of mass, inertia) is scaled; the
# controllers and the Koopman data stay at the nominal arm (all blind, as in
# (f)).  A longer elbow link raises the gravity torque at the shoulder,
#   tau_g = g [ (m1 r1 + m2 l1) sin dq1 + m2 r2 sin(dq1 + dq2) ],
# so fewer starts stay within the 4 N m shoulder limit (see torque_boundary.png).
ELBOW_LENGTH_MAIN = 1.0                # x nominal link 2 (0.2 m)
ELBOW_LENGTH_SWEEP = [0.75, 1.25]      # 0.15 m / 0.25 m

# --- Which robustness variables are run --------------------------------
# Model error (e) asks "when does data beat physics?"; sensor noise (g) and
# elbow length (i) ask how measurement error and the gravity torque demand
# change the recoverable region.  Noisy maps run in DFKI's simulator (slow).
# Also available: "torque", "velocity", "plant".
ROBUSTNESS = ["model", "noise", "length"]   # balance (run_local_lqr.py, run_koopman.py)
TRACK_ROBUSTNESS = ["model", "noise"]  # tracking (run_tracking.py).  Not "length": a
                                       # longer elbow also moves the tip (kinematics),
                                       # so the letter error would mix two effects

# --- (h) Experiment 3: drawing a letter (tracking a continuous path) -----
# Letter SIZE sweep = the same "small vs large region" question as the balance
# maps.  Only the size changes: same letters, same centre, same torque limit,
# and the drawing time grows with the size, so the mean tip speed is the same
# (speed would be a second variable).  A bigger letter moves the joints
# further from one pose, so the linear model's error is no longer constant.
#   original 10 cm at (0, 0.40): the starting setup, kept to compare with earlier runs
#   small   10 cm  -> joints move little; the Taylor model's error ~ a constant
#   medium  20 cm
#   big     30 cm  -> tip 0.15-0.47 m from the shoulder (reach 0.1-0.5 m)
# Every Koopman model is refit on |dq| <= (largest |dq| on the path + 0.2 rad).
# Run  python run_tracking.py --check  first: torque needed vs the limit.
#   large   (old scene) letters centred ON the shoulder, the arm sweeps the
#           whole workspace.  M and PACMAN cannot be drawn there (their middle
#           point is the shoulder itself, out of reach).
# Varied: letter size (scenes), observables (TRACK_OBSERVABLES), TRACK_ROBUSTNESS.
# The tip starts at rest on the letter, draws it with minimum-jerk timing,
# then holds the last point for TRACK_HOLD seconds.
_TRACK_LETTERS = ["M", "PACMAN"]       # also available: "C", "G", "O", "X"
_TRACK_CENTER = (0.0, 0.30)            # m from the shoulder (upright tip is at 0.5 m)
_TRACK_TORQUE = [4.0, 2.0]             # N m, the same for every size.  Elbow 2, not 1:
                                       # holding link 2 level alone needs m2 g r2 = 0.98 N m,
                                       # so every letter needs 1.03-1.23 N m (--check).
                                       # Tracking tests the MODEL, not saturation.
TRACK_SCENES = {
    # the starting setup (earlier results): 10 cm higher up, the elbow bends less
    "original": dict(letters=_TRACK_LETTERS, center=(0.0, 0.40), size=0.10,
                     draw_time=2.0, torque_limit=_TRACK_TORQUE),
    # the size sweep: same centre, only the size changes
    "small":  dict(letters=_TRACK_LETTERS, center=_TRACK_CENTER, size=0.10,
                   draw_time=2.0, torque_limit=_TRACK_TORQUE),
    "medium": dict(letters=_TRACK_LETTERS, center=_TRACK_CENTER, size=0.20,
                   draw_time=4.0, torque_limit=_TRACK_TORQUE),
    "big":    dict(letters=_TRACK_LETTERS, center=_TRACK_CENTER, size=0.30,
                   draw_time=6.0, torque_limit=_TRACK_TORQUE),
    "large":  dict(letters=["C", "G", "O"], center=(0.0, 0.0), size="auto",
                   draw_time=4.0, torque_limit=[4.0, 2.0]),
}
TRACK_RUN = ["small", "medium", "big"]   # which scenes run_tracking.py runs ("original" kept, not run)
TRACK_HOLD = 1.0                       # s at rest after drawing
TRACK_OBSERVABLES = ["trig1"]          # tracking: Taylor model vs trig Koopman

# --- Which simulator runs the maps ------------------------------------
# "dfki": DFKI's own Simulator (any REALISM, ~3.5 min per 31 x 31 map on 2 cores)
# "fast": vectorized copy of the same plant (matches DFKI to ~1e-13, ~30x
#         faster, ideal sensing only; falls back to "dfki" otherwise)
MAIN_SIMULATOR = "dfki"
ROBUSTNESS_SIMULATOR = "fast"

# --- Plant and sensing switches -----------------------------------------
PLANT_PROFILE = "ideal"      # "ideal" (study plant) | "hardware" (budget rig, hardware.py)
REALISM = "ideal"            # "ideal" | "realistic" (friction, torque noise, 5 ms
                             # delay; measurement noise is the variable in (g))

# =====================================================================
# 2. FIXED for every comparison (same for both controllers)
# =====================================================================
X_STAR = np.array([np.pi, 0.0, 0.0, 0.0])   # target: both links upright
DT = 0.005                   # s, 200 Hz: control period = RK4 step in DFKI
T_FINAL = 5.0                # s per run
INTEGRATOR = "runge_kutta"

# Physical cost: used by BOTH designs and to score every trajectory
Q = np.diag([10.0, 10.0, 1.0, 1.0])
R = np.diag([1.0, 1.0])

# Success: both angle errors < ANGLE_TOL and both velocities (averaged over
# VEL_AVG_WINDOW) < VEL_TOL, held for HOLD_TIME before T_FINAL
ANGLE_TOL = 0.05             # rad
VEL_TOL = 0.2                # rad / s
HOLD_TIME = 0.5              # s
VEL_AVG_WINDOW = 0.1         # s
COST_TIE = 0.01              # |J_a / J_b - 1| below this counts as a tie

SEED = 0
GRAVITY = 9.81

# =====================================================================
# 3. Plant (fixed per profile)
# =====================================================================
if PLANT_PROFILE == "ideal":
    # Point masses at the link tips: com = length, inertia = m * l^2.
    MASS = [0.6, 0.5]            # kg
    LENGTH = [0.3, 0.2]          # m
    COM = [0.3, 0.2]             # m
    INERTIA = [MASS[0] * COM[0] ** 2, MASS[1] * COM[1] ** 2]
    MOTOR_INERTIA = 0.0
    GEAR_RATIO = 1
    DAMPING = [0.05, 0.05]       # N m s / rad
    MOTOR_TORQUE_LIMIT = [np.inf, np.inf]
    TORQUE_LIMIT = list(TORQUE_LIMIT_MAIN)
elif PLANT_PROFILE == "hardware":
    from archive import hardware as _hw   # archive/hardware.py
    _p = _hw.build(torque_mode="rated")
    MASS, LENGTH, COM, INERTIA = _p["MASS"], _p["LENGTH"], _p["COM"], _p["INERTIA"]
    MOTOR_INERTIA, GEAR_RATIO = _p["MOTOR_INERTIA"], _p["GEAR_RATIO"]
    # viscous damping placeholder, ~1% of rated torque per rad/s (identify!)
    DAMPING = list(0.01 * np.asarray(_p["TORQUE_LIMIT"]))
    MOTOR_TORQUE_LIMIT = _p["TORQUE_LIMIT"]
    # Study limit: shoulder at 0.80 x its static gravity demand, elbow at
    # its full rating (local-LQR success 100% ideal / 50% realistic).
    _need = _hw.static_torque_demand(_p)
    TORQUE_LIMIT = [min(0.80 * _need[0], MOTOR_TORQUE_LIMIT[0]), MOTOR_TORQUE_LIMIT[1]]
else:
    raise ValueError(PLANT_PROFILE)

assert np.all(np.asarray(TORQUE_LIMIT) <= np.asarray(MOTOR_TORQUE_LIMIT))

# Active model error of the physics-based designs (tool_lib.apply_condition()
# changes it per condition; plant.make_plant(for_design=True) reads it)
MODEL_ERROR = MODEL_ERROR_MAIN
# Active plant change (make_plant(for_design=False) and the fast simulator read it)
PLANT_MASS = PLANT_MASS_MAIN
PLANT_ELBOW_LENGTH = ELBOW_LENGTH_MAIN

# --------------------------------------------------------- sensing / actuation
if REALISM == "ideal":
    COULOMB_FRIC = [0.0, 0.0]          # N m
    MEAS_DELAY = 0.0                   # s
    TORQUE_NOISE = [0.0, 0.0]          # N m std
    MOTOR_RESPONSIVENESS = 1.0         # 1 = torque applied instantly
elif REALISM == "realistic":
    # Coulomb friction ~2.5% of the motor rating; 14-bit encoders with
    # numerically differentiated velocity; one control period of delay.
    COULOMB_FRIC = list(0.025 * np.minimum(np.asarray(MOTOR_TORQUE_LIMIT), 4.0))
    MEAS_DELAY = 0.005
    TORQUE_NOISE = list(0.005 * np.minimum(np.asarray(MOTOR_TORQUE_LIMIT), 4.0))
    MOTOR_RESPONSIVENESS = 0.8
else:
    raise ValueError(REALISM)
# Measurement noise is the noise-level variable (g), not part of REALISM;
# set NOISE_LEVEL_MAIN = 1.0 to reproduce the earlier "realistic" setting.
MEAS_NOISE = list(NOISE_LEVEL_MAIN * np.asarray(NOISE_BASE))

# =====================================================================
# 4. Koopman identification (fixed; same data for every observable set)
# =====================================================================
# Data: whole trajectories, split 60/20/20 by trajectory (never by sample).
#   closed: local LQR + random exploration torque (region the controllers visit)
#   open:   SHORT open-loop random torque bursts (falling behaviour)
DATA_N_CLOSED, DATA_T_CLOSED = 600, 1.5      # trajectories, s
DATA_N_OPEN, DATA_T_OPEN = 1200, 0.4
DATA_V0 = 3.0                # initial velocities ~ U(-DATA_V0, DATA_V0) rad/s
DATA_V_MAX = 15.0            # drop samples faster than this (rad/s)
DATA_HOLD = (0.02, 0.10)     # s, random hold time of piecewise-constant inputs
DATA_SPLIT = (0.6, 0.2, 0.2)
# Fit only pairs with |dq1|, |dq2| <= KOOPMAN_R_TRAIN (chosen on validation
# starts by run_koopman.py --stage scan)
KOOPMAN_R_TRAIN = 0.6        # rad
LQR_METHOD = "inf"           # same gain design for every model
RIDGE_GRID = [0.0, 1e-8, 1e-6, 1e-4, 1e-2]   # relative ridge weights
PRED_HORIZON = 0.25          # s, horizon used to pick the ridge weight
PRED_PLOT_HORIZON = 0.5      # s, horizon shown in the prediction figure
PRED_DICTS = ["poly1", "poly2", "poly3", "poly4", "trig1", "trig2"]   # prediction figure
CONTROL_DICTS = OBSERVABLES                    # older name, kept for scripts
LIFTED_Q_EPS = 1e-6          # added on lifted states only if detectability fails
# Tracking (Experiment 3) moves the arm far from upright, so its Koopman
# models are refit on data covering the letter's angles:
# |dq| <= max |dq| along the path + TRACK_R_MARGIN (all data for letters
# drawn around the shoulder, which pass through hanging-down)
TRACK_R_MARGIN = 0.2         # rad

# =====================================================================
# 5. Analysis settings
# =====================================================================
RATE_E_HI = 0.5              # tail-rate fit window on sqrt(dx'Q dx)
RATE_E_LO = 1e-4
ROA_SAMPLES = 3_000_000      # 4-D samples for the sampled Lyapunov certificate
ROA_V_BOX = 40.0             # rad/s, velocity half-width of the sampled box