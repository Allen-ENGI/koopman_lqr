"""Wheel-leg robot (2D, sagittal plane): local LQR vs Koopman LQR.

A self-contained extension of the pendulum study (it does not import the
pendulum code or DFKI).  Same question, same rules: every controller gets the
same cost Q, R, the same torque limit, the same starts and the same data.

The model
---------
Both wheels are lumped into one wheel (radius r) driven by the brushless
motors; the body (chassis, battery, camera, optional SO-101 arm) sits on a
leg of height L_leg set by the leg servos.  The leg height is treated as a
parameter that the servos hold (its own motion is not modelled).  State
x = [p, theta, p_dot, theta_dot]: wheel position along the ground and body
tilt from vertical; input u = wheel torque (reaction on the body).  On a
slope of angle a (p along the slope), with l = distance wheel axle -> body COM:

  (m_w + I_w/r^2 + m_b) p_dd + m_b l cos(th+a) th_dd - m_b l sin(th+a) th_d^2
                                      = u/r - b p_d - (m_w + m_b) g sin a
  m_b l cos(th+a) p_dd + (m_b l^2 + I_b) th_dd - m_b g l sin th = -u

Driving off a step: free flight (4 DOF: x, z, wheel angle, tilt), then an
inelastic, no-slip landing (impulse-momentum), then rolling again.  The
controller keeps running and measures p from the wheel encoder (r * wheel
angle) and theta from the IMU, as a real robot would.

Scenes (the same "small region vs large region / model" question):
  flat   map of initial tilt x tilt rate on flat ground, nominal leg
  leg    leg height varied: one fixed design vs height-aware designs
         (gain-scheduled LQR; one Koopman model with leg height as an observable)
  slope  balancing on a ramp: the equilibrium leans uphill, u* != 0
  step   driving off a step: map of step height x approach speed

Controllers:
  local       LQR on the Taylor model at the target (physics)
  scheduled   (leg scene) LQR redesigned at the true leg height (physics)
  k_state     Koopman, observables = state only            (data alone)
  k_quad      Koopman, + all quadratic products            (generic)
  k_trig      Koopman, + sin/cos terms of the dynamics     (matched to physics)
  k_trig_leg  (leg scene) k_trig + leg-height products, ONE model for all heights

    python wheel_leg.py --check          # self-tests of the model (run first)
    python wheel_leg.py                  # every scene
    python wheel_leg.py --scene flat     # flat | leg | slope | step
    python wheel_leg.py --arm            # with the SO-101 arm mounted
Outputs: figures/wheel_leg_<scene>.png, results/wheel_leg/summary.md

ALL ROBOT NUMBERS BELOW ARE PLACEHOLDERS from the planned parts; replace them
with measured values once the robot is built.
"""
import argparse
import copy
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.linalg import expm, solve_discrete_are

# ======================================================================
# 1. ROBOT (placeholders)
# ======================================================================
BODY_MASS = 1.50          # kg: chassis, battery, electronics, 4 leg servos (~67 g each)
CAMERA_MASS = 0.10        # kg
ARM_MASS = 0.80           # kg: SO-101 arm (~800 g)
ARM_COM_ABOVE = 0.10      # m: arm COM above the body COM when mounted (folded)
BODY_INERTIA = 0.010      # kg m^2: body pitch inertia about its own COM
COM_ABOVE_HIP = 0.03      # m: body COM above the hip joint
WHEEL_RADIUS = 0.05       # m
WHEEL_MASS = 0.40         # kg: both wheels + brushless motors
WHEEL_DAMPING = 0.01      # N s: rolling resistance + bearings
WHEEL_TORQUE_MAX = 1.2    # N m: both wheel motors together (placeholder brushless)
LEG_SEGMENT = 0.12        # m: thigh = shank
LEG_RANGE = (0.10, 0.22)  # m: hip-to-axle height the servos can hold
LEG_NOMINAL = 0.16        # m
SERVO_TORQUE = 25 * 9.81 / 100   # N m: "25 kg" servo = 25 kg cm (DS3225 at 6.8 V)
G = 9.81

# ======================================================================
# 2. EXPERIMENT (what is varied and what is fixed)
# ======================================================================
DT = 0.005                # s (200 Hz), as in the pendulum study
T_FINAL = 4.0             # s
Q = np.diag([1.0, 10.0, 1.0, 1.0])   # p, theta, p_dot, theta_dot
R = np.array([[1.0]])
TOL_TH, TOL_THD, TOL_PD, HOLD = 0.05, 0.2, 0.1, 0.5   # success: held for HOLD s
FALL = 1.2                # rad: the body hits the ground
MAP_N = 31
FLAT_RANGE = (0.7, 4.0)   # tilt +-0.7 rad, tilt rate +-4 rad/s
LEG_SET = [0.10, 0.13, 0.16, 0.19, 0.22]
LEG_MAP_N = 21
SLOPE_SET_DEG = [0, 5, 10, 15]
STEP_HEIGHTS = np.linspace(0.0, 0.08, 17)   # m
STEP_SPEEDS = np.linspace(0.2, 1.5, 14)     # m/s
STEP_T = 3.0
# Koopman data (as in the pendulum study: closed-loop + short open-loop bursts)
DATA_CLOSED, DATA_T_CLOSED = 300, 1.5
DATA_OPEN, DATA_T_OPEN = 600, 0.3
DATA_REGION = np.array([0.5, 0.6, 1.5, 3.0])  # |p|, |theta|, |p_dot|, |theta_dot|
EXPLORE_STD = 0.3          # N m, exploration torque
RIDGE = 1e-6
LIFTED_EPS = 1e-6          # tiny weight on the extra observables
SEED = 0

COLOR = {"local": "#2a78d6", "scheduled": "#008300", "k_state": "#eda100",
         "k_quad": "#1baf7a", "k_trig": "#e87ba4", "k_trig_leg": "#6250d6"}
LABEL = {"local": "Local LQR (Taylor model)",
         "scheduled": "Local LQR, redesigned at each leg height",
         "k_state": "Koopman, state only", "k_quad": "Koopman, quadratic",
         "k_trig": "Koopman, trig", "k_trig_leg": "Koopman, trig + leg height (one model)"}
LS = {"local": "-", "scheduled": "-.", "k_state": "--", "k_quad": "-.",
      "k_trig": "-", "k_trig_leg": ":"}
FIG, RES = "figures", os.path.join("results", "wheel_leg")


# ======================================================================
# 3. MODEL
# ======================================================================
class Robot:
    """Lumped parameters; l(L_leg) = axle-to-body-COM distance."""

    def __init__(self, arm=False):
        m0 = BODY_MASS + CAMERA_MASS
        self.arm = arm
        self.mb = m0 + (ARM_MASS if arm else 0.0)
        self.c_off = (m0 * COM_ABOVE_HIP + (ARM_MASS * (COM_ABOVE_HIP + ARM_COM_ABOVE)
                      if arm else 0.0)) / self.mb
        self.Ib = BODY_INERTIA
        if arm:                       # parallel-axis shift of both parts to the new COM
            self.Ib += m0 * (COM_ABOVE_HIP - self.c_off) ** 2 + \
                ARM_MASS * (COM_ABOVE_HIP + ARM_COM_ABOVE - self.c_off) ** 2
        self.mw, self.r = WHEEL_MASS, WHEEL_RADIUS
        self.Iw = 0.5 * WHEEL_MASS * WHEEL_RADIUS ** 2
        self.b = WHEEL_DAMPING
        self.umax = WHEEL_TORQUE_MAX

    def l(self, L_leg):
        return np.asarray(L_leg, float) + self.c_off

    # --- rolling on a slope (2 DOF), vectorized over a batch -------------
    def f_roll(self, X, u, L_leg, a=0.0):
        th, pd, thd = X[:, 1], X[:, 2], X[:, 3]
        l = self.l(L_leg)
        s, c = np.sin(th + a), np.cos(th + a)
        M11 = self.mw + self.Iw / self.r ** 2 + self.mb
        M12 = self.mb * l * c
        M22 = self.mb * l ** 2 + self.Ib
        f1 = u / self.r - self.b * pd + self.mb * l * s * thd ** 2 \
            - (self.mw + self.mb) * G * np.sin(a)
        f2 = -u + self.mb * G * l * np.sin(th)
        det = M11 * M22 - M12 ** 2
        return np.stack([pd, thd, (M22 * f1 - M12 * f2) / det,
                         (M11 * f2 - M12 * f1) / det], axis=1)

    def energy_roll(self, X, L_leg):
        """Kinetic + potential energy on flat ground (for --check)."""
        th, pd, thd = X[:, 1], X[:, 2], X[:, 3]
        l = self.l(L_leg)
        T = 0.5 * (self.mw + self.Iw / self.r ** 2 + self.mb) * pd ** 2 \
            + self.mb * l * np.cos(th) * pd * thd + 0.5 * (self.mb * l ** 2 + self.Ib) * thd ** 2
        return T + self.mb * G * l * np.cos(th)

    def equilibrium(self, L_leg, a):
        """Lean and wheel torque that hold the robot still on a slope a."""
        s = self.r * (self.mw + self.mb) * np.sin(a) / (self.mb * self.l(L_leg))
        if abs(s) >= 1:
            raise ValueError(f"no equilibrium on a {np.degrees(a):.0f} deg slope")
        th = float(np.arcsin(s))
        u = float(self.r * (self.mw + self.mb) * G * np.sin(a))
        return np.array([0.0, th, 0.0, 0.0]), u

    # --- flight (4 DOF: x, z, wheel angle phi, theta), vectorized --------
    def flight_mass(self, th, L_leg):
        l = self.l(L_leg) * np.ones_like(th)
        N = len(th)
        M = np.zeros((N, 4, 4))
        M[:, 0, 0] = M[:, 1, 1] = self.mw + self.mb
        M[:, 2, 2] = self.Iw
        M[:, 3, 3] = self.mb * l ** 2 + self.Ib
        M[:, 0, 3] = M[:, 3, 0] = self.mb * l * np.cos(th)
        M[:, 1, 3] = M[:, 3, 1] = -self.mb * l * np.sin(th)
        return M

    def f_flight(self, S, u, L_leg):
        """S = [x, z, phi, th, xd, zd, phid, thd]."""
        th, thd = S[:, 3], S[:, 7]
        l = self.l(L_leg)
        M = self.flight_mass(th, L_leg)
        rhs = np.zeros((len(S), 4))
        rhs[:, 0] = self.mb * l * np.sin(th) * thd ** 2
        rhs[:, 1] = self.mb * l * np.cos(th) * thd ** 2 - (self.mw + self.mb) * G
        rhs[:, 2] = u
        rhs[:, 3] = -u + self.mb * G * l * np.sin(th)
        qdd = np.linalg.solve(M, rhs[..., None])[..., 0]
        return np.concatenate([S[:, 4:], qdd], axis=1)

    def energy_flight(self, S, L_leg):
        x, z, phi, th, xd, zd, phid, thd = S.T
        l = self.l(L_leg)
        vx, vz = xd + l * np.cos(th) * thd, zd - l * np.sin(th) * thd
        T = 0.5 * self.mw * (xd ** 2 + zd ** 2) + 0.5 * self.Iw * phid ** 2 \
            + 0.5 * self.mb * (vx ** 2 + vz ** 2) + 0.5 * self.Ib * thd ** 2
        return T + (self.mw + self.mb) * G * z + self.mb * G * l * np.cos(th)

    def land(self, S, L_leg):
        """Inelastic, no-slip landing: J qd+ = 0 with J = [z_dot; x_dot - r phi_dot]."""
        M = self.flight_mass(S[:, 3], L_leg)
        J = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, -self.r, 0.0]])
        qd = S[:, 4:]
        Minv = np.linalg.inv(M)
        JMJ = np.einsum("ij,njk,lk->nil", J, Minv, J)
        lam = -np.linalg.solve(JMJ, (qd @ J.T)[..., None])[..., 0]
        qd_new = qd + np.einsum("nij,kj,nk->ni", Minv, J, lam)
        out = S.copy(); out[:, 4:] = qd_new
        return out

    def knee_torque(self, L_leg):
        """Static knee-servo torque with the body weight shared by two legs
        (hip above the axle, thigh = shank)."""
        cos_phi = np.clip(np.asarray(L_leg) / (2 * LEG_SEGMENT), 0, 1)
        return 0.5 * self.mb * G * LEG_SEGMENT * np.sqrt(1 - cos_phi ** 2)


def rk4(f, X, *args):
    k1 = f(X, *args); k2 = f(X + 0.5 * DT * k1, *args)
    k3 = f(X + 0.5 * DT * k2, *args); k4 = f(X + DT * k3, *args)
    return X + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def linearize(robot, L_leg, a, x_star, u_star, h=1e-6):
    f = lambda x, u: robot.f_roll(x[None], np.array([u]), L_leg, a)[0]
    A = np.column_stack([(f(x_star + h * e, u_star) - f(x_star - h * e, u_star)) / (2 * h)
                         for e in np.eye(4)])
    B = ((f(x_star, u_star + h) - f(x_star, u_star - h)) / (2 * h))[:, None]
    Mb = expm(np.block([[A, B], [np.zeros((1, 5))]]) * DT)
    return A, Mb[:4, :4], Mb[:4, 4:]


def dlqr(A, B, Qz, Rz):
    P = solve_discrete_are(A, B, Qz, Rz)
    return np.linalg.solve(Rz + B.T @ P @ B, B.T @ P @ A)


# ======================================================================
# 4. OBSERVABLES (psi(0) = 0, state first, so C = [I 0])
# ======================================================================
SCALE = np.array([0.5, 0.6, 1.5, 3.0])
QUAD_IDX = [(i, j) for i in range(4) for j in range(i, 4)]


def make_lift(kind, x_star, a=0.0, with_leg=False):
    th_s = x_star[1]

    def extras(dx):
        if kind == "k_state":
            return np.zeros((len(dx), 0))
        if kind == "k_quad":
            s = dx / SCALE
            return np.stack([s[:, i] * s[:, j] for i, j in QUAD_IDX], axis=1)
        th, thd = th_s + dx[:, 1], dx[:, 3]          # trig: the functions in the dynamics
        return np.stack([np.sin(th) - np.sin(th_s),
                         np.cos(th + a) - np.cos(th_s + a),
                         thd ** 2 * np.sin(th + a),
                         np.sin(th) * np.cos(th + a) - np.sin(th_s) * np.cos(th_s + a)],
                        axis=1)

    def lift(dx, ell=None):
        z = np.concatenate([dx, extras(dx)], axis=1)
        if with_leg:                                 # leg height enters as products
            z = np.concatenate([z, ell[:, None] * z], axis=1)
        return z
    return lift


def lift_jacobian(lift, ell=0.0, h=1e-6):
    E = h * np.eye(4)
    e = np.full(4, ell)
    return ((lift(E, e) - lift(-E, e)) / (2 * h)).T


# ======================================================================
# 5. CONTROLLERS (vectorized: u = sat(u* - K psi(x - x*)))
# ======================================================================
class Ctrl:
    def __init__(self, K, x_star, u_star, umax, lift=None):
        self.K, self.x_star, self.u_star, self.umax, self.lift = K, x_star, u_star, umax, lift

    def __call__(self, X, ell=None, x_ref=None):
        dx = X - (self.x_star if x_ref is None else x_ref)
        z = dx if self.lift is None else self.lift(dx, ell)
        u = self.u_star - z @ self.K[0]                 # K has shape (1, n)
        return np.clip(u, -self.umax, self.umax)


def local_ctrl(robot, L_leg, a=0.0):
    x_star, u_star = robot.equilibrium(L_leg, a)
    _, Ad, Bd = linearize(robot, L_leg, a, x_star, u_star)
    return Ctrl(dlqr(Ad, Bd, Q, R), x_star, u_star, robot.umax), (Ad, Bd)


class Scheduled:
    """Local LQR redesigned at each robot's true leg height."""

    def __init__(self, robot, legs, a=0.0):
        self.c = {round(L, 4): local_ctrl(robot, L, a)[0] for L in legs}

    def __call__(self, X, ell=None, legs=None):
        u = np.zeros(len(X))
        for L in np.unique(legs):
            m = legs == L
            u[m] = self.c[round(float(L), 4)](X[m])
        return u


# ======================================================================
# 6. KOOPMAN: data, fit, LQR on the lifted model
# ======================================================================
def ell_of(L_leg):
    return (np.asarray(L_leg, float) - LEG_NOMINAL) / LEG_NOMINAL


def collect(robot, a, leg_sampler, rng):
    """Transitions (dx_k, du_k, dx_k+1, ell) near each run's equilibrium:
    closed-loop runs (local LQR + exploration torque) and short open-loop bursts."""
    out = []
    for n_runs, T, closed in ((DATA_CLOSED, DATA_T_CLOSED, True),
                              (DATA_OPEN, DATA_T_OPEN, False)):
        L = leg_sampler(n_runs)
        steps, hold = int(T / DT), int(0.05 / DT)
        xs, us, Ks = np.zeros((n_runs, 4)), np.zeros(n_runs), np.zeros((n_runs, 4))
        cache = {}
        for i, Li in enumerate(L):
            key = round(float(Li), 4)
            if key not in cache:
                cache[key] = local_ctrl(robot, Li, a)[0]
            xs[i], us[i], Ks[i] = cache[key].x_star, cache[key].u_star, cache[key].K[0]
        X = xs + (rng.uniform(-1, 1, (n_runs, 4)) * DATA_REGION * (0.6 if closed else 1.0))
        alive = np.ones(n_runs, bool)
        for k in range(steps):
            if k % hold == 0:
                noise = rng.normal(0, EXPLORE_STD, n_runs)
            u = us + noise - (((X - xs) * Ks).sum(axis=1) if closed else 0.0)
            u = np.clip(u, -robot.umax, robot.umax)
            Xn = rk4(robot.f_roll, X, u, L, a)
            ok = alive & (np.abs(Xn[:, 1] - xs[:, 1]) < 1.0) & (np.abs(Xn[:, 3]) < 8)
            if ok.any():
                out.append(np.column_stack([X[ok] - xs[ok], u[ok] - us[ok],
                                            Xn[ok] - xs[ok], ell_of(L[ok])]))
            alive &= ok
            X = Xn
    D = np.concatenate(out)
    return D[:, :4], D[:, 4], D[:, 5:9], D[:, 9]


def fit_koopman(lift, dX, dU, dX1, ell):
    Z, Z1 = lift(dX, ell), lift(dX1, ell)
    Phi = np.concatenate([Z, dU[:, None]], axis=1)
    Gm = Phi.T @ Phi
    W = np.linalg.solve(Gm + RIDGE * np.trace(Gm) / len(Gm) * np.eye(len(Gm)), Phi.T @ Z1).T
    n = Z.shape[1]
    return W[:, :n], W[:, n:]


def koopman_ctrl(robot, kind, a, data, L_design=LEG_NOMINAL, with_leg=False):
    """Fit, design LQR on the lifted model (Q on the state only), and check the
    gain locally on the TRUE plant (as in the pendulum's suitability check)."""
    x_star, u_star = robot.equilibrium(L_design, a)
    lift = make_lift(kind, x_star, a, with_leg)
    A, B = fit_koopman(lift, *data)
    n = A.shape[0]
    Qz = LIFTED_EPS * np.eye(n); Qz[:4, :4] = Q
    try:
        K = dlqr(A, B, Qz, R)
    except (np.linalg.LinAlgError, ValueError):
        return None, dict(suitable=False, rho=np.nan, n=n)
    _, Ad, Bd = linearize(robot, L_design, a, x_star, u_star)
    K_eff = K @ lift_jacobian(lift, float(ell_of(L_design)))
    rho = float(np.max(np.abs(np.linalg.eigvals(Ad - Bd @ K_eff))))
    return Ctrl(K, x_star, u_star, robot.umax, lift), dict(suitable=rho < 1, rho=rho, n=n)


# ======================================================================
# 7. SIMULATION AND SCORING
# ======================================================================
def run_roll(robot, ctrl, X0, L_leg, a, x_star, T=T_FINAL):
    """Batch rollout on the ground; success = never fell and, over the last
    HOLD seconds, within the tolerances of the target."""
    L = np.broadcast_to(np.asarray(L_leg, float), (len(X0),)).copy()
    ell = ell_of(L)
    X = X0.copy()
    fell = np.zeros(len(X), bool)
    inside_hold = np.ones(len(X), bool)
    steps, hold0 = int(T / DT), int((T - HOLD) / DT)
    for k in range(steps):
        u = ctrl(X, legs=L) if isinstance(ctrl, Scheduled) else ctrl(X, ell)
        X = rk4(robot.f_roll, X, u, L, a)
        bad = ~np.isfinite(X).all(axis=1)
        X[bad] = x_star + np.array([0, 2 * FALL, 0, 0])
        fell |= np.abs(X[:, 1] - x_star[1]) > FALL
        if k >= hold0:
            inside_hold &= (np.abs(X[:, 1] - x_star[1]) < TOL_TH) & \
                (np.abs(X[:, 3]) < TOL_THD) & (np.abs(X[:, 2]) < TOL_PD)
    return ~fell & inside_hold


def grid(n, th_max, thd_max):
    g1, g2 = np.linspace(-th_max, th_max, n), np.linspace(-thd_max, thd_max, n)
    T1, T2 = np.meshgrid(g1, g2)
    return g1, g2, T1.ravel(), T2.ravel()


# ======================================================================
# 8. SCENES
# ======================================================================
def scene_flat(robot, rng, lines):
    a, L = 0.0, LEG_NOMINAL
    data = collect(robot, a, lambda n: np.full(n, L), rng)
    local, _ = local_ctrl(robot, L, a)
    ctrls, info = {"local": local}, {}
    for kind in ("k_state", "k_quad", "k_trig"):
        c, info[kind] = koopman_ctrl(robot, kind, a, data)
        if c is not None:
            ctrls[kind] = c
    g1, g2, T1, T2 = grid(MAP_N, *FLAT_RANGE)
    X0 = np.column_stack([np.zeros_like(T1), T1, np.zeros_like(T1), T2])
    maps = {n: run_roll(robot, c, X0, L, a, local.x_star).reshape(MAP_N, MAP_N)
            for n, c in ctrls.items()}
    fig, ax = plt.subplots(1, len(maps), figsize=(3.4 * len(maps), 3.6), sharey=True)
    for axi, (n, m) in zip(np.atleast_1d(ax), maps.items()):
        axi.imshow(m.astype(float), origin="lower", aspect="auto",
                   extent=[g1[0], g1[-1], g2[0], g2[-1]],
                   cmap=ListedColormap(["#d9534f", "#33a532"]), vmin=0, vmax=1)
        axi.plot(0, 0, "+", color="white", ms=10, mew=2)
        extra = "" if n == "local" else f"\nN = {info[n]['n']}, " \
            f"true local radius {info[n]['rho']:.3f}"
        axi.set_title(f"{LABEL[n]}: {100 * m.mean():.1f}%{extra}", fontsize=8)
        axi.set_xlabel(r"initial tilt $\theta_0$ [rad]")
    np.atleast_1d(ax)[0].set_ylabel(r"initial tilt rate $\dot\theta_0$ [rad/s]")
    fig.suptitle("Wheel-leg, flat ground: which starts recover (green)?\n"
                 f"Fixed: leg {100 * L:.0f} cm, wheel torque limit {robot.umax} N·m, "
                 f"{'with' if robot.arm else 'no'} arm, same starts for all", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/wheel_leg_flat.png", dpi=150); plt.close(fig)
    lines += ["## Flat ground (nominal leg)", "",
              "| controller | success | observables N | true local radius |", "|---|---|---|---|"]
    for n, m in maps.items():
        i = info.get(n, {})
        lines.append(f"| {LABEL[n]} | {100 * m.mean():.1f}% | {i.get('n', 4)} | "
                     f"{i.get('rho', float('nan')):.3f} |")
    for n, i in info.items():
        if not i["suitable"]:
            lines.append(f"\n{LABEL[n]}: gain does not stabilize the true robot locally "
                         f"(radius {i['rho']:.3f}).")
    lines.append("")
    return data, ctrls


def scene_leg(robot, rng, lines):
    a = 0.0
    data_all = collect(robot, a, lambda n: rng.uniform(*LEG_RANGE, n), rng)
    data_nom = collect(robot, a, lambda n: np.full(n, LEG_NOMINAL), rng)
    ctrls = {"local": local_ctrl(robot, LEG_NOMINAL, a)[0],
             "scheduled": Scheduled(robot, LEG_SET, a)}
    c, _ = koopman_ctrl(robot, "k_trig", a, data_nom)
    if c is not None:
        ctrls["k_trig"] = c
    c, _ = koopman_ctrl(robot, "k_trig", a, data_all, with_leg=True)
    if c is not None:
        ctrls["k_trig_leg"] = c
    _, _, T1, T2 = grid(LEG_MAP_N, *FLAT_RANGE)
    X0 = np.column_stack([np.zeros_like(T1), T1, np.zeros_like(T1), T2])
    res = {n: [] for n in ctrls}
    for L in LEG_SET:
        xs, _ = robot.equilibrium(L, a)
        for n, c in ctrls.items():
            res[n].append(100 * run_roll(robot, c, X0, L, a, xs).mean())
    knee = robot.knee_torque(np.array(LEG_SET))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, v in res.items():
        ax[0].plot(100 * np.array(LEG_SET), v, color=COLOR[n], ls=LS[n], marker="o",
                   label=LABEL[n])
    ax[0].axvline(100 * LEG_NOMINAL, color="0.5", ls=":", lw=0.8)
    ax[0].annotate("fixed designs made here", (100 * LEG_NOMINAL, 2), fontsize=8, color="0.4")
    ax[0].set_xlabel("leg height [cm]"); ax[0].set_ylabel("starts that recover (%)")
    ax[0].set_ylim(0, 103); ax[0].legend(fontsize=7, loc="lower left")
    ax[0].set_title("Balance success vs leg height", fontsize=9)
    ax[1].plot(100 * np.array(LEG_SET), knee, color="#2a78d6", marker="o",
               label="static knee torque per servo")
    ax[1].axhline(SERVO_TORQUE, color="#d9534f", ls="--", label="25 kg·cm servo (2.45 N·m)")
    ax[1].set_xlabel("leg height [cm]"); ax[1].set_ylabel("N·m"); ax[1].legend(fontsize=7)
    ax[1].set_title("Can the leg servos hold the body? (static, no margin for motion)",
                    fontsize=9)
    fig.suptitle("Wheel-leg, leg height varied: one fixed design vs height-aware designs\n"
                 f"Fixed: flat ground, wheel torque limit {robot.umax} N·m, "
                 f"{'with' if robot.arm else 'no'} arm, {LEG_MAP_N} x {LEG_MAP_N} starts "
                 "per height", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/wheel_leg_leg.png", dpi=150); plt.close(fig)
    lines += ["## Leg height varied (flat ground)", "",
              "| leg height (cm) | knee torque (N·m) | " + " | ".join(LABEL[n] for n in res)
              + " |", "|" + "---|" * (len(res) + 2)]
    for i, L in enumerate(LEG_SET):
        lines.append(f"| {100 * L:.0f} | {knee[i]:.2f} | "
                     + " | ".join(f"{res[n][i]:.1f}%" for n in res) + " |")
    lines.append("")


def scene_slope(robot, rng, lines):
    L = LEG_NOMINAL
    res = {n: [] for n in ("local", "k_state", "k_trig")}
    lean, ustar = [], []
    _, _, T1, T2 = grid(LEG_MAP_N, *FLAT_RANGE)
    for deg in SLOPE_SET_DEG:
        a = np.radians(deg)
        xs, us = robot.equilibrium(L, a)
        lean.append(np.degrees(xs[1])); ustar.append(us)
        data = collect(robot, a, lambda n: np.full(n, L), rng)
        ctrls = {"local": local_ctrl(robot, L, a)[0]}
        for kind in ("k_state", "k_trig"):
            c, _ = koopman_ctrl(robot, kind, a, data)
            if c is not None:
                ctrls[kind] = c
        X0 = np.column_stack([np.zeros_like(T1), xs[1] + T1, np.zeros_like(T1), T2])
        for n in res:
            res[n].append(100 * run_roll(robot, ctrls[n], X0, L, a, xs).mean() if n in ctrls
                          else np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, v in res.items():
        ax[0].plot(SLOPE_SET_DEG, v, color=COLOR[n], ls=LS[n], marker="o", label=LABEL[n])
    ax[0].set_xlabel("slope [deg]"); ax[0].set_ylabel("starts that recover (%)")
    ax[0].set_ylim(0, 103); ax[0].legend(fontsize=7)
    ax[0].set_title("Balance success on a ramp", fontsize=9)
    ax[1].plot(SLOPE_SET_DEG, lean, marker="o", color="#2a78d6", label="equilibrium lean [deg]")
    ax2 = ax[1].twinx()
    ax2.plot(SLOPE_SET_DEG, ustar, marker="s", color="#e87ba4", label="holding torque u* [N·m]")
    ax2.axhline(robot.umax, color="#d9534f", ls="--", lw=0.8)
    ax[1].set_xlabel("slope [deg]"); ax[1].set_ylabel("lean uphill [deg]")
    ax2.set_ylabel("u* [N·m] (dashed: limit)")
    ax[1].set_title("The target is no longer upright: lean and torque to stand still",
                    fontsize=9)
    fig.suptitle("Wheel-leg on a slope: every controller is told the slope "
                 "(the Koopman models are fitted on data from that slope)\n"
                 f"Fixed: leg {100 * L:.0f} cm, wheel torque limit {robot.umax} N·m, "
                 f"{'with' if robot.arm else 'no'} arm", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/wheel_leg_slope.png", dpi=150); plt.close(fig)
    lines += ["## Slope", "", "| slope (deg) | lean (deg) | u* (N·m) | "
              + " | ".join(LABEL[n] for n in res) + " |", "|" + "---|" * (len(res) + 3)]
    for i, deg in enumerate(SLOPE_SET_DEG):
        lines.append(f"| {deg} | {lean[i]:.1f} | {ustar[i]:.2f} | "
                     + " | ".join(f"{res[n][i]:.1f}%" for n in res) + " |")
    lines.append("")


def run_step(robot, ctrl, h, v, L_leg=LEG_NOMINAL, T=STEP_T):
    """Drive at speed v off a step of height h (one robot per (h, v) pair).
    Phase 0: rolling on the top; 1: flight; 2: rolling below.  The controller
    tracks cruising at v and measures p, p_dot from the wheel encoder."""
    n = len(h)
    r = robot.r
    ctrl = copy.copy(ctrl)                           # cruise torque set below, per robot
    x0 = -0.1                                         # start 10 cm before the edge
    S = np.zeros((n, 8))                              # x, z, phi, th, xd, zd, phid, thd
    S[:, 0], S[:, 2], S[:, 4], S[:, 6] = x0, x0 / r, v, v / r
    phase = np.zeros(n, int)
    ell = np.full(n, float(ell_of(L_leg)))
    ctrl.u_star = r * robot.b * v                    # torque that holds speed v
    fell = np.zeros(n, bool); inside = np.ones(n, bool)
    hold0 = int((T - HOLD) / DT)
    for k in range(int(T / DT)):
        t = k * DT
        meas = np.column_stack([r * S[:, 2], S[:, 3], r * S[:, 6], S[:, 7]])
        x_ref = np.column_stack([x0 + v * t, np.zeros(n), v, np.zeros(n)])
        u = ctrl(meas, ell, x_ref=x_ref)
        ground = phase != 1
        if ground.any():                              # rolling: 2-DOF model
            Xg = np.column_stack([S[ground, 0], S[ground, 3], S[ground, 4], S[ground, 7]])
            Xg = rk4(robot.f_roll, Xg, u[ground], L_leg, 0.0)
            S[ground, 0], S[ground, 3], S[ground, 4], S[ground, 7] = Xg.T
            S[ground, 2], S[ground, 6], S[ground, 5] = Xg[:, 0] / r, Xg[:, 2] / r, 0.0
        air = phase == 1
        if air.any():
            S[air] = rk4(robot.f_flight, S[air], u[air], L_leg)
        go = (phase == 0) & (S[:, 0] >= 0.0) & (h > 1e-4)  # wheel centre passes the edge
        phase[go] = 1
        land = (phase == 1) & (S[:, 1] <= -h)
        if land.any():
            S[land, 1] = -h[land]
            S[land] = robot.land(S[land], L_leg)
            phase[land] = 2
        fell |= np.abs(S[:, 3]) > FALL
        if k >= hold0:
            inside &= (phase != 1) & (np.abs(S[:, 3]) < TOL_TH) & \
                (np.abs(S[:, 7]) < TOL_THD) & (np.abs(S[:, 4] - v) < TOL_PD)
    return ~fell & inside


def scene_step(robot, ctrls, lines):
    H, V = np.meshgrid(STEP_HEIGHTS, STEP_SPEEDS)
    h, v = H.ravel(), V.ravel()
    maps = {}
    for n, c in ctrls.items():
        maps[n] = run_step(robot, c, h, v).reshape(H.shape)
    fig, ax = plt.subplots(1, len(maps), figsize=(3.4 * len(maps), 3.6), sharey=True)
    for axi, (n, m) in zip(np.atleast_1d(ax), maps.items()):
        axi.imshow(m.astype(float), origin="lower", aspect="auto",
                   extent=[100 * STEP_HEIGHTS[0], 100 * STEP_HEIGHTS[-1],
                           STEP_SPEEDS[0], STEP_SPEEDS[-1]],
                   cmap=ListedColormap(["#d9534f", "#33a532"]), vmin=0, vmax=1)
        axi.set_title(f"{LABEL[n]}: {100 * m.mean():.1f}%", fontsize=8)
        axi.set_xlabel("step height [cm]")
    np.atleast_1d(ax)[0].set_ylabel("approach speed [m/s]")
    fig.suptitle("Wheel-leg driving off a step (flight + landing impact): which "
                 "combinations does each controller survive (green)?\n"
                 f"Fixed: leg {100 * LEG_NOMINAL:.0f} cm, wheel torque limit {robot.umax} N·m, "
                 f"{'with' if robot.arm else 'no'} arm, flat-ground controllers", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/wheel_leg_step.png", dpi=150); plt.close(fig)
    lines += ["## Step down (drive off a curb)", "",
              "| controller | survived (h, v) combinations |", "|---|---|"]
    for n, m in maps.items():
        lines.append(f"| {LABEL[n]} | {100 * m.mean():.1f}% |")
    lines.append("")


# ======================================================================
# 9. SELF-TESTS
# ======================================================================
def check(robot):
    L = LEG_NOMINAL
    print(f"body {robot.mb:.2f} kg, axle-to-COM {robot.l(L):.3f} m at leg {L} m, "
          f"wheel torque limit {robot.umax} N·m")
    b0, robot.b = robot.b, 0.0
    X = np.array([[0.0, 0.05, 0.0, 0.0]])
    E0 = robot.energy_roll(X, L)[0]
    for _ in range(int(0.3 / DT)):
        X = rk4(robot.f_roll, X, np.zeros(1), L, 0.0)
    print(f"1. rolling energy drift over 0.3 s (no input, no damping): "
          f"{abs(robot.energy_roll(X, L)[0] - E0):.2e} J  (expect ~0)")
    S = np.array([[0, 0, 0, 0.1, 0.5, 0.0, 3.0, 1.0]])
    E0 = robot.energy_flight(S, L)[0]
    for _ in range(int(0.2 / DT)):
        S = rk4(robot.f_flight, S, np.zeros(1), L)
    print(f"2. flight energy drift over 0.2 s (no input): "
          f"{abs(robot.energy_flight(S, L)[0] - E0):.2e} J  (expect ~0)")
    robot.b = b0
    for deg in (5, 15):
        a = np.radians(deg)
        xs, us = robot.equilibrium(L, a)
        res = np.abs(robot.f_roll(xs[None], np.array([us]), L, a)).max()
        print(f"3. slope {deg} deg: lean {np.degrees(xs[1]):.2f} deg, u* {us:.3f} N·m, "
              f"residual {res:.1e}  (expect ~0)")
    A, _, _ = linearize(robot, L, 0.0, *robot.equilibrium(L, 0.0))
    print(f"4. upright eigenvalues {np.round(np.linalg.eigvals(A), 2)}  "
          "(expect one positive: unstable)")
    S = np.array([[0.0, -0.05, 0.0, 0.2, 0.8, -1.0, 16.0, 0.5]])
    S2 = robot.land(S, L)
    print(f"5. after landing: z_dot = {S2[0, 5]:.1e}, x_dot - r phi_dot = "
          f"{S2[0, 4] - robot.r * S2[0, 6]:.1e}  (expect ~0); "
          f"theta_dot {S[0, 7]:.2f} -> {S2[0, 7]:.2f} rad/s")
    print(f"6. knee torque at {LEG_RANGE[0]} m: {robot.knee_torque(LEG_RANGE[0]):.2f} N·m "
          f"(servo {SERVO_TORQUE:.2f} N·m)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="all", choices=["all", "flat", "leg", "slope", "step"])
    ap.add_argument("--arm", action="store_true", help="SO-101 arm mounted")
    ap.add_argument("--check", action="store_true", help="self-tests of the model only")
    a = ap.parse_args()
    robot = Robot(arm=a.arm)
    if a.check:
        check(robot)
        return
    os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)
    lines = [f"# Wheel-leg results ({'with' if a.arm else 'no'} arm)", "",
             f"Body {robot.mb:.2f} kg, wheel radius {robot.r} m, wheel torque limit "
             f"{robot.umax} N·m, leg {LEG_RANGE[0]}-{LEG_RANGE[1]} m. ALL ROBOT NUMBERS "
             "ARE PLACEHOLDERS.", ""]
    flat_ctrls = None
    if a.scene in ("all", "flat", "step"):
        print("flat ground ...", flush=True)
        _, flat_ctrls = scene_flat(robot, rng, lines)
    if a.scene in ("all", "leg"):
        print("leg height ...", flush=True)
        scene_leg(robot, rng, lines)
    if a.scene in ("all", "slope"):
        print("slope ...", flush=True)
        scene_slope(robot, rng, lines)
    if a.scene in ("all", "step"):
        print("step ...", flush=True)
        scene_step(robot, flat_ctrls, lines)
    tag = "arm" if a.arm else "no_arm"
    path = os.path.join(RES, f"summary_{tag}_{a.scene}.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\nwrote {path}")


if __name__ == "__main__":
    main()
