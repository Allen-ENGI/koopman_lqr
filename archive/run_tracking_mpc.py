"""EXPERIMENT 3 with MPC: linear-model MPC vs Koopman (trig) MPC.

Following Bruder et al. (2019), who track paths on a soft arm with MPC on a
Koopman model, this script swaps the tracking LQR gain for model predictive
control.  Two controllers, IDENTICAL except for the prediction model:

  mpc_linear  MPC on the Taylor model at upright (local linearization)
  mpc_trig    MPC on the trig Koopman model (observables sin / cos terms from
              the equations of motion), refit on data covering the letter

At every step (200 Hz) each solves
    min  sum_{i=1..N-1} |C z_i - y_ref,i|_Q^2  +  |z_N - z_ref,N|_P^2
         + sum_{i=0..N-1} |u_i - u_ff,i|_R^2
    s.t. z_{i+1} = A z_i + B u_i,   z_0 = psi(measured state),
         |u_i| <= torque limit                       (box constraints)
and applies u_0.  Q, R are the project's cost; P is the LQR Riccati solution
of the same model (terminal cost); u_ff is each model's own feedforward
(control.koopman_feedforward).  Because the torque limits are constraints,
MPC plans around saturation instead of clipping afterwards.

It adds to the saved tracking results and reruns nothing else:
    python run_tracking_mpc.py                 # every scene in TRACK_RUN
    python run_tracking_mpc.py --scenes small
    python run_tracking_mpc.py --figures       # only redraw
For the table's LQR columns, run run_tracking.py and run_tracking_fair.py first
(optional; MPC runs without them).

Writes  results/tracking/<tag>/<scene>/<letter>/results_mpc.csv, paths_mpc.npz
        results/tracking/<tag>/summary_mpc.md
        figures/tracking_mpc_<scene>_<letter>.png
"""
import argparse
import csv
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
from scipy.optimize import lsq_linear

from double_pendulum.controller.abstract_controller import AbstractController

import config as cfg
import tool_lib as tl
from tool_lib import tracking_metrics, identity_lift
from control import (design_local_lqr, fit_tracking_models, koopman_feedforward,
                     _wrapped_error, psd_sqrt)
from run_tracking import (Scene, tracking_conditions, tracking, simulate, _workspace,
                          _limits, FIG)

HORIZON = 0.15                  # s of prediction (30 steps at 5 ms)
KOOPMAN = "trig1"               # the Koopman model compared with the linear one
NAMES = ["mpc_linear", "mpc_trig"]
STYLE = {  # (colour, line style, label): blue = linear model, pink = trig Koopman
    "lqr_linear": ("#2a78d6", ":", "LQR, linear model"),
    "lqr_trig": ("#e87ba4", ":", "LQR, trig Koopman"),
    "mpc_linear": ("#2a78d6", "-", "MPC, linear model"),
    "mpc_trig": ("#e87ba4", "-", "MPC, trig Koopman"),
}
METRICS = ("rmse_mm", "max_mm", "shape_mm", "final_mm", "sat_pct", "peak_u1", "peak_u2")


# ------------------------------------------------------------ the controller
class MPCController(AbstractController):
    """Condensed linear MPC with input box constraints, solved as bounded
    least squares (scipy.optimize.lsq_linear) at every step."""

    def __init__(self, A, B, lift, ref, U_ff, torque_limit, horizon=HORIZON, name=""):
        super().__init__()
        self.A, self.B, self.lift, self.name = A, B, lift, name
        n, m = B.shape
        self.N = N = max(2, int(round(horizon / cfg.DT)))
        self.dt = cfg.DT
        self.dX_ref = _wrapped_error(ref["X"])
        self.U_ff = np.asarray(U_ff, float)
        self.lim = np.asarray(torque_limit, float)
        # prediction z_i = A^i z0 + sum_j A^(i-1-j) B u_j,  i = 1..N
        Apow = [np.eye(n)]
        for _ in range(N):
            Apow.append(A @ Apow[-1])
        self.Phi = np.vstack([Apow[i] for i in range(1, N + 1)])           # (N n, n)
        Gam = np.zeros((N * n, N * m))
        for i in range(1, N + 1):
            for j in range(i):
                Gam[(i - 1) * n:i * n, j * m:(j + 1) * m] = Apow[i - 1 - j] @ B
        # weights: Q on the state rows for i < N, Riccati P on the full z_N
        Qz = cfg.LIFTED_Q_EPS * np.eye(n); Qz[:4, :4] = cfg.Q
        try:
            P = solve_discrete_are(A, B, Qz, cfg.R)
        except (np.linalg.LinAlgError, ValueError):
            P = Qz
        Wq, Wp, Wr = psd_sqrt(cfg.Q), psd_sqrt(P), psd_sqrt(cfg.R)
        rows = []
        for i in range(1, N):
            rows.append(np.hstack([np.zeros((4, (i - 1) * n)), Wq, np.zeros((4, n - 4)),
                                   np.zeros((4, (N - i) * n))]))
        rows.append(np.hstack([np.zeros((n, (N - 1) * n)), Wp]))
        self.Wz = np.vstack(rows)                                          # weights on Z
        self.Wu = np.kron(np.eye(N), Wr)                                   # weights on U
        self.M = np.vstack([self.Wz @ Gam, self.Wu])
        self.lb, self.ub = -np.tile(self.lim, N), np.tile(self.lim, N)
        self.solve_ms = []

    def _window(self, dx, k):
        """Reference over the horizon, its angles unwrapped and shifted so the
        window starts within pi of the measured state (no 2 pi jumps)."""
        idx = np.minimum(np.arange(k, k + self.N + 1), len(self.dX_ref) - 1)
        W = self.dX_ref[idx].copy()
        W[:, :2] = np.unwrap(W[:, :2], axis=0)
        W[:, :2] += 2 * np.pi * np.round((dx[:2] - W[0, :2]) / (2 * np.pi))
        return W, idx

    def get_control_output_(self, x, t=None):
        k = int(round((0.0 if t is None else t) / self.dt))
        k = min(max(k, 0), len(self.dX_ref) - 1)
        dx = _wrapped_error(x)[0]
        W, idx = self._window(dx, k)
        z0 = self.lift(dx[None])[0]
        Zref = self.lift(W[1:])                                            # (N, n)
        target = (Zref.reshape(-1) - self.Phi @ z0)
        uff = self.U_ff[idx[:-1]].reshape(-1)
        b = np.concatenate([self.Wz @ target, self.Wu @ uff])
        t0 = time.perf_counter()
        sol = lsq_linear(self.M, b, bounds=(self.lb, self.ub), method="bvls")
        self.solve_ms.append(1000 * (time.perf_counter() - t0))
        return np.clip(sol.x[:2], -self.lim, self.lim)


def mpc_controllers(ref, d, koop):
    """MPC on the linear model (d = design_local_lqr() under this condition)
    and on the trig Koopman model (A, B, lift)."""
    out = {}
    U = koopman_feedforward(d["Ad"], d["Bd"], identity_lift, ref) + d["u_star"]
    out["mpc_linear"] = MPCController(d["Ad"], d["Bd"], identity_lift, ref, U,
                                      cfg.TORQUE_LIMIT, name="mpc_linear")
    if koop is not None:
        A, B, lift = koop
        U = koopman_feedforward(A, B, lift, ref)
        out["mpc_trig"] = MPCController(A, B, lift, ref, U, cfg.TORQUE_LIMIT, name="mpc_trig")
    return out


# ------------------------------------------------------------ simulation
def run_letter(sc, letter):
    out = sc.out_dir(letter)
    os.makedirs(out, exist_ok=True)
    pts = sc.points(letter)
    print(f"\n=== MPC, {sc.what(letter)} (horizon {HORIZON:g} s) ===")
    with tracking(tl.MAIN, sc):                  # Koopman: fitted once, from true-arm data
        ref0 = sc.reference(letter)
        A, B, K, lift, info = fit_tracking_models(ref0, names=[KOOPMAN])[KOOPMAN]
        koop = (A, B, lift)
    rows, arrays = [], {"letter": pts, "ref": ref0["P"]}
    for cond in tracking_conditions():
        with tracking(cond, sc):
            ref = sc.reference(letter)
            ctrls = mpc_controllers(ref, design_local_lqr(), koop)   # linear: this condition's model
            print(f"[{sc.tag(letter)} | {cond.label()}]")
            for name, c in ctrls.items():
                T, X, U = simulate(c, ref)
                m, P = tracking_metrics(T, X, U, ref, pts)
                ms = float(np.mean(c.solve_ms)) if c.solve_ms else float("nan")
                rows.append(dict(scene=sc.name, letter=letter, condition=cond.name,
                                 label=cond.label(), controller=name, solve_ms=ms, **m))
                n = min(len(X), len(U), len(ref["T"]))
                arrays[f"path|{cond.name}|{name}"] = P
                arrays[f"u|{cond.name}|{name}"] = U[:n]
                print(f"  {STYLE[name][2]:22s} shape {m['shape_mm']:8.2f} mm  "
                      f"RMSE {m['rmse_mm']:8.2f} mm  sat {m['sat_pct']:5.1f}%  "
                      f"solve {ms:5.2f} ms/step{'  DIVERGED' if m['diverged'] else ''}",
                      flush=True)
    with open(os.path.join(out, "results_mpc.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    np.savez(os.path.join(out, "paths_mpc.npz"), **arrays)


# ------------------------------------------------------------ comparison
def _read(path, rename):
    """Rows of a results csv, controllers renamed via `rename` (others dropped)."""
    if not os.path.exists(path):
        return []
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["controller"] not in rename:
            continue
        r = dict(r, controller=rename[r["controller"]])
        for k in METRICS:
            r[k] = float(r[k])
        r["diverged"] = r["diverged"] == "True"
        rows.append(r)
    return rows


def _load(sc, letter):
    out = sc.out_dir(letter)
    rows = _read(os.path.join(out, "results_mpc.csv"), {n: n for n in NAMES})
    rows += _read(os.path.join(out, "results_linear.csv"), {"local_linear": "lqr_linear"})
    rows += _read(os.path.join(out, "results.csv"), {KOOPMAN: "lqr_trig"})
    arr = dict(np.load(os.path.join(out, "paths_mpc.npz")))
    for f, src, dst in (("paths_linear.npz", "local_linear", "lqr_linear"),
                        ("paths.npz", KOOPMAN, "lqr_trig")):
        p = os.path.join(out, f)
        if os.path.exists(p):
            for k, v in np.load(p).items():
                if k.startswith("path|") and k.endswith(f"|{src}"):
                    arr[k[:-len(src)] + dst] = v
    return rows, arr


def _cell(rows, cond_name, n):
    r = [q for q in rows if q["condition"] == cond_name and q["controller"] == n]
    if not r:
        return "—"
    return "diverged" if r[0]["diverged"] else f"{r[0]['shape_mm']:.2f}"


def fig(sc, letter, arr):
    conds = tracking_conditions()
    pts = arr["letter"]
    f, ax = plt.subplots(1, len(conds), figsize=(3.8 * len(conds), 4.2), squeeze=False)
    for a, cond in zip(ax[0], conds):
        _workspace(a)
        a.plot(pts[:, 0], pts[:, 1], color=tl.NEUTRAL, lw=6, solid_capstyle="round",
               label="target letter")
        for n in ("lqr_linear", "lqr_trig", "mpc_linear", "mpc_trig"):
            P = arr.get(f"path|{cond.name}|{n}")
            if P is not None:
                col, ls, lab = STYLE[n]
                a.plot(P[:, 0], P[:, 1], color=col, ls=ls, lw=1.8 if ls == "-" else 1.2,
                       label=lab)
        _limits(a, sc, pts)
        a.set_title(cond.label(), fontsize=9); a.set_xlabel("x (m)")
    ax[0, 0].set_ylabel("y (m)")
    f.tight_layout()
    h, l = ax[0, 0].get_legend_handles_labels()
    f.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, fontsize=8)
    tl.title(f, "Experiment 3 with MPC: linear model vs trig Koopman, same cost, horizon "
                f"{HORIZON:g} s and torque constraints (dotted: the same models with LQR)",
             f"{sc.what(letter)}; torque limit {sc.torque_limit} N·m", y=1.1)
    f.savefig(f"{FIG}/tracking_mpc_{sc.tag(letter)}.png"); plt.close(f)


def table(scenes):
    cols = ["lqr_linear", "lqr_trig", "mpc_linear", "mpc_trig"]
    md = [f"Experiment 3: shape error in mm (mean distance to the letter; lower is better). "
          f"Linear model vs trig Koopman, with LQR and with MPC (horizon {HORIZON:g} s, "
          "torque limits as constraints). Within each controller type only the model "
          "differs.", "",
          "| scene, letter | condition | " + " | ".join(STYLE[c][2] for c in cols)
          + " | MPC solve (ms/step, linear / trig) |",
          "|" + "---|" * (len(cols) + 3)]
    found = False
    for sc in scenes:
        for letter in sc.letters:
            if not os.path.exists(os.path.join(sc.out_dir(letter), "results_mpc.csv")):
                continue
            found = True
            rows, arr = _load(sc, letter)
            fig(sc, letter, arr)
            for cond in tracking_conditions():
                ms = [r["solve_ms"] for n in NAMES for r in rows
                      if r["condition"] == cond.name and r["controller"] == n]
                md.append(f"| {sc.name}, {letter} | {cond.label()} | "
                          + " | ".join(_cell(rows, cond.name, c) for c in cols)
                          + f" | {' / '.join(f'{float(v):.2f}' for v in ms)} |")
    if not found:
        print("no results_mpc.csv found: run without --figures first")
        return
    md += ["", "LQR columns come from run_tracking_fair.py (linear) and run_tracking.py "
           "(trig); '—' means that script has not been run."]
    path = os.path.join("results", "tracking", tl.TAG, "summary_mpc.md")
    open(path, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n" + "\n".join(md) + f"\n\nwrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=list(cfg.TRACK_RUN),
                    choices=list(cfg.TRACK_SCENES))
    ap.add_argument("--figures", action="store_true", help="only redraw from saved results")
    a = ap.parse_args()
    scenes = [Scene(s) for s in a.scenes]
    if not a.figures:
        for sc in scenes:
            for letter in sc.letters:
                run_letter(sc, letter)
    table(scenes)


if __name__ == "__main__":
    main()
