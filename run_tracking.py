"""EXPERIMENT 2: tracking a path (the arm tip draws letters) with LQR.

Two controllers, built identically (LQR gain + one-step least-squares
feedforward from their own model), differing only in the model:

  local_linear  Taylor model at upright (local linearization), the same model
                and gain as in balancing
  trig1         Koopman model with trigonometric observables, refit on the
                identification data over the letter's angle range

Main condition only (nominal arm, no noise).  Scenes (letters, size, centre,
drawing time, torque limit) are set in config.py, TRACK_SCENES / TRACK_RUN.

    python run_tracking.py --check                  # reachable, within the torque limit?
    python run_tracking.py                          # simulate + figures, scenes in TRACK_RUN
    python run_tracking.py --scenes small           # one scene
    python run_tracking.py --scenes big --letters PACMAN
    python run_tracking.py --figures                # only redraw from saved results
    python run_tracking.py --gif                    # also write the GIFs (slower)
Needs results/ident_data.npz (python run_koopman.py --stage data).

Writes, per scene:
  figures/tracking_<scene>_paths.png     drawn letters, local vs trig
  figures/tracking_<scene>_error.png     shape error, mean +- std along the letter
  figures/tracking_<scene>_<letter>_time.png   tip error and torques vs time
  figures/tracking_<scene>_<letter>.gif  (with --gif)
  results/tracking/<tag>/<scene>/<letter>/results.csv, paths.npz
and over all scenes:
  figures/tracking_size.png              shape error vs letter size (2+ sizes)
  results/tracking/<tag>/summary_tracking.md
"""
import argparse
import csv
import os

import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle

import config as cfg
import tool_lib as tl
from tool_lib import (build_reference, letter_points, max_angle_error, tracking_metrics,
                      letter_size, reach, inverse_kinematics)
from control import (design_local_lqr, linear_controller, fit_tracking_models,
                     koopman_controllers, path_stability, _wrapped_error)

FIG = "figures"
LOCAL, KOOP = "local_linear", "trig1"
NAMES = [LOCAL, KOOP]
LABEL = {LOCAL: "Local LQR (Taylor model)", KOOP: "Koopman LQR (trig)"}
COLOR = {LOCAL: tl.COLOR["local"], KOOP: tl.COLOR["trig1"]}
tl.apply_style()


class Scene:
    """One entry of config.TRACK_SCENES."""

    def __init__(self, name, only=None):
        s = cfg.TRACK_SCENES[name]
        self.name = name
        self.letters = [str(x).upper() for x in s["letters"]
                        if not only or str(x).upper() in only]
        self.center = tuple(float(v) for v in s["center"])
        self.size = letter_size(s["size"])
        self.draw_time = float(s["draw_time"])
        self.torque_limit = [float(v) for v in
                             np.minimum(s["torque_limit"], cfg.MOTOR_TORQUE_LIMIT)]
        self.tag = name + ("_" + "_".join(self.letters) if only else "")

    def what(self, letter=None):
        where = ("centred on the shoulder" if np.allclose(self.center, 0) else
                 f"centred at ({self.center[0]:g}, {self.center[1]:g}) m")
        head = f"letter '{letter}', " if letter else ""
        return (f"{head}{100 * self.size:.0f} cm high, {where}, drawn in "
                f"{self.draw_time:g} s, torque limit {self.torque_limit} N m")

    def reference(self, letter):
        with tl.applied(tl.MAIN):
            cfg.TORQUE_LIMIT = list(self.torque_limit)
            return build_reference(letter, self.size, self.draw_time, self.center)

    def points(self, letter):
        return letter_points(letter, self.size, self.center)

    def out_dir(self, letter):
        return os.path.join("results", "tracking", tl.TAG, self.name, letter)

    def has(self, letter):
        return os.path.exists(os.path.join(self.out_dir(letter), "results.csv"))


# ------------------------------------------------------------ check
def check(scenes):
    """Is each letter reachable, and within the torque limit?"""
    np.set_printoptions(precision=3, suppress=True)
    lo, hi = reach()
    print(f"arm reaches {lo:.2f}-{hi:.2f} m from the shoulder")
    for sc in scenes:
        for letter in sc.letters:
            ref = sc.reference(letter)
            r = np.hypot(*sc.points(letter).T)
            d = _wrapped_error(ref["X"])
            print(f"{sc.name}: {sc.what(letter)}\n"
                  f"  tip distance {r.min():.3f}-{r.max():.3f} m; torque needed "
                  f"{ref['torque_need']}  {'ok' if ref['feasible'] else 'EXCEEDS LIMIT'}\n"
                  f"  joint offsets from upright: dq1 {d[:, 0].min():+.2f}..{d[:, 0].max():+.2f}, "
                  f"dq2 {d[:, 1].min():+.2f}..{d[:, 1].max():+.2f} rad (Koopman refit on "
                  f"|dq| <= {min(np.pi, max_angle_error(ref) + cfg.TRACK_R_MARGIN):.2f} rad)")


# ------------------------------------------------------------ simulation
def run_letter(sc, letter):
    """Simulate both controllers on the true arm and save the results."""
    print(f"\n=== {sc.name}: {sc.what(letter)} ===")
    ref = sc.reference(letter)
    print(f"torque needed {np.round(ref['torque_need'], 2)} N m: "
          f"{'feasible' if ref['feasible'] else 'EXCEEDS THE LIMIT'}")
    with tl.applied(tl.MAIN):
        cfg.TORQUE_LIMIT = list(sc.torque_limit)
        ctrls = {LOCAL: linear_controller(ref, design_local_lqr())}
        ctrls.update(koopman_controllers(ref, fit_tracking_models(ref, [KOOP])))
        pts = sc.points(letter)
        rows, arrays = [], {"letter": pts, "ref": ref["P"], "order": np.array(NAMES)}
        for name in NAMES:
            if name not in ctrls:
                print(f"  {LABEL[name]}: no stabilizing design, skipped"); continue
            unst, rho = path_stability(ctrls[name], ref)
            T, X, U = tl.simulate(ctrls[name], ref["X"][0], tf=ref["T"][-1], seed=cfg.SEED)
            m, P = tracking_metrics(T, X, U, ref, pts)
            n = min(len(X), len(U), len(ref["T"]))
            rows.append(dict(scene=sc.name, letter=letter, condition="main",
                             controller=name, path_unstable_pct=unst, path_max_rho=rho, **m))
            arrays[f"path|main|{name}"] = P
            arrays[f"err|main|{name}"] = np.linalg.norm(P[:n] - ref["P"][:n], axis=1)
            arrays[f"u|main|{name}"] = U[:n]
            arrays[f"x|main|{name}"] = np.asarray(X)[:n]
            print(f"  {LABEL[name]:26s} shape {m['shape_mm']:7.2f} mm   "
                  f"sat {m['sat_pct']:5.1f}%   gain unstable on {unst:5.1f}% of the path"
                  f"{'   DIVERGED' if m['diverged'] else ''}", flush=True)
    out = sc.out_dir(letter)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    np.savez(os.path.join(out, "paths.npz"), **arrays)


# ------------------------------------------------------------ loading
def load(sc, letter):
    """Saved results of one letter: {controller: row} and the arrays."""
    out = sc.out_dir(letter)
    rows = {}
    for r in csv.DictReader(open(os.path.join(out, "results.csv"), encoding="utf-8")):
        if r.get("condition", "main") != "main" or r["controller"] not in NAMES:
            continue                       # older runs also saved other controllers
        for k in ("shape_mm", "rmse_mm", "max_mm", "sat_pct", "peak_u1", "peak_u2",
                  "path_unstable_pct", "path_max_rho"):
            if k in r:
                r[k] = float(r[k])
        r["diverged"] = r["diverged"] == "True"
        rows[r["controller"]] = r
    return rows, dict(np.load(os.path.join(out, "paths.npz")))


def shape_samples(sc, letter, arr, name):
    """Distance (mm) of every pen-down tip sample to the nearest letter point."""
    P = arr.get(f"path|main|{name}")
    if P is None:
        return None
    ref = sc.reference(letter)
    k = min(len(P), len(ref["T"]))
    on = ref["draw"][:k] & ref["pen"][:k]
    return 1000 * cKDTree(arr["letter"]).query(P[:k][on])[0]


# ------------------------------------------------------------ figures
def _workspace(a):
    for r in reach():
        a.add_patch(Circle((0.0, 0.0), r, fill=False, ls=":", lw=0.8, color=tl.TEXT2))
    a.plot([0], [0], marker="o", ms=6, color=tl.TEXT, zorder=5)


def _zoom(a, sc, pts):
    if np.allclose(sc.center, 0):
        L = 1.1 * reach()[1]
        a.set_xlim(-L, L); a.set_ylim(-L, L)
    else:
        pad = 0.35 * sc.size
        a.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
        a.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    a.set_aspect("equal")


def _start(a, ref_P):
    """The arm at t = 0, the pen's start point and the drawing direction."""
    q1, q2 = inverse_kinematics(ref_P[:1])[0]
    l1, l2 = cfg.LENGTH
    elbow = np.array([l1 * np.sin(q1), -l1 * np.cos(q1)])
    tip = elbow + l2 * np.array([np.sin(q1 + q2), -np.cos(q1 + q2)])
    a.plot([0, elbow[0], tip[0]], [0, elbow[1], tip[1]], color=tl.TEXT, lw=2.2, alpha=0.35,
           solid_capstyle="round", zorder=2, label="arm at the start")
    a.plot(*ref_P[0], "o", mfc="white", mec=tl.TEXT, mew=1.6, ms=8, zorder=6,
           label="start")
    d = np.linalg.norm(ref_P - ref_P[0], axis=1)
    k = int(np.argmax(d > 0.15 * max(d.max(), 1e-9)))
    if k > 0:
        a.annotate("", xy=ref_P[k], xytext=ref_P[0], zorder=6,
                   arrowprops=dict(arrowstyle="->", color=tl.TEXT, lw=1.4))


def fig_paths(sc, data):
    """One panel per letter: target, local path, trig path, start pose."""
    letters = list(data)
    fig, ax = plt.subplots(1, len(letters), figsize=(4.6 * len(letters), 4.8), squeeze=False)
    for a, letter in zip(ax[0], letters):
        rows, arr = data[letter]
        pts = arr["letter"]
        a.plot(pts[:, 0], pts[:, 1], color=tl.NEUTRAL, lw=7, solid_capstyle="round",
               label="target")
        for n in NAMES:
            P, r = arr.get(f"path|main|{n}"), rows.get(n)
            if P is None or r is None:
                continue
            txt = "diverged" if r["diverged"] else f"{r['shape_mm']:.1f} mm"
            a.plot(P[:, 0], P[:, 1], color=COLOR[n], lw=1.8, label=f"{LABEL[n]}: {txt}")
        _start(a, arr["ref"])
        _zoom(a, sc, pts)
        a.set_title(letter, fontsize=10); a.set_xlabel("x (m)")
        a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax[0, 0].set_ylabel("y (m)")
    fig.tight_layout()
    tl.title(fig, "Tracking: local LQR vs Koopman LQR (same gain design, same feedforward rule)",
             f"{sc.what()}; legend: mean distance from the drawn line to the letter", y=1.08)
    fig.savefig(f"{FIG}/tracking_{sc.tag}_paths.png"); plt.close(fig)


def fig_error(sc, data):
    """Shape error per letter: mean +- std of the distance along the letter."""
    letters = list(data)
    fig, a = plt.subplots(figsize=(2.6 + 1.6 * len(letters), 3.8))
    x = np.arange(len(letters)); w = 0.36; top = 0
    for i, n in enumerate(NAMES):
        for j, letter in enumerate(letters):
            rows, arr = data[letter]
            r, d = rows.get(n), shape_samples(sc, letter, arr, n)
            if r is None or d is None:
                continue
            xi = x[j] + (i - 0.5) * w
            if r["diverged"]:
                a.text(xi, 0, "diverged", rotation=90, ha="center", va="bottom", fontsize=8)
                continue
            m, sd = d.mean(), d.std()
            a.bar(xi, m, w, color=COLOR[n], label=LABEL[n] if j == 0 else None)
            a.errorbar(xi, m, yerr=[[min(sd, m)], [sd]], color=tl.TEXT, capsize=5, lw=1)
            a.text(xi, m + sd, f"{m:.1f} ± {sd:.1f}", ha="center", va="bottom", fontsize=8.5)
            top = max(top, m + sd)
    a.set_xticks(x); a.set_xticklabels(letters)
    a.set_ylabel("shape error (mm)\ndistance from the drawn line to the letter")
    a.set_ylim(0, 1.3 * top if top else 1)
    a.grid(axis="x", visible=False)
    a.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    tl.title(fig, f"Shape error, {100 * sc.size:.0f} cm letters (lower is better)",
             "bars: mean; whiskers: ±1 std of the distance along the letter "
             "(one deterministic run each)", y=1.12)
    fig.savefig(f"{FIG}/tracking_{sc.tag}_error.png"); plt.close(fig)


def fig_time(sc, letter, arr):
    """Tip error and both torques vs time."""
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for n in NAMES:
        err, U = arr.get(f"err|main|{n}"), arr.get(f"u|main|{n}")
        if err is None:
            continue
        t = np.arange(len(err)) * cfg.DT
        ax[0].plot(t, 1000 * err, color=COLOR[n], lw=1.6, label=LABEL[n])
        ax[1].plot(t, U[:, 0], color=COLOR[n], lw=1.4)
        ax[2].plot(t, U[:, 1], color=COLOR[n], lw=1.4)
    for a, j in ((ax[1], 0), (ax[2], 1)):
        for s in (1, -1):
            a.axhline(s * sc.torque_limit[j], color=tl.TEXT2, ls=":", lw=0.8)
        a.set_ylabel(f"$u_{j + 1}$ (N m)")
    for a in ax:
        a.axvline(sc.draw_time, color=tl.TEXT2, ls="--", lw=0.8)
    ax[0].set_ylabel("tip error (mm)"); ax[0].set_yscale("log")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[2].set_xlabel("time (s)  (dashed: letter finished, holding the end point)")
    fig.tight_layout()
    tl.title(fig, "Tip error and joint torques vs time", f"{sc.name}: {sc.what(letter)}",
             y=1.05)
    fig.savefig(f"{FIG}/tracking_{sc.name}_{letter}_time.png"); plt.close(fig)


def gif(sc, letter, arr, fps=25):
    """Both arms drawing the letter, side by side."""
    names = [n for n in NAMES if f"x|main|{n}" in arr]
    if not names:
        return
    l1 = cfg.LENGTH[0]
    X = {n: np.nan_to_num(arr[f"x|main|{n}"]) for n in names}
    P = {n: tl.forward_kinematics(X[n]) for n in names}
    N = min(len(v) for v in X.values())
    idx = np.arange(0, N, max(1, int(round(1.0 / (fps * cfg.DT)))))
    fig, axs = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.8), squeeze=False)
    pts = arr["letter"]; L = 1.1 * reach()[1]
    arms, trails = {}, {}
    for a, n in zip(axs[0], names):
        _workspace(a)
        a.plot(pts[:, 0], pts[:, 1], color=tl.NEUTRAL, lw=5, solid_capstyle="round")
        trails[n], = a.plot([], [], color=COLOR[n], lw=1.8)
        arms[n], = a.plot([], [], "o-", color=tl.TEXT, lw=2.5, ms=4)
        a.set_xlim(-L, L); a.set_ylim(-L, L); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(LABEL[n], fontsize=9)
    head = fig.suptitle("", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    def update(i):
        j = idx[i]
        for n in names:
            q1 = X[n][j, 0]
            elbow, tip = (l1 * np.sin(q1), -l1 * np.cos(q1)), P[n][j]
            arms[n].set_data([0, elbow[0], tip[0]], [0, elbow[1], tip[1]])
            trails[n].set_data(P[n][:j + 1, 0], P[n][:j + 1, 1])
        head.set_text(f"{sc.name}: letter '{letter}', {100 * sc.size:.0f} cm\n"
                      f"t = {j * cfg.DT:4.2f} s")
        return [*arms.values(), *trails.values(), head]

    anim = animation.FuncAnimation(fig, update, frames=len(idx), blit=False)
    anim.save(f"{FIG}/tracking_{sc.name}_{letter}.gif", writer=animation.PillowWriter(fps=fps))
    plt.close(fig)


def fig_size(scenes):
    """Shape error vs letter height for scenes sharing one centre (size sweep)."""
    off = [sc for sc in scenes if not np.allclose(sc.center, 0)]
    if not off:
        return
    centres = [sc.center for sc in off]
    sweep = sorted([sc for sc in off if sc.center == max(set(centres), key=centres.count)],
                   key=lambda sc: sc.size)
    letters = [l for l in dict.fromkeys(l for sc in sweep for l in sc.letters)
               if sum(sc.has(l) for sc in sweep if l in sc.letters) >= 2]
    if not letters:
        return
    fig, ax = plt.subplots(1, len(letters), figsize=(4.2 * len(letters), 3.6), squeeze=False)
    for a, letter in zip(ax[0], letters):
        scs = [sc for sc in sweep if letter in sc.letters and sc.has(letter)]
        rows = [load(sc, letter)[0] for sc in scs]
        x = 100 * np.array([sc.size for sc in scs])
        ok = [r[n]["shape_mm"] for r in rows for n in NAMES if n in r and not r[n]["diverged"]]
        top = 1.3 * max(ok) if ok else 10.0
        for n in NAMES:
            y = np.array([np.nan if n not in r else (top if r[n]["diverged"] else r[n]["shape_mm"])
                          for r in rows])
            a.plot(x, np.where(y >= top, np.nan, y), "o-", color=COLOR[n], lw=1.8, label=LABEL[n])
            a.plot(x[y >= top], y[y >= top], "x", color=COLOR[n], ms=10, mew=2.2)
        a.set_ylim(0, top * 1.08)
        a.set_xticks(x); a.set_xlabel("letter height (cm)")
        a.set_title(letter, fontsize=10)
    ax[0, 0].set_ylabel("shape error (mm)")
    ax[0, 0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    tl.title(fig, "Shape error vs letter size (x on the top edge = diverged)",
             f"same centre {sweep[0].center} m, same mean tip speed, same torque limit", y=1.1)
    fig.savefig(f"{FIG}/tracking_size.png"); plt.close(fig)


def summary(scenes):
    md = ["Tracking, shape error in mm (mean distance from the drawn line to the letter; "
          "lower is better).", "",
          f"| scene | letter | size (cm) | {LABEL[LOCAL]} | {LABEL[KOOP]} | Koopman / local |",
          "|---|---|---|---|---|---|"]
    for sc in scenes:
        for letter in sc.letters:
            if not sc.has(letter):
                continue
            rows, _ = load(sc, letter)
            cell = {n: ("—" if n not in rows else "diverged" if rows[n]["diverged"]
                        else f"{rows[n]['shape_mm']:.2f}") for n in NAMES}
            both = all(n in rows and not rows[n]["diverged"] for n in NAMES)
            ratio = (f"×{rows[KOOP]['shape_mm'] / rows[LOCAL]['shape_mm']:.2f}" if both else "")
            md.append(f"| {sc.name} | {letter} | {100 * sc.size:.0f} | {cell[LOCAL]} | "
                      f"{cell[KOOP]} | {ratio} |")
    path = os.path.join("results", "tracking", tl.TAG, "summary_tracking.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n" + "\n".join(md) + f"\n\nwrote {path}")


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=list(cfg.TRACK_RUN),
                    choices=list(cfg.TRACK_SCENES))
    ap.add_argument("--letters", nargs="+", metavar="LETTER", help="only these letters")
    ap.add_argument("--check", action="store_true", help="only check the letters are feasible")
    ap.add_argument("--figures", action="store_true", help="only redraw from saved results")
    ap.add_argument("--gif", action="store_true", help="also write the GIFs (slower)")
    a = ap.parse_args()
    only = [l.upper() for l in a.letters] if a.letters else None
    scenes = [Scene(s, only) for s in a.scenes]
    if a.check:
        check(scenes)
        return
    os.makedirs(FIG, exist_ok=True)
    for sc in scenes:
        if not a.figures:
            for letter in sc.letters:
                run_letter(sc, letter)
        data = {l: load(sc, l) for l in sc.letters if sc.has(l)}
        if not data:
            print(f"{sc.name}: no saved results; run without --figures first")
            continue
        fig_paths(sc, data)
        fig_error(sc, data)
        for letter, (_, arr) in data.items():
            fig_time(sc, letter, arr)
            if a.gif:
                gif(sc, letter, arr)
        print(f"wrote figures/tracking_{sc.tag}_*.png")
    fig_size([Scene(s) for s in cfg.TRACK_RUN])
    summary([Scene(s) for s in cfg.TRACK_RUN])


if __name__ == "__main__":
    main()