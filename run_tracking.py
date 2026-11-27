"""EXPERIMENT 3: tracking a path (the arm tip draws letters), with LQR.

The question is the same as for balancing: does a Koopman model beat local
linearization when the controller is the same?  So the two main controllers
are built IDENTICALLY (LQR gain + one-step least-squares feedforward from
their own model) and differ only in the model:

  local_linear  Taylor model at upright              (local linearization)
  trig1 ...     Koopman model, sets in TRACK_OBSERVABLES, refit on data covering
                the letter, fitted once from the true arm's data
  local_fixed   upright LQR gain + EXACT nonlinear inverse-dynamics feedforward:
                given the full model, so it is an upper bound, not a peer

Varied: TRACK_ROBUSTNESS (default: model error; the physics-based designs are
rebuilt under each condition, Koopman is not).  Fixed per scene (config.py,
TRACK_SCENES): letters, centre, size, drawing time, torque limit; Q, R, dt.

    python run_tracking.py --check            # reachable, within the torque limit?
    python run_tracking.py                    # every scene in TRACK_RUN
    python run_tracking.py --scenes small     # one scene
    python run_tracking.py --figures          # only redraw from saved results
    python run_tracking.py --gif              # also write the (slower) GIFs
Needs results/ident_data.npz (python run_koopman.py --stage data).

Writes results/tracking/<tag>/<scene>/<letter>/results.csv, paths.npz,
summary_tracking.md;  results/tracking/<tag>/summary_scenes.md;
figures/tracking_paths_<scene>_<letter>.png, tracking_timeseries_...png,
tracking_scale.png (shape error vs letter size, when 2+ sizes are run)
"""
import argparse
import csv
import os
from contextlib import contextmanager

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle

import config as cfg
import tool_lib as tl
from tool_lib import (build_reference, letter_points, max_angle_error, tracking_metrics,
                      letter_size, reach, inverse_kinematics)
from control import (design_local_lqr, linear_controller, physics_feedforward,
                     TrackingController, fit_tracking_models, koopman_controllers,
                     path_stability, _wrapped_error)

FIG = "figures"
BASELINE, REFERENCE = "local_linear", "local_fixed"
tl.apply_style()


class Scene:
    """One entry of config.TRACK_SCENES, with sizes and limits resolved."""

    def __init__(self, name):
        s = cfg.TRACK_SCENES[name]
        self.name = name
        self.letters = [str(x).upper() for x in s["letters"]]
        self.center = tuple(float(v) for v in s["center"])
        self.size = letter_size(s["size"])
        self.draw_time = float(s["draw_time"])
        self.torque_limit = [float(v) for v in
                             np.minimum(s["torque_limit"], cfg.MOTOR_TORQUE_LIMIT)]

    def what(self, letter):
        where = ("centred on the shoulder" if np.allclose(self.center, 0) else
                 f"centred at ({self.center[0]:g}, {self.center[1]:g}) m")
        return (f"{self.name} scene: letter '{letter}', {100 * self.size:.0f} cm high, "
                f"{where}, drawn in {self.draw_time:g} s")

    def reference(self, letter):
        return build_reference(letter, self.size, self.draw_time, self.center)

    def points(self, letter):
        return letter_points(letter, self.size, self.center)

    def out_dir(self, letter):
        return os.path.join("results", "tracking", tl.TAG, self.name, letter)

    def tag(self, letter):
        return f"{self.name}_{letter}"


def tracking_conditions():
    """Main condition plus the robustness variables tracking uses."""
    return tl.conditions("all", groups=cfg.TRACK_ROBUSTNESS)


@contextmanager
def tracking(cond, scene):
    """Apply a condition, with the scene's torque limit."""
    with tl.applied(cond):
        cfg.TORQUE_LIMIT = list(scene.torque_limit)
        yield cond


def simulate(ctrl, ref):
    """One run on the TRUE plant of the current condition; the same noise
    seed for every controller."""
    return tl.simulate(ctrl, ref["X"][0], tf=ref["T"][-1], seed=cfg.SEED)


# ------------------------------------------------------------ check
def check(scenes):
    """Is each letter reachable, and within the torque limit?"""
    np.set_printoptions(precision=3, suppress=True)
    lo, hi = reach()
    print(f"arm reaches {lo:.2f}-{hi:.2f} m from the shoulder")
    for sc in scenes:
        for letter in sc.letters:
            r = np.hypot(*sc.points(letter).T)               # distance from the shoulder
            print(f"{sc.what(letter)}: tip distance {r.min():.3f}-{r.max():.3f} m; "
                  f"torque limit {sc.torque_limit} N m")
            for cond in tracking_conditions():
                with tracking(cond, sc):
                    ref = sc.reference(letter)
                    print(f"  {cond.label():30s} torque needed {ref['torque_need']}  "
                          f"{'ok' if ref['feasible'] else 'EXCEEDS LIMIT'}")
            d = _wrapped_error(ref["X"])
            print(f"  joint offsets from upright along the path: "
                  f"dq1 {d[:, 0].min():+.2f}..{d[:, 0].max():+.2f} rad, "
                  f"dq2 {d[:, 1].min():+.2f}..{d[:, 1].max():+.2f} rad (tracking refits "
                  f"Koopman on |dq| <= "
                  f"{min(np.pi, max_angle_error(ref) + cfg.TRACK_R_MARGIN):.2f} rad)")


# ------------------------------------------------------------ simulation
def controllers(ref, koop):
    """The three trackers for one condition (physics designs use this
    condition's model; `koop` was fitted once from the true arm)."""
    d = design_local_lqr()
    out = {BASELINE: linear_controller(ref, d)}
    out.update(koop)
    out[REFERENCE] = TrackingController(ref["T"], ref["X"], physics_feedforward(ref),
                                        d["K"], cfg.TORQUE_LIMIT, name=REFERENCE)
    return out


def run_letter(sc, letter):
    out = sc.out_dir(letter)
    os.makedirs(out, exist_ok=True)
    print(f"\n=== Experiment 3: {sc.what(letter)} ===")
    with tracking(tl.MAIN, sc):
        ref0 = sc.reference(letter)
        print(f"torque needed on the nominal arm {np.round(ref0['torque_need'], 2)} N·m "
              f"(limit {sc.torque_limit}): "
              f"{'feasible' if ref0['feasible'] else 'EXCEEDS THE LIMIT'}")
        koop = koopman_controllers(ref0, fit_tracking_models(ref0))
    order = [BASELINE] + [n for n in cfg.TRACK_OBSERVABLES if n in koop] + [REFERENCE]
    pts = sc.points(letter)
    rows, arrays = [], {"letter": pts, "ref": ref0["P"], "order": np.array(order)}
    for cond in tracking_conditions():
        with tracking(cond, sc):
            ref = sc.reference(letter)              # same path; torque need on this arm
            ctrls = controllers(ref, koop)
            print(f"\n[{sc.tag(letter)} | {cond.label()}]")
            for name in order:
                unst, rho = path_stability(ctrls[name], ref)   # gain along the path
                T, X, U = simulate(ctrls[name], ref)
                m, P = tracking_metrics(T, X, U, ref, pts)
                rows.append(dict(scene=sc.name, letter=letter, condition=cond.name,
                                 group=cond.group, label=cond.label(), controller=name,
                                 path_unstable_pct=unst, path_max_rho=rho, **m))
                n = min(len(X), len(U), len(ref["T"]))
                arrays[f"path|{cond.name}|{name}"] = P
                arrays[f"err|{cond.name}|{name}"] = np.linalg.norm(P[:n] - ref["P"][:n], axis=1)
                arrays[f"u|{cond.name}|{name}"] = U[:n]
                if cond.group == "main":
                    arrays[f"x|main|{name}"] = np.asarray(X)[:n]    # for the GIF
                print(f"  {tl.LABEL[name]:50s} shape {m['shape_mm']:8.2f} mm  "
                      f"RMSE {m['rmse_mm']:8.2f} mm  sat {m['sat_pct']:5.1f}%  "
                      f"gain unstable on {unst:5.1f}% of path"
                      f"{'  DIVERGED' if m['diverged'] else ''}", flush=True)
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    np.savez(os.path.join(out, "paths.npz"), **arrays)


# ------------------------------------------------------------ results
def _load(sc, letter):
    out = sc.out_dir(letter)
    rows = list(csv.DictReader(open(os.path.join(out, "results.csv"), encoding="utf-8")))
    for r in rows:
        for k in ("rmse_mm", "max_mm", "shape_mm", "final_mm", "sat_pct", "peak_u1",
                  "peak_u2", "path_unstable_pct", "path_max_rho"):
            if k in r:
                r[k] = float(r[k])
        r["diverged"] = r["diverged"] == "True"
    arr = dict(np.load(os.path.join(out, "paths.npz")))
    return rows, arr, [str(n) for n in arr["order"]]


def _get(rows, cond_name, n):
    r = [q for q in rows if q["condition"] == cond_name and q["controller"] == n]
    return r[0] if r else None


def _cell(r):
    if r is None:
        return "—"
    return "diverged" if r["diverged"] else f"{r['shape_mm']:.2f}"


def _verdict(rows, cond_name, koops):
    """Best Koopman vs the linear-model baseline (the fair comparison)."""
    lin = _get(rows, cond_name, BASELINE)
    ok = [(r["shape_mm"], r["controller"]) for r in (_get(rows, cond_name, n) for n in koops)
          if r and not r["diverged"]]
    if lin is None:
        return "—"
    if not ok:
        return "both diverged" if lin["diverged"] else "linear better (Koopman diverged)"
    if lin["diverged"]:
        return f"Koopman ({tl.SHORT[min(ok)[1]]}); linear diverged"
    best, who = min(ok)
    ratio = best / lin["shape_mm"]
    if ratio < 0.99:
        return f"Koopman better ({tl.SHORT[who]}, ×{ratio:.2f})"
    return f"linear better (Koopman ×{ratio:.2f})" if ratio > 1.01 else "tie"


def _workspace(a):
    """Shoulder motor and the ring the tip can reach."""
    for r in reach():                                   # the shoulder is at the origin
        a.add_patch(Circle((0.0, 0.0), r, fill=False, ls=":", lw=0.8, color=tl.TEXT2))
    a.plot([0], [0], marker="o", ms=6, color=tl.TEXT, zorder=5)


def _limits(a, sc, pts):
    if np.allclose(sc.center, 0):                       # whole workspace
        L = 1.1 * reach()[1]
        a.set_xlim(-L, L); a.set_ylim(-L, L)
    else:                                               # zoom on the small letter
        pad = 0.35 * sc.size
        a.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
        a.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    a.set_aspect("equal")


def _style(n):
    """Colour, line style, width: the exact-model reference is grey and thin."""
    if n == REFERENCE:
        return tl.TEXT2, "-", 0.9
    return tl.COLOR[n], "-" if n == BASELINE else tl.LS[n], 1.8


def _start(a, ref_P):
    """The arm at t = 0 (shoulder -> elbow -> tip, from the reference pose),
    the pen's start point and an arrow for the drawing direction."""
    q1, q2 = inverse_kinematics(ref_P[:1])[0]
    l1, l2 = cfg.LENGTH
    elbow = np.array([l1 * np.sin(q1), -l1 * np.cos(q1)])
    tip = elbow + l2 * np.array([np.sin(q1 + q2), -np.cos(q1 + q2)])
    a.plot([0, elbow[0], tip[0]], [0, elbow[1], tip[1]], color=tl.TEXT, lw=2.2, alpha=0.35,
           solid_capstyle="round", zorder=2, label="arm at the start")
    a.plot(*elbow, "o", color=tl.TEXT, ms=5, alpha=0.5, zorder=2)
    a.plot(*ref_P[0], "o", mfc="white", mec=tl.TEXT, mew=1.6, ms=8, zorder=6,
           label="start (pen down)")
    d = np.linalg.norm(ref_P - ref_P[0], axis=1)
    k = int(np.argmax(d > 0.15 * max(d.max(), 1e-9)))     # first clear step away
    if k > 0:
        a.annotate("", xy=ref_P[k], xytext=ref_P[0], zorder=6,
                   arrowprops=dict(arrowstyle="->", color=tl.TEXT, lw=1.4))


def fig_paths(sc, letter, arr, order):
    """One panel per condition: the target letter and every controller's tip path."""
    conds = tracking_conditions()
    pts = arr["letter"]
    fig, ax = plt.subplots(1, len(conds), figsize=(3.8 * len(conds), 4.2), squeeze=False)
    for a, cond in zip(ax[0], conds):
        _workspace(a)
        a.plot(pts[:, 0], pts[:, 1], color=tl.NEUTRAL, lw=6, solid_capstyle="round",
               label="target letter")
        for name in order:
            P = arr.get(f"path|{cond.name}|{name}")
            if P is not None:
                col, ls, lw = _style(name)
                a.plot(P[:, 0], P[:, 1], color=col, ls=ls, lw=lw, label=tl.LABEL[name])
        _start(a, arr["ref"])
        _limits(a, sc, pts)
        a.set_title(cond.label(), fontsize=9)
        a.set_xlabel("x (m)")
    ax[0, 0].set_ylabel("y (m)")
    fig.tight_layout()
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8)
    tl.title(fig, "Experiment 3: linear model vs Koopman model, same LQR tracker "
                  "(grey: given the exact nonlinear model, an upper bound)",
             f"{sc.what(letter)}; torque limit {sc.torque_limit} N·m; one variable "
             "changed per panel", y=1.1)
    fig.savefig(f"{FIG}/tracking_paths_{sc.tag(letter)}.png"); plt.close(fig)


def fig_scale(scenes):
    """Letter size sweep: shape error vs letter height, one line per controller,
    one panel per condition, one row per letter.  Diverged runs are drawn as
    an x on the top edge."""
    # the sweep = the scenes that share the most common centre (not the shoulder)
    off = [sc for sc in scenes if not np.allclose(sc.center, 0)]
    if not off:
        return
    centres = [sc.center for sc in off]
    common = max(set(centres), key=centres.count)
    scenes = [sc for sc in off if sc.center == common]
    letters = [l for l in dict.fromkeys(l for sc in scenes for l in sc.letters)
               if sum(os.path.exists(os.path.join(sc.out_dir(l), "results.csv"))
                      for sc in scenes if l in sc.letters) >= 2]
    if not letters:
        return
    scenes = sorted(scenes, key=lambda sc: sc.size)
    conds = tracking_conditions()
    fig, ax = plt.subplots(len(letters), len(conds), figsize=(3.6 * len(conds),
                           3.3 * len(letters)), squeeze=False, sharey="row")
    for i, letter in enumerate(letters):
        data = {}
        for sc in scenes:
            if letter in sc.letters and os.path.exists(os.path.join(sc.out_dir(letter),
                                                                    "results.csv")):
                rows, _, order = _load(sc, letter)
                data[sc.size] = (rows, order)
        sizes = sorted(data)
        order = data[sizes[0]][1]
        ok_vals = [r["shape_mm"] for rows, _ in data.values() for r in rows
                   if not r["diverged"]]
        top = 2.0 * max(ok_vals) if ok_vals else 100.0
        for j, cond in enumerate(conds):
            a = ax[i, j]
            for n in order:
                col, ls, lw = _style(n)
                y = []
                for sz in sizes:
                    r = _get(data[sz][0], cond.name, n)
                    y.append(np.nan if r is None else (top if r["diverged"] else r["shape_mm"]))
                y = np.array(y)
                x = 100 * np.array(sizes)
                a.plot(x, np.where(y >= top, np.nan, y), color=col, ls=ls, lw=lw,
                       marker=tl.MARKER.get(n, "o"), ms=5, label=tl.SHORT[n])
                a.plot(x[y >= top], y[y >= top], "x", color=col, ms=9, mew=2)
            a.set_yscale("log"); a.set_ylim(top=top * 1.3)
            a.set_xticks(100 * np.array(sizes))
            a.set_xlabel("letter height [cm]")
            a.set_title(f"{letter}: {cond.label()}", fontsize=8)
        ax[i, 0].set_ylabel("shape error [mm] (log)")
    ax[0, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    tl.title(fig, "Experiment 3: letter size varied. Does the linear model fall behind "
                  "as the letter grows?",
             f"same centre {scenes[0].center} m, same torque limit, same mean tip speed; "
             "x on the top edge = diverged", y=1.06)
    fig.savefig(f"{FIG}/tracking_scale.png"); plt.close(fig)
    print(f"wrote {FIG}/tracking_scale.png")


def fig_timeseries(sc, letter, arr, order):
    """Main condition: tip error and both torques vs time."""
    fig, ax = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    for name in order:
        err, U = arr.get(f"err|main|{name}"), arr.get(f"u|main|{name}")
        if err is None:
            continue
        tt = np.arange(len(err)) * cfg.DT
        col, ls, lw = _style(name)
        kw = dict(color=col, ls=ls, lw=lw)
        ax[0].plot(tt, 1000 * err, label=tl.LABEL[name], **kw)
        ax[1].plot(tt, U[:, 0], **kw)
        ax[2].plot(tt, U[:, 1], **kw)
    for a, j in ((ax[1], 0), (ax[2], 1)):
        for sgn in (1, -1):
            a.axhline(sgn * sc.torque_limit[j], color=tl.TEXT2, ls=":", lw=0.8)
        a.set_ylabel(f"$u_{j + 1}$ (N·m)")
    for a in ax:
        a.axvline(sc.draw_time, color=tl.TEXT2, ls="--", lw=0.8)
    ax[0].annotate("letter finished, holding", (sc.draw_time, 1), xytext=(4, 4),
                   textcoords="offset points", fontsize=8, color=tl.TEXT2)
    ax[0].set_ylabel("tip error (mm)"); ax[0].set_yscale("log")
    ax[0].legend(fontsize=7, loc="upper right")
    ax[2].set_xlabel("time (s)")
    fig.tight_layout()
    tl.title(fig, f"Experiment 3: tip error and joint torques vs time ({sc.what(letter)})",
             f"main condition; torque limit {sc.torque_limit} N·m", y=1.05)
    fig.savefig(f"{FIG}/tracking_timeseries_{sc.tag(letter)}.png"); plt.close(fig)


def gif(sc, letter, arr, order, fps=25):
    """Main condition: every controller's arm drawing the letter, side by side."""
    names = [n for n in order if f"x|main|{n}" in arr]
    if not names:
        return
    l1 = cfg.LENGTH[0]
    X = {n: np.nan_to_num(arr[f"x|main|{n}"]) for n in names}
    P = {n: tl.forward_kinematics(X[n]) for n in names}
    N = min(len(v) for v in X.values())
    idx = np.arange(0, N, max(1, int(round(1.0 / (fps * cfg.DT)))))
    fig, axs = plt.subplots(1, len(names), figsize=(2.9 * len(names), 3.4), squeeze=False)
    pts = arr["letter"]
    arms, trails = {}, {}
    for a, n in zip(axs[0], names):
        _workspace(a)
        a.plot(pts[:, 0], pts[:, 1], color=tl.NEUTRAL, lw=5, solid_capstyle="round")
        trails[n], = a.plot([], [], color=_style(n)[0], lw=1.8)
        arms[n], = a.plot([], [], "o-", color=tl.TEXT, lw=2.5, ms=4)
        L = 1.1 * reach()[1]
        a.set_xlim(-L, L); a.set_ylim(-L, L); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(tl.LABEL[n], fontsize=8)
    head = fig.suptitle("", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    def update(i):
        j = idx[i]
        for n in names:
            q1 = X[n][j, 0]
            elbow, tip = (l1 * np.sin(q1), -l1 * np.cos(q1)), P[n][j]
            arms[n].set_data([0, elbow[0], tip[0]], [0, elbow[1], tip[1]])
            trails[n].set_data(P[n][:j + 1, 0], P[n][:j + 1, 1])
        head.set_text(f"Experiment 3: {sc.what(letter)}\nt = {j * cfg.DT:4.2f} s")
        return [*arms.values(), *trails.values(), head]

    anim = animation.FuncAnimation(fig, update, frames=len(idx), blit=False)
    anim.save(f"{FIG}/tracking_{sc.tag(letter)}.gif", writer=animation.PillowWriter(fps=fps))
    plt.close(fig)


def tables(scenes):
    """Per letter: summary_tracking.md.  All scenes: summary_scenes.md with the
    fair verdict (best Koopman vs the linear-model baseline)."""
    allmd, header = [], None
    for sc in scenes:
        for letter in sc.letters:
            if not os.path.exists(os.path.join(sc.out_dir(letter), "results.csv")):
                continue
            rows, arr, order = _load(sc, letter)
            koops = [n for n in order if n not in (BASELINE, REFERENCE)]
            head = ("| condition | " + " | ".join(tl.SHORT[n] for n in order)
                    + " | Koopman vs linear |")
            md = [f"{sc.what(letter)}; torque limit {sc.torque_limit} N·m. Shape error "
                  "in mm (mean distance to the letter; lower is better).", "", head,
                  "|" + "---|" * (len(order) + 2)]
            for cond in tracking_conditions():
                line = (" | ".join(_cell(_get(rows, cond.name, n)) for n in order)
                        + f" | {_verdict(rows, cond.name, koops)} |")
                md.append(f"| {cond.label()} | " + line)
                allmd.append(f"| {sc.name}, {letter} | {cond.label()} | " + line)
            r = [_get(rows, "main", n) for n in order]
            md.append("| gain unstable along the path, main (% of points) | " + " | ".join(
                "—" if q is None else f"{q.get('path_unstable_pct', float('nan')):.0f}%"
                for q in r) + " | |")
            open(os.path.join(sc.out_dir(letter), "summary_tracking.md"), "w",
                 encoding="utf-8").write("\n".join(md) + "\n")
            header = header or order
    if not allmd:
        print("no results found: run without --figures first")
        return
    md = ["Experiment 3, shape error in mm (lower is better). `Local LQR (linear)` and the "
          "Koopman trackers share the controller structure and differ only in the model; "
          "`Local LQR + exact ID` is given the exact nonlinear model (upper bound).", "",
          "| scene, letter | condition | " + " | ".join(tl.SHORT[n] for n in header)
          + " | Koopman vs linear |", "|" + "---|" * (len(header) + 3)] + allmd
    path = os.path.join("results", "tracking", tl.TAG, "summary_scenes.md")
    open(path, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n" + "\n".join(md) + f"\n\nwrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=list(cfg.TRACK_RUN),
                    choices=list(cfg.TRACK_SCENES))
    ap.add_argument("--figures", action="store_true", help="only redraw from saved results")
    ap.add_argument("--check", action="store_true", help="only check the letters are feasible")
    ap.add_argument("--gif", action="store_true", help="also write the GIFs (slower)")
    a = ap.parse_args()
    scenes = [Scene(s) for s in a.scenes]
    if a.check:
        check(scenes)
        return
    for sc in scenes:
        for letter in sc.letters:
            if not a.figures:
                run_letter(sc, letter)
            rows, arr, order = _load(sc, letter)
            fig_paths(sc, letter, arr, order)
            fig_timeseries(sc, letter, arr, order)
            if a.gif:
                gif(sc, letter, arr, order)
    tables(scenes)
    fig_scale(scenes)


if __name__ == "__main__":
    main()