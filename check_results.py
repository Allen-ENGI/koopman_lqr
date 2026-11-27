"""What balance results exist, which are missing or out of date, and what to run.

    python check_results.py

Reads only file names and dates; it simulates nothing.  Covers the
self-balancing study (run_local_lqr.py, run_koopman.py).  Tracking
(run_tracking.py) is listed at the end.
"""
import json
import os

import config as cfg
import tool_lib as tl

RES, FIG = "results", "figures"


def t(path):
    return os.path.getmtime(path) if os.path.exists(path) else None


def show(label, path, ok):
    print(f"  [{'ok ' if ok else '-- '}] {label:38s} {path}")
    return ok


def main():
    todo = []
    print(f"Balance results for TAG = {tl.TAG}\n")

    # 1. data -> fit -> design (one chain: each step needs the one before)
    print("Koopman models (run_koopman.py stages data, fit, design)")
    data = f"{RES}/ident_data.npz"
    have_data = show("identification data", data, t(data) is not None)
    models = {n: f"{RES}/koopman_{n}.npz" for n in cfg.PRED_DICTS}
    have_fit = have_data and all(t(p) and t(p) >= t(data) for p in models.values())
    for n, p in models.items():
        show(f"fitted model {n}", p, bool(t(p)) and have_data and t(p) >= t(data))
    summary = f"{RES}/design_summary.json"
    have_design = have_fit and t(summary) is not None and \
        t(summary) >= max(t(p) for p in models.values())
    suitable = []
    if t(summary):
        info = json.load(open(summary))
        missing = [n for n in cfg.OBSERVABLES if n not in info]
        have_design = have_design and not missing
        suitable = [n for n in cfg.OBSERVABLES if info.get(n, {}).get("suitable")]
        for n in cfg.OBSERVABLES:
            row = info.get(n)
            msg = ("not designed yet" if row is None else
                   f"stabilizable={row.get('stabilizable')} detectable={row.get('detectable')} "
                   f"suitable={row.get('suitable')}")
            print(f"        {n:6s} {msg}")
    show("design summary (LQR gains)", summary, have_design)
    if not have_data:
        todo.append("python run_koopman.py                # everything: data, fit, design, maps, figures")
    elif not have_fit:
        todo.append("python run_koopman.py --stage fit    # then design, maps, figures below")
        todo.append("python run_koopman.py --stage design")
    elif not have_design:
        todo.append("python run_koopman.py --stage design")

    # 2. maps: one file per controller x condition
    print("\nSuccess maps (results/maps/...)")
    conds = tl.conditions("all")
    newest_model = max([t(p) or 0 for p in models.values()] + [t(summary) or 0])
    miss = {"local": [], "koopman": []}
    for cond in conds:
        for ctrl in ["local"] + (suitable or list(cfg.OBSERVABLES)):
            p = tl.map_path(ctrl, cond)
            stale = ctrl != "local" and t(p) is not None and t(p) < newest_model
            ok = t(p) is not None and not stale
            show(f"{ctrl:6s} {cond.name}" + (" (older than model)" if stale else ""), p, ok)
            if not ok:
                miss["local" if ctrl == "local" else "koopman"].append(cond)
    def which(cs):
        main = any(c.group == "main" for c in cs)
        robust = any(c.group != "main" for c in cs)
        return "all" if main and robust else ("main" if main else "robust")
    if miss["local"]:
        todo.insert(0, f"python run_local_lqr.py --maps {which(miss['local'])}")   # needs nothing else
    if miss["koopman"] and have_data:
        todo.append(f"python run_koopman.py --stage maps --maps {which(miss['koopman'])}")
    noisy = [c for c in conds if c.noise_level > 0]
    if noisy:
        print(f"  note: {len(noisy)} noise condition(s) run in DFKI's simulator (slow)")

    # 3. figures
    print("\nFigures (run_koopman.py --stage figures)")
    figs = ["koopman_prediction.png", "koopman_eigenvalues.png", "maps_success_all.png",
            "maps_who_wins.png", "by_distance.png", "torque_boundary.png",
            "timeseries_koopman_only.png", "timeseries_both.png", "robustness.png"]
    figs += [f"maps_success_{c.name}.png" for c in conds if c.group != "main"]
    newest_map = max([t(tl.map_path(c_, cond)) or 0 for cond in conds
                      for c_ in ["local"] + suitable] + [0])
    need_figs = False
    for f in figs:
        p = f"{FIG}/{f}"
        ok = t(p) is not None and t(p) >= newest_map
        if f == "timeseries_koopman_only.png" and t(p) is None:
            ok = True   # only drawn if some start is won by Koopman alone
        need_figs |= not show(f, p, ok)
    if need_figs or any(todo):
        todo.append("python run_koopman.py --stage figures")

    print("\nTracking (not checked here): python run_tracking.py")
    print("\n" + ("Run, in this order:\n  " + "\n  ".join(dict.fromkeys(todo))
                  if todo else "Balance results are complete and up to date; nothing to run."))


if __name__ == "__main__":
    main()