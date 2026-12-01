"""Observability and controllability of the identified / linearized models.

    python check_observability.py          (after run_koopman.py --stage design)

For each model (local Taylor model, every Koopman model in OBSERVABLES):
  * controllability of (A, B): rank and how weak the weakest direction is
  * observability of (A, H) for two sensor sets:
        full state  H = [I4 0]   (what the controllers use now)
        angles only H = [I2 0]   (encoders only: velocities must be estimated)
Rank says yes/no; the smallest singular value of a finite-horizon Gramian
(0.5 s) says HOW WELL (near 0 = almost unobservable / uncontrollable).
Writes results/observability.md.  Simulates nothing.
"""
import numpy as np

import config as cfg
import control as ctl
import koopman as kp

HORIZON = int(round(0.5 / cfg.DT))      # Gramian horizon: 0.5 s


def ctrb(A, B):
    n = A.shape[0]
    return np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])


def obsv(A, H):
    n = A.shape[0]
    return np.vstack([H @ np.linalg.matrix_power(A, k) for k in range(n)])


def gramians(A, B, H, N=HORIZON):
    """Finite-horizon Gramians (A is unstable, so the infinite ones diverge)."""
    n = A.shape[0]
    Wc = np.zeros((n, n)); Wo = np.zeros((n, n)); Ak = np.eye(n)
    for _ in range(N):
        Wc += Ak @ B @ B.T @ Ak.T
        Wo += Ak.T @ H.T @ H @ Ak
        Ak = A @ Ak
    return Wc, Wo


def rank(M, tol=1e-9):
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > tol * s[0])), s


def models():
    d = ctl.design_local_lqr()
    out = [("local (Taylor)", d["Ad"], d["Bd"])]
    for name in cfg.OBSERVABLES:
        try:
            m, _ = kp.load_model(name)
            out.append((f"Koopman {name}", np.asarray(m["A"]), np.asarray(m["B"])))
        except FileNotFoundError:
            print(f"  {name}: no fitted model (run run_koopman.py --stage fit)")
    return out


def main():
    md = ["Observability / controllability of the linear models "
          f"(Gramians over {HORIZON * cfg.DT:g} s).", "",
          "| model | n | ctrb rank | weakest ctrl. direction | sensors | obsv rank "
          "| weakest obs. direction | unstable open-loop eig. |",
          "|---|---|---|---|---|---|---|---|"]
    for label, A, B in models():
        n = A.shape[0]
        rc, _ = rank(ctrb(A, B))
        eig = np.linalg.eigvals(A)
        unstable = ", ".join(f"{abs(e):.4f}" for e in eig if abs(e) >= 1) or "none"
        for sensors, H in (("full state", np.eye(4, n)),
                           ("angles only", np.eye(2, n))):
            ro, _ = rank(obsv(A, H))
            Wc, Wo = gramians(A, B, H)
            wc = np.linalg.eigvalsh(Wc); wo = np.linalg.eigvalsh(Wo)
            md.append(f"| {label} | {n} | {rc}/{n} | {wc[0] / wc[-1]:.1e} | {sensors} | "
                      f"{ro}/{n} | {wo[0] / wo[-1]:.1e} | {unstable} |")
    md += ["", "weakest direction = smallest / largest Gramian eigenvalue "
           "(1 = all directions equally easy, ~0 = one direction almost invisible).",
           "Lifted models: z lies on a 4-D surface in R^N, so rank < N is expected and "
           "harmless; LQR only needs stabilizability / detectability "
           "(design_summary.json)."]
    open("results/observability.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()