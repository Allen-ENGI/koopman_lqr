import numpy as np, config as cfg, tool_lib as tl, control as ctl
ctrl, _ = ctl.local_lqr_factory()
x0 = cfg.X_STAR + np.array([0.3, -0.2, 0, 0])
for lvl in [0, 3, 30]:
    with tl.applied(tl.Condition("noise", noise_level=lvl)):
        T, X, U = tl.simulate(ctrl, x0)
    print(lvl, "torque jitter (std of du):", np.std(np.diff(U, axis=0), axis=0))