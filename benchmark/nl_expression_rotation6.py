"""
Re-verification of the sequel's central claim, clean harness with diagnostics.

Claims:
  (1) coupled 1st-order rotation system => two INDEPENDENT 2nd-order equations
  (2) channels u=(x+iy)/2, w=(x-iy)/2 advance by pure scalar multiplication
  (3) P-decode closed form reproduces the iterated trajectory and R^n entries
  (4) any diagonalizable 2x2 A: x(n+2) - tr(A) x(n+1) + det(A) x(n) = 0
"""
import numpy as np

rng = np.random.default_rng(20261217)
N_STEPS, TRIALS = 40, 500

def check(name, dev, ref, worst):
    rel = dev / max(ref, 1e-30)
    if rel > worst[name][0]:
        worst[name] = (rel, dev, ref)

# ---------- rotation case ----------
worst = {k: (0.0, 0.0, 0.0) for k in
         ("2nd_order_residual", "channel_scalar", "closed_form_vs_iterated", "decoded_coeffs")}
for trial in range(TRIALS):
    theta = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(theta), np.sin(theta)
    lam1, lam2 = c + 1j*s, c - 1j*s
    x0, y0 = rng.normal(size=2)

    xs, ys = [x0], [y0]
    for n in range(N_STEPS):
        nx = c*xs[-1] - s*ys[-1]      # both coordinates computed from
        ny = s*xs[-1] + c*ys[-1]      # the OLD state (no aliasing)
        xs.append(nx); ys.append(ny)
    xs, ys = np.array(xs), np.array(ys)
    scale = max(np.abs(xs).max(), np.abs(ys).max())

    rx = np.abs(xs[2:] - 2*c*xs[1:-1] + (c*c + s*s)*xs[:-2]).max()
    ry = np.abs(ys[2:] - 2*c*ys[1:-1] + (c*c + s*s)*ys[:-2]).max()
    check("2nd_order_residual", float(max(rx, ry)), float(scale), worst)

    u = 0.5*(xs + 1j*ys); w = 0.5*(xs - 1j*ys)
    dev = max(np.abs(u[1:] - lam1*u[:-1]).max(), np.abs(w[1:] - lam2*w[:-1]).max())
    check("channel_scalar", float(dev), float(np.abs(u).max()), worst)

    ns = np.arange(N_STEPS + 1)
    x_closed = 0.5*(lam1**ns*(x0 + 1j*y0) + lam2**ns*(x0 - 1j*y0))
    check("closed_form_vs_iterated", float(np.abs(x_closed - xs).max()), float(scale), worst)

    cn = 0.5*(lam1**ns + lam2**ns)
    sn = (-0.5j)*(lam1**ns - lam2**ns)
    R = np.array([[c, -s], [s, c]])
    dev = 0.0
    for k in (0, 7, N_STEPS):
        Rn = np.linalg.matrix_power(R, k)
        dev = max(dev, float(abs(Rn[0, 0] - cn[k]) + abs(Rn[1, 0] - sn[k])))
    check("decoded_coeffs", dev, 1.0, worst)

# ---------- general 2x2 case ----------
worst_gen = {k: (0.0, 0.0, 0.0) for k in ("2nd_order_residual", "closed_form_vs_iterated")}
for trial in range(TRIALS):
    A = rng.normal(size=(2, 2))
    if abs(np.linalg.det(A)) < 1e-3:
        continue
    tr, det = np.trace(A), np.linalg.det(A)
    x0 = rng.normal(size=2)
    traj = [x0]
    for n in range(N_STEPS):
        traj.append(A @ traj[-1])
    traj = np.array(traj)
    scale = np.abs(traj).max()

    rx = np.abs(traj[2:, 0] - tr*traj[1:-1, 0] + det*traj[:-2, 0]).max()
    ry = np.abs(traj[2:, 1] - tr*traj[1:-1, 1] + det*traj[:-2, 1]).max()
    check("2nd_order_residual", float(max(rx, ry)), float(scale), worst_gen)

    evals, evecs = np.linalg.eig(A)
    ns = np.arange(N_STEPS + 1)
    coeffs = np.linalg.inv(evecs) @ x0
    closed = (evecs @ (coeffs[:, None] * evals[:, None]**ns[None, :]))
    dev = float(np.abs(closed.T - traj).max())
    check("closed_form_vs_iterated", dev, float(scale), worst_gen)

print("=" * 74)
print(f"ROTATION CASE: {TRIALS} random angles x {N_STEPS} steps")
print("=" * 74)
for k, (rel, dev, ref) in worst.items():
    print(f"  {k:<26}: dev = {dev:.3e}   rel-to-scale = {rel:.3e}")
print()
print("=" * 74)
print(f"GENERAL 2x2 CASE: {TRIALS} random matrices x {N_STEPS} steps")
print("=" * 74)
for k, (rel, dev, ref) in worst_gen.items():
    print(f"  {k:<26}: dev = {dev:.3e}   rel-to-scale = {rel:.3e}")
verdict = (max(v[0] for v in worst.values()) < 1e-12 and
           max(v[0] for v in worst_gen.values()) < 1e-9)
print()
print("VERDICT: claims (1)-(4) confirmed" if verdict else "VERDICT: DEVIATION FOUND")
