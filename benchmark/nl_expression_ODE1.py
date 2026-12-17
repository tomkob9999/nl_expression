import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt


def verify_and_plot_same_curve_stepping():
    # =========================================================================
    # 1: General 2nd-Order ODE from Part I (y'' + 3y' + 2y = 0)
    # Continuous roots: lambda_1 = -1, lambda_2 = -2
    # Direct Scalar Recurrence: y(x + 2*dx) = (mu_1 + mu_2)*y(x + dx) - (mu_1*mu_2)*y(x)
    # =========================================================================
    A_c = np.array([[0.0, 1.0], [-2.0, -3.0]])
    X_0 = np.array([1.0, 0.5])  # [y(0), y'(0)]

    def exact_continuous_y(x_val):
        return (scipy.linalg.expm(A_c * x_val) @ X_0)[0]

    print("=" * 112)
    print("VERIFICATION 1: GENERAL 2ND-ORDER ODE (y'' + 3y' + 2y = 0) ON SHARED VARIABLE x")
    print("=" * 112)

    results_ode1 = {}
    for dx in [0.5, 2.0]:
        mu_1 = np.exp(-1.0 * dx)
        mu_2 = np.exp(-2.0 * dx)
        c1 = mu_1 + mu_2
        c0 = mu_1 * mu_2

        x_grid = np.arange(0.0, 6.0 + 1e-9, dx)
        y_cont = np.array([exact_continuous_y(x) for x in x_grid])

        y_disc = np.zeros_like(x_grid)
        y_disc[0] = y_cont[0]
        y_disc[1] = y_cont[1]
        for k in range(len(x_grid) - 2):
            y_disc[k + 2] = c1 * y_disc[k + 1] - c0 * y_disc[k]

        max_err = np.max(np.abs(y_cont - y_disc))
        assert max_err < 1e-14, f"Mismatch at dx={dx}: {max_err}"
        results_ode1[dx] = (x_grid, y_disc)

        print(f"\nStep Size dx = {dx}:  mu_1 + mu_2 = {c1:+.8f},  mu_1 * mu_2 = {c0:+.8f}  (Max Error: {max_err:.2e})")
        print(f"{'x':>8} | {'Continuous y(x)':>18} | {'Scalar Difference y(x)':>24} | {'Abs Error':>12}")
        print("-" * 70)
        for x_val, yc, yd in zip(x_grid, y_cont, y_disc):
            print(f"{x_val:>8.2f} | {yc:>+18.10f} | {yd:>+24.10f} | {abs(yc - yd):>12.2e}")

    # =========================================================================
    # 2: Circular (y'' + w^2 y = 0) vs Hyperbolic (y'' - w^2 y = 0)
    # Symmetric Recurrence: y(x + dx) = (mu + mu^(-1)) * y(x) - y(x - dx)
    # =========================================================================
    print("\n" + "=" * 112)
    print("VERIFICATION 2: SYMMETRIC CIRCULAR vs HYPERBOLIC RECURRENCES ON SHARED VARIABLE x")
    print("=" * 112)
    omega = 0.75
    dx = 0.5
    x_grid = np.arange(0.0, 4.0 + 1e-9, dx)

    y_circ_cont = np.cos(omega * x_grid) + 0.5 * np.sin(omega * x_grid)
    y_hyp_cont  = np.cosh(omega * x_grid) + 0.5 * np.sinh(omega * x_grid)

    mult_circ = 2.0 * np.cos(omega * dx)
    mult_hyp  = 2.0 * np.cosh(omega * dx)

    y_circ_disc = np.zeros_like(x_grid)
    y_hyp_disc  = np.zeros_like(x_grid)
    y_circ_disc[:2] = y_circ_cont[:2]
    y_hyp_disc[:2]  = y_hyp_cont[:2]

    for k in range(1, len(x_grid) - 1):
        y_circ_disc[k + 1] = mult_circ * y_circ_disc[k] - y_circ_disc[k - 1]
        y_hyp_disc[k + 1]  = mult_hyp  * y_hyp_disc[k]  - y_hyp_disc[k - 1]

    err_circ = np.max(np.abs(y_circ_cont - y_circ_disc))
    err_hyp  = np.max(np.abs(y_hyp_cont  - y_hyp_disc))
    assert err_circ < 1e-14 and err_hyp < 1e-14

    hdr = f"{'x':>6} | {'Cont Circ y(x)':>15} | {'Disc Circ y(x)':>15} | {'Circ Err':>10} || {'Cont Hyp y(x)':>15} | {'Disc Hyp y(x)':>15} | {'Hyp Err':>10}"
    print(hdr)
    print("-" * len(hdr))
    for i, x_val in enumerate(x_grid):
        print(
            f"{x_val:>6.2f} | {y_circ_cont[i]:>+15.8f} | {y_circ_disc[i]:>+15.8f} | {abs(y_circ_cont[i]-y_circ_disc[i]):>10.2e} || "
            f"{y_hyp_cont[i]:>+15.8f} | {y_hyp_disc[i]:>+15.8f} | {abs(y_hyp_cont[i]-y_hyp_disc[i]):>10.2e}"
        )

    print("=" * 112)
    print(f"ALL ASSERTIONS PASSED (Max Circular Error: {err_circ:.2e}, Max Hyperbolic Error: {err_hyp:.2e}).")
    print("=" * 112)

    # =========================================================================
    # 3: Generate Two-Panel Diagram Along Shared Variable x
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

    # --- Panel 1: General 2nd-Order ODE y'' + 3y' + 2y = 0 ---
    x_smooth1 = np.linspace(0.0, 6.0, 400)
    y_smooth1 = np.array([exact_continuous_y(x) for x in x_smooth1])

    # Forward Euler scalar difference approximation at dx = 0.5 for contrast
    x_half, y_disc_half = results_ode1[0.5]
    x_two,  y_disc_two  = results_ode1[2.0]
    A_euler = np.eye(2) + A_c * 0.5
    X_eul = np.zeros((len(x_half), 2))
    X_eul[0] = X_0
    for k in range(len(x_half) - 1):
        X_eul[k + 1] = A_euler @ X_eul[k]

    ax1.plot(x_smooth1, y_smooth1, 'k-', linewidth=2.4,
             label=r"Continuous ODE Curve $y(x)$ ($y'' + 3y' + 2y = 0$)")
    ax1.plot(x_half, X_eul[:, 0], 'r--x', linewidth=1.2, markersize=6,
             label=r"Forward Euler Approx ($\Delta x = 0.5$) [Drifts!]")
    ax1.scatter(x_half, y_disc_half, color='dodgerblue', s=70, zorder=5, edgecolors='black',
                label=r"Scalar Difference Eq. ($\Delta x = 0.5$)")
    ax1.scatter(x_two, y_disc_two, color='limegreen', marker='D', s=110, zorder=6, edgecolors='black',
                label=r"Scalar Difference Eq. ($\Delta x = 2.0$)")
    ax1.set_title(r"General 2nd-Order Recurrence Stepping Along $y(x)$", fontsize=11.5, fontweight='bold')
    ax1.set_xlabel(r"Shared Variable $x$", fontsize=11)
    ax1.set_ylabel(r"State $y(x)$", fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right', fontsize=8.5)

    # --- Panel 2: Symmetric Circular vs Hyperbolic Recurrences ---
    x_smooth2 = np.linspace(0.0, 4.0, 400)
    y_circ_smooth = np.cos(omega * x_smooth2) + 0.5 * np.sin(omega * x_smooth2)
    y_hyp_smooth  = np.cosh(omega * x_smooth2) + 0.5 * np.sinh(omega * x_smooth2)

    ax2.plot(x_smooth2, y_circ_smooth, 'b-', linewidth=2.2,
             label=r"Continuous Circular $y'' + \omega^2 y = 0$")
    ax2.scatter(x_grid, y_circ_disc, color='dodgerblue', s=70, zorder=5, edgecolors='black',
                label=r"Discrete Circular $y(x+\Delta x) - 2\cos(\omega\Delta x)y(x) + y(x-\Delta x) = 0$")

    ax2.plot(x_smooth2, y_hyp_smooth, 'darkorange', linewidth=2.2, linestyle='-',
             label=r"Continuous Hyperbolic $y'' - \omega^2 y = 0$")
    ax2.scatter(x_grid, y_hyp_disc, color='gold', marker='s', s=75, zorder=5, edgecolors='black',
                label=r"Discrete Hyperbolic $y(x+\Delta x) - 2\cosh(\omega\Delta x)y(x) + y(x-\Delta x) = 0$")

    ax2.set_title(r"Symmetric Circular & Hyperbolic Recurrences Along $x$ ($\Delta x = 0.5$)",
                  fontsize=11.5, fontweight='bold')
    ax2.set_xlabel(r"Shared Variable $x$", fontsize=11)
    ax2.set_ylabel(r"State $y(x)$", fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='upper left', fontsize=8.2)

    plt.tight_layout()
    plt.savefig("same_curve_scalar_recurrence.png", dpi=150)
    print("\nDiagram saved to 'same_curve_scalar_recurrence.png' and displaying window...")
    plt.show()


if __name__ == "__main__":
    verify_and_plot_same_curve_stepping()
