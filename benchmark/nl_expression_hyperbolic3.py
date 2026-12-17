import numpy as np
import matplotlib.pyplot as plt
from fractions import Fraction


def analyze_and_plot_hyperbolic_rhombus():
    print("=" * 118)
    print("THOROUGH GEOMETRIC VERIFICATION OF THE AREA-1 HYPERBOLIC RHOMBUS FROM INPUT x ALONE (ZERO e)")
    print("  d_origin_through (||) = x       --> Line passing through (0,0) to tip (x, x)")
    print("  d_origin_perp    (_|_) = x^(-1) --> Line perpendicular to origin line, connecting (C, S) and (S, C)")
    print("=" * 118)
    print(f"{'Input x':<10} | {'C = (x+x^-1)/2':<16} | {'S = (x-x^-1)/2':<16} | "
          f"{'Tip (x, x)':<16} | {'D_|| / sqrt(2)':<14} | {'D_|_ / sqrt(2)':<14} | "
          f"{'Dot(||, _|_)':<12} | {'Rhombus Area'}")
    print("-" * 118)

    test_x_values = [
        Fraction(1, 3),
        Fraction(1, 2),
        Fraction(1, 1),
        Fraction(3, 2),
        Fraction(2, 1),
        Fraction(3, 1),
    ]

    sqrt2 = np.sqrt(2.0)

    for x_frac in test_x_values:
        x_inv = Fraction(1, 1) / x_frac
        C = Fraction(1, 2) * (x_frac + x_inv)
        S = Fraction(1, 2) * (x_frac - x_inv)

        # Rhombus vertices: O=(0,0), U1=(C,S), U2=(S,C), Tip=(C+S, C+S)=(x,x)
        O = np.array([0.0, 0.0])
        U1 = np.array([float(C), float(S)])
        U2 = np.array([float(S), float(C)])
        Tip = U1 + U2  # Always (x, x)!

        # 1. Origin-Through Diagonal vector: from O(0,0) to Tip(x,x)
        vec_through = Tip - O
        len_through = np.linalg.norm(vec_through)
        ratio_through = len_through / sqrt2  # Exactly x!

        # 2. Origin-Perpendicular Diagonal vector: from U2(S,C) to U1(C,S)
        vec_perp = U1 - U2
        len_perp = np.linalg.norm(vec_perp)
        ratio_perp = len_perp / sqrt2        # Exactly |x^(-1)|!

        # 3. Verify perpendicularity (dot product == 0) and equal side lengths (rhombus)
        dot_diags = float(np.dot(vec_through, vec_perp))
        side1 = np.linalg.norm(U1 - O)
        side2 = np.linalg.norm(U2 - O)
        side3 = np.linalg.norm(Tip - U1)
        side4 = np.linalg.norm(Tip - U2)
        assert np.allclose([side1, side2, side3], side4), "Sides must be equal for a rhombus!"
        assert abs(dot_diags) < 1e-14, "Diagonals must be perpendicular!"

        # 4. Area of rhombus = 1/2 * D_through * D_perp == A*D - B*C == C^2 - S^2 == 1
        area_diags = 0.5 * len_through * len_perp
        area_det = float(C * C - S * S)
        assert abs(area_diags - 1.0) < 1e-14 and abs(area_det - 1.0) < 1e-14

        tip_str = f"({x_frac}, {x_frac})"
        print(f"{str(x_frac):<10} | {str(C):<16} | {str(S):<16} | "
              f"{tip_str:<16} | {ratio_through:<14.6f} | {ratio_perp:<14.6f} | "
              f"{dot_diags:<+12.2e} | {area_diags:.10f}")

    print("=" * 118)

    # =========================================================================
    # DRAW 3-PANEL MATPLOTLIB DIAGRAM
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    fig.suptitle(
        "Hyperbolic Trigonometry as an Area-1 Rhombus Touching the Hyperbola X^2 - Y^2 = 1 (Zero e)\n"
        "Origin-Through Diagonal Ratio = x (Tip on the 45° Asymptote)   |   Origin-Perpendicular Diagonal Ratio = x^(-1)   |   "
        "Corner U1 (C, S) = ((x + x^-1)/2, (x - x^-1)/2) Lies Exactly on X^2 - Y^2 = 1",
        fontsize=13, fontweight="bold", y=1.02
    )

    def draw_single_rhombus(ax, x_val, title_str, color_main):
        x_f = float(x_val)
        C_f = 0.5 * (x_f + 1.0 / x_f)
        S_f = 0.5 * (x_f - 1.0 / x_f)

        # Hyperbola X^2 - Y^2 = 1 (the U1 corner locus) and conjugate Y^2 - X^2 = 1 (U2 locus)
        t_h = np.linspace(0.25, 2.3, 300)
        ax.plot(0.5 * (t_h + 1.0 / t_h), 0.5 * (t_h - 1.0 / t_h), color="black",
                linewidth=1.6, label="Hyperbola X^2 - Y^2 = 1 (U1 locus)")
        ax.plot(0.5 * (t_h - 1.0 / t_h), 0.5 * (t_h + 1.0 / t_h), color="dimgray",
                linestyle="--", linewidth=1.2, label="Conjugate Y^2 - X^2 = 1 (U2 locus)")

        # Unit square reference (x = 1)
        sq_x = [0, 1, 1, 0, 0]
        sq_y = [0, 0, 1, 1, 0]
        ax.plot(sq_x, sq_y, linestyle="--", color="gray", alpha=0.6, linewidth=1.5, label="Unit Square (x=1, Area=1)")
        ax.fill(sq_x, sq_y, color="gray", alpha=0.08)

        # Rhombus vertices: (0,0) -> (C,S) -> (x,x) -> (S,C) -> (0,0)
        rh_x = [0, C_f, x_f, S_f, 0]
        rh_y = [0, S_f, x_f, C_f, 0]
        ax.plot(rh_x, rh_y, color=color_main, linewidth=2.5, label=f"Rhombus (x={x_val}, Area=1)")
        ax.fill(rh_x, rh_y, color=color_main, alpha=0.18)

        # 1. Origin-Through Diagonal: (0,0) to (x,x)
        ax.plot([0, x_f], [0, x_f], color="#d62728", linewidth=2.2,
                label=f"Origin-Through Diag: ratio = x = {x_val}")
        # 2. Origin-Perpendicular Diagonal: (S,C) to (C,S)
        ax.plot([S_f, C_f], [C_f, S_f], color="#1f77b4", linewidth=2.2,
                label=f"Origin-Perp Diag: ratio = x^(-1) = {1/x_val}")

        # Plot key vertices
        ax.scatter([0, C_f, S_f, x_f], [0, S_f, C_f, x_f], color="black", zorder=5, s=40)
        ax.annotate(f"Tip ({x_val}, {x_val})", (x_f, x_f), textcoords="offset points",
                    xytext=(6, 6), fontsize=9.5, fontweight="bold", color="#d62728")
        ax.annotate(f"U1 ({C_f:.2f}, {S_f:.2f})\ntouches X^2 - Y^2 = 1", (C_f, S_f),
                    textcoords="offset points", xytext=(6, -12), fontsize=9,
                    fontweight="bold", color=color_main)
        ax.annotate(f"U2 ({S_f:.2f}, {C_f:.2f})", (S_f, C_f), textcoords="offset points",
                    xytext=(-45, 8), fontsize=9, color=color_main)

        # Reference 45-degree line through origin
        lim_min, lim_max = -0.9, 2.4
        ax.plot([lim_min, lim_max], [lim_min, lim_max], linestyle=":", color="#d62728", alpha=0.35)
        ax.axhline(0, color="black", linewidth=0.7, alpha=0.4)
        ax.axvline(0, color="black", linewidth=0.7, alpha=0.4)
        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_title(title_str, fontsize=11, fontweight="bold")
        ax.set_xlabel("x-axis")
        ax.set_ylabel("y-axis")
        ax.legend(loc="lower right", fontsize=8.2)

    # Panel 1: x = 2
    draw_single_rhombus(
        axes[0], Fraction(2, 1),
        "Panel 1: Stretch x = 2 (C = 5/4, S = 3/4)\nU1 Touches X^2 - Y^2 = 1, Tip (2, 2) on the Asymptote",
        "#2ca02c"
    )

    # Panel 2: x = 1/2
    draw_single_rhombus(
        axes[1], Fraction(1, 2),
        "Panel 2: Contraction x = 1/2 (C = 5/4, S = -3/4)\nU1 Touches the Lower Branch, Tip (1/2, 1/2) on the Asymptote",
        "#9467bd"
    )

    # Panel 3: Family of Rhombuses & Locus of Corner (C(x), S(x)) on Hyperbola C^2 - S^2 = 1
    ax3 = axes[2]
    x_curve = np.linspace(0.25, 3.2, 300)
    C_curve = 0.5 * (x_curve + 1.0 / x_curve)
    S_curve = 0.5 * (x_curve - 1.0 / x_curve)
    ax3.plot(C_curve, S_curve, color="black", linewidth=2.0,
             label="Corner U1 Locus: C^2 - S^2 = 1 (every rhombus touches it)")
    ax3.plot(S_curve, C_curve, color="dimgray", linestyle="--", linewidth=1.4,
             label="Corner U2 Locus: Y^2 - X^2 = 1 (conjugate branch)")

    palette = ["#8c564b", "#9467bd", "gray", "#ff7f0e", "#2ca02c", "#17becf"]
    for x_val, col in zip(test_x_values, palette):
        xf = float(x_val)
        Cf = 0.5 * (xf + 1.0 / xf)
        Sf = 0.5 * (xf - 1.0 / xf)
        rh_x = [0, Cf, xf, Sf, 0]
        rh_y = [0, Sf, xf, Cf, 0]
        ax3.plot(rh_x, rh_y, color=col, linewidth=1.6, label=f"x = {x_val} (Area=1)")
        ax3.scatter([Cf], [Sf], color=col, s=45, zorder=5)
        ax3.scatter([Sf], [Cf], color=col, s=28, zorder=4, alpha=0.7)

    ax3.plot([-1, 3.2], [-1, 3.2], linestyle=":", color="#d62728", alpha=0.4, label="Origin-Through Axis (+45°)")
    ax3.axhline(0, color="black", linewidth=0.7, alpha=0.4)
    ax3.axvline(0, color="black", linewidth=0.7, alpha=0.4)
    ax3.set_xlim(-1.0, 3.2)
    ax3.set_ylim(-1.0, 3.2)
    ax3.set_aspect("equal", adjustable="box")
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.set_title("Panel 3: Family of Area-1 Rhombuses\nCorner U1(C, S) Traces Hyperbola C^2 - S^2 = 1",
                  fontsize=11, fontweight="bold")
    ax3.set_xlabel("x-axis (C = cosh)")
    ax3.set_ylabel("y-axis (S = sinh)")
    ax3.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig("rhombus_3panel.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    analyze_and_plot_hyperbolic_rhombus()
