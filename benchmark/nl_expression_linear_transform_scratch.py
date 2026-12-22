# ==============================================================================
# BUILDING A 2x2 LINEAR TRANSFORMATION FROM SCRATCH VIA RAW NL ALGEBRA
# (Powered by NLExpression v3.3 — 100% Native Symbolic Reduction + 4-Panel Plot!)
#
# Target SPD Matrix A:
#   • Eigenvalue lam_1 = 3    at 75 degrees  (p_1 = 75/180  = 5/12)
#   • Eigenvalue lam_2 = 1/2  at 165 degrees (p_2 = 165/180 = 11/12)
#   • Offset Angle     = 75 deg - 45 deg = 30 degrees (p_offset = 1/6)
# ==============================================================================

from fractions import Fraction
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

# try:
#     from nl_expression_03_03 import NLExpression, nl_eval_base_neg1_power
# except ImportError:
#     try:
#         from nl_expression_03_02 import NLExpression, nl_eval_base_neg1_power
#     except ImportError:
#         from nl_expression import NLExpression, nl_eval_base_neg1_power


# ==============================================================================
# 1. RATIONAL TRIG & HYPERBOLIC BUILDERS IN NLExpression v3.3
# ==============================================================================

def build_circular_rotation_nl(p_frac: Fraction):
    """
    Dissects 2x2 rotation R_r(p) via eigendecomposition on base (-1):
      R_r(p) = P_r @ diag((-1)^p, (-1)^(-p)) @ P_r^(-1)
    """
    p = Fraction(p_frac)
    a, b = p.numerator, p.denominator

    lam_rot_1 = NLExpression(f"(-1)^({a}*({b})^(-1))").reduce()
    lam_rot_2 = NLExpression(f"(-1)^({-a}*({b})^(-1))").reduce()

    if p == Fraction(1, 6):       # +30 deg
        c_rad = NLExpression("2^(-1) * (3)^(2^(-1))").reduce()
        s_rad = NLExpression("2^(-1)").reduce()
    elif p == Fraction(-1, 6):    # -30 deg
        c_rad = NLExpression("2^(-1) * (3)^(2^(-1))").reduce()
        s_rad = NLExpression("-1 * 2^(-1)").reduce()
    elif p == Fraction(5, 12):    # +75 deg = 45 deg + 30 deg
        c_rad = NLExpression("4^(-1) * ((6)^(2^(-1)) - (2)^(2^(-1)))").reduce()
        s_rad = NLExpression("4^(-1) * ((6)^(2^(-1)) + (2)^(2^(-1)))").reduce()
    elif p == Fraction(11, 12):   # +165 deg = 75 deg + 90 deg
        c_rad = NLExpression("-1 * 4^(-1) * ((6)^(2^(-1)) + (2)^(2^(-1)))").reduce()
        s_rad = NLExpression("4^(-1) * ((6)^(2^(-1)) - (2)^(2^(-1)))").reduce()
    else:
        inv_2 = NLExpression("2^(-1)")
        minus_i = NLExpression("-1 * (-1)^(2^(-1))")
        c_rad = (inv_2 * (lam_rot_1 + lam_rot_2)).reduce()
        s_rad = (inv_2 * minus_i * (lam_rot_1 - lam_rot_2)).reduce()

    norm_sq = (c_rad * c_rad + s_rad * s_rad).reduce()
    assert norm_sq.common == "1", f"Expected norm^2 = 1, got {norm_sq.common}"

    R_mat = [[c_rad, (NLExpression(-1) * s_rad).reduce()],
             [s_rad, c_rad]]
    return R_mat, c_rad, s_rad, lam_rot_1, lam_rot_2, norm_sq


def build_hyperbolic_stretch_nl():
    """
    Decomposes eigenvalues lam_1 = 3 and lam_2 = 2^(-1) in NLExpression v3.3:
      • Geometric mean scale factor: k = (3 * 2^(-1))^(1/2)
      • Unit-det hyperbolic stretch: lam_h = (3 / 2^(-1))^(1/2) = 6^(1/2)
      • C = 2^(-1) * (lam_h + lam_h^(-1)),  S = 2^(-1) * (lam_h - lam_h^(-1))
    """
    inv_2 = NLExpression("2^(-1)")

    k_scale = NLExpression("(3 * 2^(-1))^(2^(-1))").reduce()
    lam_h = NLExpression("(6)^(2^(-1))").reduce()
    lam_h_inv = NLExpression("(6)^(-1 * 2^(-1))").reduce()

    C_h = (inv_2 * (lam_h + lam_h_inv)).reduce()
    S_h = (inv_2 * (lam_h - lam_h_inv)).reduce()

    det_H = (C_h * C_h - S_h * S_h).reduce()
    assert det_H.common == "1"

    d_diag = (k_scale * C_h).reduce()
    d_off = (k_scale * S_h).reduce()
    D_45 = [[d_diag, d_off],
            [d_off,  d_diag]]

    return k_scale, lam_h, lam_h_inv, C_h, S_h, det_H, D_45


def mat_mul_2x2_nl(M1, M2):
    return [
        [(M1[0][0] * M2[0][0] + M1[0][1] * M2[1][0]).reduce(),
         (M1[0][0] * M2[0][1] + M1[0][1] * M2[1][1]).reduce()],
        [(M1[1][0] * M2[0][0] + M1[1][1] * M2[1][0]).reduce(),
         (M1[1][0] * M2[0][1] + M1[1][1] * M2[1][1]).reduce()],
    ]


def mat_vec_2x2_nl(M, v):
    return [
        (M[0][0] * v[0] + M[0][1] * v[1]).reduce(),
        (M[1][0] * v[0] + M[1][1] * v[1]).reduce(),
    ]


def to_float_mat(M_nl):
    return np.array([
        [float(M_nl[0][0].eval_numeric()), float(M_nl[0][1].eval_numeric())],
        [float(M_nl[1][0].eval_numeric()), float(M_nl[1][1].eval_numeric())],
    ], dtype=float)


# ==============================================================================
# 2. 4-PANEL MATPLOTLIB DIAGRAM GENERATOR (PI-FREE CIRCLE SAMPLING)
# ==============================================================================
def plot_spd_transformation_diagrams(H_num, D45_num, R30_num, A_num, v75_num, v165_num,
                                     save_path="spd_linear_transform_diagrams.png"):
    """
    Clean, unclipped 4-panel visual explanation of the SPD matrix construction:
      Panel 1: Native 45° Hyperbolic Rhombus H (det=1) & Scaled D_45 = k*H (det=3/2)
      Panel 2: Subtracting 45° -> 30° Offset Rotation R_r(1/6) with (-1)^(±1/6)
      Panel 3: Rotating the 45° Hyperbolic Ellipse by +30° into the 75°/165° SPD Ellipse of A
      Panel 4: Action of A on a Ring of Vectors & Principal Axes (λ₁ = 3 at 75°, λ₂ = 1/2 at 165°)
    """
    N_pts = 361
    circle_pts = np.zeros((2, N_pts))
    for idx, k in enumerate(range(-180, 181)):
        c_val, s_val = nl_eval_base_neg1_power(Fraction(k, 180))
        circle_pts[0, idx] = c_val
        circle_pts[1, idx] = s_val

    fig, axes = plt.subplots(2, 2, figsize=(15, 13.5), dpi=150)
    fig.suptitle(
        "Constructing a 2×2 Linear Transformation from Scratch via Raw Rational Algebra\n"
        "Target SPD Matrix A: Stretch λ₁ = 3 at 75° (p=5/12) and λ₂ = 1/2 at 165° (p=11/12)",
        fontsize=14, fontweight="bold", y=0.98
    )

    unit_sq = np.array([[0, 1, 1, 0, 0],
                        [0, 0, 1, 1, 0]], dtype=float)
    d45_vec = np.array([1.0, 1.0]) / math.sqrt(2.0)
    d135_vec = np.array([-1.0, 1.0]) / math.sqrt(2.0)

    # --------------------------------------------------------------------------
    # PANEL 1: Native 45° Hyperbolic Rhombus H & Scaled D_45 = k * H (Unclipped!)
    # --------------------------------------------------------------------------
    ax1 = axes[0, 0]
    ax1.set_title(
        "1. Native Hyperbolic Matrix H Deforms Along 45° & 135°\n"
        "Unit Rhombus H (det = C²−S² = 1) and Scaled D₄₅ = k·H = [[7/4, 5/4], [5/4, 7/4]]",
        fontsize=10.5, fontweight="bold"
    )
    rhombus_H = H_num @ unit_sq
    rhombus_D45 = D45_num @ unit_sq

    ax1.fill(unit_sq[0], unit_sq[1], color="#b0bec5", alpha=0.40, label="Initial Unit Square [0,1]×[0,1] (Area = 1)")
    ax1.plot(unit_sq[0], unit_sq[1], color="#455a64", lw=1.6, ls="--")

    ax1.fill(rhombus_H[0], rhombus_H[1], color="#42a5f5", alpha=0.30,
             label="Unit Hyperbolic Rhombus H (det = 1, λ_h = √6)")
    ax1.plot(rhombus_H[0], rhombus_H[1], color="#1565c0", lw=2.2)

    ax1.fill(rhombus_D45[0], rhombus_D45[1], color="#ef5350", alpha=0.22,
             label="Scaled Rhombus D₄₅ = k·H (det = 3/2, tip at [3, 3]ᵀ)")
    ax1.plot(rhombus_D45[0], rhombus_D45[1], color="#c62828", lw=2.2)

    ax1.axline((0, 0), slope=1.0, color="#2e7d32", ls=":", lw=1.6, label="Native 45° Stretch Axis (λ₁ = 3)")
    ax1.axline((0, 0), slope=-1.0, color="#6a1b9a", ls=":", lw=1.6, label="Native 135° Squeeze Axis (λ₂ = 1/2)")

    # Mark vertices of D_45 clearly without clipping
    ax1.plot([1.75, 1.25, 3.0], [1.25, 1.75, 3.0], "o", color="#b71c1c", ms=6)
    ax1.annotate("Tip D₄₅·[1,1]ᵀ = [3, 3]ᵀ\n(Stretched 3× along 45°)",
                 xy=(3.0, 3.0), xytext=(1.45, 3.15),
                 arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.5),
                 fontsize=9, fontweight="bold", color="#b71c1c")
    ax1.text(1.80, 1.10, "[7/4, 5/4]ᵀ", fontsize=8.5, color="#b71c1c", fontweight="bold")
    ax1.text(0.55, 1.82, "[5/4, 7/4]ᵀ", fontsize=8.5, color="#b71c1c", fontweight="bold")

    ax1.set_xlim(-0.8, 3.6)
    ax1.set_ylim(-0.6, 3.6)
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.axvline(0, color="black", lw=0.8)
    ax1.legend(loc="lower right", fontsize=8.0)

    # --------------------------------------------------------------------------
    # PANEL 2: Subtracting 45° Gives the 30° Offset Rotation R_r(1/6)
    # --------------------------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.set_title(
        "2. Why We Subtract 45°: The 30° Offset Rotation R_r(1/6)\n"
        "p_offset = 75° − 45° = 30° (p = 5/12 − 1/4 = 1/6)  ⟹  λ_rot = (−1)^(±1/6)",
        fontsize=10.5, fontweight="bold"
    )
    ax2.plot(circle_pts[0], circle_pts[1], color="#37474f", lw=1.8, label="Unit Circle (norm = 1)")

    # Shade the two +30° angular wedges (45° -> 75° and 135° -> 165°)
    wedge1_k = [Fraction(k, 180) for k in range(45, 76)]
    w1_pts = np.array([[0.0, 0.0]] + [list(nl_eval_base_neg1_power(p)) for p in wedge1_k] + [[0.0, 0.0]]).T
    wedge2_k = [Fraction(k, 180) for k in range(135, 166)]
    w2_pts = np.array([[0.0, 0.0]] + [list(nl_eval_base_neg1_power(p)) for p in wedge2_k] + [[0.0, 0.0]]).T
    ax2.fill(w1_pts[0], w1_pts[1], color="#ffb74d", alpha=0.35, label="+30° Offset Rotation Wedge (p = 1/6)")
    ax2.fill(w2_pts[0], w2_pts[1], color="#ffb74d", alpha=0.35)

    # Plot native 45° & 135° unit vectors
    ax2.quiver(0, 0, d45_vec[0], d45_vec[1], angles="xy", scale_units="xy", scale=1,
               color="#2e7d32", width=0.010, label="Native Hyperbolic Axis: 45° (p = 1/4)")
    ax2.quiver(0, 0, d135_vec[0], d135_vec[1], angles="xy", scale_units="xy", scale=1,
               color="#2e7d32", width=0.008, alpha=0.65, label="Native Orthogonal Axis: 135° (p = 3/4)")

    # Plot target 75° & 165° unit vectors
    ax2.quiver(0, 0, v75_num[0], v75_num[1], angles="xy", scale_units="xy", scale=1,
               color="#d32f2f", width=0.011, label="Target Axis 1: 75° (p = 5/12)")
    ax2.quiver(0, 0, v165_num[0], v165_num[1], angles="xy", scale_units="xy", scale=1,
               color="#1976d2", width=0.011, label="Target Axis 2: 165° (p = 11/12)")

    # Draw Arc at radius 0.75 (diameter = 1.50 in Matplotlib Arc!)
    arc1 = Arc((0, 0), 1.50, 1.50, angle=0, theta1=45, theta2=75, color="#e65100", lw=2.5)
    arc2 = Arc((0, 0), 1.50, 1.50, angle=0, theta1=135, theta2=165, color="#e65100", lw=2.5)
    ax2.add_patch(arc1)
    ax2.add_patch(arc2)

    ax2.text(0.36, 0.66, "+30°\n(p = 1/6)", color="#e65100", fontsize=9, fontweight="bold")
    ax2.text(-0.76, 0.36, "+30°\n(p = 1/6)", color="#e65100", fontsize=9, fontweight="bold")
    ax2.text(d45_vec[0] + 0.04, d45_vec[1] - 0.04, "45° (p=1/4)", color="#1b5e20", fontsize=9, fontweight="bold")
    ax2.text(d135_vec[0] - 0.36, d135_vec[1] + 0.04, "135° (p=3/4)", color="#1b5e20", fontsize=9, fontweight="bold")
    ax2.text(v75_num[0] + 0.04, v75_num[1] + 0.02, "75° (p=5/12)", color="#b71c1c", fontsize=9.5, fontweight="bold")
    ax2.text(v165_num[0] - 0.36, v165_num[1] + 0.04, "165° (p=11/12)", color="#0d47a1", fontsize=9.5, fontweight="bold")

    ax2.set_xlim(-1.35, 1.35)
    ax2.set_ylim(-1.15, 1.35)
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.3)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.legend(loc="lower right", fontsize=8.0)

    # --------------------------------------------------------------------------
    # PANEL 3: Rotating the 45° Ellipse by +30° into the 75°/165° SPD Ellipse of A
    # --------------------------------------------------------------------------
    ax3 = axes[1, 0]
    ax3.set_title(
        "3. Assembling A = R_r(1/6) · D₄₅ · R_r(−1/6)\n"
        "Rotating the 45° Hyperbolic Ellipse by +30° Aligns Principal Stretch with 75° & 165°",
        fontsize=10.5, fontweight="bold"
    )
    ellipse_D45 = D45_num @ circle_pts
    ellipse_A = A_num @ circle_pts

    ax3.plot(circle_pts[0], circle_pts[1], color="#546e7a", lw=1.6, ls="--", label="Initial Unit Circle (r = 1)")
    ax3.plot(ellipse_D45[0], ellipse_D45[1], color="#2e7d32", lw=1.8, ls=":",
             label="45° Hyperbolic Ellipse D₄₅·Circle (Before 30° Rotation)")
    ax3.fill(ellipse_A[0], ellipse_A[1], color="#ab47bc", alpha=0.18)
    ax3.plot(ellipse_A[0], ellipse_A[1], color="#6a1b9a", lw=2.5,
             label="Final 75° SPD Ellipse A·Circle (After 30° Rotation)")

    ev1 = 3.0 * v75_num
    ev2 = 0.5 * v165_num
    ax3.quiver(0, 0, ev1[0], ev1[1], angles="xy", scale_units="xy", scale=1,
               color="#d32f2f", width=0.011, label="Major Principal Axis: A·v₇₅ = 3·v₇₅ (λ₁ = 3)")
    ax3.quiver(0, 0, ev2[0], ev2[1], angles="xy", scale_units="xy", scale=1,
               color="#1976d2", width=0.011, label="Minor Principal Axis: A·v₁₆₅ = 0.5·v₁₆₅ (λ₂ = 1/2)")

    # Show the +30° rotation of the major tip (from 3*d45_vec to 3*v75_num)
    tip_45 = 3.0 * d45_vec
    ax3.plot(tip_45[0], tip_45[1], "o", color="#2e7d32", ms=6)
    ax3.plot(ev1[0], ev1[1], "o", color="#d32f2f", ms=6)
    arc_tip = Arc((0, 0), 6.0, 6.0, angle=0, theta1=45, theta2=75, color="#e65100", lw=2.2, ls="-.")
    ax3.add_patch(arc_tip)
    ax3.text(1.55, 2.55, "+30° Shift\n(45° → 75°)", color="#e65100", fontsize=9, fontweight="bold")

    mat_box_text = (
        "Exact Symbolic Matrix A:\n"
        "  A₀₀ = 7/4 − (5/8)√3 ≈ 0.6675\n"
        "  A₀₁ = A₁₀ = 5/8      = 0.6250\n"
        "  A₁₁ = 7/4 + (5/8)√3 ≈ 2.8325\n"
        "  trace(A) = 7/2,  det(A) = 3/2"
    )
    ax3.text(-3.15, 1.80, mat_box_text, fontsize=8.5, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#f3e5f5", edgecolor="#8e24aa"))

    ax3.set_xlim(-3.3, 3.3)
    ax3.set_ylim(-3.3, 3.3)
    ax3.set_aspect("equal")
    ax3.grid(True, alpha=0.3)
    ax3.axhline(0, color="black", lw=0.8)
    ax3.axvline(0, color="black", lw=0.8)
    ax3.legend(loc="lower right", fontsize=8.0)

    # --------------------------------------------------------------------------
    # PANEL 4: Action of SPD Matrix A on a Ring of Vectors (Pure Orthogonal Stretch!)
    # --------------------------------------------------------------------------
    ax4 = axes[1, 1]
    ax4.set_title(
        "4. Pure Orthogonal Deformation of Space by Symmetric Matrix A\n"
        "Every Vector v Splits into 75° Component (×3) and 165° Component (×1/2) with Zero Twist",
        fontsize=10.5, fontweight="bold"
    )
    ax4.plot(circle_pts[0], circle_pts[1], color="#78909c", lw=1.4, ls="--", label="Input Unit Vectors v (norm = 1)")
    ax4.plot(ellipse_A[0], ellipse_A[1], color="#6a1b9a", lw=2.2, label="Output Vectors A·v")

    # Draw principal axes lines
    ax4.axline((0, 0), xy2=(v75_num[0], v75_num[1]), color="#d32f2f", ls="-.", lw=1.6,
               label="75° Eigenspace (Stretched 3×, Zero Rotation)")
    ax4.axline((0, 0), xy2=(v165_num[0], v165_num[1]), color="#1976d2", ls="-.", lw=1.6,
               label="165° Eigenspace (Compressed 0.5×, Zero Rotation)")

    # Plot 12 sample unit vectors around the circle and displacement arrows v -> A*v
    sample_degs = [15, 45, 75, 105, 135, 165, 195, 225, 255, 285, 315, 345]
    for deg in sample_degs:
        vx, vy = nl_eval_base_neg1_power(Fraction(deg, 180))
        v_in = np.array([vx, vy])
        v_out = A_num @ v_in
        ax4.plot([0, v_in[0]], [0, v_in[1]], color="#90a4ae", lw=1.0, alpha=0.7)
        ax4.annotate("", xy=v_out, xytext=v_in,
                     arrowprops=dict(arrowstyle="->", color="#ef6c00", lw=1.6, alpha=0.85))
        ax4.plot(v_in[0], v_in[1], "o", color="#546e7a", ms=4.5)
        ax4.plot(v_out[0], v_out[1], "o", color="#6a1b9a", ms=5.5)

    # Highlight the exact eigenvectors at 75° and 165° (arrows move strictly radially!)
    ax4.annotate("75° Eigenvector:\nMoves strictly along\n75° line (1.0 → 3.0)",
                 xy=3.0 * v75_num, xytext=(1.25, 2.35),
                 arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.5),
                 fontsize=8.5, fontweight="bold", color="#b71c1c")
    ax4.annotate("165° Eigenvector:\nShrinks strictly along\n165° line (1.0 → 0.5)",
                 xy=0.5 * v165_num, xytext=(-2.95, 1.35),
                 arrowprops=dict(arrowstyle="->", color="#0d47a1", lw=1.5),
                 fontsize=8.5, fontweight="bold", color="#0d47a1")

    ax4.set_xlim(-3.3, 3.3)
    ax4.set_ylim(-3.3, 3.3)
    ax4.set_aspect("equal")
    ax4.grid(True, alpha=0.3)
    ax4.axhline(0, color="black", lw=0.8)
    ax4.axvline(0, color="black", lw=0.8)
    ax4.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"\n[DIAGRAM SAVED] Clean 4-panel visualization saved to: {save_path}")



# ==============================================================================
# 3. MAIN DEMONSTRATION: CONSTRUCTING, VERIFYING, & PLOTTING THE SPD MATRIX A
# ==============================================================================

def run_spd_linear_transform_demo():
    print("=" * 106)
    print("BUILDING A 2x2 LINEAR TRANSFORMATION FROM SCRATCH VIA RAW NL ALGEBRA (NLExpression v3.3)")
    print("  Target: Eigenvalue lam_1 = 3 at 75 deg  |  Eigenvalue lam_2 = 1/2 (0.5) at 165 deg")
    print("=" * 106)

    # STEP 1: HYPERBOLIC RHOMBUS MATRIX H (Stretches along 45 deg & 135 deg)
    k_scale, lam_h, lam_h_inv, C_h, S_h, det_H, D_45 = build_hyperbolic_stretch_nl()
    H_nl = [[C_h, S_h], [S_h, C_h]]

    print("\n[STEP 1] HYPERBOLIC DEFORMATION ALONG 45 DEG (1/4 Turn) AND 135 DEG (3/4 Turn):")
    print("-" * 106)
    print(f"  • Target Eigenvalues             : lam_1 = 3,  lam_2 = 1/2 (= 0.5)")
    print(f"  • Geometric Mean Scale Factor k  : (lam_1 * lam_2)^(1/2) = {k_scale.common}")
    print(f"  • Unit-Det Hyperbolic Eigenvalue : lam_h = (lam_1 / lam_2)^(1/2) = {lam_h.common}")
    print(f"  • Rational Hyperbolic C          : {C_h.common}")
    print(f"  • Rational Hyperbolic S          : {S_h.common}")
    print(f"  • Symbolic Rhombus Area det(H)   : C^2 - S^2 = {det_H.common}  (EXACT 1!)")
    print(f"  • Scaled 45-deg Matrix D_45=k*H  : [[ {D_45[0][0].common} ,  {D_45[0][1].common} ],")
    print(f"                                      [ {D_45[1][0].common} ,  {D_45[1][1].common} ]]")

    # STEP 2: SUBTRACT 45 DEG FROM TARGET ANGLES -> 30 DEG OFFSET ROTATION R_r(1/6)
    p_target_1 = Fraction(75, 180)   # 5/12
    p_target_2 = Fraction(165, 180)  # 11/12
    p_hyp_axis = Fraction(45, 180)   # 1/4
    p_offset = p_target_1 - p_hyp_axis  # 5/12 - 1/4 = 1/6 (30 degrees)

    R_pos, c_30, s_30, lam_rot1, lam_rot2, norm_30 = build_circular_rotation_nl(p_offset)
    R_neg, _, _, _, _, _ = build_circular_rotation_nl(-p_offset)

    print("\n[STEP 2] DISSECTING THE OFFSET ROTATION MATRIX R_r(p_offset) VIA EIGENDECOMPOSITION:")
    print("-" * 106)
    print(f"  • Target Principal Axis 1        : 75 deg  = {p_target_1} half-turn")
    print(f"  • Hyperbolic Native Axis         : 45 deg  = {p_hyp_axis} half-turn")
    print(f"  • Offset Angle (75 - 45 = 30 deg): p_offset = {p_target_1} - {p_hyp_axis} = {p_offset} half-turn")
    print(f"  • Rotational Eigenvalues ((-1)^p): lam_rot_1 = {lam_rot1.common},  lam_rot_2 = {lam_rot2.common}")
    print(f"  • cos_r(1/6) & sin_r(1/6)        : cos_r(1/6) = {c_30.common},  sin_r(1/6) = {s_30.common}")
    print(f"  • Symbolic Euclidean Length^2    : cos_r^2 + sin_r^2 = {norm_30.common}  (EXACT norm = 1!)")

    # STEP 3: ASSEMBLE THE SPD MATRIX A = R_r(1/6) @ D_45 @ R_r(-1/6)
    A_nl = mat_mul_2x2_nl(mat_mul_2x2_nl(R_pos, D_45), R_neg)

    trace_A = (A_nl[0][0] + A_nl[1][1]).reduce()
    det_A = (A_nl[0][0] * A_nl[1][1] - A_nl[0][1] * A_nl[1][0]).reduce()
    sym_diff = (A_nl[0][1] - A_nl[1][0]).reduce()

    print("\n[STEP 3] ASSEMBLED SYMMETRIC POSITIVE DEFINITE MATRIX A = R_r(1/6) @ (k*H) @ R_r(-1/6):")
    print("-" * 106)
    print(f"  • A[0, 0] (Symbolic)             : {A_nl[0][0].common:<35} (float: {A_nl[0][0].eval_numeric():+.8f})")
    print(f"  • A[0, 1] (Symbolic)             : {A_nl[0][1].common:<35} (float: {A_nl[0][1].eval_numeric():+.8f})")
    print(f"  • A[1, 0] (Symbolic)             : {A_nl[1][0].common:<35} (float: {A_nl[1][0].eval_numeric():+.8f})")
    print(f"  • A[1, 1] (Symbolic)             : {A_nl[1][1].common:<35} (float: {A_nl[1][1].eval_numeric():+.8f})")
    print(f"  • Symmetry Check A[0,1] - A[1,0] : {sym_diff.common}  (100% Symmetric!)")
    print(f"  • Symbolic Trace(A) = lam1+lam2  : {trace_A.common} == 3.5  (EXACT!)")
    print(f"  • Symbolic Det(A)   = lam1*lam2  : {det_A.common} == 1.5  (EXACT!)")
    assert sym_diff.common == "0"
    assert trace_A.common == "7 * (2)^-1"
    assert det_A.common == "3 * (2)^-1"

    # STEP 4: SYMBOLIC EIGENVECTOR PROOF AT 75 DEG (p=5/12) & 165 DEG (p=11/12)
    _, c_75, s_75, lam_75_1, _, _ = build_circular_rotation_nl(p_target_1)
    _, c_165, s_165, lam_165_1, _, _ = build_circular_rotation_nl(p_target_2)

    v_75 = [c_75, s_75]
    v_165 = [c_165, s_165]

    Av_75 = mat_vec_2x2_nl(A_nl, v_75)
    Av_165 = mat_vec_2x2_nl(A_nl, v_165)

    err_75_x = (Av_75[0] - NLExpression(3) * v_75[0]).reduce()
    err_75_y = (Av_75[1] - NLExpression(3) * v_75[1]).reduce()
    err_165_x = (Av_165[0] - NLExpression("2^(-1)") * v_165[0]).reduce()
    err_165_y = (Av_165[1] - NLExpression("2^(-1)") * v_165[1]).reduce()

    dot_75_165 = (v_75[0] * v_165[0] + v_75[1] * v_165[1]).reduce()

    print("\n[STEP 4] 100% SYMBOLIC PROOF THAT A STRETCHES 75 DEG BY 3 AND 165 DEG BY 1/2:")
    print("-" * 106)
    print(f"  • 75-deg Rotational Eigenvalue   : lam_rot(75 deg)  = {lam_75_1.common}")
    print(f"  • 75-deg Unit Vector v_75        : [ {v_75[0].common} ,  {v_75[1].common} ]")
    print(f"  • Symbolic (A @ v_75 - 3 * v_75) : [ {err_75_x.common} ,  {err_75_y.common} ]  (EXACT ZERO!)")
    print("-" * 106)
    print(f"  • 165-deg Rotational Eigenvalue  : lam_rot(165 deg) = {lam_165_1.common}")
    print(f"  • 165-deg Unit Vector v_165      : [ {v_165[0].common} ,  {v_165[1].common} ]")
    print(f"  • Symbolic (A @ v_165 - 2^-1*v)  : [ {err_165_x.common} ,  {err_165_y.common} ]  (EXACT ZERO!)")
    print(f"  • Symbolic Dot Product v_75.v_165: {dot_75_165.common}  (EXACT ORTHOGONALITY!)")
    assert err_75_x.common == "0" and err_75_y.common == "0"
    assert err_165_x.common == "0" and err_165_y.common == "0"
    assert dot_75_165.common == "0"
    print("=" * 106)

    # STEP 5: DRAW THE 4-PANEL DIAGRAMS
    H_num = to_float_mat(H_nl)
    D45_num = to_float_mat(D_45)
    R30_num = to_float_mat(R_pos)
    A_num = to_float_mat(A_nl)
    v75_num = np.array([float(v_75[0].eval_numeric()), float(v_75[1].eval_numeric())])
    v165_num = np.array([float(v_165[0].eval_numeric()), float(v_165[1].eval_numeric())])

    plot_spd_transformation_diagrams(H_num, D45_num, R30_num, A_num, v75_num, v165_num)


if __name__ == "__main__":
    run_spd_linear_transform_demo()
