import math
import numpy as np
from fractions import Fraction


def base_neg1_pow(p_frac):
    """
    Evaluates (-1)^p for a rational exponent p_frac using (-1 + 0j)**p
    with exact symmetry in (-1, 1] so (-1)^(+p) and (-1)^(-p) are exact
    opposite-exponent partners.
    """
    frac = Fraction(p_frac) % 2
    if frac > 1:
        frac -= 2
    if frac == 0:
        return 1.0 + 0.0j
    if frac == 1 or frac == -1:
        return -1.0 + 0.0j
    sign = 1.0 if frac >= 0 else -1.0
    val = (-1.0 + 0.0j) ** float(abs(frac))
    return complex(val.real, sign * val.imag)


def run_orthogonal_eigen_exploration():
    print("=" * 84)
    print("PART 1: DISSECTING R = P @ Lambda @ P^-1 WITH NATIVE NUMPY & BASE (-1)^p")
    print("=" * 84)

    # Unresolved half-power gadget: i = (-1)^(1/2)
    i_gadget = base_neg1_pow(Fraction(1, 2))  # 0 + 1j

    # Angle-independent eigenvector matrix P and inverse P^-1
    P = np.array([
        [1.0 + 0.0j,  1.0 + 0.0j],
        [-i_gadget,   +i_gadget],
    ], dtype=np.complex128)

    P_inv = 0.5 * np.array([
        [1.0 + 0.0j, +i_gadget],
        [1.0 + 0.0j, -i_gadget],
    ], dtype=np.complex128)

    print("Static Eigenvector Matrix P (independent of angle theta):")
    print(P)
    I_err = np.max(np.abs((P @ P_inv) - np.eye(2)))
    print(f"\nCheck max|P @ P^-1 - I| = {I_err:.2e} (all i gadgets cancel!)\n")

    test_angles = [
        ("0 deg",   Fraction(0, 1)),
        ("30 deg",  Fraction(1, 6)),
        ("45 deg",  Fraction(1, 4)),
        ("60 deg",  Fraction(1, 3)),
        ("90 deg",  Fraction(1, 2)),
        ("180 deg", Fraction(1, 1)),
    ]

    print(f"{'Angle':<8} | {'Exp p':<6} | {'R_00 (cos)':<12} | {'R_01 (-sin)':<12} | "
          f"{'R_10 (+sin)':<12} | {'Max Imag Left'} | {'Diff vs Trig'}")
    print("-" * 84)

    for label, p_exp in test_angles:
        B_pos = base_neg1_pow(p_exp)    # B   = (-1)^(+2k/M)
        B_neg = base_neg1_pow(-p_exp)   # B^-1 = (-1)^(-2k/M)

        Lambda = np.diag([B_pos, B_neg])
        R_reconstructed = P @ Lambda @ P_inv

        # Compare cell-by-cell with direct exponential formulas
        cos_formula = 0.5 * (B_pos + B_neg)
        sin_formula = 0.5 * (-i_gadget) * (B_pos - B_neg)
        assert abs(R_reconstructed[0, 0] - cos_formula) < 1e-15
        assert abs(R_reconstructed[1, 0] - sin_formula) < 1e-15

        max_imag = np.max(np.abs(R_reconstructed.imag))
        R_real = R_reconstructed.real

        theta_rad = float(p_exp) * math.pi
        R_ref = np.array([
            [math.cos(theta_rad), -math.sin(theta_rad)],
            [math.sin(theta_rad),  math.cos(theta_rad)],
        ])
        max_diff = np.max(np.abs(R_real - R_ref))

        print(f"{label:<8} | {str(p_exp):<6} | {R_real[0,0]:+12.8f} | {R_real[0,1]:+12.8f} | "
              f"{R_real[1,0]:+12.8f} | {max_imag:<13.2e} | {max_diff:.2e}")

    print("\n" + "=" * 84)
    print("PART 2: SPIRAL MATRIX MIRACLE (NO ARTIFICIAL CONJUGATION NEEDED)")
    print("=" * 84)
    # Spiral matrix S = [[3, -4], [4, 3]] (extension r = 5)
    # Solving (lambda - 3)^2 = -16 gives BOTH branches in Lambda simultaneously:
    lam1 = 3.0 + 4.0 * i_gadget
    lam2 = 3.0 - 4.0 * i_gadget
    Lambda_spiral = np.diag([lam1, lam2])
    S_reconstructed = P @ Lambda_spiral @ P_inv
    # Plain multiplication of the two eigenvalues in Lambda (no np.conj() call!)
    r_squared = lam1 * lam2

    print(f"Eigenvalues in Lambda        : lambda_1 = {lam1}, lambda_2 = {lam2}")
    print(f"Reconstructed S (real part)  :\n{S_reconstructed.real}")
    print(f"Max imaginary leftover in S  : {np.max(np.abs(S_reconstructed.imag)):.2e}")
    print(f"Plain product lam1 * lam2    : {r_squared.real:.1f} + {r_squared.imag:.1f}j  (= r^2 = 25)")

    print("\n" + "=" * 84)
    print("PART 3: HIGH-POWER ROTATION R^n VIA EXPONENT REDUCTION vs. FLOAT64 MATRIX POWER")
    print("Base rotation step: 3 degrees (p = 1/60 of a half-turn)")
    print("=" * 84)

    p_step = Fraction(1, 60)
    theta_step = float(p_step) * math.pi
    R_float = np.array([
        [math.cos(theta_step), -math.sin(theta_step)],
        [math.sin(theta_step),  math.cos(theta_step)],
    ], dtype=np.float64)

    R_target_30deg = np.array([
        [math.sqrt(3.0) / 2.0, -0.5],
        [0.5,  math.sqrt(3.0) / 2.0],
    ], dtype=np.float64)

    print(f"{'Power n':<16} | {'Reduced Exp':<12} | {'P @ Lambda^n @ P^-1 Err':<24} | "
          f"{'Float64 MatPow Err':<18} | {'Float64 det(R^n)-1'}")
    print("-" * 84)

    for n in [10, 120_010, 120_000_010, 120_000_000_010]:
        p_n = (p_step * n) % 2
        Lambda_n = np.diag([base_neg1_pow(p_n), base_neg1_pow(-p_n)])
        R_eigen_n = (P @ Lambda_n @ P_inv).real
        eigen_err = np.max(np.abs(R_eigen_n - R_target_30deg))

        R_fl_n = np.linalg.matrix_power(R_float, n)
        fl_err = np.max(np.abs(R_fl_n - R_target_30deg))
        det_drift = abs(np.linalg.det(R_fl_n) - 1.0)

        print(f"{n:<16,d} | {str(p_n):<12} | {eigen_err:<24.2e} | "
              f"{fl_err:<18.2e} | {det_drift:.2e}")

    print("\n" + "=" * 84)
    print("PART 4: 4x4 CIRCULANT SHIFT MATRIX S_4 (90-DEGREE ROTATION IN 4D — HELLO FOURIER!)")
    print("Keeping the intermediate state X = P_4^-1 @ x (DFT) and shifting via Lambda_4^t")
    print("=" * 84)

    x_vec = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.complex128)
    P4 = np.array([[base_neg1_pow(Fraction(n * k, 2)) for k in range(4)] for n in range(4)])
    P4_inv = 0.25 * np.array([[base_neg1_pow(Fraction(-n * k, 2)) for n in range(4)] for k in range(4)])

    # 1. Keep the intermediate state X = P_4^-1 @ x (The Forward Discrete Fourier Transform)
    X_intermediate = P4_inv @ x_vec
    print("Input vector x                     :", x_vec.real.astype(int).tolist())
    print("Kept Intermediate State X = P_4^-1 @ x:")
    for k, val in enumerate(X_intermediate):
        print(f"  Mode k={k}: {val.real:+6.1f} {val.imag:+6.1f}i")

    # 2. Revert directly from intermediate state via P_4 @ X (shift t=0)
    x_reverted = (P4 @ X_intermediate).real
    print(f"\nRevert P_4 @ X (shift t=0)         : {np.round(x_reverted, 6).tolist()}")

    # 3. Shift by t = 1, 2, 3, 4 slots by exponentiating eigenvalues Lambda_4^t
    for t_shift in [1, 2, 3, 4]:
        Lambda4_t = np.diag([base_neg1_pow(Fraction(-k * t_shift, 2)) for k in range(4)])
        x_shifted = (P4 @ (Lambda4_t @ X_intermediate)).real
        print(f"Shifted P_4 @ Lambda_4^({t_shift}) @ X   : {np.round(x_shifted, 6).tolist()}")


if __name__ == "__main__":
    run_orthogonal_eigen_exploration()
