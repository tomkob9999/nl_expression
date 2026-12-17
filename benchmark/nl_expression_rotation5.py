import numpy as np
from fractions import Fraction


def base_neg1_pow(p_frac: Fraction) -> complex:
    """Evaluate (-1)^p cleanly in native Python complex arithmetic."""
    p_mod = ((p_frac + 1) % 2) - 1
    if p_mod == 0:
        return 1.0 + 0.0j
    if p_mod == 1 or p_mod == -1:
        return -1.0 + 0.0j
    if p_mod == Fraction(1, 2):
        return 0.0 + 1.0j
    if p_mod == Fraction(-1, 2):
        return 0.0 - 1.0j
    return (-1.0 + 0.0j) ** float(p_mod)


def det_2x2_ad_minus_bc(M: np.ndarray) -> complex:
    """Direct 2x2 determinant AD - BC."""
    return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]


def run_characteristic_boss_verification():
    i_unit = base_neg1_pow(Fraction(1, 2))  # (-1)^(1/2) = 1j

    # Universal angle-free parent engine K = [[-i, -1], [1, -i]]
    K_boss = np.array([
        [-i_unit, -1.0 + 0.0j],
        [1.0 + 0.0j, -i_unit]
    ])

    print("=" * 96)
    print("PART 1: THE UNIVERSAL PARENT ENGINE K = [[-i, -1], [1, -i]] AND ITS DUAL CHANNELS")
    print("=" * 96)
    ad_term = K_boss[0, 0] * K_boss[1, 1]
    bc_term = K_boss[0, 1] * K_boss[1, 0]
    det_K = det_2x2_ad_minus_bc(K_boss)
    print(f"Main-Diagonal Product AD = (-i)*(-i) : {ad_term.real:+.1f} {ad_term.imag:+.1f}j  (i acts as subtracter!)")
    print(f"Off-Diagonal Product  BC = (-1)*(+1) : {bc_term.real:+.1f} {bc_term.imag:+.1f}j")
    print(f"Determinant AD - BC of K             : {det_K.real:+.1f} {det_K.imag:+.1f}j  (Exact Singularity!)")

    v1 = np.array([1.0 + 0.0j, -i_unit])  # Annihilated null vector
    v2 = np.array([1.0 + 0.0j, +i_unit])  # Surviving complement vector
    kv1 = K_boss @ v1
    kv2 = K_boss @ v2
    assert np.max(np.abs(kv1)) == 0.0
    assert np.max(np.abs(kv2 - (-2.0 * i_unit * v2))) == 0.0
    print(f"Annihilated Channel K @ v1           : [{kv1[0]}, {kv1[1]}]  (Null space -> Eigenvector)")
    print(f"Surviving Channel   K @ v2           : (-2i) * v2 = [{kv2[0]}, {kv2[1]}]  (Carries full Trace = -2i)")

    print("\n" + "=" * 96)
    print("PART 2: VERIFYING M_theta = R_theta - lambda_1 * I == sin(theta) * K ACROSS ANGLES")
    print("=" * 96)
    print(f"{'Angle':<8} | {'Turn k/M':<10} | {'sin(theta)':<12} | {'|det(M_theta)|':<14} | {'Max |M_theta/sin - K|'}")
    print("-" * 96)

    test_angles = [
        ("1 deg",  Fraction(1, 360)),
        ("30 deg", Fraction(1, 12)),
        ("45 deg", Fraction(1, 8)),
        ("60 deg", Fraction(1, 6)),
        ("90 deg", Fraction(1, 4)),
    ]

    # Rank-1 outer-product projectors P1 = 1/2 * v1 * v1^H and P2 = 1/2 * v2 * v2^H
    P1_proj = 0.5 * np.outer(v1, np.conj(v1))
    P2_proj = 0.5 * np.outer(v2, np.conj(v2))

    for label, turn_km in test_angles:
        p = 2 * turn_km  # Exponent on base -1: B = (-1)^(2k/M)
        B = base_neg1_pow(p)
        B_inv = base_neg1_pow(-p)

        # Build physical rotation matrix R_theta from outer-product spectral re-assembly
        R_reassembled = B * P1_proj + B_inv * P2_proj
        assert np.max(np.abs(R_reassembled.imag)) < 1e-15
        R_real = R_reassembled.real

        cos_val = R_real[0, 0]
        sin_val = R_real[1, 0]

        # Characteristic matrix M_theta = R_theta - lambda_1 * I
        M_theta = R_real.astype(complex) - B * np.eye(2, dtype=complex)
        det_M = det_2x2_ad_minus_bc(M_theta)

        # Factor out sin(theta) to expose the invariant parent matrix K
        K_recovered = M_theta / sin_val
        diff_K = np.max(np.abs(K_recovered - K_boss))
        assert abs(det_M) < 1e-15
        assert diff_K < 1e-14

        print(f"{label:<8} | {str(turn_km):<10} | {sin_val:+12.8f} | {abs(det_M):<14.2e} | {diff_K:.2e}")

    print("\n" + "=" * 96)
    print("PART 3: RANK-1 COMPLEX PROJECTORS RE-ASSEMBLING INTO FULL-RANK REAL ROTATION (det = 1)")
    print("=" * 96)
    print(f"det(P1_proj) alone : {abs(det_2x2_ad_minus_bc(P1_proj)):.2e}  (Rank-1 collapsed channel)")
    print(f"det(P2_proj) alone : {abs(det_2x2_ad_minus_bc(P2_proj)):.2e}  (Rank-1 collapsed channel)")
    print(f"det(P1 + P2 = I)   : {det_2x2_ad_minus_bc(P1_proj + P2_proj).real:+.10f}  (Full Rank-2 restored!)")

    print("\n" + "=" * 96)
    print("PART 4: 4D CAMERA TILT — STACKED 2x2 ROTATION R_block vs. CIRCULANT SHIFT MATRIX S_4")
    print("=" * 96)
    R_block = np.array([
        [1.0,  0.0,  0.0,  0.0],
        [0.0, -1.0,  0.0,  0.0],
        [0.0,  0.0,  0.0, -1.0],
        [0.0,  0.0,  1.0,  0.0]
    ])
    s2 = np.sqrt(2.0)
    Q_camera = 0.5 * np.array([
        [1.0,  1.0,  s2,  0.0],
        [1.0, -1.0,  0.0, -s2],
        [1.0,  1.0, -s2,  0.0],
        [1.0, -1.0,  0.0,  s2]
    ])
    S4_expected = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0]
    ])

    ortho_err = np.max(np.abs(Q_camera @ Q_camera.T - np.eye(4)))
    S4_from_camera = Q_camera @ R_block @ Q_camera.T
    shift_err = np.max(np.abs(S4_from_camera - S4_expected))
    assert ortho_err < 1e-15
    assert shift_err < 1e-15

    print(f"Camera Matrix Orthogonality Max |Q @ Q^T - I|         : {ortho_err:.2e}")
    print(f"Max |Q @ R_block @ Q^T - S_4 (Circulant Shift)|       : {shift_err:.2e}")
    print("Reconstructed Circulant Shift S_4 = Q @ R_block @ Q^T :")
    print(np.round(S4_from_camera, 10).astype(int))
    print("=" * 96)


if __name__ == "__main__":
    run_characteristic_boss_verification()
