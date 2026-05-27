# ==============================================================================
# RECURSIVE REGULARIZATION (RR-LBM) — Hermite projection through order 3
# ==============================================================================
# Pure-projection regularization per:
#   Latt & Chopard 2006, Math. Comput. Simul. 72 (regularized LBM, original)
#   Coreixas 2017, PRE 96, 033306 (recursive-regularized LBM)
#   Coreixas & Latt 2019, Comput. Math. Appl. 79 (stability of Hermite-based LBM)
#   Schukmann & Hass 2025, Fluids 10 (HRR-LBM with WALE for aeroacoustics)
#
# The D3Q39 lattice has 39 degrees of freedom and exactly supports Hermite
# moments through order N=4 in 3D. The physical (resolvable) subspace has
# dimension 1 + 3 + 6 + 10 + 15 = 35 (mass, momentum, stress, heat-flux,
# hyperflux). The remaining 4-dimensional ghost subspace contains
# non-hydrodynamic eigenmodes including the (-1)^(y+z) "checkerboard" mode
# that escaped all per-direction stabilizers in cases 001-006.
#
# This routine applies the orthogonal projection f -> f^reg defined by:
#
#   f^reg_k = f_eq_k + w_k * Σ_{n=2..N_max} (1/(n!·cs^(2n))) · H^(n)(c_k) : a^(n),neq
#
# where a^(n),neq = Σ_k (f_k - f_eq_k) H^(n)(c_k) are the projection of the
# non-equilibrium part onto the n-th order Hermite tensor.
#
# By construction:
#   * Mass and momentum are exactly conserved (H^(n) is orthogonal to H^(0,1)
#     under the lattice weight measure).
#   * Stress (a^(2)) and heat-flux (a^(3)) are preserved exactly when the
#     pre-projection populations carry only physical content.
#   * Any non-hydrodynamic mode (≥ order 4 + ghost) is annihilated.
#
# Implementation: N_max = 3 in this version (orders 2 + 3). The Y-Z
# checkerboard projects onto order 3 (its leading non-vanishing Hermite
# coefficient is the heat-flux moment Q_yyz ~ Q_yzz ~ Q_xyz), so this is
# the minimum order that targets it directly. Extension to order 4 (R-tensor,
# 15 components) is a straightforward template extension once verified.
#
# Cost per cell: ~10 mults + 10 adds for moments (order 2), ~30 mults + 30
# adds for moments (order 3), then ~6 + ~12 = ~18 mults + adds per direction
# (~720 FLOPs per cell for reconstruction). About 15-25 % overhead on the
# entropic collision step. Acceptable per the user's "irrespective of cost"
# directive (high-impact paper quality).
# ==============================================================================

using StaticArrays

"""
    regularize_d3q39_inline!(f_stored, f_eq, cx_arr, cy_arr, cz_arr, w_arr, n_d, cs2_val)

Project f_stored onto the order-3 Hermite subspace and reconstruct in-place.

`f_stored` and `f_eq` are local MVector{39, Float32} living on the GPU
register stack (or shared memory). `cx_arr`, `cy_arr`, `cz_arr`, `w_arr`
are the lattice velocity and weight tables (already shifted if Galilean
shift is active). `cs2_val` is the lattice speed of sound squared (2/3
for D3Q39).

The reconstruction discards population content outside the Hermite-3
subspace, which is what kills the Y-Z checkerboard ghost eigenmode.
"""
@inline function regularize_d3q39_inline!(
    f_stored::MVector{39, Float32},
    f_eq::MVector{39, Float32},
    cx_arr, cy_arr, cz_arr, w_arr,
    n_d::Int32,
    cs2_val::Float32
)
    # ── STEP 1: Compute non-equilibrium moments a^(2) and a^(3) ──────────
    #
    # a^(2)_αβ = Σ_k (f_k − f_eq_k) · H^(2)_αβ(c_k)
    #          = Σ_k f_neq_k · (c_α c_β − cs² δ_αβ)
    #
    # a^(3)_αβγ = Σ_k (f_k − f_eq_k) · H^(3)_αβγ(c_k)
    #
    # All tensors are fully symmetric; store only unique components.
    @inbounds begin
        a2_xx = 0.0f0; a2_yy = 0.0f0; a2_zz = 0.0f0
        a2_xy = 0.0f0; a2_xz = 0.0f0; a2_yz = 0.0f0

        a3_xxx = 0.0f0; a3_yyy = 0.0f0; a3_zzz = 0.0f0
        a3_xxy = 0.0f0; a3_xyy = 0.0f0
        a3_xxz = 0.0f0; a3_xzz = 0.0f0
        a3_yyz = 0.0f0; a3_yzz = 0.0f0
        a3_xyz = 0.0f0

        for k in Int32(1):n_d
            fk = f_stored[k] - f_eq[k]
            cx_k = Float32(cx_arr[k])
            cy_k = Float32(cy_arr[k])
            cz_k = Float32(cz_arr[k])

            # Powers and pairs cached once per k
            cxcx = cx_k * cx_k
            cycy = cy_k * cy_k
            czcz = cz_k * cz_k
            cxcy = cx_k * cy_k
            cxcz = cx_k * cz_k
            cycz = cy_k * cz_k

            # ── Order 2 (H^(2)_αβ = c_α c_β − cs² δ_αβ) ──
            a2_xx += fk * (cxcx - cs2_val)
            a2_yy += fk * (cycy - cs2_val)
            a2_zz += fk * (czcz - cs2_val)
            a2_xy += fk * cxcy
            a2_xz += fk * cxcz
            a2_yz += fk * cycz

            # ── Order 3 (H^(3)_αβγ = c_α c_β c_γ − cs² (c_α δ_βγ + c_β δ_γα + c_γ δ_αβ)) ──
            # aaa diagonal:    H^(3)_xxx = c_x^3 − 3 cs² c_x
            # aab "near-diag": H^(3)_xxy = c_x^2 c_y − cs² c_y
            # abc all-distinct: H^(3)_xyz = c_x c_y c_z
            a3_xxx += fk * (cxcx * cx_k - 3.0f0 * cs2_val * cx_k)
            a3_yyy += fk * (cycy * cy_k - 3.0f0 * cs2_val * cy_k)
            a3_zzz += fk * (czcz * cz_k - 3.0f0 * cs2_val * cz_k)
            a3_xxy += fk * (cxcx * cy_k - cs2_val * cy_k)
            a3_xyy += fk * (cycy * cx_k - cs2_val * cx_k)
            a3_xxz += fk * (cxcx * cz_k - cs2_val * cz_k)
            a3_xzz += fk * (czcz * cx_k - cs2_val * cx_k)
            a3_yyz += fk * (cycy * cz_k - cs2_val * cz_k)
            a3_yzz += fk * (czcz * cy_k - cs2_val * cy_k)
            a3_xyz += fk * (cxcy * cz_k)
        end

        # ── STEP 2: Reconstruct populations from the projected moments ────
        #
        # f^reg_k = f_eq_k + w_k · [ (1/(2 cs^4)) H^(2):a^(2)
        #                          + (1/(6 cs^6)) H^(3):a^(3) ]
        #
        # For symmetric tensors the contraction has multiplicities:
        #   H^(2): a_αβ           : 1 for diagonal (xx,yy,zz), 2 for off-diagonal
        #   H^(3): a_αβγ          : 1 for aaa, 3 for aab, 6 for abc
        inv_2cs4 = 0.5f0 / (cs2_val * cs2_val)
        inv_6cs6 = 1.0f0 / (6.0f0 * cs2_val * cs2_val * cs2_val)

        for k in Int32(1):n_d
            cx_k = Float32(cx_arr[k])
            cy_k = Float32(cy_arr[k])
            cz_k = Float32(cz_arr[k])
            w_k  = Float32(w_arr[k])

            cxcx = cx_k * cx_k
            cycy = cy_k * cy_k
            czcz = cz_k * cz_k
            cxcy = cx_k * cy_k
            cxcz = cx_k * cz_k
            cycz = cy_k * cz_k

            # H^(2):a^(2) contraction
            H2a2 = a2_xx * (cxcx - cs2_val) +
                   a2_yy * (cycy - cs2_val) +
                   a2_zz * (czcz - cs2_val) +
                   2.0f0 * (a2_xy * cxcy + a2_xz * cxcz + a2_yz * cycz)

            # H^(3):a^(3) contraction (with symmetric-tensor multiplicities)
            H3a3 = a3_xxx * (cxcx * cx_k - 3.0f0 * cs2_val * cx_k) +
                   a3_yyy * (cycy * cy_k - 3.0f0 * cs2_val * cy_k) +
                   a3_zzz * (czcz * cz_k - 3.0f0 * cs2_val * cz_k) +
                   3.0f0 * (
                       a3_xxy * (cxcx * cy_k - cs2_val * cy_k) +
                       a3_xyy * (cycy * cx_k - cs2_val * cx_k) +
                       a3_xxz * (cxcx * cz_k - cs2_val * cz_k) +
                       a3_xzz * (czcz * cx_k - cs2_val * cx_k) +
                       a3_yyz * (cycy * cz_k - cs2_val * cz_k) +
                       a3_yzz * (czcz * cy_k - cs2_val * cy_k)
                   ) +
                   6.0f0 * a3_xyz * (cxcy * cz_k)

            f_stored[k] = f_eq[k] + w_k * (H2a2 * inv_2cs4 + H3a3 * inv_6cs6)
        end
    end
    return nothing
end
