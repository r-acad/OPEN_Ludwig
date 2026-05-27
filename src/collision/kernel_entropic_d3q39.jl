using KernelAbstractions
using StaticArrays

# ==============================================================================
# ENTROPIC LBM (KBC) COLLISION OPERATOR — D3Q39
# ==============================================================================
# Implements the KBC (Karlin-Bösch-Chikatamarla) entropic multi-relaxation-time
# model on the D3Q39 Variant B lattice (Frapolli/Chikatamarla/Karlin, 2015).
#
# This is the D3Q39 counterpart to kernel_entropic.jl (D3Q27). Key differences:
#   - 39 directions instead of 27
#   - cs² = 2/3 instead of 1/3
#   - 13-moment Newton-Raphson numerical equilibrium instead of polynomial
#   - Max |c| = 3 (vs 1 for D3Q27) — streaming reaches 3 cells
#
# The mirror decomposition, α solvers, and KBC collision formula are identical
# in structure to the D3Q27 version, just operating over 39 directions.
#
# Pull-scheme streaming handles |c| ≤ 3 transparently because:
#   - Within a block: sx = x - cx is always within [-3, block_size+3]
#   - BLOCK_SIZE = 8 >> 3, so multi-hop reaches at most the nearest neighbor block
#   - The neighbor_table already encodes block offsets for {-1,0,+1}³
#   - For |c|=2 or |c|=3 along one axis, the offset is still within ±1 blocks
#
# IMPORTANT: The neighbor table indexing uses (off_x+1) + (off_y+1)*3 + (off_z+1)*9
# where off ∈ {-1,0,+1}. For |c|≤3 with BLOCK_SIZE=8:
#   c=2: sx = x-2 can be < 1 at x=1,2 → off = -1 ✓
#   c=3: sx = x-3 can be < 1 at x=1,2,3 → off = -1 ✓
#   c=-3: sx = x+3 can be > 8 at x=6,7,8 → off = +1 ✓
#
# The wrap-around: nsx = sx + block_size (or sx - block_size) handles the exact
# local coordinate within the neighbor block.
# ==============================================================================

# Reuse utilities from the D3Q27 entropic kernel (same file scope):
# F_FLOOR, safe_log are defined in kernel_entropic.jl

# ──────────────────────────────────────────────────────────────────────
# D3Q39 entropy and α solvers — identical algorithm, 39 directions
# ──────────────────────────────────────────────────────────────────────

@inline function entropy_H_39(f::MVector{39, Float32}, w_arr, n::Int32)
    H = 0.0f0
    for k in Int32(1):n
        fk = max(f[k], F_FLOOR)
        H += fk * safe_log(fk / w_arr[k])
    end
    return H
end

@inline function entropy_at_alpha_39(
    f_eq::MVector{39, Float32},
    s::MVector{39, Float32},
    h::MVector{39, Float32},
    w_arr,
    beta::Float32,
    alpha::Float32,
    n::Int32
)
    coeff_s = 1.0f0 - 2.0f0 * beta
    coeff_h = 1.0f0 - 2.0f0 * beta * alpha
    H = 0.0f0
    for k in Int32(1):n
        fk = f_eq[k] + coeff_s * s[k] + coeff_h * h[k]
        fk = max(fk, F_FLOOR)
        H += fk * safe_log(fk / w_arr[k])
    end
    return H
end

@inline function entropy_and_deriv_at_alpha_39(
    f_eq::MVector{39, Float32},
    s::MVector{39, Float32},
    h::MVector{39, Float32},
    w_arr,
    beta::Float32,
    alpha::Float32,
    n::Int32
)
    coeff_s = 1.0f0 - 2.0f0 * beta
    coeff_h = 1.0f0 - 2.0f0 * beta * alpha
    H  = 0.0f0
    dH = 0.0f0
    for k in Int32(1):n
        fk = f_eq[k] + coeff_s * s[k] + coeff_h * h[k]
        fk = max(fk, F_FLOOR)
        log_ratio = safe_log(fk / w_arr[k])
        H  += fk * log_ratio
        dH += (-2.0f0 * beta * h[k]) * (1.0f0 + log_ratio)
    end
    return H, dH
end

@inline function solve_alpha_bisection_39(
    f_eq::MVector{39, Float32},
    s::MVector{39, Float32},
    h::MVector{39, Float32},
    w_arr,
    beta::Float32,
    H_pre::Float32,
    max_iter::Int32,
    n::Int32
)
    inv_2beta = 0.5f0 / max(beta, 0.01f0)
    alpha_lo = max(inv_2beta - 0.1f0, 0.1f0)
    alpha_hi = max(inv_2beta + 3.0f0, 4.0f0)

    H_lo = entropy_at_alpha_39(f_eq, s, h, w_arr, beta, alpha_lo, n)
    H_hi = entropy_at_alpha_39(f_eq, s, h, w_arr, beta, alpha_hi, n)

    if !((H_lo - H_pre) * (H_hi - H_pre) < 0.0f0)
        return inv_2beta
    end

    for _ in Int32(1):max_iter
        alpha_mid = 0.5f0 * (alpha_lo + alpha_hi)
        H_mid = entropy_at_alpha_39(f_eq, s, h, w_arr, beta, alpha_mid, n)
        if (H_mid - H_pre) * (H_lo - H_pre) > 0.0f0
            alpha_lo = alpha_mid
            H_lo = H_mid
        else
            alpha_hi = alpha_mid
            H_hi = H_mid
        end
        # Early exit: bracket converged
        if (alpha_hi - alpha_lo) < 0.001f0 * (inv_2beta + 1.0f-6)
            break
        end
    end
    return 0.5f0 * (alpha_lo + alpha_hi)
end

@inline function solve_alpha_newton_39(
    f_eq::MVector{39, Float32},
    s::MVector{39, Float32},
    h::MVector{39, Float32},
    w_arr,
    beta::Float32,
    H_pre::Float32,
    max_iter::Int32,
    tol::Float32,
    n::Int32
)
    alpha = 2.0f0
    inv_2beta = 0.5f0 / max(beta, 0.01f0)

    for iter in Int32(1):max_iter
        H_val, dH = entropy_and_deriv_at_alpha_39(f_eq, s, h, w_arr, beta, alpha, n)
        residual = H_val - H_pre
        if abs(residual) < tol
            break
        end
        if abs(dH) < 1.0f-12
            break
        end
        delta = residual / dH
        alpha -= delta
        alpha = clamp(alpha, max(inv_2beta - 0.1f0, 0.1f0), 6.0f0)
        # Early exit: step size negligible
        if abs(delta) < 1.0f-5
            break
        end
    end
    if !(alpha > 0.0f0)
        alpha = inv_2beta
    end
    return alpha
end

@inline function solve_alpha_approximate_39(
    f_eq::MVector{39, Float32},
    s::MVector{39, Float32},
    h::MVector{39, Float32},
    w_arr,
    beta::Float32,
    n::Int32
)
    h_norm_sq = 0.0f0
    f_norm_sq = 0.0f0
    for k in Int32(1):n
        h_norm_sq += h[k] * h[k]
        f_norm_sq += f_eq[k] * f_eq[k]
    end
    ratio = h_norm_sq / max(f_norm_sq, 1.0f-15)
    inv_2beta = 0.5f0 / max(beta, 0.01f0)
    alpha = 2.0f0 - 0.5f0 * ratio
    return clamp(alpha, inv_2beta, 4.0f0)
end

# ──────────────────────────────────────────────────────────────────────
# Three-regime (Taylor) alpha solver for D3Q39 — see D3Q27 version for
# full documentation.  Identical algorithm, different MVector size.
# ──────────────────────────────────────────────────────────────────────
@inline function solve_alpha_taylor_39(
    f_eq::MVector{39, Float32},
    s::MVector{39, Float32},
    h::MVector{39, Float32},
    w_arr,
    beta::Float32,
    H_pre::Float32,
    max_iter::Int32,
    n::Int32
)
    dev = 0.0f0
    for k in Int32(1):n
        fneq_k = s[k] + h[k]
        f_k = max(f_eq[k] + fneq_k, F_FLOOR)
        t = abs(fneq_k) / f_k
        dev = max(dev, t)
        dev > 0.01f0 && break
    end

    inv_2beta = 0.5f0 / max(beta, 0.01f0)

    # Regime 1: Trivial
    if dev < 1.0f-6
        return 2.0f0
    end

    # Regime 2: Taylor series (closed-form, no log, no iteration)
    if dev < 0.01f0
        a1 = 0.0f0
        a2 = 0.0f0
        a3 = 0.0f0
        a4 = 0.0f0
        for k in Int32(1):n
            t = s[k] + h[k]
            f_k = max(f_eq[k] + t, F_FLOOR)
            inv = 1.0f0 / f_k
            p = t * t * inv
            a1 += p
            p *= t * inv
            a2 += p
            p *= t * inv
            a3 += p
            p *= t * inv
            a4 += p
        end
        a1 *= 0.5f0
        a2 *= -1.0f0 / 6.0f0
        a3 *= 1.0f0 / 12.0f0
        a4 *= -0.05f0

        if abs(a1) > 1.0f-20
            inv_a1 = 1.0f0 / a1
            alpha = 2.0f0 - 4.0f0 * a2 * inv_a1 +
                    16.0f0 * a2 * a2 * inv_a1 * inv_a1 - 8.0f0 * a3 * inv_a1 +
                    80.0f0 * a2 * a3 * inv_a1 * inv_a1 - 80.0f0 * a2 * a2 * a2 * inv_a1 * inv_a1 * inv_a1 -
                    16.0f0 * a4 * inv_a1
            return clamp(alpha, inv_2beta, 6.0f0)
        else
            return 2.0f0
        end
    end

    # Regime 3: Large deviation — fall back to bisection
    return solve_alpha_bisection_39(f_eq, s, h, w_arr, beta, H_pre, max_iter, n)
end


# ==============================================================================
# MAIN KERNEL: stream_collide_entropic_d3q39!
# ==============================================================================
@kernel function stream_collide_entropic_d3q39!(
    f_out, f_in, f_post_collision,
    rho_out, vel_out, vel_in,
    obstacle, sponge_arr, wall_dist_arr, amr_covered_in,
    neighbor_table,
    active_coords_x, active_coords_y, active_coords_z,
    parent_f, parent_rho, parent_vel, parent_ptr,
    parent_f_old, parent_rho_old, parent_vel_old,
    parent_temperature, parent_temperature_old, parent_pi_neq,
    parent_dim_x::Int32, parent_dim_y::Int32, parent_dim_z::Int32,
    tau_molecular::Float32,
    tau_parent::Float32,
    c_wale::Float32,
    nu_sgs_background::Float32,
    amr_sgs_scale::Float32,
    cs2_val::Float32, cs4_val::Float32,
    is_level_1::Int32,
    ymin_wall_bc::Int32,
    nx_global::Int32, ny_global::Int32, nz_global::Int32,
    u_inlet::Float32,
    n_blocks::Int32,
    block_size::Int32,
    cx_arr, cy_arr, cz_arr, w_arr, opp_arr,
    mirror_y_arr, mirror_z_arr,
    wall_model_active::Int32,
    wall_model_max_distance::Float32,
    time_step_seed::Int32,
    store_post_collision::Int32,
    inlet_turbulence::Float32,
    temporal_weight::Float32,
    use_temporal_interp::Int32,
    use_macro_temporal_interp::Int32,
    use_parent_pi_neq::Int32,
    interface_entropic_h_scale::Float32,
    sponge_blend_distributions::Int32,
    # ── Cumulant params (unused, kept for uniform interface) ──
    _omega_bulk_param::Float32,
    _omega_3_param::Float32,
    _omega_4_param::Float32,
    _adaptive_omega4::Int32,    # Reused: 0=bisection, 1=newton, 2=approximate
    _lambda_param::Float32,
    _limiter_type::Int32,
    # ── Compressibility correction (unused for D3Q39 — always numerical eq) ──
    compressible_corr::Int32,
    # ── Phase 4: two-way thermal coupling ──
    temperature_arr,           # temperature field from DDF (or dummy = rho when no thermal)
    T_inlet::Float32,          # freestream temperature (1.0 for athermal)
    thermal_coupling::Int32,   # 0 = isothermal (T ignored), 1 = coupled (p = ρ·cs²·T)
    feedback_relaxation::Float32,
    # ── Phase 4b: Frapolli energy transport — kinetic energy output ──
    kinetic_energy_out,        # [8,8,8,n_blocks] array: stores Σf·|c_unshifted|² per cell
    Cv_thermal::Float32,       # C_v (2.5 for air). 0.0 = no energy output (skip E_kin store)
    # ── Phase 5: Pre-computed inlet/outlet equilibrium ──
    f_eq_inlet_arr,            # 39-element array: numerical equilibrium at inlet velocity
    transverse_freestream_boundary::Int32,
    transverse_freestream_blend::Float32,
    outlet_freestream_boundary::Int32,
    outlet_boundary_mode::Int32,
    outlet_freestream_blend::Float32,
    inlet_density_mode::Int32,
    # ── Multi-GPU block offset ──
    block_offset::Int32,       # 0 for single-GPU; >0 shifts b_idx for multi-GPU partitioning
    # ── Phase B: variable ν_sgs from local Π_neq ──
    pi_neq_in,                 # BS×BS×BS×n_blocks×6 (stub 1×1×1×1×6 when disabled)
    variable_nu_sgs_i::Int32,  # 0 = use constant nu_sgs_background; 1 = per-cell from Π_neq
    c_pi_stress::Float32,      # coupling constant for |Π_neq^pre|/(ρ·cs²)
    nu_sgs_floor::Float32,     # minimum ν_sgs in smooth regions (replaces nu_sgs_background)
    # ── Phase B4: adaptive sigma (h-damping) from |Π_neq| ──
    variable_sigma_i::Int32,   # 0 = use constant lambda_p; 1 = per-cell from Π_neq
    sigma_min_p::Float32,      # minimum damping (applied where |Π_neq| >> pi_ref)
    sigma_max_p::Float32,      # maximum damping (applied in smooth regions)
    sigma_pi_ref_p::Float32,   # |Π_neq^pre| normalization threshold
    # ── Phase C1: Xu-Sagaut sponge (post-collision additive forcing) ──
    sponge_xu_sagaut_i::Int32, # 0 = use pre-collision blending (legacy); 1 = post-collision Xu-Sagaut
    # ── Tier A-2: Knudsen-adaptive τ (Latt 2020 Eq. 2.28) ──
    knudsen_adaptive_i::Int32,  # 0 = off; 1 = apply α(ε) threshold on τ using Π_neq as ε proxy
    # ── AMR feather-band extra dissipation ──
    # Per-cell Float32 in [0,1], 1.0 at halo-adjacent face, 0.0 in interior.
    # Multiplied by feather_nu_max to add an extra viscous contribution that
    # damps the O(1e-4) density seam injected by the prolongation-streaming
    # mix at AMR boundaries. Stub (1×1×1×1) when FEATHER_DEPTH = 0.
    feather_weight_in,
    feather_nu_max::Float32,
    feather_active_i::Int32,
    # Separate switch for AMR interface h-mode cleanup. This may use the same
    # geometric weights as feathering, but it must not imply equilibrium-only
    # prolongation or added viscosity when feather_nu_max=0.
    amr_regularization_active_i::Int32,
    # ── Recursive Regularization (RR-LBM) — Hermite projection (order 2+3) ──
    # Latt-Chopard 2006, Coreixas 2017, Coreixas-Latt 2019, Schukmann 2025.
    # When active, the post-collision populations are projected onto the
    # physically representable Hermite subspace (mass + momentum + stress +
    # heat-flux). The 4-dimensional ghost subspace of D3Q39 (which contains
    # the (-1)^(y+z) checkerboard eigenmode) is annihilated exactly. See
    # src/collision/kernel_regularization_d3q39.jl for the full derivation.
    # Gated per-level by the caller in timestep.jl; pass Int32(1) to apply on
    # this level, Int32(0) to skip.
    rr_lbm_active_i::Int32,
    # ── Spectral Vanishing Viscosity (SVV) — Y-Z bi-Laplacian (order 4) ──
    # Tadmor 1989 / Karamanos-Karniadakis 2000 / Pasquetti 2006.
    # Addresses spatial high-wavenumber modes (e.g., (-1)^(y+z) checkerboard)
    # that have NONZERO macroscopic moments and therefore CANNOT be killed by
    # Hermite projection. The bi-Laplacian eigenvalue scales as k⁴ — 47×
    # selectivity between Nyquist (k=π) and 4-cell wavelength (k=π/4).
    # See src/collision/kernel_svv_yz_d3q39.jl for the derivation.
    # epsilon == 0 → filter disabled (no-op). Per-level gating by caller.
    svv_yz_epsilon::Float32,
    # ── HRR-hybrid stress reconstruction (Coreixas 2017, Jacob-Malaspinas-Sagaut 2018,
    # Astoul 2020, Schukmann 2025) ──
    # When active, the projection-based 2nd-order non-equilibrium coefficient is
    # blended with a finite-difference strain-rate version. σ=1 → pure projection
    # (legacy entropic, no change). σ=0.98 → recommended for transonic per Schukmann
    # 2025 §3.1. Suppresses non-hydrodynamic 2nd-order modes that alias at AMR
    # interfaces and emit spurious acoustic waves.
    hrr_hybrid_active::Int32,
    hrr_sigma::Float32,
    amr_halo_fullcell_recompose_i::Int32,
    amr_halo_fullcell_macro_alpha::Float32,
    amr_halo_fullcell_pop_alpha::Float32,
    amr_prolongation_monotone_velocity_i::Int32,
    amr_halo_temporal_macro_closure_i::Int32,
    amr_halo_eq_projection_i::Int32,
    amr_halo_constrained_completion_i::Int32,
    # Pass180 (Tier A item A2 — quadratic temporal interpolation at AMR halos).
    # Older parent snapshots (state 1 parent step before parent_*_old). When
    # use_quadratic_temporal=1, the AMR halo interpolation uses 3-point quadratic
    # Lagrange through {*_older, *_old, *_new} for the macro fields. Default 0 /
    # stub arrays → linear-in-time blend (existing behavior, backward-compatible).
    parent_rho_older,
    parent_vel_older,
    parent_temperature_older,
    use_quadratic_temporal::Int32
)
    x, y, z, b_local = @index(Global, NTuple)
    b_idx = b_local + block_offset

    if b_idx <= n_blocks
        @inbounds begin
            bx = active_coords_x[b_idx]
            by = active_coords_y[b_idx]
            bz = active_coords_z[b_idx]
            gx = (bx - Int32(1)) * block_size + Int32(x)
            gy = (by - Int32(1)) * block_size + Int32(y)
            gz = (bz - Int32(1)) * block_size + Int32(z)

            is_obs = obstacle[x, y, z, b_idx]
            is_covered = amr_covered_in[x, y, z, b_idx] && !is_obs

            n_d = Int32(39)

            # ── Galilean shift (Phase 3.2) ──
            # Extract shift from rest direction (index 1): c_rest = (0,0,0) unshifted,
            # so cx_arr[1] = shift_x, cy_arr[1] = shift_y, cz_arr[1] = shift_z.
            # When shift=0, these are all zero and all u_rel computations reduce to u.
            shift_x = Float32(cx_arr[Int32(1)])
            shift_y = Float32(cy_arr[Int32(1)])
            shift_z = Float32(cz_arr[Int32(1)])

            # ══════════════════════════════════════════════════════════
            # STEP 1: Pull-streaming — gather 39 distributions
            # ══════════════════════════════════════════════════════════
            # For D3Q39, velocities can be |c| ≤ 3 (unshifted), |c'| ≤ 3+|U| (shifted).
            # The pull scheme: f_stored[k] = f_in(x - c'_k)
            # Multi-hop streaming is handled by the same neighbor table
            # because BLOCK_SIZE=8 >> max|c'| means at most 1 block hop.

            rho = 0.0f0
            jx  = 0.0f0
            jy  = 0.0f0
            jz  = 0.0f0
            E_kin_shifted = 0.0f0   # Phase 4b: Σf·|c'_shifted|² for Frapolli T recovery
            f_stored = MVector{39, Float32}(undef)
            parent_halo_mask = MVector{39, Int32}(undef)
            for kk in Int32(1):n_d
                parent_halo_mask[kk] = Int32(0)
            end
            parent_halo_links = Int32(0)
            parent_halo_x_neg = Int32(0)
            parent_halo_x_pos = Int32(0)
            parent_halo_y_neg = Int32(0)
            parent_halo_y_pos = Int32(0)
            parent_halo_z_neg = Int32(0)
            parent_halo_z_pos = Int32(0)
            parent_halo_y_neg_pure = Int32(0)
            parent_halo_y_pos_pure = Int32(0)
            parent_halo_z_neg_pure = Int32(0)
            parent_halo_z_pos_pure = Int32(0)

            # Inlet/outlet BCs use fast polynomial O(u²) equilibrium.
            # Only the main collision step uses the 13-moment Newton-Raphson numerical
            # equilibrium. This keeps the kernel size manageable for GPU JIT compilation.

            for k in Int32(1):n_d
                val = 0.0f0

                if is_covered
                    val = f_in[x, y, z, b_idx, k]
                else
                    cx = cx_arr[k]
                    cy = cy_arr[k]
                    cz = cz_arr[k]

                    sx = Int32(x) - cx
                    sy = Int32(y) - cy
                    sz = Int32(z) - cz

                    if sx >= Int32(1) && sx <= block_size && sy >= Int32(1) && sy <= block_size && sz >= Int32(1) && sz <= block_size
                        val = f_in[sx, sy, sz, b_idx, k]
                    else
                    # Multi-hop: compute which neighbor block to read from.
                    # For |c| ≤ 3, off ∈ {-1,0,+1} because BLOCK_SIZE=8.
                    nb_off_x = sx < Int32(1) ? Int32(-1) : (sx > block_size ? Int32(1) : Int32(0))
                    nb_off_y = sy < Int32(1) ? Int32(-1) : (sy > block_size ? Int32(1) : Int32(0))
                    nb_off_z = sz < Int32(1) ? Int32(-1) : (sz > block_size ? Int32(1) : Int32(0))
                    dir_idx = (nb_off_x + Int32(1)) + (nb_off_y + Int32(1))*Int32(3) + (nb_off_z + Int32(1))*Int32(9) + Int32(1)
                    nb_idx_global = neighbor_table[b_idx, dir_idx]

                    if nb_idx_global > Int32(0)
                        # Wrap local coordinate into neighbor block
                        nsx = sx < Int32(1) ? sx + block_size : (sx > block_size ? sx - block_size : sx)
                        nsy = sy < Int32(1) ? sy + block_size : (sy > block_size ? sy - block_size : sy)
                        nsz = sz < Int32(1) ? sz + block_size : (sz > block_size ? sz - block_size : sz)
                        val = f_in[nsx, nsy, nsz, nb_idx_global, k]
                    else
                        # Domain boundary
                        src_gx = gx - cx
                        src_gy = gy - cy
                        src_gz = gz - cz

                        is_inlet  = src_gx < Int32(1)
                        is_outlet = src_gx > nx_global
                        is_y_min  = src_gy < Int32(1)
                        is_y_max  = src_gy > ny_global
                        is_z_min  = src_gz < Int32(1)
                        is_z_max  = src_gz > nz_global

                        at_y_boundary = is_y_min || is_y_max
                        at_z_boundary = is_z_min || is_z_max

                        if transverse_freestream_boundary == Int32(1) && (at_y_boundary || at_z_boundary)
                            # beta=1 preserves the legacy hard farfield clamp; beta=0 gives
                            # zero-gradient carry-over.  The carry-over base is less
                            # injective than a mirror ghost for multi-speed D3Q39 acoustics.
                            beta_t = transverse_freestream_blend
                            donor = f_in[x, y, z, b_idx, k]
                            val = (1.0f0 - beta_t) * donor + beta_t * f_eq_inlet_arr[k]
                        elseif (outlet_boundary_mode == Int32(1) ||
                                (outlet_boundary_mode == Int32(0) && outlet_freestream_boundary == Int32(1))) && is_outlet
                            beta = outlet_freestream_blend
                            val = (1.0f0 - beta) * f_in[x, y, z, b_idx, k] + beta * f_eq_inlet_arr[k]
                        elseif outlet_boundary_mode == Int32(3) && is_outlet
                            donor = f_in[x, y, z, b_idx, k]
                            if x > Int32(1)
                                donor = f_in[x - Int32(1), y, z, b_idx, k]
                            else
                                # One-cell interior extrapolation across a block edge.
                                # Direction (-x,0,0) maps to neighbor-table index 13.
                                nb_xm = neighbor_table[b_idx, Int32(13)]
                                if nb_xm > Int32(0)
                                    donor = f_in[block_size, y, z, nb_xm, k]
                                end
                            end
                            beta = outlet_freestream_blend
                            val = (1.0f0 - beta) * donor + beta * f_eq_inlet_arr[k]
                        elseif is_inlet && at_y_boundary && at_z_boundary
                            # Inlet corner: subordinate the x-inlet prescription to the
                            # slip walls, mirroring the outlet-corner treatment below.
                            # Pure freestream equilibrium here resets the corner
                            # non-equilibrium every step and prints a bright corner
                            # artifact into schlieren that can seed weak reflections.
                            k_mirror_z = mirror_z_arr[k]
                            val = f_in[x, y, z, b_idx, mirror_y_arr[k_mirror_z]]
                        elseif is_inlet && at_y_boundary
                            # Inlet+y-wall edge: preserve the slip wall rather than
                            # overwriting the edge state with pure inlet equilibrium.
                            val = f_in[x, y, z, b_idx, mirror_y_arr[k]]
                        elseif is_inlet && at_z_boundary
                            # Inlet+z-wall edge: same rationale as the y-wall edge.
                            val = f_in[x, y, z, b_idx, mirror_z_arr[k]]
                        elseif is_inlet
                            # Interior inlet: impose the ramped inlet velocity, but
                            # optionally carry the local boundary density. The local
                            # mode avoids resetting missing populations to rho=1
                            # during acceleration, which otherwise pumps a global
                            # compressible mass transient into obstacle-free AMR tests.
                            rho_inlet_bc = 1.0f0
                            if inlet_density_mode == Int32(1)
                                rho_inlet_bc = rho_out[x, y, z, b_idx]
                                if !(rho_inlet_bc == rho_inlet_bc) || rho_inlet_bc < 0.01f0
                                    rho_inlet_bc = 1.0f0
                                end
                            end
                            val = rho_inlet_bc * f_eq_inlet_arr[k]
                        elseif is_outlet && at_y_boundary && at_z_boundary
                            # Outlet corner cell: subordinate outlet to the slip walls.
                            # Earlier 4-way mirror blend caused a density pile-up
                            # (+1% hotspot) at the top-right corner because averaging
                            # f_k with its transverse mirrors does not preserve
                            # mass locally — the blended state has a different ρ
                            # than either constituent. Use composite wall mirror
                            # (reflect in both transverse walls) so the corner
                            # respects the slip boundaries without mass gain.
                            k_mirror_z = mirror_z_arr[k]
                            val = f_in[x, y, z, b_idx, mirror_y_arr[k_mirror_z]]
                        elseif is_outlet && at_y_boundary
                            # Slip wall dominates at outlet+y-wall edge
                            val = f_in[x, y, z, b_idx, mirror_y_arr[k]]
                        elseif is_outlet && at_z_boundary
                            # Slip wall dominates at outlet+z-wall edge
                            val = f_in[x, y, z, b_idx, mirror_z_arr[k]]
                        elseif is_outlet
                            # Supersonic outlet: carry over the outgoing state instead of
                            # imposing the inlet equilibrium, which reflects compression waves.
                            val = f_in[x, y, z, b_idx, k]
                        elseif is_y_min && ymin_wall_bc == Int32(1)
                            val = f_in[x, y, z, b_idx, opp_arr[k]]
                        elseif at_y_boundary
                            val = f_in[x, y, z, b_idx, mirror_y_arr[k]]
                        elseif at_z_boundary
                            val = f_in[x, y, z, b_idx, mirror_z_arr[k]]
                        elseif is_level_1 == Int32(0)
                            parent_halo_links += Int32(1)
                            parent_halo_mask[k] = Int32(1)
                            parent_halo_x_neg += nb_off_x < Int32(0) ? Int32(1) : Int32(0)
                            parent_halo_x_pos += nb_off_x > Int32(0) ? Int32(1) : Int32(0)
                            parent_halo_y_neg += nb_off_y < Int32(0) ? Int32(1) : Int32(0)
                            parent_halo_y_pos += nb_off_y > Int32(0) ? Int32(1) : Int32(0)
                            parent_halo_z_neg += nb_off_z < Int32(0) ? Int32(1) : Int32(0)
                            parent_halo_z_pos += nb_off_z > Int32(0) ? Int32(1) : Int32(0)
                            if nb_off_x == Int32(0)
                                parent_halo_y_neg_pure += nb_off_y < Int32(0) ? Int32(1) : Int32(0)
                                parent_halo_y_pos_pure += nb_off_y > Int32(0) ? Int32(1) : Int32(0)
                                parent_halo_z_neg_pure += nb_off_z < Int32(0) ? Int32(1) : Int32(0)
                                parent_halo_z_pos_pure += nb_off_z > Int32(0) ? Int32(1) : Int32(0)
                            end
                            # Mirror-decomposed interpolation from parent
                            # In the AMR feather band, keep only the interpolated
                            # conserved macros. Coarse-grid Pi_neq/h content is a
                            # persistent source of comb/checkerboard frontier modes.
                            kb = opp_arr[k]
                            val = interpolate_entropic_mirror_d3q39(
                                parent_f, parent_rho, parent_vel,
                                parent_f_old, parent_rho_old, parent_vel_old,
                                parent_ptr,
                                parent_dim_x, parent_dim_y, parent_dim_z,
                                src_gx, src_gy, src_gz,
                                k, kb, block_size,
                                w_arr[k],  Float32(cx),         Float32(cy),         Float32(cz),
                                w_arr[kb], Float32(cx_arr[kb]), Float32(cy_arr[kb]), Float32(cz_arr[kb]),
                                tau_parent, tau_molecular,
                                temporal_weight,
                                use_temporal_interp,
                                use_macro_temporal_interp,
                                cs2_val,
                                cx_arr, cy_arr, cz_arr, w_arr,
                                shift_x, shift_y, shift_z,
                                Int32(0),
                                parent_temperature,
                                parent_temperature_old,
                                use_parent_pi_neq,
                                parent_pi_neq,
                                interface_entropic_h_scale,
                                T_inlet,
                                amr_prolongation_monotone_velocity_i,
                                # Parent-filled AMR halo links are directional
                                # ghost values, not a complete fine-cell state.
                                # Keep them macro-consistent but equilibrium-only
                                # so coarse stress is not injected into just the
                                # missing directions of fine-boundary cells.
                                Int32(1),
                                # Pass180: quadratic temporal interpolation through
                                # {parent_*_older, parent_*_old, parent_*_new} when
                                # use_quadratic_temporal=1 AND macro_temporal=1. The
                                # interpolate function gates internally on both.
                                parent_rho_older,
                                parent_vel_older,
                                parent_temperature_older,
                                use_quadratic_temporal
                            )
                        else
                            val = w_arr[k]
                        end
                    end
                    end
                end

                f_stored[k] = val
                rho += val
                jx += val * Float32(cx_arr[k])
                jy += val * Float32(cy_arr[k])
                jz += val * Float32(cz_arr[k])
                # Phase 4b: accumulate Σf·|c'|² (shifted frame) for Frapolli T recovery
                E_kin_shifted += val * (Float32(cx_arr[k])*Float32(cx_arr[k]) +
                                        Float32(cy_arr[k])*Float32(cy_arr[k]) +
                                        Float32(cz_arr[k])*Float32(cz_arr[k]))
            end

            # ══════════════════════════════════════════════════════════
            if false &&
               amr_halo_constrained_completion_i == Int32(1) &&
               is_level_1 == Int32(0) &&
               parent_halo_links >= Int32(4) &&
               !is_obs && !is_covered
                rho_target_cc, ux_target_cc, uy_target_cc, uz_target_cc, parent_cc_valid =
                    sample_parent_macro_for_fine_cell(
                        parent_rho, parent_vel,
                        parent_rho_old, parent_vel_old,
                        parent_ptr,
                        parent_dim_x, parent_dim_y, parent_dim_z,
                        gx, gy, gz,
                        block_size,
                        temporal_weight,
                        use_temporal_interp
                    )
                if parent_cc_valid &&
                   rho_target_cc == rho_target_cc &&
                   ux_target_cc == ux_target_cc &&
                   uy_target_cc == uy_target_cc &&
                   uz_target_cc == uz_target_cc &&
                   rho_target_cc > 0.01f0
                    rho_target_cc = max(rho_target_cc, 0.01f0)
                    lambda_parent_cc = solve_13mom_lambdas_d3q39(
                        rho_target_cc,
                        ux_target_cc - shift_x,
                        uy_target_cc - shift_y,
                        uz_target_cc - shift_z,
                        cx_arr, cy_arr, cz_arr, w_arr,
                        cs2_val, Int32(80), T_inlet,
                        shift_x, shift_y, shift_z,
                        100.0f0
                    )
                    mass_corr_parent_cc = compute_13mom_mass_correction_d3q39(
                        rho_target_cc, lambda_parent_cc,
                        cx_arr, cy_arr, cz_arr, w_arr,
                        cs2_val, shift_x, shift_y, shift_z
                    )

                    m00_cc = 0.0f0
                    m01_cc = 0.0f0
                    m02_cc = 0.0f0
                    m03_cc = 0.0f0
                    m11_cc = 0.0f0
                    m12_cc = 0.0f0
                    m13_cc = 0.0f0
                    m22_cc = 0.0f0
                    m23_cc = 0.0f0
                    m33_cc = 0.0f0
                    rho_current_subset_cc = 0.0f0
                    jx_current_subset_cc = 0.0f0
                    jy_current_subset_cc = 0.0f0
                    jz_current_subset_cc = 0.0f0
                    rho_target_subset_cc = 0.0f0
                    jx_target_subset_cc = 0.0f0
                    jy_target_subset_cc = 0.0f0
                    jz_target_subset_cc = 0.0f0
                    active_cc = Int32(0)
                    for kk in Int32(1):n_d
                        if parent_halo_mask[kk] == Int32(1)
                            wk_cc = max(Float32(w_arr[kk]), 1.0f-12)
                            cx_cc = Float32(cx_arr[kk])
                            cy_cc = Float32(cy_arr[kk])
                            cz_cc = Float32(cz_arr[kk])
                            f_current_cc = f_stored[kk]
                            f_target_cc = mass_corr_parent_cc * eval_13mom_feq_single(
                                rho_target_cc,
                                lambda_parent_cc,
                                cx_cc - shift_x,
                                cy_cc - shift_y,
                                cz_cc - shift_z,
                                wk_cc,
                                cs2_val
                            )

                            rho_current_subset_cc += f_current_cc
                            jx_current_subset_cc += f_current_cc * cx_cc
                            jy_current_subset_cc += f_current_cc * cy_cc
                            jz_current_subset_cc += f_current_cc * cz_cc
                            rho_target_subset_cc += f_target_cc
                            jx_target_subset_cc += f_target_cc * cx_cc
                            jy_target_subset_cc += f_target_cc * cy_cc
                            jz_target_subset_cc += f_target_cc * cz_cc

                            m00_cc += wk_cc
                            m01_cc += wk_cc * cx_cc
                            m02_cc += wk_cc * cy_cc
                            m03_cc += wk_cc * cz_cc
                            m11_cc += wk_cc * cx_cc * cx_cc
                            m12_cc += wk_cc * cx_cc * cy_cc
                            m13_cc += wk_cc * cx_cc * cz_cc
                            m22_cc += wk_cc * cy_cc * cy_cc
                            m23_cc += wk_cc * cy_cc * cz_cc
                            m33_cc += wk_cc * cz_cc * cz_cc
                            active_cc += Int32(1)
                        end
                    end

                    if active_cc >= Int32(4)
                        a0_cc, ax_cc, ay_cc, az_cc, ok_cc =
                            solve_shell_moment4(
                                m00_cc, m01_cc, m02_cc, m03_cc,
                                m11_cc, m12_cc, m13_cc,
                                m22_cc, m23_cc,
                                m33_cc,
                                rho_target_subset_cc - rho_current_subset_cc,
                                jx_target_subset_cc - jx_current_subset_cc,
                                jy_target_subset_cc - jy_current_subset_cc,
                                jz_target_subset_cc - jz_current_subset_cc
                            )
                        if ok_cc
                            pos_limiter_cc = 1.0f0
                            for kk in Int32(1):n_d
                                if parent_halo_mask[kk] == Int32(1)
                                    wk_cc = max(Float32(w_arr[kk]), 1.0f-12)
                                    cx_cc = Float32(cx_arr[kk])
                                    cy_cc = Float32(cy_arr[kk])
                                    cz_cc = Float32(cz_arr[kk])
                                    df_cc = wk_cc * (
                                        a0_cc +
                                        ax_cc * cx_cc +
                                        ay_cc * cy_cc +
                                        az_cc * cz_cc
                                    )
                                    if df_cc < 0.0f0
                                        pos_limiter_cc = min(
                                            pos_limiter_cc,
                                            max((f_stored[kk] - F_FLOOR) / (-df_cc), 0.0f0)
                                        )
                                    end
                                end
                            end
                            pos_limiter_cc = min(pos_limiter_cc, 1.0f0)

                            if pos_limiter_cc > 0.0f0
                                for kk in Int32(1):n_d
                                    if parent_halo_mask[kk] == Int32(1)
                                        wk_cc = max(Float32(w_arr[kk]), 1.0f-12)
                                        cx_cc = Float32(cx_arr[kk])
                                        cy_cc = Float32(cy_arr[kk])
                                        cz_cc = Float32(cz_arr[kk])
                                        df_cc = pos_limiter_cc * wk_cc * (
                                            a0_cc +
                                            ax_cc * cx_cc +
                                            ay_cc * cy_cc +
                                            az_cc * cz_cc
                                        )
                                        f_stored[kk] = max(f_stored[kk] + df_cc, F_FLOOR)
                                    end
                                end

                                rho = 0.0f0
                                jx = 0.0f0
                                jy = 0.0f0
                                jz = 0.0f0
                                E_kin_shifted = 0.0f0
                                for kk in Int32(1):n_d
                                    fval_cc = f_stored[kk]
                                    cx_cc = Float32(cx_arr[kk])
                                    cy_cc = Float32(cy_arr[kk])
                                    cz_cc = Float32(cz_arr[kk])
                                    rho += fval_cc
                                    jx += fval_cc * cx_cc
                                    jy += fval_cc * cy_cc
                                    jz += fval_cc * cz_cc
                                    E_kin_shifted += fval_cc * (
                                        cx_cc * cx_cc +
                                        cy_cc * cy_cc +
                                        cz_cc * cz_cc
                                    )
                                end
                            end
                        end
                    end
                end
            end

            # Obstacle: simple bounce-back
            # ══════════════════════════════════════════════════════════
            if is_covered
                rho_raw = rho
                rho = max(rho_raw, 0.01f0)
                if !(rho_raw == rho_raw)
                    rho = max(rho_out[x, y, z, b_idx], 0.01f0)
                end

                inv_rho = 1.0f0 / rho
                ux = jx * inv_rho
                uy = jy * inv_rho
                uz = jz * inv_rho
                if !(ux == ux) || !(uy == uy) || !(uz == uz)
                    ux = vel_in[x, y, z, b_idx, 1]
                    uy = vel_in[x, y, z, b_idx, 2]
                    uz = vel_in[x, y, z, b_idx, 3]
                end

                vel_out[x, y, z, b_idx, 1] = ux
                vel_out[x, y, z, b_idx, 2] = uy
                vel_out[x, y, z, b_idx, 3] = uz
                rho_out[x, y, z, b_idx] = rho

                if Cv_thermal > 0.0f0
                    U_dot_j = shift_x * jx + shift_y * jy + shift_z * jz
                    U_sq = shift_x*shift_x + shift_y*shift_y + shift_z*shift_z
                    E_kin_unshifted = E_kin_shifted - 2.0f0 * U_dot_j + U_sq * rho
                    kinetic_energy_out[x, y, z, b_idx] = E_kin_unshifted
                end

                for k in Int32(1):n_d
                    f_out[x, y, z, b_idx, k] = f_stored[k]
                    if store_post_collision == Int32(1)
                        f_post_collision[x, y, z, b_idx, k] = f_stored[k]
                    end
                end
            elseif is_obs
                vel_out[x, y, z, b_idx, 1] = 0.0f0
                vel_out[x, y, z, b_idx, 2] = 0.0f0
                vel_out[x, y, z, b_idx, 3] = 0.0f0
                rho_out[x, y, z, b_idx] = 1.0f0

                for k in Int32(1):n_d
                    f_coll = f_stored[opp_arr[k]]
                    f_out[x, y, z, b_idx, k] = f_coll
                    if store_post_collision == Int32(1)
                        f_post_collision[x, y, z, b_idx, k] = f_coll
                    end
                end
            else
                # ══════════════════════════════════════════════════════
                # STEP 2: Macroscopic quantities + sponge + wall model
                # ══════════════════════════════════════════════════════
                rho_raw = rho
                rho = max(rho_raw, 0.01f0)
                inv_rho = 1.0f0 / rho
                # Lab-frame velocity from shifted-lattice moments:
                # jx = Σ f·c'_x = ρ·u_lab (shifted c' gives lab-frame momentum)
                # Do NOT subtract shift here — ux_rel = ux - shift is done later
                # for the equilibrium only. Subtracting here would double-shift.
                ux = jx * inv_rho
                uy = jy * inv_rho
                uz = jz * inv_rho

                # ── NaN / unphysical density guard ──
                # Reset to freestream equilibrium ONLY for truly catastrophic states:
                # NaN or density < 0.01. Physical supersonic flows can have low density
                # from isentropic expansion (ρ_min ≈ 0.24 at Ma=1.1, 0.09 at Ma=2.5).
                # The previous threshold of 0.3 was clipping physical states and
                # causing mass-conservation violations that triggered cascading instability.
                is_nan = !(rho_raw == rho_raw) || !(ux == ux) || !(uy == uy) || !(uz == uz)
                is_unphysical = rho_raw < 0.01f0
                if is_nan || is_unphysical
                    rho = 1.0f0
                    ux  = u_inlet
                    uy  = 0.0f0
                    uz  = 0.0f0
                    inv_rho = 1.0f0
                    jx = u_inlet  # ρ*u for E_kin unshifting
                    jy = 0.0f0
                    jz = 0.0f0
                    # Phase 5: Use pre-computed numerical inlet equilibrium
                    E_kin_shifted = 0.0f0
                    for kk in Int32(1):n_d
                        f_stored[kk] = f_eq_inlet_arr[kk]
                        E_kin_shifted += f_eq_inlet_arr[kk] * (Float32(cx_arr[kk])*Float32(cx_arr[kk]) +
                                                                Float32(cy_arr[kk])*Float32(cy_arr[kk]) +
                                                                Float32(cz_arr[kk])*Float32(cz_arr[kk]))
                    end
                end

                # ── Phase 4: Read temperature for two-way coupling ──
                # When thermal_coupling=1, T_local enters equilibrium via p = ρ·cs²·T
                # When thermal_coupling=0 or T≈1, this is bit-identical to isothermal behavior
                T_local = 1.0f0
                T_feedback_max = T_inlet
                if thermal_coupling == Int32(1)
                    if Cv_thermal > 0.1f0
                        gamma_thermal = 1.0f0 + 1.0f0 / Cv_thermal
                        Ma_inlet_sq = (u_inlet * u_inlet) / max(cs2_val * T_inlet, 1.0f-6)
                        # Allow 2× the isentropic stagnation temperature as upper bound.
                        # Must match the thermal kernel's bound to avoid inconsistency.
                        T_feedback_max = max(
                            T_inlet,
                            T_inlet * (1.0f0 + 0.5f0 * (gamma_thermal - 1.0f0) * Ma_inlet_sq) * 2.0f0
                        )
                    end
                    T_center = temperature_arr[x, y, z, b_idx]
                    T_e = get_scalar_neighbor_fluid_amr(
                        temperature_arr, obstacle, x, y, z, b_idx, 1, 0, 0,
                        block_size, neighbor_table,
                        is_level_1,
                        parent_temperature, parent_temperature_old, parent_ptr,
                        parent_dim_x, parent_dim_y, parent_dim_z,
                        gx, gy, gz,
                        temporal_weight, use_temporal_interp
                    )
                    T_w = get_scalar_neighbor_fluid_amr(
                        temperature_arr, obstacle, x, y, z, b_idx, -1, 0, 0,
                        block_size, neighbor_table,
                        is_level_1,
                        parent_temperature, parent_temperature_old, parent_ptr,
                        parent_dim_x, parent_dim_y, parent_dim_z,
                        gx, gy, gz,
                        temporal_weight, use_temporal_interp
                    )
                    T_n = get_scalar_neighbor_fluid_amr(
                        temperature_arr, obstacle, x, y, z, b_idx, 0, 1, 0,
                        block_size, neighbor_table,
                        is_level_1,
                        parent_temperature, parent_temperature_old, parent_ptr,
                        parent_dim_x, parent_dim_y, parent_dim_z,
                        gx, gy, gz,
                        temporal_weight, use_temporal_interp
                    )
                    T_s = get_scalar_neighbor_fluid_amr(
                        temperature_arr, obstacle, x, y, z, b_idx, 0, -1, 0,
                        block_size, neighbor_table,
                        is_level_1,
                        parent_temperature, parent_temperature_old, parent_ptr,
                        parent_dim_x, parent_dim_y, parent_dim_z,
                        gx, gy, gz,
                        temporal_weight, use_temporal_interp
                    )
                    T_t = get_scalar_neighbor_fluid_amr(
                        temperature_arr, obstacle, x, y, z, b_idx, 0, 0, 1,
                        block_size, neighbor_table,
                        is_level_1,
                        parent_temperature, parent_temperature_old, parent_ptr,
                        parent_dim_x, parent_dim_y, parent_dim_z,
                        gx, gy, gz,
                        temporal_weight, use_temporal_interp
                    )
                    T_b = get_scalar_neighbor_fluid_amr(
                        temperature_arr, obstacle, x, y, z, b_idx, 0, 0, -1,
                        block_size, neighbor_table,
                        is_level_1,
                        parent_temperature, parent_temperature_old, parent_ptr,
                        parent_dim_x, parent_dim_y, parent_dim_z,
                        gx, gy, gz,
                        temporal_weight, use_temporal_interp
                    )
                    shifted_lattice = abs(shift_x) + abs(shift_y) + abs(shift_z) > 1.0f-6
                    T_mean6 = (T_e + T_w + T_n + T_s + T_t + T_b) * (1.0f0 / 6.0f0)
                    if shifted_lattice
                        T_local = 0.5f0 * T_center + 0.5f0 * T_mean6
                    else
                        Tmin_nb = min(min(T_e, T_w), min(T_n, min(T_s, min(T_t, T_b))))
                        Tmax_nb = max(max(T_e, T_w), max(T_n, max(T_s, max(T_t, T_b))))
                        T_center_clipped = clamp(T_center, Tmin_nb, Tmax_nb)
                        T_local = 0.25f0 * T_center_clipped + 0.75f0 * T_mean6
                    end
                    # NaN and safety guard
                    if !(T_local == T_local) || T_local < 0.1f0
                        T_local = T_inlet
                    end
                    if is_nan
                        T_local = T_inlet
                    end
                    T_local = min(T_local, T_feedback_max)
                    # Scale feedback by local Mach to suppress thermal noise during
                    # subsonic/transonic ramp. The transonic regime (Ma≈0.85-1.1) is
                    # extremely sensitive to pressure perturbations from temperature
                    # errors — even tiny T deviations create dp = ρcs²dT that seed
                    # instabilities near the sonic line. The feedback is fully disabled
                    # below Ma=1.2 (athermal through transonic) and ramps linearly
                    # from 0 to full between Ma=1.2 and Ma=1.5. This allows the
                    # entropic stabilizer to handle the transonic regime unassisted,
                    # and only enables thermal coupling once the flow is fully
                    # supersonic and the shock structure is established.
                    u_mag_sq = ux*ux + uy*uy + uz*uz
                    Ma_local_sq = u_mag_sq / max(cs2_val * T_inlet, 1.0f-6)
                    Ma_local = sqrt(Ma_local_sq)
                    # Linear ramp: 0 below Ma=1.2, 1.0 at Ma=1.5
                    feedback_scale = clamp((Ma_local - 1.2f0) / 0.3f0, 0.0f0, 1.0f0)
                    effective_relaxation = feedback_relaxation * feedback_scale
                    T_local = T_inlet + effective_relaxation * (T_local - T_inlet)
                end

                sp = sponge_arr[x, y, z, b_idx]
                if sp > 0.0f0 && sponge_xu_sagaut_i == Int32(0)
                    rho_target = 1.0f0
                    ux_target  = u_inlet

                    rho = rho * (1.0f0 - sp) + rho_target * sp
                    ux  = ux  * (1.0f0 - sp) + ux_target  * sp
                    uy  = uy  * (1.0f0 - sp)
                    uz  = uz  * (1.0f0 - sp)

                    # Phase 4: blend temperature toward freestream in sponge zone.
                    # Required for compressible stability — without this, T drifts in the
                    # sponge, feeding back through p = ρ·cs²·T and generating unbounded
                    # pressure waves. The "cold stripe" cosmetic artifact is the lesser
                    # evil vs. solver divergence.
                    if thermal_coupling == Int32(1)
                        T_local = T_local * (1.0f0 - sp) + T_inlet * sp
                    end

                    if sponge_blend_distributions == Int32(1)
                        # Blend distributions toward inlet equilibrium (freestream conditions).
                        # f_eq_inlet_arr is pre-computed by NR on CPU at (ρ=1, u=u_inlet),
                        # which is the target state the sponge should drive toward.
                        for kk in Int32(1):n_d
                            f_eq_sponge = f_eq_inlet_arr[kk]
                            f_stored[kk] = f_stored[kk] * (1.0f0 - sp) + f_eq_sponge * sp
                        end

                        # CRITICAL: Recompute macroscopic quantities and E_kin from
                        # blended distributions. Without this, E_kin (computed from
                        # pre-sponge f) is inconsistent with rho/u (blended macroscopic).
                        # The mismatch T = (E_kin_old - rho_new*u_new² + 2Σg) / (2*rho*Cv)
                        # produces severe temperature artifacts in the sponge zone.
                        rho = 0.0f0
                        jx  = 0.0f0
                        jy  = 0.0f0
                        jz  = 0.0f0
                        E_kin_shifted = 0.0f0
                        for kk in Int32(1):n_d
                            fval = f_stored[kk]
                            rho += fval
                            jx  += fval * Float32(cx_arr[kk])
                            jy  += fval * Float32(cy_arr[kk])
                            jz  += fval * Float32(cz_arr[kk])
                            E_kin_shifted += fval * (Float32(cx_arr[kk])*Float32(cx_arr[kk]) +
                                                     Float32(cy_arr[kk])*Float32(cy_arr[kk]) +
                                                     Float32(cz_arr[kk])*Float32(cz_arr[kk]))
                        end
                        rho = max(rho, 0.01f0)
                        inv_rho = 1.0f0 / rho
                        # Lab-frame velocity (no shift subtraction — same as primary)
                        ux = jx * inv_rho
                        uy = jy * inv_rho
                        uz = jz * inv_rho
                    end
                end

                # ── Wall model ──
                amr_eq_project = 0.0f0
                amr_mismatch_weight = 0.0f0
                if parent_halo_links > Int32(0)
                    # Parent-halo links are a directional subset of the cell, so
                    # they leave the recovered f with a small non-hydrodynamic
                    # mixed-grid residue. Clean it with a whole-cell projection
                    # toward the same rho/u equilibrium. That projection preserves
                    # conserved moments; the rejected pairwise h cleanup changed
                    # pair momentum and brightened the signed velocity rail.
                    halo_frac = Float32(parent_halo_links) / Float32(n_d)
                    # The visible "y" AMR-jump artifact on XZ slices is a
                    # physical z-neighbor ux jump. Treat transverse y/z pulls
                    # separately from x-facing pulls: pass125-128 showed that a
                    # soft x projection plus stronger signed y/z projection is
                    # the least invasive compromise seen in the A/B runs.
                    x_halo_count = parent_halo_x_neg + parent_halo_x_pos
                    y_halo_count_pure = parent_halo_y_neg_pure + parent_halo_y_pos_pure
                    z_halo_count_pure = parent_halo_z_neg_pure + parent_halo_z_pos_pure
                    # Diagonal D3Q39 links on an x-facing AMR frontier can also
                    # cross a y/z block face. Counting those as signed transverse
                    # halo links over-cleans the top/bottom corners of the x face
                    # and shows up as an apparent z-asymmetry. Keep the stronger
                    # transverse projection for pure y/z halo pulls only; x-corner
                    # links stay on the softer x-face path.
                    yz_halo_count = y_halo_count_pure + z_halo_count_pure
                    signed_halo_count = max(
                        abs(parent_halo_y_pos_pure - parent_halo_y_neg_pure),
                        abs(parent_halo_z_pos_pure - parent_halo_z_neg_pure)
                    )
                    x_halo_frac = Float32(x_halo_count) / Float32(n_d)
                    yz_halo_frac = Float32(yz_halo_count) / Float32(n_d)
                    signed_halo_frac = Float32(signed_halo_count) / Float32(n_d)
                    amr_x_project = min(0.10f0, 0.18f0 * x_halo_frac)
                    amr_yz_project = min(
                        0.55f0,
                        0.85f0 * yz_halo_frac + 0.40f0 * signed_halo_frac
                    )
                    if amr_halo_eq_projection_i == Int32(1)
                        amr_eq_project = max(amr_x_project, amr_yz_project)
                    end

                    if amr_halo_temporal_macro_closure_i == Int32(1)
                    # Keep conserved-macro closure at pass122 strength. The
                    # sign-resolved term is for h-mode/equilibrium cleanup; in
                    # pass123, also raising the macro closure amplified the
                    # x-face density split.
                    alpha_macro = min(0.14f0, 0.35f0 * halo_frac)

                    rho_prev_halo = max(rho_out[x, y, z, b_idx], 0.01f0)
                    ux_prev_halo = vel_in[x, y, z, b_idx, 1]
                    uy_prev_halo = vel_in[x, y, z, b_idx, 2]
                    uz_prev_halo = vel_in[x, y, z, b_idx, 3]

                    drho_halo = rho_prev_halo - rho
                    drho_cap = max(1.0f-5, 3.5f-4 * max(rho, 0.01f0))
                    rho = max(rho + alpha_macro * clamp(drho_halo, -drho_cap, drho_cap), 0.01f0)
                    inv_rho = 1.0f0 / rho

                    dux_halo = ux_prev_halo - ux
                    duy_halo = uy_prev_halo - uy
                    duz_halo = uz_prev_halo - uz
                    du_mag_halo = sqrt(dux_halo * dux_halo +
                                       duy_halo * duy_halo +
                                       duz_halo * duz_halo)
                    u_ref_halo = max(
                        max(
                            sqrt(ux * ux + uy * uy + uz * uz),
                            sqrt(ux_prev_halo * ux_prev_halo +
                                 uy_prev_halo * uy_prev_halo +
                                 uz_prev_halo * uz_prev_halo)
                        ),
                        0.1f0
                    )
                    du_cap_halo = max(1.0f-4, 2.0f-3 * u_ref_halo)
                    du_limiter_halo = du_mag_halo > du_cap_halo ?
                        du_cap_halo / max(du_mag_halo, 1.0f-12) : 1.0f0
                    ux += alpha_macro * du_limiter_halo * dux_halo
                    uy += alpha_macro * du_limiter_halo * duy_halo
                    uz += alpha_macro * du_limiter_halo * duz_halo

                    jx = rho * ux
                    jy = rho * uy
                    jz = rho * uz
                    end
                end

                if amr_halo_fullcell_recompose_i == Int32(1) &&
                   parent_halo_links > Int32(0) &&
                   is_level_1 == Int32(0)
                    rho_parent_fc, ux_parent_fc, uy_parent_fc, uz_parent_fc, parent_fc_valid =
                        sample_parent_macro_for_fine_cell(
                            parent_rho, parent_vel,
                            parent_rho_old, parent_vel_old,
                            parent_ptr,
                            parent_dim_x, parent_dim_y, parent_dim_z,
                            gx, gy, gz,
                            block_size,
                            temporal_weight,
                            use_temporal_interp
                        )
                    if parent_fc_valid
                        macro_alpha_fc = clamp(amr_halo_fullcell_macro_alpha, 0.0f0, 1.0f0)
                        pop_alpha_fc = clamp(amr_halo_fullcell_pop_alpha, 0.0f0, 0.95f0)

                        rho = max((1.0f0 - macro_alpha_fc) * rho + macro_alpha_fc * rho_parent_fc, 0.01f0)
                        ux = (1.0f0 - macro_alpha_fc) * ux + macro_alpha_fc * ux_parent_fc
                        uy = (1.0f0 - macro_alpha_fc) * uy + macro_alpha_fc * uy_parent_fc
                        uz = (1.0f0 - macro_alpha_fc) * uz + macro_alpha_fc * uz_parent_fc
                        inv_rho = 1.0f0 / rho
                        jx = rho * ux
                        jy = rho * uy
                        jz = rho * uz

                        # Reuse the existing whole-population projection below.
                        # The important distinction from the old partial cleanup is
                        # that the equilibrium is built from one coherent parent
                        # macro state, not from the mixed fine/parent streamed sum.
                        if amr_halo_eq_projection_i == Int32(1)
                            amr_eq_project = max(amr_eq_project, pop_alpha_fc)
                        end
                    end
                end

                if feather_active_i == Int32(1) || amr_regularization_active_i == Int32(1)
                    fw_u = feather_weight_in[x, y, z, b_idx]
                    if fw_u > 0.0f0
                        wall_dist_local = wall_dist_arr[x, y, z, b_idx]
                        far_from_wall = wall_dist_local > 6.0f0
                        wall_scale = far_from_wall ? 1.0f0 : 0.50f0
                        # Do not force fine-side macros toward parent values just
                        # because the cell is in the AMR feather band. That
                        # geometry-conditioned pull turns the refinement box into
                        # a body force and prints vorticity/schlieren rectangles.
                        # We still measure the parent/fine mismatch below so any
                        # optional dissipation can react to an actual mismatch,
                        # but the conservative distribution transfer remains the
                        # only source of macro coupling.

                        if is_level_1 == Int32(0)
                            rho_parent, ux_parent, uy_parent, uz_parent, parent_valid =
                                sample_parent_macro_for_fine_cell(
                                    parent_rho, parent_vel,
                                    parent_rho_old, parent_vel_old,
                                    parent_ptr,
                                    parent_dim_x, parent_dim_y, parent_dim_z,
                                    gx, gy, gz,
                                    block_size,
                                    temporal_weight,
                                    use_temporal_interp
                                )
                            if parent_valid
                                drho_parent = rho_parent - rho

                                du_parent_x = ux_parent - ux
                                du_parent_y = uy_parent - uy
                                du_parent_z = uz_parent - uz
                                du_parent_mag = sqrt(
                                    du_parent_x * du_parent_x +
                                    du_parent_y * du_parent_y +
                                    du_parent_z * du_parent_z
                                )
                                u_parent_ref = max(
                                    max(
                                        sqrt(ux * ux + uy * uy + uz * uz),
                                        sqrt(ux_parent * ux_parent + uy_parent * uy_parent + uz_parent * uz_parent)
                                    ),
                                    0.1f0
                                )
                                drho_rel_parent = abs(drho_parent) / max(rho, 0.01f0)
                                du_rel_parent = du_parent_mag / u_parent_ref
                                amr_mismatch_weight = max(
                                    amr_mismatch_weight,
                                    wall_scale * clamp(max(90.0f0 * drho_rel_parent, 18.0f0 * du_rel_parent), 0.0f0, 1.0f0)
                                )
                            end
                        end
                        jx = rho * ux
                        jy = rho * uy
                        jz = rho * uz
                    end
                end

                Fx_wall = 0.0f0
                Fy_wall = 0.0f0
                Fz_wall = 0.0f0

                if wall_model_active == Int32(1)
                    dist_wall = wall_dist_arr[x, y, z, b_idx]
                    if dist_wall > 0.0f0 && dist_wall < wall_model_max_distance
                        u_mag  = sqrt(ux*ux + uy*uy + uz*uz)
                        nu_visc = (tau_molecular - 0.5f0) * cs2_val  # nu = (tau - 0.5) * cs²

                        if u_mag > 1.0f-6 && nu_visc > 1.0f-10
                            u_tau = u_mag * (nu_visc / (dist_wall * u_mag + 1.0f-10))^(1.0f0/7.0f0) * (2.0f0 * 8.3f0)^(-1.0f0/7.0f0)
                            u_tau = max(u_tau, 1.0f-6)

                            y_p = u_tau * dist_wall / nu_visc
                            if y_p > 11.81f0
                                u_plus_law = (1.0f0 / KAPPA) * log(y_p) + 5.2f0
                                if u_plus_law > 0.1f0
                                    u_tau = u_tau * ((u_mag / u_tau) / u_plus_law)
                                    u_tau = max(u_tau, 1.0f-6)
                                end
                            end

                            tau_wall = rho * u_tau * u_tau
                            tau_res  = rho * nu_visc * (u_mag / dist_wall)

                            if tau_wall > tau_res
                                force_mag = (tau_wall - tau_res) / dist_wall
                                # Bound the wall-model half-kick. At high Re the
                                # algebraic equilibrium wall model can otherwise
                                # inject an O(1) velocity change in one lattice
                                # step on cut cells with very small wall distance,
                                # which overwhelms Bouzidi and the AMR shell.
                                cap_du = min(0.02f0, 0.12f0 * u_mag)
                                force_mag = min(force_mag, 2.0f0 * rho * cap_du)
                                Fx_wall = -force_mag * ux / u_mag
                                Fy_wall = -force_mag * uy / u_mag
                                Fz_wall = -force_mag * uz / u_mag
                            end
                        end
                    end
                end

                ux_eq = ux + 0.5f0 * Fx_wall * inv_rho
                uy_eq = uy + 0.5f0 * Fy_wall * inv_rho
                uz_eq = uz + 0.5f0 * Fz_wall * inv_rho

                # Shifted lattice: relative velocity for equilibrium (u_rel = u - U)
                # When shift=0, these equal ux_eq, uy_eq, uz_eq (no change).
                ux_rel = ux_eq - shift_x
                uy_rel = uy_eq - shift_y
                uz_rel = uz_eq - shift_z

                vel_out[x, y, z, b_idx, 1] = ux
                vel_out[x, y, z, b_idx, 2] = uy
                vel_out[x, y, z, b_idx, 3] = uz
                rho_out[x, y, z, b_idx] = rho

                # ── Phase 4b: Unshift E_kin and store for Frapolli T recovery ──
                # E_kin_unshifted = Σf·|c_unshifted|² = Σf·|c'-U|²
                #   = Σf·|c'|² - 2U·Σ(f·c') + |U|²·Σf
                #   = E_kin_shifted - 2U·j_shifted + |U|²·ρ
                # where j_shifted = (jx,jy,jz) = ρ·u_lab (in shifted frame moment)
                if Cv_thermal > 0.0f0
                    U_dot_j = shift_x * jx + shift_y * jy + shift_z * jz
                    U_sq = shift_x*shift_x + shift_y*shift_y + shift_z*shift_z
                    E_kin_unshifted = E_kin_shifted - 2.0f0 * U_dot_j + U_sq * rho
                    kinetic_energy_out[x, y, z, b_idx] = E_kin_unshifted
                end

                # ══════════════════════════════════════════════════════
                # STEP 3a: Compute f_eq EARLY (Phase 1.1 paper-quality)
                # ══════════════════════════════════════════════════════
                # Latt 2020 Knudsen-adaptive τ needs ε = ‖f − f_eq‖ / ‖f_eq‖ as
                # its input — that requires f_eq available BEFORE τ_eff. We
                # compute it here so the nu_eddy block below can use the real
                # Latt ε, and the later collision STEP 5 onward re-uses this
                # same f_eq (no duplication). This replaces the old Π_neq-based
                # Knudsen-τ proxy with the canonical Latt formulation.
                #
                # Implementation is identical to the later "STEP 4" — the 13-moment
                # Newton-Raphson run once per cell per timestep, amortised across
                # positivity clamp, Knudsen-τ, mirror decomposition, and collision.
                lambda_eq = solve_13mom_lambdas_d3q39(
                    rho, ux_rel, uy_rel, uz_rel,
                    cx_arr, cy_arr, cz_arr, w_arr,
                    cs2_val, Int32(200), T_local,
                    shift_x, shift_y, shift_z
                )
                mass_corr_eq = compute_13mom_mass_correction_d3q39(
                    rho, lambda_eq,
                    cx_arr, cy_arr, cz_arr, w_arr,
                    cs2_val, shift_x, shift_y, shift_z
                )
                f_eq = MVector{39, Float32}(undef)
                for k in Int32(1):n_d
                    cx_eq = Float32(cx_arr[k]) - shift_x
                    cy_eq = Float32(cy_arr[k]) - shift_y
                    cz_eq = Float32(cz_arr[k]) - shift_z
                    f_eq[k] = mass_corr_eq * eval_13mom_feq_single(
                        rho, lambda_eq, cx_eq, cy_eq, cz_eq, w_arr[k], cs2_val
                    )
                end

                if amr_halo_constrained_completion_i == Int32(1) &&
                   parent_halo_links > Int32(0) &&
                   is_level_1 == Int32(0) &&
                   !is_obs && !is_covered
                    # Regularized AMR boundary closure. A fine boundary cell is
                    # assembled from local fine streams plus parent-supplied
                    # ghost links; leaving that mixed population untouched keeps
                    # high-order kinetic content that has no single-grid
                    # Chapman-Enskog interpretation. Reconstruct the whole cell
                    # from the coherent conserved state plus the projected
                    # second-order non-equilibrium stress. This is the LBM AMR
                    # analogue of moment-consistent prolongation/restriction:
                    # mass and momentum are preserved, stress is retained, and
                    # non-hydrodynamic grid-parity modes are removed at the
                    # place where they enter the refined level.
                    rho_target_amr = rho
                    jx_target_amr = jx
                    jy_target_amr = jy
                    jz_target_amr = jz

                    pxx_amr = 0.0f0
                    pyy_amr = 0.0f0
                    pzz_amr = 0.0f0
                    pxy_amr = 0.0f0
                    pxz_amr = 0.0f0
                    pyz_amr = 0.0f0

                    # Use the local post-streaming non-equilibrium tensor as
                    # the hydrodynamic stress carrier. A finite-difference HRR
                    # stress at a coarse/fine cell samples a composite stencil
                    # with mixed phase and resolution; in the AMR-only uniform
                    # flow case that aliases the transfer error into vertical
                    # bands. The regularized LBM transfer used by Palabos/OpenLB
                    # style coupling is moment-space: keep rho and rho*u exactly,
                    # project the measured second moment, discard higher kinetic
                    # content.
                    for kk in Int32(1):n_d
                        df_amr = f_stored[kk] - f_eq[kk]
                        cxr = Float32(cx_arr[kk]) - shift_x
                        cyr = Float32(cy_arr[kk]) - shift_y
                        czr = Float32(cz_arr[kk]) - shift_z
                        pxx_amr += cxr * cxr * df_amr
                        pyy_amr += cyr * cyr * df_amr
                        pzz_amr += czr * czr * df_amr
                        pxy_amr += cxr * cyr * df_amr
                        pxz_amr += cxr * czr * df_amr
                        pyz_amr += cyr * czr * df_amr
                    end

                    stress_theta_amr = 1.0f0
                    for kk in Int32(1):n_d
                        cxr = Float32(cx_arr[kk]) - shift_x
                        cyr = Float32(cy_arr[kk]) - shift_y
                        czr = Float32(cz_arr[kk]) - shift_z
                        s_amr = project_pi_neq_stress_mode(
                            Float32(w_arr[kk]),
                            cxr, cyr, czr,
                            cs2_val,
                            pxx_amr, pyy_amr, pzz_amr,
                            pxy_amr, pxz_amr, pyz_amr
                        )
                        if f_eq[kk] + s_amr < F_FLOOR
                            stress_theta_amr = min(
                                stress_theta_amr,
                                max((f_eq[kk] - F_FLOOR) / max(-s_amr, 1.0f-20), 0.0f0)
                            )
                        end
                    end
                    stress_theta_amr = clamp(stress_theta_amr, 0.0f0, 1.0f0)

                    for kk in Int32(1):n_d
                        cxr = Float32(cx_arr[kk]) - shift_x
                        cyr = Float32(cy_arr[kk]) - shift_y
                        czr = Float32(cz_arr[kk]) - shift_z
                        s_amr = project_pi_neq_stress_mode(
                            Float32(w_arr[kk]),
                            cxr, cyr, czr,
                            cs2_val,
                            pxx_amr, pyy_amr, pzz_amr,
                            pxy_amr, pxz_amr, pyz_amr
                        )
                        f_stored[kk] = max(f_eq[kk] + stress_theta_amr * s_amr, F_FLOOR)
                    end

                    # The stress projection has zero zeroth and first moments on
                    # the lattice quadrature. A single scalar positivity limiter
                    # therefore keeps the reconstructed cell conservative without
                    # an additional affine correction sweep.
                    rho = rho_target_amr
                    jx = jx_target_amr
                    jy = jy_target_amr
                    jz = jz_target_amr
                    inv_rho = 1.0f0 / max(rho, 0.01f0)
                    ux = jx * inv_rho
                    uy = jy * inv_rho
                    uz = jz * inv_rho
                    E_kin_shifted = 0.0f0
                    for kk in Int32(1):n_d
                        cxx = Float32(cx_arr[kk])
                        cyy = Float32(cy_arr[kk])
                        czz = Float32(cz_arr[kk])
                        E_kin_shifted += f_stored[kk] * (cxx*cxx + cyy*cyy + czz*czz)
                    end
                end

                if amr_eq_project > 0.0f0
                    keep_f = 1.0f0 - clamp(amr_eq_project, 0.0f0, 0.95f0)
                    proj_f = 1.0f0 - keep_f

                    rho_proj = 0.0f0
                    jx_proj = 0.0f0
                    jy_proj = 0.0f0
                    jz_proj = 0.0f0
                    E_kin_shifted_proj = 0.0f0

                    for kk in Int32(1):n_d
                        f_blend = keep_f * f_stored[kk] + proj_f * f_eq[kk]
                        f_stored[kk] = max(f_blend, F_FLOOR)

                        cxx = Float32(cx_arr[kk])
                        cyy = Float32(cy_arr[kk])
                        czz = Float32(cz_arr[kk])

                        rho_proj += f_stored[kk]
                        jx_proj += f_stored[kk] * cxx
                        jy_proj += f_stored[kk] * cyy
                        jz_proj += f_stored[kk] * czz
                        E_kin_shifted_proj += f_stored[kk] * (cxx*cxx + cyy*cyy + czz*czz)
                    end

                    rho_proj = 0.0f0
                    jx_proj = 0.0f0
                    jy_proj = 0.0f0
                    jz_proj = 0.0f0
                    E_kin_shifted_proj = 0.0f0
                    for kk in Int32(1):n_d
                        cxx = Float32(cx_arr[kk])
                        cyy = Float32(cy_arr[kk])
                        czz = Float32(cz_arr[kk])
                        rho_proj += f_stored[kk]
                        jx_proj += f_stored[kk] * cxx
                        jy_proj += f_stored[kk] * cyy
                        jz_proj += f_stored[kk] * czz
                        E_kin_shifted_proj += f_stored[kk] * (cxx*cxx + cyy*cyy + czz*czz)
                    end

                    rho = max(rho_proj, 0.01f0)
                    inv_rho = 1.0f0 / rho
                    jx = jx_proj
                    jy = jy_proj
                    jz = jz_proj
                    ux = jx * inv_rho
                    uy = jy * inv_rho
                    uz = jz * inv_rho
                    E_kin_shifted = E_kin_shifted_proj

                    ux_eq = ux + 0.5f0 * Fx_wall * inv_rho
                    uy_eq = uy + 0.5f0 * Fy_wall * inv_rho
                    uz_eq = uz + 0.5f0 * Fz_wall * inv_rho
                    ux_rel = ux_eq - shift_x
                    uy_rel = uy_eq - shift_y
                    uz_rel = uz_eq - shift_z

                    lambda_eq = solve_13mom_lambdas_d3q39(
                        rho, ux_rel, uy_rel, uz_rel,
                        cx_arr, cy_arr, cz_arr, w_arr,
                        cs2_val, Int32(200), T_local,
                        shift_x, shift_y, shift_z
                    )
                    mass_corr_eq = compute_13mom_mass_correction_d3q39(
                        rho, lambda_eq,
                        cx_arr, cy_arr, cz_arr, w_arr,
                        cs2_val, shift_x, shift_y, shift_z
                    )
                    for kk in Int32(1):n_d
                        cx_eq = Float32(cx_arr[kk]) - shift_x
                        cy_eq = Float32(cy_arr[kk]) - shift_y
                        cz_eq = Float32(cz_arr[kk]) - shift_z
                        f_eq[kk] = mass_corr_eq * eval_13mom_feq_single(
                            rho, lambda_eq, cx_eq, cy_eq, cz_eq, w_arr[kk], cs2_val
                        )
                    end

                    vel_out[x, y, z, b_idx, 1] = ux
                    vel_out[x, y, z, b_idx, 2] = uy
                    vel_out[x, y, z, b_idx, 3] = uz
                    rho_out[x, y, z, b_idx] = rho

                    if Cv_thermal > 0.0f0
                        U_dot_j = shift_x * jx + shift_y * jy + shift_z * jz
                        U_sq = shift_x*shift_x + shift_y*shift_y + shift_z*shift_z
                        kinetic_energy_out[x, y, z, b_idx] =
                            E_kin_shifted - 2.0f0 * U_dot_j + U_sq * rho
                    end
                end

                # STEP 3: WALE SGS → effective relaxation rate β
                # ══════════════════════════════════════════════════════
                g11, g12, g13, g21, g22, g23, g31, g32, g33 = compute_velocity_gradients_amr_fluid(
                    vel_in, obstacle, x, y, z, b_idx, block_size, neighbor_table,
                    is_level_1, parent_vel, parent_vel_old, parent_ptr,
                    parent_dim_x, parent_dim_y, parent_dim_z,
                    gx, gy, gz, temporal_weight, use_temporal_interp
                )

                gsq11 = g11*g11 + g12*g21 + g13*g31
                gsq12 = g11*g12 + g12*g22 + g13*g32
                gsq13 = g11*g13 + g12*g23 + g13*g33
                gsq21 = g21*g11 + g22*g21 + g23*g31
                gsq22 = g21*g12 + g22*g22 + g23*g32
                gsq23 = g21*g13 + g22*g23 + g23*g33
                gsq31 = g31*g11 + g32*g21 + g33*g31
                gsq32 = g31*g12 + g32*g22 + g33*g32
                gsq33 = g31*g13 + g32*g23 + g33*g33

                tr_gsq  = gsq11 + gsq22 + gsq33
                tr_term = tr_gsq / 3.0f0

                Sd11 = gsq11 - tr_term
                Sd22 = gsq22 - tr_term
                Sd33 = gsq33 - tr_term
                Sd12 = 0.5f0 * (gsq12 + gsq21)
                Sd13 = 0.5f0 * (gsq13 + gsq31)
                Sd23 = 0.5f0 * (gsq23 + gsq32)

                S12 = 0.5f0 * (g12 + g21)
                S13 = 0.5f0 * (g13 + g31)
                S23 = 0.5f0 * (g23 + g32)

                OP1 = Sd11*Sd11 + Sd22*Sd22 + Sd33*Sd33 + 2.0f0*(Sd12*Sd12 + Sd13*Sd13 + Sd23*Sd23)
                OP2 = g11*g11 + g22*g22 + g33*g33 + 2.0f0*(S12*S12 + S13*S13 + S23*S23)

                # Keep additive AMR stabilizers level-consistent in lattice units.
                # A constant lattice ν on fine levels imprints visible plateaus when
                # the interface band is wide, so scale the viscous feather with the
                # same level factor as the background/floor terms. AMR-specific
                # high-order cleanup is handled below through h-mode damping.
                nu_sgs_background_local = nu_sgs_background * amr_sgs_scale
                nu_sgs_floor_local = nu_sgs_floor * amr_sgs_scale
                feather_nu_max_local = feather_nu_max * amr_sgs_scale

                nu_eddy = 0.0f0
                if OP1 > 1.0f-12
                    OP1_32 = OP1 * sqrt(OP1)
                    OP2_52 = OP2 * OP2 * sqrt(max(OP2, 1.0f-12))
                    denom = OP2_52 + OP1 * sqrt(sqrt(max(OP1, 1.0f-12)))
                    if denom > 1.0f-12
                        nu_eddy = (c_wale * c_wale) * OP1_32 / denom
                    end
                end

                # Phase B: variable ν_sgs from local Π_neq (per-cell adaptive dissipation).
                # When enabled, reads Π_neq^post from pi_neq_in (populated by refresh_pi_neq!
                # after PREVIOUS timestep), applies τ-correction, and computes Smagorinsky-like
                # proxy ν_cell = C_π·|Π_neq^pre|/(ρ·cs²).  Takes max against WALE and floor.
                if variable_nu_sgs_i == Int32(1)
                    pxx_pn = pi_neq_in[x, y, z, b_idx, 1]
                    pyy_pn = pi_neq_in[x, y, z, b_idx, 2]
                    pzz_pn = pi_neq_in[x, y, z, b_idx, 3]
                    pxy_pn = pi_neq_in[x, y, z, b_idx, 4]
                    pxz_pn = pi_neq_in[x, y, z, b_idx, 5]
                    pyz_pn = pi_neq_in[x, y, z, b_idx, 6]
                    pi_mag_post = sqrt(pxx_pn*pxx_pn + pyy_pn*pyy_pn + pzz_pn*pzz_pn +
                                       2.0f0*(pxy_pn*pxy_pn + pxz_pn*pxz_pn + pyz_pn*pyz_pn))
                    # τ-correction for post→pre: |Π^pre| = |τ/(τ−1)|·|Π^post|
                    denom_tau = tau_molecular - 1.0f0
                    tau_corr = (abs(denom_tau) < 1.0f-3) ? 1.0f0 : (tau_molecular / denom_tau)
                    pi_mag_pre = abs(tau_corr) * pi_mag_post
                    # Guard ρ against uninitialized values
                    rho_cell = rho_out[x, y, z, b_idx]
                    if !isfinite(rho_cell) || rho_cell < 0.01f0
                        rho_cell = 1.0f0
                    end
                    nu_sgs_stress = c_pi_stress * pi_mag_pre / (rho_cell * cs2_val + 1.0f-10)
                    # Safety clamp: cap adaptive ν_sgs at a physical maximum (prevents runaway)
                    nu_sgs_stress = min(nu_sgs_stress, 0.1f0)
                    nu_eddy = max(nu_eddy, nu_sgs_stress, nu_sgs_floor_local)
                else
                    nu_eddy = max(nu_eddy, nu_sgs_background_local)
                end

                # ── Knudsen-adaptive τ — Latt, Coreixas, Beny, Parmigiani 2020 Eq. 2.28 ──
                # FULL (not proxy) form using the population-level Knudsen number:
                #     ε = Σ_k |f_k − f_eq_k| / Σ_k |f_eq_k|      (L1 relative residual)
                # Captures all 39-direction non-equilibrium, not just the 2nd moment —
                # this is what Latt 2020 actually publishes. f_eq is already computed
                # above (STEP 3a). α(ε) piecewise-constant table: smooth flow (ε<0.01)
                # gets α=1 (no extra dissipation); boundary-layer / shock regions
                # (ε≥1) get α=1/τ, capping τ_eff at 1 (max stability margin). The
                # dissipation increment is layered via max() with existing WALE +
                # variable_nu_sgs so the user can validate Knudsen-alone by disabling
                # those independently.
                if knudsen_adaptive_i == Int32(1)
                    sum_df  = 0.0f0
                    sum_feq = 0.0f0
                    for k in Int32(1):n_d
                        sum_df  += abs(f_stored[k] - f_eq[k])
                        sum_feq += abs(f_eq[k])
                    end
                    eps_kn = sum_feq > 1.0f-10 ? sum_df / sum_feq : 0.0f0
                    alpha_kn = eps_kn < 0.01f0 ? 1.0f0 :
                               eps_kn < 0.1f0  ? 1.05f0 :
                               eps_kn < 1.0f0  ? 1.35f0 :
                                                 (tau_molecular > 1.0f-3 ? 1.0f0 / tau_molecular : 2.0f0)
                    if alpha_kn > 1.0f0
                        # Δτ = (α−1)·τ → Δν = Δτ·cs² (layered via max with existing stack)
                        nu_knudsen = (alpha_kn - 1.0f0) * tau_molecular * cs2_val
                        nu_eddy = max(nu_eddy, nu_knudsen)
                    end
                end

                # ── AMR feather-band extra dissipation ────────────────
                # Adds fw·feather_nu_max to ν_eddy in the N-cell-thick band
                # adjacent to any inactive-block face of this fine level.
                # Damps the O(1e-4) density seam that the prolongation-
                # streaming mix injects at the halo, preventing it from
                # propagating inward into the flow region of interest.
                # Layered via max() so it never reduces dissipation when
                # WALE / variable_ν_sgs / Knudsen-τ are already larger.
                if feather_active_i == Int32(1)
                    fw = feather_weight_in[x, y, z, b_idx]
                    if fw > 0.0f0
                        fw_eff = fw * amr_mismatch_weight
                        if fw_eff > 0.0f0
                            nu_eddy = max(nu_eddy, fw_eff * feather_nu_max_local)
                        end
                    end
                end

                # tau = nu / cs² + 0.5  (generalized for cs² = 2/3)
                nu_mol  = (tau_molecular - 0.5f0) * cs2_val
                nu_eff  = nu_mol + nu_eddy
                tau_eff = 0.5f0 + nu_eff / cs2_val
                omega   = 1.0f0 / max(tau_eff, 0.500001f0)
                beta = 0.5f0 * omega

                # ══════════════════════════════════════════════════════
                # STEP 4: f_eq already computed in STEP 3a above (moved up for
                # the Knudsen-τ refactor). `lambda_eq`, `mass_corr_eq`, `f_eq`
                # are in scope and reused through the rest of the collision.
                # ══════════════════════════════════════════════════════

                # ══════════════════════════════════════════════════════
                # STEP 4b: Clamp f_stored for positivity before entropy
                # ══════════════════════════════════════════════════════
                any_negative = false
                for k in Int32(1):n_d
                    if f_stored[k] < F_FLOOR
                        any_negative = true
                    end
                end
                if any_negative
                    worst_ratio = 1.0f0
                    for k in Int32(1):n_d
                        fneq_k = f_stored[k] - f_eq[k]
                        if fneq_k < 0.0f0 && f_eq[k] > F_FLOOR
                            alpha_k = (f_eq[k] - F_FLOOR) / (-fneq_k + F_FLOOR)
                            worst_ratio = min(worst_ratio, alpha_k)
                        end
                    end
                    worst_ratio = clamp(worst_ratio, 0.0f0, 1.0f0)
                    for k in Int32(1):n_d
                        f_stored[k] = f_eq[k] + worst_ratio * (f_stored[k] - f_eq[k])
                        f_stored[k] = max(f_stored[k], F_FLOOR)
                    end
                end

                # ══════════════════════════════════════════════════════
                # STEP 5: Mirror decomposition  Δf = s + h
                # ══════════════════════════════════════════════════════
                s_arr = MVector{39, Float32}(undef)
                h_arr = MVector{39, Float32}(undef)
                for k in Int32(1):n_d
                    df_k  = f_stored[k] - f_eq[k]
                    df_kb = f_stored[opp_arr[k]] - f_eq[opp_arr[k]]
                    s_arr[k] = 0.5f0 * (df_k + df_kb)
                    h_arr[k] = 0.5f0 * (df_k - df_kb)
                end

                # ══════════════════════════════════════════════════════
                # STEP 5b: HRR-style hybridization of the stress mode
                # ══════════════════════════════════════════════════════
                # Per Coreixas 2017 (PRE 96, 033306), Jacob-Malaspinas-Sagaut 2018
                # (J. Turbulence 19), Astoul 2020 (JCP 418), Schukmann 2025 (Fluids
                # 10, 31): the projection-based 2nd-order non-equilibrium coefficient
                # contains aliased non-hydrodynamic content that AMR interfaces
                # amplify, emitting spurious acoustic waves.
                #
                # The HRR cure blends a_1^(2),PR (projection from f_neq, current path)
                # with a_1^(2),FD (finite-difference Chapman-Enskog continuum stress):
                #     a_1^(2)_αβ = σ·a_1^(2),PR_αβ + (1-σ)·a_1^(2),FD_αβ
                # where a_1^(2),FD_αβ = -ρ·c_s²·(2τ-1)·S_αβ and S = (∇u + ∇uᵀ)/2.
                # The strain rate tensor uses the velocity gradients g_αβ already
                # computed above for WALE (line 1027-1032) — zero extra memory traffic.
                #
                # σ=1 → pure projection (legacy entropic). σ=0.98 → recommended for
                # transonic per Schukmann 2025 §3.1. σ=0.999 → low-Re per DAGA 2024.
                if hrr_hybrid_active == Int32(1) && hrr_sigma < 0.999f0
                    # Strain rate from already-computed velocity gradients
                    Sxx_hrr = g11
                    Syy_hrr = g22
                    Szz_hrr = g33
                    # S12, S13, S23 already computed at lines 1063-1065 (above)
                    Sxy_hrr = S12
                    Sxz_hrr = S13
                    Syz_hrr = S23

                    # FD-based stress moment via Chapman-Enskog: Π^FD = -ρ·c_s²·(2τ-1)·S
                    # tau_eff is in scope from STEP 3 (after WALE/Knudsen/SGS adjustments)
                    tau_minus_half = max(tau_eff - 0.5f0, 0.0f0)
                    coeff_pi_fd = -2.0f0 * rho * cs2_val * tau_minus_half
                    pi_xx_fd = coeff_pi_fd * Sxx_hrr
                    pi_yy_fd = coeff_pi_fd * Syy_hrr
                    pi_zz_fd = coeff_pi_fd * Szz_hrr
                    pi_xy_fd = coeff_pi_fd * Sxy_hrr
                    pi_xz_fd = coeff_pi_fd * Sxz_hrr
                    pi_yz_fd = coeff_pi_fd * Syz_hrr

                    # Project Π^FD onto each direction's 2nd-order Hermite tensor
                    # to produce the FD-based stress mode s_FD_k. The result is
                    # symmetric in k ↔ k̄ by construction (Q_αβ is even in c_k),
                    # so it lives entirely in the s subspace and does not pollute h.
                    inv_2cs4 = 0.5f0 / (cs2_val * cs2_val)
                    one_minus_sigma = 1.0f0 - hrr_sigma
                    @inbounds for k in Int32(1):n_d
                        cxk = Float32(cx_arr[k]) - shift_x
                        cyk = Float32(cy_arr[k]) - shift_y
                        czk = Float32(cz_arr[k]) - shift_z
                        wk  = Float32(w_arr[k])
                        Qxx = cxk * cxk - cs2_val
                        Qyy = cyk * cyk - cs2_val
                        Qzz = czk * czk - cs2_val
                        Qxy = cxk * cyk
                        Qxz = cxk * czk
                        Qyz = cyk * czk
                        contraction = Qxx * pi_xx_fd + Qyy * pi_yy_fd + Qzz * pi_zz_fd +
                                      2.0f0 * (Qxy * pi_xy_fd + Qxz * pi_xz_fd + Qyz * pi_yz_fd)
                        s_fd_k = wk * contraction * inv_2cs4
                        s_arr[k] = hrr_sigma * s_arr[k] + one_minus_sigma * s_fd_k
                    end
                end

                # ── Sigma regularization: damp higher-order h-component ──
                # _lambda_param is reused as sigma ∈ [0,1]:
                #   sigma=0 → pure KBC (no damping, standard entropic)
                #   sigma=1 → full regularization (discard h, only stress remains)
                # Applied before α solver so entropy is computed on dampened h.
                # This selectively removes spurious high-frequency content from
                # polynomial equilibrium errors at supersonic speeds without
                # destroying the stress tensor (which sets viscosity correctly).
                # Phase B4: adaptive sigma (h-damping) from local |Π_neq|.
                # Smooth regions (small |Π_neq|): sigma → sigma_max (kills checkerboard)
                # Physics regions (shocks, BL): sigma → sigma_min (preserves structure)
                sigma = _lambda_param
                if variable_sigma_i == Int32(1)
                    # Read Π_neq^post already loaded by variable_nu_sgs path (or re-read)
                    pxx_sg = pi_neq_in[x, y, z, b_idx, 1]
                    pyy_sg = pi_neq_in[x, y, z, b_idx, 2]
                    pzz_sg = pi_neq_in[x, y, z, b_idx, 3]
                    pxy_sg = pi_neq_in[x, y, z, b_idx, 4]
                    pxz_sg = pi_neq_in[x, y, z, b_idx, 5]
                    pyz_sg = pi_neq_in[x, y, z, b_idx, 6]
                    pi_mag_post_sg = sqrt(pxx_sg*pxx_sg + pyy_sg*pyy_sg + pzz_sg*pzz_sg +
                                          2.0f0*(pxy_sg*pxy_sg + pxz_sg*pxz_sg + pyz_sg*pyz_sg))
                    # τ-correction to pre-collision magnitude
                    denom_tau_sg = tau_molecular - 1.0f0
                    tau_corr_sg = (abs(denom_tau_sg) < 1.0f-3) ? 1.0f0 : (tau_molecular / denom_tau_sg)
                    pi_mag_pre_sg = abs(tau_corr_sg) * pi_mag_post_sg
                    # Quadratic blend: keeps sigma HIGH unless |Π|/pi_ref is large.
                    # Linear blend gave too little damping in moderate-|Π| regions (wakes,
                    # post-shock) where noise still accumulates. Quadratic concentrates
                    # the transition at strong shocks only.
                    #   σ = σ_max − (σ_max−σ_min)·min((|Π|/pi_ref)², 1)
                    t_blend = min(pi_mag_pre_sg / max(sigma_pi_ref_p, 1.0f-10), 1.0f0)
                    blend = t_blend * t_blend
                    sigma = sigma_max_p - (sigma_max_p - sigma_min_p) * blend
                end
                if amr_regularization_active_i == Int32(1)
                    fw_sigma = feather_weight_in[x, y, z, b_idx]
                    if fw_sigma > 0.0f0
                        # AMR bands need high-order cleanup more than extra stress
                        # viscosity. Suppress h modes near refinement frontiers while
                        # leaving the hydrodynamic stress mode to τ/WALE/Knudsen.
                        fw_sigma_eff = fw_sigma * amr_mismatch_weight
                        if fw_sigma_eff > 0.0f0
                            sigma = max(sigma, min(0.995f0, 0.98f0 + 0.015f0 * fw_sigma_eff))
                        end
                    end
                end
                if sigma > 0.0f0
                    h_scale = 1.0f0 - sigma
                    for k in Int32(1):n_d
                        h_arr[k] *= h_scale
                    end
                end

                # ══════════════════════════════════════════════════════
                # STEP 6: Solve for entropic stabilizer α
                # ══════════════════════════════════════════════════════
                h_norm_sq = 0.0f0
                for k in Int32(1):n_d
                    h_norm_sq += h_arr[k] * h_arr[k]
                end

                inv_2beta = 0.5f0 / max(beta, 0.01f0)
                alpha = 2.0f0

                if h_norm_sq > 1.0f-20
                    H_pre = entropy_H_39(f_stored, w_arr, n_d)

                    solver_type = _adaptive_omega4

                    if solver_type == Int32(1)
                        alpha = solve_alpha_newton_39(f_eq, s_arr, h_arr, w_arr, beta, H_pre,
                                    Int32(8), 1.0f-5, n_d)
                    elseif solver_type == Int32(2)
                        alpha = solve_alpha_approximate_39(f_eq, s_arr, h_arr, w_arr, beta, n_d)
                    elseif solver_type == Int32(3)
                        alpha = solve_alpha_taylor_39(f_eq, s_arr, h_arr, w_arr, beta, H_pre,
                                    Int32(10), n_d)
                    else
                        alpha = solve_alpha_bisection_39(f_eq, s_arr, h_arr, w_arr, beta, H_pre,
                                    Int32(10), n_d)
                    end

                    if !(alpha > 0.0f0)
                        alpha = inv_2beta
                    end
                    alpha = clamp(alpha, inv_2beta, 6.0f0)
                end

                # ══════════════════════════════════════════════════════
                # STEP 7: KBC collision
                #   f* = f_eq + (1 - 2β)·s + (1 - 2β·α)·h
                # ══════════════════════════════════════════════════════
                coeff_s = 1.0f0 - 2.0f0 * beta
                coeff_h = 1.0f0 - 2.0f0 * beta * alpha

                # ══════════════════════════════════════════════════════
                # STEP 8: Guo forcing + positivity check + write output
                # ══════════════════════════════════════════════════════
                inv_cs2 = 1.0f0 / cs2_val

                f_post = MVector{39, Float32}(undef)
                f_min_val = 1.0f0
                for k in Int32(1):n_d
                    # Shifted lattice: Guo forcing uses unshifted c with relative velocity
                    cx_f = Float32(cx_arr[k]) - shift_x
                    cy_f = Float32(cy_arr[k]) - shift_y
                    cz_f = Float32(cz_arr[k]) - shift_z
                    w_k  = w_arr[k]

                    f_coll_k = f_eq[k] + coeff_s * s_arr[k] + coeff_h * h_arr[k]

                    # Guo forcing with variable cs² (unshifted c, relative velocity)
                    cu = cx_f*ux_rel + cy_f*uy_rel + cz_f*uz_rel
                    force_term = w_k * inv_cs2 * (
                        (cx_f - ux_rel + inv_cs2*cu*cx_f) * Fx_wall +
                        (cy_f - uy_rel + inv_cs2*cu*cy_f) * Fy_wall +
                        (cz_f - uz_rel + inv_cs2*cu*cz_f) * Fz_wall
                    )

                    f_post[k] = f_coll_k + (1.0f0 - 0.5f0*omega) * force_term
                    f_min_val = min(f_min_val, f_post[k])
                end

                # ── Positivity enforcement ──
                if f_min_val < 0.0f0
                    blend = 1.0f0
                    for k in Int32(1):n_d
                        feq_k = f_eq[k]
                        fneq_k = f_post[k] - feq_k
                        if fneq_k < 0.0f0 && feq_k > F_FLOOR
                            blend_k = feq_k / (feq_k - fneq_k + F_FLOOR)
                            blend = min(blend, blend_k)
                        end
                    end
                    blend = max(blend, 0.0f0)
                    for k in Int32(1):n_d
                        f_post[k] = f_eq[k] + blend * (f_post[k] - f_eq[k])
                    end
                end

                # ── Recursive Regularization (RR-LBM) — Hermite projection ──
                # Project the post-collision populations onto the order-3
                # Hermite subspace (mass + momentum + stress + heat-flux).
                # This annihilates the ghost eigenmodes — including the
                # (-1)^(y+z) checkerboard mode visible in the wake of cases
                # 001-006 — by construction. Mass, momentum, stress, and
                # heat-flux are preserved exactly (Hermite orthogonality).
                # See kernel_regularization_d3q39.jl for derivation.
                if rr_lbm_active_i == Int32(1)
                    regularize_d3q39_inline!(
                        f_post, f_eq, cx_arr, cy_arr, cz_arr, w_arr, n_d, cs2_val
                    )
                end

                # ── Spectral Vanishing Viscosity (SVV) — Y-Z bi-Laplacian ──
                # Damps spatial high-k modes (the visible Y-Z checkerboard)
                # without touching low-k physical scales. Conservation correction
                # restores ρ and ρu exactly per cell. See
                # kernel_svv_yz_d3q39.jl for derivation and theory.
                if svv_yz_epsilon > 0.0f0
                    apply_svv_yz_d3q39_inline!(
                        f_post, f_in, obstacle, neighbor_table,
                        x, y, z, b_idx, block_size,
                        svv_yz_epsilon, n_d,
                        w_arr, cx_arr, cy_arr, cz_arr, cs2_val,
                        shift_x, shift_y, shift_z
                    )
                end

                # Write output (with optional Xu-Sagaut sponge correction)
                # Phase C1: when sponge_xu_sagaut enabled, apply post-collision
                # additive forcing:  f_out[k] = f_coll + sp · (f_eq_ref[k] − f_eq_local[k])
                # f_eq_inlet_arr is the pre-computed reference equilibrium (const inlet state).
                apply_xu_sagaut = (sponge_xu_sagaut_i == Int32(1)) && (sp > 0.0f0)
                for k in Int32(1):n_d
                    f_coll = f_post[k]
                    if !(f_coll == f_coll) || f_coll > 1.0f3
                        f_coll = f_eq[k]
                    end
                    if apply_xu_sagaut
                        f_coll += sp * (f_eq_inlet_arr[k] - f_eq[k])
                    end
                    if store_post_collision == Int32(1)
                        f_post_collision[x, y, z, b_idx, k] = f_coll
                    end
                    f_out[x, y, z, b_idx, k] = f_coll
                end
            end
        end
    end
end
