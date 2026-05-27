using KernelAbstractions
using StaticArrays

# ==============================================================================
# ENTROPIC LBM (KBC) COLLISION OPERATOR — D3Q27
# ==============================================================================
# Implements the KBC (Karlin-Bösch-Chikatamarla, Phys. Rev. E 90, 2014) entropic
# multi-relaxation-time model on the standard D3Q27 lattice.
#
# The key idea: decompose the non-equilibrium part into a stress component (s)
# and a higher-order component (h) using mirror symmetry:
#   Δf_k = f_k - f_eq_k = s_k + h_k
#   s_k = ½[Δf_k + Δf_k̄]    (mirror-symmetric part)
#   h_k = ½[Δf_k - Δf_k̄]    (mirror-antisymmetric part)
# where k̄ is the opposite direction (c_k̄ = -c_k).
#
# The stress part (s) is relaxed at rate 2β = ω (the standard BGK rate from
# viscosity) to recover correct hydrodynamics.  The higher-order part (h) is
# relaxed at rate 2β·α where α is determined by enforcing the discrete
# H-theorem:  H(f_post) ≤ H(f_pre).
#
# This gives nominal viscosity (no entropic viscosity contamination) while
# providing unconditional nonlinear stability via the H-theorem.
#
# α solver options (configurable via YAML):
#   :taylor       — 3-regime: trivial/Taylor-series/bisection (DEFAULT, fastest)
#   :bisection    — Fixed 10 iterations, no thread divergence (GPU-safe)
#   :newton       — Fast convergence (~5 iter), may diverge near shocks
#   :approximate  — No iteration, simple polynomial fit (legacy)
#
# ROBUSTNESS MEASURES FOR HIGH-MACH FLOWS:
#   - All populations clamped to f_floor > 0 before entropy computation
#   - Entropy function uses safe log (clamped argument)
#   - Bisection bracket validated; falls back to α=2 if no valid bracket
#   - Post-collision positivity enforcement (f_k ≥ f_floor)
#   - NaN/Inf detection → fallback to equilibrium
# ==============================================================================

# Minimum population value — prevents log(0) and negative distributions
const F_FLOOR = 1.0f-10

# ──────────────────────────────────────────────────────────────────────
# Safe log: clamps argument to avoid NaN from log(0) or log(negative)
# ──────────────────────────────────────────────────────────────────────
@inline safe_log(x::Float32) = log(max(x, F_FLOOR))

# ──────────────────────────────────────────────────────────────────────
# Discrete entropy: H = Σ f_k · ln(f_k / w_k)
# Uses clamped populations to prevent NaN propagation.
# ──────────────────────────────────────────────────────────────────────
@inline function entropy_H(f::MVector{27, Float32}, w_arr, n::Int32)
    H = 0.0f0
    for k in Int32(1):n
        fk = max(f[k], F_FLOOR)
        H += fk * safe_log(fk / w_arr[k])
    end
    return H
end

# ──────────────────────────────────────────────────────────────────────
# Compute H(f_eq + (1-2β)·s + (1-2βα)·h) as a function of α.
# Returns both H and dH/dα to avoid recomputing the inner loop.
# ──────────────────────────────────────────────────────────────────────
@inline function entropy_and_deriv_at_alpha(
    f_eq::MVector{27, Float32},
    s::MVector{27, Float32},
    h::MVector{27, Float32},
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

@inline function entropy_at_alpha(
    f_eq::MVector{27, Float32},
    s::MVector{27, Float32},
    h::MVector{27, Float32},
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

# ──────────────────────────────────────────────────────────────────────
# Bisection solver for α: find α such that H(α) = H_pre
# Bracket: dynamically validated.  If the bracket doesn't contain a root,
# returns α = 2 (standard over-relaxation, safe fallback).
# Fixed iteration count → no thread divergence on GPU.
# ──────────────────────────────────────────────────────────────────────
@inline function solve_alpha_bisection(
    f_eq::MVector{27, Float32},
    s::MVector{27, Float32},
    h::MVector{27, Float32},
    w_arr,
    beta::Float32,
    H_pre::Float32,
    max_iter::Int32,
    n::Int32
)
    # The entropy function H(α) is convex with minimum at α_min ≈ 1/(2β).
    # At α_min, the h-coefficient (1-2βα) = 0, so h vanishes.
    # We seek the root H(α) = H_pre on the right branch (α > α_min).
    #
    # For correct KBC dynamics, α should be near 2 in smooth regions
    # (giving standard over-relaxation) and decrease toward 1/(2β) near
    # shocks/discontinuities (maximum entropy production, most stable).
    #
    # The bracket must span from somewhere near the entropy minimum
    # (where H < H_pre because entropy is reduced) to a large α
    # (where H > H_pre because entropy increases with over-relaxation).

    # Dynamic bracket based on β:
    inv_2beta = 0.5f0 / max(beta, 0.01f0)  # entropy minimum location
    alpha_lo = max(inv_2beta - 0.1f0, 0.1f0)   # slightly left of minimum
    alpha_hi = max(inv_2beta + 3.0f0, 4.0f0)    # well to the right

    H_lo = entropy_at_alpha(f_eq, s, h, w_arr, beta, alpha_lo, n)
    H_hi = entropy_at_alpha(f_eq, s, h, w_arr, beta, alpha_hi, n)

    # Check if bracket contains a root (sign change in H - H_pre)
    if !((H_lo - H_pre) * (H_hi - H_pre) < 0.0f0)
        # No valid root: return α = 1/(2β) which zeroes out h-component.
        # This is the maximum-dissipation, maximum-stability choice.
        return inv_2beta
    end

    for _ in Int32(1):max_iter
        alpha_mid = 0.5f0 * (alpha_lo + alpha_hi)
        H_mid = entropy_at_alpha(f_eq, s, h, w_arr, beta, alpha_mid, n)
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

# ──────────────────────────────────────────────────────────────────────
# Newton-Raphson solver for α: H(α) = H_pre
# Faster convergence but variable iteration count.
# Falls back to α=2 on any numerical difficulty.
# ──────────────────────────────────────────────────────────────────────
@inline function solve_alpha_newton(
    f_eq::MVector{27, Float32},
    s::MVector{27, Float32},
    h::MVector{27, Float32},
    w_arr,
    beta::Float32,
    H_pre::Float32,
    max_iter::Int32,
    tol::Float32,
    n::Int32
)
    alpha = 2.0f0  # initial guess: standard over-relaxation
    inv_2beta = 0.5f0 / max(beta, 0.01f0)

    for _ in Int32(1):max_iter
        H_val, dH = entropy_and_deriv_at_alpha(f_eq, s, h, w_arr, beta, alpha, n)
        residual = H_val - H_pre
        if abs(residual) < tol
            break
        end
        if abs(dH) < 1.0f-12
            break  # derivative too small, keep current alpha
        end
        delta = residual / dH
        alpha -= delta
        # Safety clamp: never go below the entropy minimum at 1/(2β)
        alpha = clamp(alpha, max(inv_2beta - 0.1f0, 0.1f0), 6.0f0)
        # Early exit: step size negligible
        if abs(delta) < 1.0f-5
            break
        end
    end
    # Final safety: if alpha went negative or NaN, fall back to entropy minimum
    if !(alpha > 0.0f0)  # catches NaN too
        alpha = inv_2beta
    end
    return alpha
end

# ──────────────────────────────────────────────────────────────────────
# Approximate solver: no iteration, polynomial estimate.
# Based on expanding H around α=2 for near-equilibrium flows.
# Falls back to α=2 (standard over-relaxation) when deviation is small.
# ──────────────────────────────────────────────────────────────────────
@inline function solve_alpha_approximate(
    f_eq::MVector{27, Float32},
    s::MVector{27, Float32},
    h::MVector{27, Float32},
    w_arr,
    beta::Float32,
    n::Int32
)
    # Measure departure from equilibrium via |h|² / |f_eq|²
    h_norm_sq = 0.0f0
    f_norm_sq = 0.0f0
    for k in Int32(1):n
        h_norm_sq += h[k] * h[k]
        f_norm_sq += f_eq[k] * f_eq[k]
    end
    ratio = h_norm_sq / max(f_norm_sq, 1.0f-15)
    inv_2beta = 0.5f0 / max(beta, 0.01f0)

    # Near equilibrium: α ≈ 2 (BGK over-relaxation)
    # Farther from equilibrium: reduce α toward 1/(2β) for stability
    alpha = 2.0f0 - 0.5f0 * ratio
    return clamp(alpha, inv_2beta, 4.0f0)
end

# ──────────────────────────────────────────────────────────────────────
# Three-regime (Taylor) alpha solver — Palabos-inspired approach.
# Uses deviation parameter dev = max(|f_neq_k / f_k|) to select regime:
#   - dev < 1e-6:  α = 2 (trivial, near-equilibrium, 0 cost)
#   - dev < 0.01:  Closed-form 4th-order Taylor series expansion of the
#                  entropy condition around α=2 (no log, no iteration,
#                  ~4Q FLOPS — GPU-friendly)
#   - dev ≥ 0.01:  Fall back to bisection (robust for large deviations)
#
# The Taylor regime covers ~80% of cells at steady state. The formula
# inverts H(f - α·fNeq) = H(f) expanded to 4th order in fNeq/f, giving
# α as a rational function of power sums a1..a4:
#   a1 = ½ Σ fNeq²/f,  a2 = -⅙ Σ fNeq³/f²,
#   a3 = 1/12 Σ fNeq⁴/f³,  a4 = -1/20 Σ fNeq⁵/f⁴
#
# Reference: Ansumali, Karlin, Öttinger, Europhys. Lett. 63, 798 (2003);
#            Palabos implementation (ELBMOperations::getAlpha).
# ──────────────────────────────────────────────────────────────────────
@inline function solve_alpha_taylor(
    f_eq::MVector{27, Float32},
    s::MVector{27, Float32},
    h::MVector{27, Float32},
    w_arr,
    beta::Float32,
    H_pre::Float32,
    max_iter::Int32,
    n::Int32
)
    # Reconstruct full f and f_neq from decomposition
    # f = f_eq + s + h,  f_neq = s + h
    # Compute deviation parameter: max |f_neq_k / f_k|
    dev = 0.0f0
    for k in Int32(1):n
        fneq_k = s[k] + h[k]
        f_k = max(f_eq[k] + fneq_k, F_FLOOR)
        t = abs(fneq_k) / f_k
        dev = max(dev, t)
        # Early exit: once we know we're in Newton/bisection regime, stop scanning
        dev > 0.01f0 && break
    end

    inv_2beta = 0.5f0 / max(beta, 0.01f0)

    # ── Regime 1: Trivial (near-equilibrium) ──
    if dev < 1.0f-6
        return 2.0f0
    end

    # ── Regime 2: Taylor series (closed-form, no iteration) ──
    if dev < 0.01f0
        a1 = 0.0f0
        a2 = 0.0f0
        a3 = 0.0f0
        a4 = 0.0f0
        for k in Int32(1):n
            t = s[k] + h[k]          # f_neq_k
            f_k = max(f_eq[k] + t, F_FLOOR)
            inv = 1.0f0 / f_k
            p = t * t * inv           # fNeq²/f
            a1 += p
            p *= t * inv              # fNeq³/f²
            a2 += p
            p *= t * inv              # fNeq⁴/f³
            a3 += p
            p *= t * inv              # fNeq⁵/f⁴
            a4 += p
        end
        a1 *= 0.5f0
        a2 *= -1.0f0 / 6.0f0
        a3 *= 1.0f0 / 12.0f0
        a4 *= -0.05f0

        # Inverted series: α from entropy condition to 4th order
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

    # ── Regime 3: Large deviation — fall back to bisection ──
    return solve_alpha_bisection(f_eq, s, h, w_arr, beta, H_pre, max_iter, n)
end


# ==============================================================================
# MAIN KERNEL: stream_collide_entropic!
# ==============================================================================
@kernel function stream_collide_entropic!(
    f_out, f_in, f_post_collision,
    rho_out, vel_out, vel_in,
    obstacle, sponge_arr, wall_dist_arr,
    neighbor_table,
    active_coords_x, active_coords_y, active_coords_z,
    parent_f, parent_rho, parent_vel, parent_ptr,
    parent_f_old, parent_rho_old, parent_vel_old,
    _parent_temperature, _parent_temperature_old,
    parent_dim_x::Int32, parent_dim_y::Int32, parent_dim_z::Int32,
    tau_molecular::Float32,
    tau_parent::Float32,
    c_wale::Float32,
    nu_sgs_background::Float32,
    _amr_sgs_scale::Float32,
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
    sponge_blend_distributions::Int32,
    # ── Cumulant params (unused by entropic, kept for uniform interface) ──
    # _adaptive_omega4 is REUSED to encode α-solver type:
    #   0 = bisection, 1 = newton, 2 = approximate
    _omega_bulk_param::Float32,
    _omega_3_param::Float32,
    _omega_4_param::Float32,
    _adaptive_omega4::Int32,
    _lambda_param::Float32,
    _limiter_type::Int32,
    # ── Compressibility correction ──
    compressible_corr::Int32,
    # Phase 4: thermal coupling (used by D3Q39 only — ignored here)
    _temperature_arr,
    _T_inlet::Float32,
    _thermal_coupling::Int32,
    _feedback_relaxation::Float32,
    # Phase 4b: Frapolli E_kin output (unused in D3Q27 entropic — only D3Q39 computes this)
    _kinetic_energy_out,
    _Cv_thermal::Float32,
    _f_eq_inlet_arr,      # Phase 5: unused in D3Q27 entropic
    _transverse_freestream_boundary::Int32,
    _transverse_freestream_blend::Float32,
    _outlet_freestream_boundary::Int32,
    _outlet_boundary_mode::Int32,
    _outlet_freestream_blend::Float32,
    _inlet_density_mode::Int32,
    # ── Multi-GPU block offset ──
    block_offset::Int32,  # 0 for single-GPU; >0 shifts b_idx for multi-GPU partitioning
    # ── Phase B: variable ν_sgs (signature-only; not implemented for D3Q27 entropic yet) ──
    _pi_neq_in,
    _variable_nu_sgs_i::Int32,
    _c_pi_stress::Float32,
    _nu_sgs_floor::Float32,
    # ── Phase B4: adaptive sigma (signature-only; not implemented for D3Q27 entropic yet) ──
    _variable_sigma_i::Int32,
    _sigma_min_p::Float32,
    _sigma_max_p::Float32,
    _sigma_pi_ref_p::Float32,
    # ── Phase C1: Xu-Sagaut sponge (signature-only; not implemented here yet) ──
    _sponge_xu_sagaut_i::Int32,
    _knudsen_adaptive_i::Int32,  # Tier A-2 knob; D3Q39-entropic only. Accepted for signature compatibility.
    # ── AMR feather-band (signature-only for D3Q27 entropic) ──
    _feather_weight_in,
    _feather_nu_max::Float32,
    _feather_active_i::Int32,
    _amr_regularization_active_i::Int32,
    _rr_lbm_active_i::Int32,                # RR-LBM (signature-only for D3Q27 entropic; D3Q39 implements)
    _svv_yz_epsilon::Float32,               # SVV Y-Z bi-Laplacian (signature-only for D3Q27 entropic; D3Q39 implements)
    # ── HRR-hybrid (signature-only for D3Q27 entropic; D3Q39 implements) ──
    _hrr_hybrid_active::Int32,
    _hrr_sigma::Float32,
    _amr_halo_fullcell_recompose_i::Int32,
    _amr_halo_fullcell_macro_alpha::Float32,
    _amr_halo_fullcell_pop_alpha::Float32,
    _amr_prolongation_monotone_velocity_i::Int32,
    _amr_halo_temporal_macro_closure_i::Int32,
    _amr_halo_eq_projection_i::Int32,
    _amr_halo_constrained_completion_i::Int32,
    _parent_rho_older,
    _parent_vel_older,
    _parent_temperature_older,
    _use_quadratic_temporal::Int32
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

            # ══════════════════════════════════════════════════════════
            # STEP 1: Pull-streaming — gather 27 distributions
            # ══════════════════════════════════════════════════════════
            rho = 0.0f0
            jx  = 0.0f0
            jy  = 0.0f0
            jz  = 0.0f0
            f_stored = MVector{27, Float32}(undef)

            for k in Int32(1):Int32(27)
                cx = cx_arr[k]
                cy = cy_arr[k]
                cz = cz_arr[k]

                sx = Int32(x) - cx
                sy = Int32(y) - cy
                sz = Int32(z) - cz

                val = 0.0f0

                if sx >= Int32(1) && sx <= block_size && sy >= Int32(1) && sy <= block_size && sz >= Int32(1) && sz <= block_size
                    val = f_in[sx, sy, sz, b_idx, k]
                else
                    nb_off_x = sx < Int32(1) ? Int32(-1) : (sx > block_size ? Int32(1) : Int32(0))
                    nb_off_y = sy < Int32(1) ? Int32(-1) : (sy > block_size ? Int32(1) : Int32(0))
                    nb_off_z = sz < Int32(1) ? Int32(-1) : (sz > block_size ? Int32(1) : Int32(0))
                    dir_idx = (nb_off_x + Int32(1)) + (nb_off_y + Int32(1))*Int32(3) + (nb_off_z + Int32(1))*Int32(9) + Int32(1)
                    nb_idx_global = neighbor_table[b_idx, dir_idx]

                    if nb_idx_global > Int32(0)
                        nsx = sx < Int32(1) ? sx + block_size : (sx > block_size ? sx - block_size : sx)
                        nsy = sy < Int32(1) ? sy + block_size : (sy > block_size ? sy - block_size : sy)
                        nsz = sz < Int32(1) ? sz + block_size : (sz > block_size ? sz - block_size : sz)
                        val = f_in[nsx, nsy, nsz, nb_idx_global, k]
                    else
                        src_gx = gx - cx
                        src_gy = gy - cy
                        src_gz = gz - cz

                        is_inlet  = src_gx < Int32(1)
                        is_outlet = src_gx > nx_global
                        is_y_min  = src_gy < Int32(1)
                        is_y_max  = src_gy > ny_global
                        is_z_min  = src_gz < Int32(1)
                        is_z_max  = src_gz > nz_global

                        if is_inlet
                            noise = inlet_turbulence > 0.0f0 ? gradient_noise(gy, gz, time_step_seed, Int32(1234)) * inlet_turbulence * u_inlet : 0.0f0
                            u_inst = u_inlet + noise
                            val = calculate_equilibrium_auto(1.0f0, u_inst, 0.0f0, 0.0f0,
                                      w_arr[k], Float32(cx), Float32(cy), Float32(cz), compressible_corr)
                        elseif is_outlet
                            # Neumann (zero-gradient) outlet: carry over the cell's own
                            # current-direction value. Matches Palabos CopyUnknownPopulations.
                            val = f_in[x, y, z, b_idx, k]
                        elseif is_y_min && ymin_wall_bc == Int32(1)
                            val = f_in[x, y, z, b_idx, opp_arr[k]]
                        elseif is_y_min || is_y_max
                            val = f_in[x, y, z, b_idx, mirror_y_arr[k]]
                        elseif is_z_min || is_z_max
                            val = f_in[x, y, z, b_idx, mirror_z_arr[k]]
                        elseif is_level_1 == Int32(0)
                            # Mirror-decomposed interpolation: reads both k and k̄
                            # from the parent, decomposes f_neq into symmetric (s)
                            # and antisymmetric (h), rescales only s by tau_f/tau_c.
                            # Eliminates checkerboard from incorrect h rescaling.
                            kb = opp_arr[k]
                            val = interpolate_entropic_mirror(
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
                                compressible_corr
                            )
                            # VRAM-constrained alternative (uncomment to save memory reads):
                            # val = interpolate_with_rescaling(
                            #     parent_f, parent_rho, parent_vel,
                            #     parent_f_old, parent_rho_old, parent_vel_old,
                            #     parent_ptr,
                            #     parent_dim_x, parent_dim_y, parent_dim_z,
                            #     src_gx, src_gy, src_gz,
                            #     k, block_size, w_arr[k],
                            #     Float32(cx), Float32(cy), Float32(cz),
                            #     tau_parent, tau_molecular,
                            #     temporal_weight,
                            #     use_temporal_interp,
                            #     compressible_corr,
                            #     Int32(1)  # entropic_mode: eq-only (no f_neq rescaling)
                            # )
                        else
                            val = w_arr[k]
                        end
                    end
                end

                f_stored[k] = val
                rho += val
                jx += val * Float32(cx_arr[k])
                jy += val * Float32(cy_arr[k])
                jz += val * Float32(cz_arr[k])
            end

            # ══════════════════════════════════════════════════════════
            # Obstacle: simple bounce-back
            # ══════════════════════════════════════════════════════════
            if is_obs
                vel_out[x, y, z, b_idx, 1] = 0.0f0
                vel_out[x, y, z, b_idx, 2] = 0.0f0
                vel_out[x, y, z, b_idx, 3] = 0.0f0
                rho_out[x, y, z, b_idx] = 1.0f0

                for k in Int32(1):Int32(27)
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
                rho = max(rho, 0.01f0)
                inv_rho = 1.0f0 / rho
                ux = jx * inv_rho
                uy = jy * inv_rho
                uz = jz * inv_rho

                # ── NaN guard: if density or velocity is NaN, reset to equilibrium ──
                is_nan = !(rho == rho) || !(ux == ux) || !(uy == uy) || !(uz == uz)
                if is_nan
                    rho = 1.0f0
                    ux  = u_inlet
                    uy  = 0.0f0
                    uz  = 0.0f0
                    inv_rho = 1.0f0
                    # Reset f_stored to equilibrium
                    for k in Int32(1):Int32(27)
                        f_stored[k] = calculate_equilibrium_auto(rho, ux, 0.0f0, 0.0f0,
                                          w_arr[k], Float32(cx_arr[k]), Float32(cy_arr[k]), Float32(cz_arr[k]),
                                          compressible_corr)
                    end
                end

                sp = sponge_arr[x, y, z, b_idx]
                if sp > 0.0f0
                    rho_target = 1.0f0
                    ux_target  = u_inlet

                    rho = rho * (1.0f0 - sp) + rho_target * sp
                    ux  = ux  * (1.0f0 - sp) + ux_target  * sp
                    uy  = uy  * (1.0f0 - sp)
                    uz  = uz  * (1.0f0 - sp)

                    if sponge_blend_distributions == Int32(1)
                        for k in Int32(1):Int32(27)
                            feq_target = calculate_equilibrium_auto(rho_target, ux_target, 0.0f0, 0.0f0,
                                                               w_arr[k], Float32(cx_arr[k]), Float32(cy_arr[k]), Float32(cz_arr[k]),
                                                               compressible_corr)
                            f_stored[k] = f_stored[k] * (1.0f0 - sp) + feq_target * sp
                        end
                    end
                end

                Fx_wall = 0.0f0
                Fy_wall = 0.0f0
                Fz_wall = 0.0f0

                if wall_model_active == Int32(1)
                    dist_wall = wall_dist_arr[x, y, z, b_idx]
                    if dist_wall > 0.0f0 && dist_wall < wall_model_max_distance
                        u_mag  = sqrt(ux*ux + uy*uy + uz*uz)
                        nu_visc = (tau_molecular - 0.5f0) / 3.0f0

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

                vel_out[x, y, z, b_idx, 1] = ux
                vel_out[x, y, z, b_idx, 2] = uy
                vel_out[x, y, z, b_idx, 3] = uz
                rho_out[x, y, z, b_idx] = rho

                # ══════════════════════════════════════════════════════
                # STEP 3: WALE SGS → effective relaxation rate β
                # ══════════════════════════════════════════════════════
                g11, g12, g13, g21, g22, g23, g31, g32, g33 = compute_velocity_gradients_fluid(
                    vel_in, obstacle, x, y, z, b_idx, block_size, neighbor_table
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

                nu_eddy = 0.0f0
                if OP1 > 1.0f-12
                    OP1_32 = OP1 * sqrt(OP1)
                    OP2_52 = OP2 * OP2 * sqrt(max(OP2, 1.0f-12))
                    denom = OP2_52 + OP1 * sqrt(sqrt(max(OP1, 1.0f-12)))
                    if denom > 1.0f-12
                        nu_eddy = (c_wale * c_wale) * OP1_32 / denom
                    end
                end

                nu_eddy = max(nu_eddy, nu_sgs_background)

                nu_mol  = (tau_molecular - 0.5f0) / 3.0f0
                nu_eff  = nu_mol + nu_eddy
                tau_eff = 0.5f0 + 3.0f0 * nu_eff
                omega   = 1.0f0 / max(tau_eff, 0.500001f0)

                # β = ω/2 — half the BGK relaxation rate
                beta = 0.5f0 * omega

                # ══════════════════════════════════════════════════════
                # STEP 4: Compute equilibrium distributions
                # ══════════════════════════════════════════════════════
                f_eq = MVector{27, Float32}(undef)
                for k in Int32(1):Int32(27)
                    f_eq[k] = calculate_equilibrium_auto(rho, ux_eq, uy_eq, uz_eq,
                                  w_arr[k], Float32(cx_arr[k]), Float32(cy_arr[k]), Float32(cz_arr[k]),
                                  compressible_corr)
                end

                # ══════════════════════════════════════════════════════
                # STEP 4b: Clamp f_stored to be positive before
                #          entropy computation.  Negative populations
                #          make log() produce NaN.  We redistribute
                #          any negative mass to equilibrium.
                # ══════════════════════════════════════════════════════
                any_negative = false
                for k in Int32(1):Int32(27)
                    if f_stored[k] < F_FLOOR
                        any_negative = true
                    end
                end
                if any_negative
                    # Blend towards equilibrium just enough to make all f_k positive.
                    # Find the worst offender.
                    worst_ratio = 1.0f0
                    for k in Int32(1):Int32(27)
                        fneq_k = f_stored[k] - f_eq[k]
                        if fneq_k < 0.0f0 && f_eq[k] > F_FLOOR
                            # f_stored[k] = f_eq[k] + α*fneq_k ≥ F_FLOOR
                            # α ≤ (f_eq[k] - F_FLOOR) / (-fneq_k)
                            alpha_k = (f_eq[k] - F_FLOOR) / (-fneq_k + F_FLOOR)
                            worst_ratio = min(worst_ratio, alpha_k)
                        end
                    end
                    worst_ratio = clamp(worst_ratio, 0.0f0, 1.0f0)
                    for k in Int32(1):Int32(27)
                        f_stored[k] = f_eq[k] + worst_ratio * (f_stored[k] - f_eq[k])
                        f_stored[k] = max(f_stored[k], F_FLOOR)
                    end
                end

                # ══════════════════════════════════════════════════════
                # STEP 5: Mirror decomposition  Δf = s + h
                # ══════════════════════════════════════════════════════
                # s_k = ½(Δf_k + Δf_k̄)  — symmetric (stress-related)
                # h_k = ½(Δf_k − Δf_k̄)  — antisymmetric (higher-order)
                s_arr = MVector{27, Float32}(undef)
                h_arr = MVector{27, Float32}(undef)
                for k in Int32(1):Int32(27)
                    df_k  = f_stored[k] - f_eq[k]
                    df_kb = f_stored[opp_arr[k]] - f_eq[opp_arr[k]]
                    s_arr[k] = 0.5f0 * (df_k + df_kb)
                    h_arr[k] = 0.5f0 * (df_k - df_kb)
                end

                # ── Sigma regularization: damp higher-order h-component ──
                # _lambda_param is reused as sigma ∈ [0,1]:
                #   sigma=0 → pure KBC (no damping, standard entropic)
                #   sigma=1 → full regularization (discard h, only stress remains)
                sigma = _lambda_param
                if sigma > 0.0f0
                    h_scale = 1.0f0 - sigma
                    for k in Int32(1):Int32(27)
                        h_arr[k] *= h_scale
                    end
                end

                # ══════════════════════════════════════════════════════
                # STEP 6: Solve for entropic stabilizer α
                # ══════════════════════════════════════════════════════
                # For near-equilibrium flow (|h|≈0), α = 2 (standard
                # over-relaxation) and we skip the expensive entropy solve.

                h_norm_sq = 0.0f0
                for k in Int32(1):Int32(27)
                    h_norm_sq += h_arr[k] * h_arr[k]
                end

                # The safe "zero h-contribution" value: at α = 1/(2β), coeff_h = 0.
                inv_2beta = 0.5f0 / max(beta, 0.01f0)

                # Only skip solver when h is truly negligible (pure rounding noise).
                # At high β (low viscosity), even tiny h gets amplified by (1-2βα),
                # so we must always solve unless h is at machine epsilon level.
                alpha = 2.0f0  # default: standard over-relaxation (BGK-equivalent)

                if h_norm_sq > 1.0f-20
                    # Pre-collision entropy
                    H_pre = entropy_H(f_stored, w_arr, Int32(27))

                    # Select solver via the reused _adaptive_omega4 slot:
                    #   0 = bisection (GPU-safe, fixed iterations)
                    #   1 = newton
                    #   2 = approximate (no iteration)
                    #   3 = taylor (3-regime: trivial/Taylor-series/bisection — default)
                    solver_type = _adaptive_omega4

                    if solver_type == Int32(1)
                        alpha = solve_alpha_newton(f_eq, s_arr, h_arr, w_arr, beta, H_pre,
                                    Int32(8), 1.0f-5, Int32(27))
                    elseif solver_type == Int32(2)
                        alpha = solve_alpha_approximate(f_eq, s_arr, h_arr, w_arr, beta, Int32(27))
                    elseif solver_type == Int32(3)
                        alpha = solve_alpha_taylor(f_eq, s_arr, h_arr, w_arr, beta, H_pre,
                                    Int32(10), Int32(27))
                    else
                        alpha = solve_alpha_bisection(f_eq, s_arr, h_arr, w_arr, beta, H_pre,
                                    Int32(10), Int32(27))
                    end

                    # Safety: α must be positive and finite
                    if !(alpha > 0.0f0)  # catches NaN
                        alpha = inv_2beta   # fallback: zero h-contribution
                    end
                    # Clamp: never below inv_2beta (which zeroes h) and never too large
                    alpha = clamp(alpha, inv_2beta, 6.0f0)
                end

                # ══════════════════════════════════════════════════════
                # STEP 7: KBC collision
                #   f* = f_eq + (1 - 2β)·s + (1 - 2β·α)·h
                # Stress relaxation uses β (gives correct viscosity).
                # Higher-order relaxation uses β·α (ensures H-theorem).
                # ══════════════════════════════════════════════════════
                coeff_s = 1.0f0 - 2.0f0 * beta
                coeff_h = 1.0f0 - 2.0f0 * beta * alpha

                # ══════════════════════════════════════════════════════
                # STEP 8: Guo forcing + positivity check + write output
                # ══════════════════════════════════════════════════════

                # First pass: compute post-collision and check for negatives
                f_post = MVector{27, Float32}(undef)
                f_min_val = 1.0f0
                for k in Int32(1):Int32(27)
                    cx_f = Float32(cx_arr[k])
                    cy_f = Float32(cy_arr[k])
                    cz_f = Float32(cz_arr[k])
                    w_k  = w_arr[k]

                    f_coll_k = f_eq[k] + coeff_s * s_arr[k] + coeff_h * h_arr[k]

                    cu = cx_f*ux_eq + cy_f*uy_eq + cz_f*uz_eq
                    force_term = w_k * 3.0f0 * (
                        (cx_f - ux + 3.0f0*cu*cx_f) * Fx_wall +
                        (cy_f - uy + 3.0f0*cu*cy_f) * Fy_wall +
                        (cz_f - uz + 3.0f0*cu*cz_f) * Fz_wall
                    )

                    f_post[k] = f_coll_k + (1.0f0 - 0.5f0*omega) * force_term
                    f_min_val = min(f_min_val, f_post[k])
                end

                # ── Positivity enforcement ──
                # If any post-collision population is negative, blend back toward
                # equilibrium with the minimum scaling that makes all f_k ≥ 0.
                # This is the same positivity limiter as the cumulant operator.
                if f_min_val < 0.0f0
                    blend = 1.0f0
                    for k in Int32(1):Int32(27)
                        feq_k = f_eq[k]
                        fneq_k = f_post[k] - feq_k
                        if fneq_k < 0.0f0 && feq_k > F_FLOOR
                            blend_k = feq_k / (feq_k - fneq_k + F_FLOOR)
                            blend = min(blend, blend_k)
                        end
                    end
                    blend = max(blend, 0.0f0)
                    for k in Int32(1):Int32(27)
                        f_post[k] = f_eq[k] + blend * (f_post[k] - f_eq[k])
                    end
                end

                # Write output
                for k in Int32(1):Int32(27)
                    f_coll = f_post[k]
                    # Final NaN/Inf guard — if collision produced garbage, write equilibrium
                    if !(f_coll == f_coll) || f_coll > 1.0f3  # NaN or absurd value
                        f_coll = f_eq[k]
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
