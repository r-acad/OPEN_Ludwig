using KernelAbstractions
using StaticArrays

# ==============================================================================
# PRE-COMPUTE KERNEL: Equilibrium for D3Q39
# ==============================================================================
# Two-pass approach (Phase 5): This kernel runs BEFORE the collision kernel.
# It computes f_eq for every fluid cell and stores in f_post_collision.
#
# TWO MODES controlled by max_iter parameter:
#
# max_iter == 0: O(u⁴) POLYNOMIAL EQUILIBRIUM (fast)
#   - Standard Hermite expansion to 4th order
#   - Valid for |u_rel/cs| ≤ ~0.8 (transonic without shift)
#   - Single pass over 39 directions, no iteration
#   - Performance: ~10 MLUPS (same overhead as direct inline computation)
#
# max_iter > 0: FIXED-POINT ITERATION (accurate)
#   - 13-moment entropic equilibrium: f_eq_i = ρ·w_i·exp(Σ λ_M · a_M(c_i))
#   - Diagonal-preconditioned gradient descent on Lagrange multipliers
#   - Required for shifted lattice where |u_rel/cs| > 1.0 at stagnation
#   - Performance: ~2 MLUPS (exp() per direction per iteration)
#
# WHY TWO MODES?
# At Ma=0.8 without shift, the polynomial equilibrium is perfectly valid
# (all values positive, ~1% error in f_eq). The fixed-point iteration adds
# unnecessary overhead (5× slower) for no benefit. But at Ma=2.0 with shift,
# the polynomial produces negative values at stagnation (|u_rel/cs| = 1.22),
# so the fixed-point iteration is essential.
# ==============================================================================

@kernel function kernel_precompute_equilibrium_d3q39!(
    f_eq_out,           # [8,8,8,n_blocks,39] — pre-computed equilibrium
    rho_in,             # [8,8,8,n_blocks] — density from previous step
    vel_in,             # [8,8,8,n_blocks,3] — velocity from previous step
    obs_arr,            # [8,8,8,n_blocks] — obstacle mask
    temperature_arr,    # [8,8,8,n_blocks] — temperature field (or dummy)
    cx_arr, cy_arr, cz_arr, w_arr,  # SHIFTED lattice arrays (39 elements)
    n_blocks::Int32,
    cs2_val::Float32,
    shift_x::Float32,
    shift_y::Float32,
    shift_z::Float32,
    u_inlet::Float32,
    T_inlet::Float32,
    thermal_coupling::Int32,
    max_iter::Int32
)
    x, y, z, b_idx = @index(Global, NTuple)

    if b_idx <= n_blocks
        @inbounds begin
            is_obs = obs_arr[x, y, z, b_idx] > Int32(0)

            if is_obs
                for k in Int32(1):Int32(39)
                    f_eq_out[x, y, z, b_idx, k] = w_arr[k]
                end
            else
                rho = rho_in[x, y, z, b_idx]
                ux  = vel_in[x, y, z, b_idx, 1]
                uy  = vel_in[x, y, z, b_idx, 2]
                uz  = vel_in[x, y, z, b_idx, 3]

                # Safety clamps
                if !(rho == rho) || rho < 0.01f0
                    rho = 1.0f0
                    ux = u_inlet
                    uy = 0.0f0
                    uz = 0.0f0
                end
                if !(ux == ux); ux = u_inlet; end
                if !(uy == uy); uy = 0.0f0; end
                if !(uz == uz); uz = 0.0f0; end

                # Temperature for thermal EOS
                T_local = 1.0f0
                if thermal_coupling == Int32(1)
                    T_local = temperature_arr[x, y, z, b_idx]
                    if !(T_local == T_local) || T_local < 0.1f0
                        T_local = T_inlet
                    end
                end

                # Relative velocity for equilibrium (u_rel = u - U)
                ux_rel = ux - shift_x
                uy_rel = uy - shift_y
                uz_rel = uz - shift_z

                if max_iter == Int32(0)
                    # ══════════════════════════════════════════════════
                    # MODE 1: O(u⁴) Polynomial Equilibrium (fast path)
                    # ══════════════════════════════════════════════════
                    cs2T = cs2_val * T_local
                    inv_cs2 = 1.0f0 / cs2T
                    inv_cs4 = inv_cs2 * inv_cs2
                    inv_cs6 = inv_cs4 * inv_cs2
                    inv_cs8 = inv_cs4 * inv_cs4
                    usq = ux_rel*ux_rel + uy_rel*uy_rel + uz_rel*uz_rel

                    for k in Int32(1):Int32(39)
                        # Unshifted lattice velocity for equilibrium
                        cx_k = Float32(cx_arr[k]) - shift_x
                        cy_k = Float32(cy_arr[k]) - shift_y
                        cz_k = Float32(cz_arr[k]) - shift_z
                        w_k  = w_arr[k]

                        cu = cx_k*ux_rel + cy_k*uy_rel + cz_k*uz_rel
                        cu2 = cu * cu

                        # O(u²) terms
                        t2 = cu * inv_cs2 + 0.5f0 * cu2 * inv_cs4 - 0.5f0 * usq * inv_cs2

                        # O(u³) terms
                        t3 = cu2 * cu * inv_cs6 / 6.0f0 - cu * usq * inv_cs4 * 0.5f0

                        # O(u⁴) terms
                        t4 = cu2 * cu2 * inv_cs8 / 24.0f0 - cu2 * usq * inv_cs6 / 4.0f0 + usq * usq * inv_cs4 / 8.0f0

                        f_eq_k = rho * w_k * (1.0f0 + t2 + t3 + t4)
                        f_eq_out[x, y, z, b_idx, k] = max(f_eq_k, Float32(1e-10))
                    end

                else
                    # ══════════════════════════════════════════════════
                    # MODE 2: Fixed-Point Iteration (shifted lattice)
                    # ══════════════════════════════════════════════════
                    usq = ux_rel*ux_rel + uy_rel*uy_rel + uz_rel*uz_rel
                    dT = T_local - 1.0f0
                    dplus2_cs2 = 5.0f0 * cs2_val   # (D+2)·cs² for D=3

                    # Target moments from Maxwell-Boltzmann
                    m_target = MVector{13, Float32}(undef)
                    m_target[1]  = rho
                    m_target[2]  = rho * ux_rel
                    m_target[3]  = rho * uy_rel
                    m_target[4]  = rho * uz_rel
                    m_target[5]  = rho * (ux_rel * ux_rel + cs2_val * dT)
                    m_target[6]  = rho * (uy_rel * uy_rel + cs2_val * dT)
                    m_target[7]  = rho * (uz_rel * uz_rel + cs2_val * dT)
                    m_target[8]  = rho * ux_rel * uy_rel
                    m_target[9]  = rho * ux_rel * uz_rel
                    m_target[10] = rho * uy_rel * uz_rel
                    eflux_corr = usq + 5.0f0 * cs2_val * dT
                    m_target[11] = rho * ux_rel * eflux_corr
                    m_target[12] = rho * uy_rel * eflux_corr
                    m_target[13] = rho * uz_rel * eflux_corr

                    # Initial guess for λ from polynomial equilibrium
                    inv_cs2 = 1.0f0 / cs2_val
                    inv_cs4 = inv_cs2 * inv_cs2

                    lambda = MVector{13, Float32}(undef)
                    lambda[1]  = -0.5f0 * usq * inv_cs2
                    lambda[2]  = ux_rel * inv_cs2
                    lambda[3]  = uy_rel * inv_cs2
                    lambda[4]  = uz_rel * inv_cs2
                    lambda[5]  = 0.5f0 * inv_cs4 * ux_rel * ux_rel
                    lambda[6]  = 0.5f0 * inv_cs4 * uy_rel * uy_rel
                    lambda[7]  = 0.5f0 * inv_cs4 * uz_rel * uz_rel
                    lambda[8]  = inv_cs4 * ux_rel * uy_rel
                    lambda[9]  = inv_cs4 * ux_rel * uz_rel
                    lambda[10] = inv_cs4 * uy_rel * uz_rel
                    lambda[11] = 0.0f0
                    lambda[12] = 0.0f0
                    lambda[13] = 0.0f0

                    # Fixed-point iteration
                    f_eq_local = MVector{39, Float32}(undef)
                    F_FLOOR = Float32(1e-15)

                    for iter in Int32(1):max_iter
                        m_computed = MVector{13, Float32}(undef)
                        diag = MVector{13, Float32}(undef)
                        for mm in Int32(1):Int32(13)
                            m_computed[mm] = 0.0f0
                            diag[mm] = 0.0f0
                        end

                        for i in Int32(1):Int32(39)
                            cx_i = Float32(cx_arr[i]) - shift_x
                            cy_i = Float32(cy_arr[i]) - shift_y
                            cz_i = Float32(cz_arr[i]) - shift_z
                            w_i  = w_arr[i]
                            csq_i = cx_i*cx_i + cy_i*cy_i + cz_i*cz_i

                            a1  = 1.0f0
                            a2  = cx_i
                            a3  = cy_i
                            a4  = cz_i
                            a5  = cx_i*cx_i - cs2_val
                            a6  = cy_i*cy_i - cs2_val
                            a7  = cz_i*cz_i - cs2_val
                            a8  = cx_i*cy_i
                            a9  = cx_i*cz_i
                            a10 = cy_i*cz_i
                            a11 = cx_i * (csq_i - dplus2_cs2)
                            a12 = cy_i * (csq_i - dplus2_cs2)
                            a13 = cz_i * (csq_i - dplus2_cs2)

                            lda = lambda[1]*a1 + lambda[2]*a2 + lambda[3]*a3 + lambda[4]*a4 +
                                  lambda[5]*a5 + lambda[6]*a6 + lambda[7]*a7 +
                                  lambda[8]*a8 + lambda[9]*a9 + lambda[10]*a10 +
                                  lambda[11]*a11 + lambda[12]*a12 + lambda[13]*a13

                            lda_clamped = clamp(lda, -20.0f0, 20.0f0)
                            fi = rho * w_i * exp(lda_clamped)
                            fi = max(fi, F_FLOOR)
                            f_eq_local[i] = fi

                            m_computed[1]  += fi * a1
                            m_computed[2]  += fi * a2
                            m_computed[3]  += fi * a3
                            m_computed[4]  += fi * a4
                            m_computed[5]  += fi * a5
                            m_computed[6]  += fi * a6
                            m_computed[7]  += fi * a7
                            m_computed[8]  += fi * a8
                            m_computed[9]  += fi * a9
                            m_computed[10] += fi * a10
                            m_computed[11] += fi * a11
                            m_computed[12] += fi * a12
                            m_computed[13] += fi * a13

                            diag[1]  += fi * a1  * a1
                            diag[2]  += fi * a2  * a2
                            diag[3]  += fi * a3  * a3
                            diag[4]  += fi * a4  * a4
                            diag[5]  += fi * a5  * a5
                            diag[6]  += fi * a6  * a6
                            diag[7]  += fi * a7  * a7
                            diag[8]  += fi * a8  * a8
                            diag[9]  += fi * a9  * a9
                            diag[10] += fi * a10 * a10
                            diag[11] += fi * a11 * a11
                            diag[12] += fi * a12 * a12
                            diag[13] += fi * a13 * a13
                        end

                        res_norm_sq = 0.0f0
                        for mm in Int32(1):Int32(13)
                            r_mm = m_target[mm] - m_computed[mm]
                            res_norm_sq += r_mm * r_mm
                        end

                        if res_norm_sq < 1.0f-10 * rho * rho
                            break
                        end

                        for mm in Int32(1):Int32(13)
                            r_mm = m_target[mm] - m_computed[mm]
                            d_mm = diag[mm]
                            if d_mm > F_FLOOR
                                lambda[mm] += r_mm / d_mm
                            end
                        end
                    end

                    # Write to output
                    for k in Int32(1):Int32(39)
                        f_eq_out[x, y, z, b_idx, k] = max(f_eq_local[k], Float32(1e-10))
                    end
                end  # if max_iter == 0
            end  # if is_obs
        end  # @inbounds
    end
end
