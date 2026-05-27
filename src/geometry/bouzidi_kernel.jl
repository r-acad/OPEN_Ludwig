// # FILE: .\src\bouzidi_kernel.jl
using KernelAbstractions
using CUDA

"""
BOUZIDI_KERNEL.JL - GPU Correction Kernel

The Bouzidi interpolation scheme:
- For q < 0.5:  f_opp(x_f, t+1) = 2q * f_k(x_f, t*) + (1-2q) * f_k(x_ff, t*)
- For q >= 0.5: f_opp(x_f, t+1) = (1/2q) * f_k(x_f, t*) + (2q-1)/(2q) * f_opp(x_f, t*)
"""

@kernel function bouzidi_correction_kernel_fixed!(
    f_out,
    f_post_collision,
    obstacle,
    q_map,
    cell_block,
    cell_x,
    cell_y,
    cell_z,
    neighbor_table,
    block_size::Int32,
    cx_arr, cy_arr, cz_arr,
    w_arr,                       # pass193: lattice weights (used by wall_eq fallback)
    opp_arr,
    q_min_threshold::Float32,
    n_dirs::Int32,
    cell_offset::Int32,    # 0 for single-GPU; >0 shifts cell_idx for multi-GPU partitioning
    # Pass193: q<0.5 behind-cell fallback when x_ff is solid / OOB / no-neighbor.
    #   0 = legacy: f_ff = f_k → silently collapses to halfway BB. Pre-pass193 default.
    #   1 = wall_eq: f_ff = w_k * rho_f → continuum no-slip equilibrium at q→0.
    # See PASS193_DIAGNOSIS.md for the motivation.
    ff_fallback_mode::Int32
)
    cell_idx = @index(Global, Linear) + cell_offset

    @inbounds begin
        b_idx = cell_block[cell_idx]
        x = cell_x[cell_idx]
        y = cell_y[cell_idx]
        z = cell_z[cell_idx]

        # Lazy local density for the wall_eq fallback. Computed at most once
        # per boundary cell, only if the fallback actually fires.
        rho_f = 0.0f0
        rho_f_valid = false

        for k in 1:n_dirs
            q = Float32(q_map[x, y, z, b_idx, k])

            if q > q_min_threshold && q <= 1.0f0
                opp_k = opp_arr[k]

                # f_k at fluid node x_f (post-collision)
                f_k = f_post_collision[x, y, z, b_idx, k]

                if q < 0.5f0

                    # This is x_ff: the cell "behind" x_f
                    ncx = cx_arr[opp_k]
                    ncy = cy_arr[opp_k]
                    ncz = cz_arr[opp_k]

                    nx = x + ncx
                    ny = y + ncy
                    nz = z + ncz

                    f_ff = f_k
                    have_ff_support = false

                    if nx >= 1 && nx <= block_size && ny >= 1 && ny <= block_size && nz >= 1 && nz <= block_size
                        if !obstacle[nx, ny, nz, b_idx]
                            f_ff = f_post_collision[nx, ny, nz, b_idx, k]
                            have_ff_support = true
                        end
                    else
                        nb_off_x = (nx < 1) ? Int32(-1) : (nx > block_size ? Int32(1) : Int32(0))
                        nb_off_y = (ny < 1) ? Int32(-1) : (ny > block_size ? Int32(1) : Int32(0))
                        nb_off_z = (nz < 1) ? Int32(-1) : (nz > block_size ? Int32(1) : Int32(0))

                        dir_idx = (nb_off_x + Int32(1)) + (nb_off_y + Int32(1)) * Int32(3) + (nb_off_z + Int32(1)) * Int32(9) + Int32(1)
                        nb_block = neighbor_table[b_idx, dir_idx]

                        if nb_block > 0
                            nnx = nx < 1 ? nx + block_size : (nx > block_size ? nx - block_size : nx)
                            nny = ny < 1 ? ny + block_size : (ny > block_size ? ny - block_size : ny)
                            nnz = nz < 1 ? nz + block_size : (nz > block_size ? nz - block_size : nz)
                            if !obstacle[nnx, nny, nnz, nb_block]
                                f_ff = f_post_collision[nnx, nny, nnz, nb_block, k]
                                have_ff_support = true
                            end
                        end
                    end

                    # Pass193: when x_ff support is missing, replace the silent
                    # f_ff = f_k collapse (halfway BB) with the local no-slip
                    # equilibrium projection f_ff = w_k * rho_f. This removes
                    # the cell-pair-asymmetric injection mechanism diagnosed in
                    # PASS192_DIAGNOSIS.md (third-channel macroscopic Nyquist).
                    if (!have_ff_support) && ff_fallback_mode == Int32(1)
                        if !rho_f_valid
                            s = 0.0f0
                            for kk in 1:n_dirs
                                s += f_post_collision[x, y, z, b_idx, kk]
                            end
                            rho_f = s
                            rho_f_valid = true
                        end
                        f_ff = w_arr[k] * rho_f
                    elseif (!have_ff_support) && ff_fallback_mode == Int32(2)
                        f_ff = f_post_collision[x, y, z, b_idx, opp_k]
                    end

                    # Interpolation for q < 0.5
                    coeff1 = 2.0f0 * q
                    f_out[x, y, z, b_idx, opp_k] = coeff1 * f_k + (1.0f0 - coeff1) * f_ff

                else

                    # Interpolation for q >= 0.5
                    f_opp_post = f_post_collision[x, y, z, b_idx, opp_k]

                    inv_2q = 1.0f0 / (2.0f0 * q)
                    coeff2 = (2.0f0 * q - 1.0f0) * inv_2q

                    f_out[x, y, z, b_idx, opp_k] = inv_2q * f_k + coeff2 * f_opp_post
                end
            end
        end
    end
end

"""
    apply_bouzidi_correction!(f_out, f_post_collision, ...)

Apply Bouzidi boundary correction. Call AFTER the main stream-collide kernel.
"""
function apply_bouzidi_correction!(f_out, f_post_collision, obstacle,
                                   q_map, cell_block, cell_x, cell_y, cell_z, n_boundary_cells,
                                   neighbor_table,
                                   block_size::Int,
                                   cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu,
                                   q_min_threshold::Float32,
                                   backend;
                                   cell_offset::Int32 = Int32(0),
                                   ndrange_cells::Int = n_boundary_cells,
                                   ff_fallback_mode::Int32 = Int32(0))

    if ndrange_cells == 0
        return
    end

    kernel! = bouzidi_correction_kernel_fixed!(backend)
    kernel!(f_out, f_post_collision, obstacle,
            q_map,
            cell_block,
            cell_x,
            cell_y,
            cell_z,
            neighbor_table,
            Int32(block_size),
            cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu,
            q_min_threshold,
            N_DIRS,
            cell_offset,
            ff_fallback_mode,
            ndrange=(ndrange_cells,))
end

@kernel function bouzidi_missed_link_fix_kernel!(
    f_out,
    f_post_collision,
    obstacle,
    q_map,
    cell_block,
    cell_x,
    cell_y,
    cell_z,
    neighbor_table,
    block_size::Int32,
    cx_arr, cy_arr, cz_arr,
    w_arr,
    opp_arr,
    q_min_threshold::Float32,
    n_dirs::Int32,
    cell_offset::Int32,
    missed_link_fix_mode::Int32,
    missed_link_eq_blend::Float32,
    missed_link_delta_rel_cap::Float32,
    missed_link_delta_abs_cap::Float32
)
    cell_idx = @index(Global, Linear) + cell_offset

    @inbounds begin
        b_idx = cell_block[cell_idx]
        x = cell_x[cell_idx]
        y = cell_y[cell_idx]
        z = cell_z[cell_idx]

        rho_f = 0.0f0
        rho_f_valid = false

        for k in 1:n_dirs
            q = Float32(q_map[x, y, z, b_idx, k])
            q <= q_min_threshold || q > 1.0f0 || continue

            # If the opposite wall link is active, Bouzidi already wrote
            # population k via opp_k -> k. Only the double-missing case is
            # a true uncovered streamed population.
            opp_k = opp_arr[k]
            q_opp = Float32(q_map[x, y, z, b_idx, opp_k])
            if q_opp > q_min_threshold && q_opp <= 1.0f0
                continue
            end

            nx = x - cx_arr[k]
            ny = y - cy_arr[k]
            nz = z - cz_arr[k]

            upstream_solid = false
            if nx >= 1 && nx <= block_size && ny >= 1 && ny <= block_size && nz >= 1 && nz <= block_size
                upstream_solid = obstacle[nx, ny, nz, b_idx]
            else
                nb_off_x = (nx < 1) ? Int32(-1) : (nx > block_size ? Int32(1) : Int32(0))
                nb_off_y = (ny < 1) ? Int32(-1) : (ny > block_size ? Int32(1) : Int32(0))
                nb_off_z = (nz < 1) ? Int32(-1) : (nz > block_size ? Int32(1) : Int32(0))
                dir_idx = (nb_off_x + Int32(1)) + (nb_off_y + Int32(1)) * Int32(3) + (nb_off_z + Int32(1)) * Int32(9) + Int32(1)
                nb_block = neighbor_table[b_idx, dir_idx]

                if nb_block > 0
                    nnx = nx < 1 ? nx + block_size : (nx > block_size ? nx - block_size : nx)
                    nny = ny < 1 ? ny + block_size : (ny > block_size ? ny - block_size : ny)
                    nnz = nz < 1 ? nz + block_size : (nz > block_size ? nz - block_size : nz)
                    upstream_solid = obstacle[nnx, nny, nnz, nb_block]
                end
            end

            if upstream_solid
                if missed_link_fix_mode == Int32(1) || missed_link_fix_mode == Int32(3) || missed_link_fix_mode == Int32(4)
                    if !rho_f_valid
                        s = 0.0f0
                        for kk in 1:n_dirs
                            s += f_post_collision[x, y, z, b_idx, kk]
                        end
                        rho_f = s
                        rho_f_valid = true
                    end
                    wall_eq = w_arr[k] * rho_f
                    if missed_link_fix_mode == Int32(1)
                        f_out[x, y, z, b_idx, k] = wall_eq
                    else
                        bb = f_post_collision[x, y, z, b_idx, opp_k]
                        target = missed_link_eq_blend * wall_eq + (1.0f0 - missed_link_eq_blend) * bb
                        if missed_link_fix_mode == Int32(4)
                            base = f_out[x, y, z, b_idx, k]
                            scale = max(max(abs(base), abs(target)), 1.0f-12)
                            cap = max(missed_link_delta_abs_cap, missed_link_delta_rel_cap * scale)
                            delta = clamp(target - base, -cap, cap)
                            f_out[x, y, z, b_idx, k] = max(base + delta, 1.0f-12)
                        else
                            f_out[x, y, z, b_idx, k] = target
                        end
                    end
                elseif missed_link_fix_mode == Int32(2)
                    f_out[x, y, z, b_idx, k] = f_post_collision[x, y, z, b_idx, opp_k]
                end
            end
        end
    end
end

function apply_bouzidi_missed_link_fix!(f_out, f_post_collision, obstacle,
                                        q_map, cell_block, cell_x, cell_y, cell_z, n_boundary_cells,
                                        neighbor_table,
                                        block_size::Int,
                                        cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu,
                                        q_min_threshold::Float32,
                                        backend;
                                        cell_offset::Int32 = Int32(0),
                                        ndrange_cells::Int = n_boundary_cells,
                                        missed_link_fix_mode::Int32 = Int32(0),
                                        missed_link_eq_blend::Float32 = 0.35f0,
                                        missed_link_delta_rel_cap::Float32 = 0.08f0,
                                        missed_link_delta_abs_cap::Float32 = 2.0f-4)
    if ndrange_cells == 0
        return
    end

    kernel! = bouzidi_missed_link_fix_kernel!(backend)
    kernel!(f_out, f_post_collision, obstacle,
            q_map,
            cell_block,
            cell_x,
            cell_y,
            cell_z,
            neighbor_table,
            Int32(block_size),
            cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu,
            q_min_threshold,
            N_DIRS,
            cell_offset,
            missed_link_fix_mode,
            missed_link_eq_blend,
            missed_link_delta_rel_cap,
            missed_link_delta_abs_cap,
            ndrange=(ndrange_cells,))
end

@kernel function thermal_adiabatic_wall_reflection_kernel!(
    g_out,
    g_post_collision,
    q_map,
    cell_block,
    cell_x,
    cell_y,
    cell_z,
    opp_arr,
    q_min_threshold::Float32,
    n_dirs::Int32,
    cell_offset::Int32
)
    cell_idx = @index(Global, Linear) + cell_offset

    @inbounds begin
        b_idx = cell_block[cell_idx]
        x = cell_x[cell_idx]
        y = cell_y[cell_idx]
        z = cell_z[cell_idx]

        for k in 1:n_dirs
            q = Float32(q_map[x, y, z, b_idx, k])

            if q > q_min_threshold && q <= 1.0f0
                opp_k = opp_arr[k]
                g_reflected = g_post_collision[x, y, z, b_idx, k]
                if g_reflected == g_reflected
                    g_out[x, y, z, b_idx, opp_k] = max(g_reflected, Float32(1e-10))
                end
            end
        end
    end
end

"""
    apply_thermal_adiabatic_bouzidi_correction!(g_out, g_post_collision, ...)

Apply zero-normal-heat-flux reflection on Bouzidi wall links for the thermal DDF.
The momentum BFL interpolation is intentionally not reused here: for an adiabatic
wall the thermal condition is no flux, so reflecting the outgoing thermal
population is the conservative and non-dispersive choice.
"""
function apply_thermal_adiabatic_bouzidi_correction!(g_out, g_post_collision,
                                                     q_map, cell_block, cell_x, cell_y, cell_z, n_boundary_cells,
                                                     opp_gpu,
                                                     q_min_threshold::Float32,
                                                     n_dirs::Int32,
                                                     backend;
                                                     cell_offset::Int32 = Int32(0),
                                                     ndrange_cells::Int = n_boundary_cells)

    if ndrange_cells == 0
        return
    end

    kernel! = thermal_adiabatic_wall_reflection_kernel!(backend)
    kernel!(g_out, g_post_collision,
            q_map,
            cell_block,
            cell_x,
            cell_y,
            cell_z,
            opp_gpu,
            q_min_threshold,
            n_dirs,
            cell_offset,
            ndrange=(ndrange_cells,))
end
