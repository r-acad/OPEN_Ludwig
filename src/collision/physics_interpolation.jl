using KernelAbstractions


# ────────────────────────────────────────────────────────────────────
# Cubic midpoint weights (Palabos-style):
#   For a fine cell at the midpoint between parent cells i and i+1,
#   the cubic Lagrange weights over 4 parent cells {i-1, i, i+1, i+2} are:
#     {-1/16, 9/16, 9/16, -1/16}
#   This gives C1 continuity (matching value AND derivative) at the midpoint.
# ────��───────────────────────────────────────────────────────────────
@inline function cubic_interp_1d(vm1::Float32, v0::Float32, v1::Float32, v2::Float32, w::Float32)
    # General cubic Lagrange at fractional position w in [0,1] between v0 and v1:
    #   L(w) = vm1*(-w*(w-1)*(w-2)/6) + v0*((w+1)*(w-1)*(w-2)/2)
    #        + v1*(-w*(w+1)*(w-2)/2)  + v2*(w*(w+1)*(w-1)/6)
    # At w=0.5 (midpoint), this reduces to: -1/16*vm1 + 9/16*v0 + 9/16*v1 - 1/16*v2
    a = -w * (w - 1.0f0) * (w - 2.0f0) / 6.0f0
    b = (w + 1.0f0) * (w - 1.0f0) * (w - 2.0f0) / 2.0f0
    c = -w * (w + 1.0f0) * (w - 2.0f0) / 2.0f0
    d = w * (w + 1.0f0) * (w - 1.0f0) / 6.0f0
    return a * vm1 + b * v0 + c * v1 + d * v2
end

# Fine-cell centers live at x_f = (i_f - 0.5) * dx_f with dx_f = dx_c / 2.
# Expressed in the parent cell-center index space, that becomes:
#   x_f / dx_c + 0.5 = 0.5 * i_f + 0.25
# The previous map omitted the +0.5 parent-center shift and sampled half a
# coarse cell too far toward the negative side.
@inline _fine_to_parent_interp_coord(fine_g::Int32) = Float32(fine_g) * 0.5f0 + 0.25f0

@inline function _parent_interp_bracket(p_cont::Float32, parent_n::Int32)
    if parent_n <= Int32(1)
        return Int32(1), Int32(1), 0.0f0
    end
    # Clamp the continuous parent coordinate before computing the bracket.
    # Without this, fine cells adjacent to a physical wall use wx/wy/wz < 0
    # or > 1 after the index clamp, i.e. an unintended extrapolation. That
    # shows up as wall-corner rails in temperature/schlieren slices.
    p_clamped = clamp(p_cont, 1.0f0, Float32(parent_n))
    i0 = clamp(floor(Int32, p_clamped), Int32(1), parent_n - Int32(1))
    i1 = i0 + Int32(1)
    return i0, i1, clamp(p_clamped - Float32(i0), 0.0f0, 1.0f0)
end

@inline function sample_parent_macro_for_fine_cell(
    parent_rho_new, parent_vel_new,
    parent_rho_old, parent_vel_old,
    parent_ptr,
    parent_dim_x::Int32, parent_dim_y::Int32, parent_dim_z::Int32,
    fine_gx::Int32, fine_gy::Int32, fine_gz::Int32,
    block_size::Int32,
    temporal_weight::Float32,
    use_temporal_interp::Int32
)
    px_cont = _fine_to_parent_interp_coord(fine_gx)
    py_cont = _fine_to_parent_interp_coord(fine_gy)
    pz_cont = _fine_to_parent_interp_coord(fine_gz)

    parent_nx = parent_dim_x * block_size
    parent_ny = parent_dim_y * block_size
    parent_nz = parent_dim_z * block_size
    px0, px1, wx = _parent_interp_bracket(px_cont, parent_nx)
    py0, py1, wy = _parent_interp_bracket(py_cont, parent_ny)
    pz0, pz1, wz = _parent_interp_bracket(pz_cont, parent_nz)

    @inline function get_macro(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = div(pgx - Int32(1), block_size) + Int32(1)
        pby = div(pgy - Int32(1), block_size) + Int32(1)
        pbz = div(pgz - Int32(1), block_size) + Int32(1)
        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)
                rho_v = parent_rho_new[plx, ply, plz, pb_idx]
                ux_v = parent_vel_new[plx, ply, plz, pb_idx, 1]
                uy_v = parent_vel_new[plx, ply, plz, pb_idx, 2]
                uz_v = parent_vel_new[plx, ply, plz, pb_idx, 3]
                if use_temporal_interp == Int32(1) && temporal_weight < 0.99f0
                    tw = temporal_weight
                    rho_v = parent_rho_old[plx, ply, plz, pb_idx] * (1.0f0 - tw) + rho_v * tw
                    ux_v = parent_vel_old[plx, ply, plz, pb_idx, 1] * (1.0f0 - tw) + ux_v * tw
                    uy_v = parent_vel_old[plx, ply, plz, pb_idx, 2] * (1.0f0 - tw) + uy_v * tw
                    uz_v = parent_vel_old[plx, ply, plz, pb_idx, 3] * (1.0f0 - tw) + uz_v * tw
                end
                return (rho_v, ux_v, uy_v, uz_v, true)
            end
        end
        return (1.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    end

    d000 = get_macro(px0, py0, pz0)
    d100 = get_macro(px1, py0, pz0)
    d010 = get_macro(px0, py1, pz0)
    d110 = get_macro(px1, py1, pz0)
    d001 = get_macro(px0, py0, pz1)
    d101 = get_macro(px1, py0, pz1)
    d011 = get_macro(px0, py1, pz1)
    d111 = get_macro(px1, py1, pz1)

    w000 = (1.0f0 - wx) * (1.0f0 - wy) * (1.0f0 - wz)
    w100 = wx * (1.0f0 - wy) * (1.0f0 - wz)
    w010 = (1.0f0 - wx) * wy * (1.0f0 - wz)
    w110 = wx * wy * (1.0f0 - wz)
    w001 = (1.0f0 - wx) * (1.0f0 - wy) * wz
    w101 = wx * (1.0f0 - wy) * wz
    w011 = (1.0f0 - wx) * wy * wz
    w111 = wx * wy * wz

    rho_acc = 0.0f0
    ux_acc = 0.0f0
    uy_acc = 0.0f0
    uz_acc = 0.0f0
    wsum = 0.0f0

    if d000[5]; rho_acc += w000 * d000[1]; ux_acc += w000 * d000[2]; uy_acc += w000 * d000[3]; uz_acc += w000 * d000[4]; wsum += w000; end
    if d100[5]; rho_acc += w100 * d100[1]; ux_acc += w100 * d100[2]; uy_acc += w100 * d100[3]; uz_acc += w100 * d100[4]; wsum += w100; end
    if d010[5]; rho_acc += w010 * d010[1]; ux_acc += w010 * d010[2]; uy_acc += w010 * d010[3]; uz_acc += w010 * d010[4]; wsum += w010; end
    if d110[5]; rho_acc += w110 * d110[1]; ux_acc += w110 * d110[2]; uy_acc += w110 * d110[3]; uz_acc += w110 * d110[4]; wsum += w110; end
    if d001[5]; rho_acc += w001 * d001[1]; ux_acc += w001 * d001[2]; uy_acc += w001 * d001[3]; uz_acc += w001 * d001[4]; wsum += w001; end
    if d101[5]; rho_acc += w101 * d101[1]; ux_acc += w101 * d101[2]; uy_acc += w101 * d101[3]; uz_acc += w101 * d101[4]; wsum += w101; end
    if d011[5]; rho_acc += w011 * d011[1]; ux_acc += w011 * d011[2]; uy_acc += w011 * d011[3]; uz_acc += w011 * d011[4]; wsum += w011; end
    if d111[5]; rho_acc += w111 * d111[1]; ux_acc += w111 * d111[2]; uy_acc += w111 * d111[3]; uz_acc += w111 * d111[4]; wsum += w111; end

    if wsum > 1.0f-12
        inv_w = 1.0f0 / wsum
        return (rho_acc * inv_w, ux_acc * inv_w, uy_acc * inv_w, uz_acc * inv_w, true)
    end
    return (1.0f0, 0.0f0, 0.0f0, 0.0f0, false)
end

@inline function sample_parent_pi_neq_for_fine_cell(
    parent_pi_neq,
    parent_ptr,
    parent_dim_x::Int32, parent_dim_y::Int32, parent_dim_z::Int32,
    fine_gx::Int32, fine_gy::Int32, fine_gz::Int32,
    block_size::Int32
)
    px_cont = _fine_to_parent_interp_coord(fine_gx)
    py_cont = _fine_to_parent_interp_coord(fine_gy)
    pz_cont = _fine_to_parent_interp_coord(fine_gz)

    parent_nx = parent_dim_x * block_size
    parent_ny = parent_dim_y * block_size
    parent_nz = parent_dim_z * block_size
    px0, px1, wx = _parent_interp_bracket(px_cont, parent_nx)
    py0, py1, wy = _parent_interp_bracket(py_cont, parent_ny)
    pz0, pz1, wz = _parent_interp_bracket(pz_cont, parent_nz)

    @inline function get_pi(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)
        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)
                return (
                    parent_pi_neq[plx, ply, plz, pb_idx, 1],
                    parent_pi_neq[plx, ply, plz, pb_idx, 2],
                    parent_pi_neq[plx, ply, plz, pb_idx, 3],
                    parent_pi_neq[plx, ply, plz, pb_idx, 4],
                    parent_pi_neq[plx, ply, plz, pb_idx, 5],
                    parent_pi_neq[plx, ply, plz, pb_idx, 6],
                    true
                )
            end
        end
        return (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    end

    d000 = get_pi(px0, py0, pz0)
    d100 = get_pi(px1, py0, pz0)
    d010 = get_pi(px0, py1, pz0)
    d110 = get_pi(px1, py1, pz0)
    d001 = get_pi(px0, py0, pz1)
    d101 = get_pi(px1, py0, pz1)
    d011 = get_pi(px0, py1, pz1)
    d111 = get_pi(px1, py1, pz1)

    w000 = (1.0f0 - wx) * (1.0f0 - wy) * (1.0f0 - wz)
    w100 = wx * (1.0f0 - wy) * (1.0f0 - wz)
    w010 = (1.0f0 - wx) * wy * (1.0f0 - wz)
    w110 = wx * wy * (1.0f0 - wz)
    w001 = (1.0f0 - wx) * (1.0f0 - wy) * wz
    w101 = wx * (1.0f0 - wy) * wz
    w011 = (1.0f0 - wx) * wy * wz
    w111 = wx * wy * wz

    pxx = 0.0f0; pyy = 0.0f0; pzz = 0.0f0
    pxy = 0.0f0; pxz = 0.0f0; pyz = 0.0f0
    wsum = 0.0f0

    if d000[7]; pxx += w000*d000[1]; pyy += w000*d000[2]; pzz += w000*d000[3]; pxy += w000*d000[4]; pxz += w000*d000[5]; pyz += w000*d000[6]; wsum += w000; end
    if d100[7]; pxx += w100*d100[1]; pyy += w100*d100[2]; pzz += w100*d100[3]; pxy += w100*d100[4]; pxz += w100*d100[5]; pyz += w100*d100[6]; wsum += w100; end
    if d010[7]; pxx += w010*d010[1]; pyy += w010*d010[2]; pzz += w010*d010[3]; pxy += w010*d010[4]; pxz += w010*d010[5]; pyz += w010*d010[6]; wsum += w010; end
    if d110[7]; pxx += w110*d110[1]; pyy += w110*d110[2]; pzz += w110*d110[3]; pxy += w110*d110[4]; pxz += w110*d110[5]; pyz += w110*d110[6]; wsum += w110; end
    if d001[7]; pxx += w001*d001[1]; pyy += w001*d001[2]; pzz += w001*d001[3]; pxy += w001*d001[4]; pxz += w001*d001[5]; pyz += w001*d001[6]; wsum += w001; end
    if d101[7]; pxx += w101*d101[1]; pyy += w101*d101[2]; pzz += w101*d101[3]; pxy += w101*d101[4]; pxz += w101*d101[5]; pyz += w101*d101[6]; wsum += w101; end
    if d011[7]; pxx += w011*d011[1]; pyy += w011*d011[2]; pzz += w011*d011[3]; pxy += w011*d011[4]; pxz += w011*d011[5]; pyz += w011*d011[6]; wsum += w011; end
    if d111[7]; pxx += w111*d111[1]; pyy += w111*d111[2]; pzz += w111*d111[3]; pxy += w111*d111[4]; pxz += w111*d111[5]; pyz += w111*d111[6]; wsum += w111; end

    if wsum > 1.0f-12
        inv_w = 1.0f0 / wsum
        return (pxx*inv_w, pyy*inv_w, pzz*inv_w, pxy*inv_w, pxz*inv_w, pyz*inv_w, true)
    end
    return (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, false)
end

@inline function interpolate_with_rescaling(
    parent_f_new, parent_rho_new, parent_vel_new,
    parent_f_old, parent_rho_old, parent_vel_old,
    parent_ptr,
    parent_dim_x::Int32, parent_dim_y::Int32, parent_dim_z::Int32,
    fine_gx::Int32, fine_gy::Int32, fine_gz::Int32,
    k::Int32, block_size::Int32,
    w_k::Float32, cx::Float32, cy::Float32, cz::Float32,
    tau_coarse::Float32, tau_fine::Float32,
    temporal_weight::Float32,
    use_temporal_interp::Int32,
    compressible_corr::Int32 = Int32(0),
    entropic_mode::Int32 = Int32(0)
)

    px_cont = _fine_to_parent_interp_coord(fine_gx)
    py_cont = _fine_to_parent_interp_coord(fine_gy)
    pz_cont = _fine_to_parent_interp_coord(fine_gz)

    parent_nx = parent_dim_x * block_size
    parent_ny = parent_dim_y * block_size
    parent_nz = parent_dim_z * block_size
    px0, px1, wx = _parent_interp_bracket(px_cont, parent_nx)
    py0, py1, wy = _parent_interp_bracket(py_cont, parent_ny)
    pz0, pz1, wz = _parent_interp_bracket(pz_cont, parent_nz)
    px0_cubic = px0
    py0_cubic = py0
    pz0_cubic = pz0
    px1_cubic = px1
    py1_cubic = py1
    pz1_cubic = pz1


    @inline function get_blended(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)

        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)

                f_new = parent_f_new[plx, ply, plz, pb_idx, k]
                rho_new = parent_rho_new[plx, ply, plz, pb_idx]
                ux_new = parent_vel_new[plx, ply, plz, pb_idx, 1]
                uy_new = parent_vel_new[plx, ply, plz, pb_idx, 2]
                uz_new = parent_vel_new[plx, ply, plz, pb_idx, 3]

                if use_temporal_interp == Int32(1) && temporal_weight < 0.99f0
                    f_old = parent_f_old[plx, ply, plz, pb_idx, k]
                    rho_old = parent_rho_old[plx, ply, plz, pb_idx]
                    ux_old = parent_vel_old[plx, ply, plz, pb_idx, 1]
                    uy_old = parent_vel_old[plx, ply, plz, pb_idx, 2]
                    uz_old = parent_vel_old[plx, ply, plz, pb_idx, 3]

                    tw = temporal_weight
                    return (f_old*(1.0f0-tw) + f_new*tw,
                            rho_old*(1.0f0-tw) + rho_new*tw,
                            ux_old*(1.0f0-tw) + ux_new*tw,
                            uy_old*(1.0f0-tw) + uy_new*tw,
                            uz_old*(1.0f0-tw) + uz_new*tw, true)
                end
                return (f_new, rho_new, ux_new, uy_new, uz_new, true)
            end
        end
        return (w_k, 1.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    end

    # ── Fetch macroscopic field from a parent cell (rho, u only) ──
    @inline function get_macro(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)
        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)
                rho_v = parent_rho_new[plx, ply, plz, pb_idx]
                ux_v = parent_vel_new[plx, ply, plz, pb_idx, 1]
                uy_v = parent_vel_new[plx, ply, plz, pb_idx, 2]
                uz_v = parent_vel_new[plx, ply, plz, pb_idx, 3]
                if use_temporal_interp == Int32(1) && temporal_weight < 0.99f0
                    tw = temporal_weight
                    rho_v = parent_rho_old[plx, ply, plz, pb_idx] * (1.0f0 - tw) + rho_v * tw
                    ux_v = parent_vel_old[plx, ply, plz, pb_idx, 1] * (1.0f0 - tw) + ux_v * tw
                    uy_v = parent_vel_old[plx, ply, plz, pb_idx, 2] * (1.0f0 - tw) + uy_v * tw
                    uz_v = parent_vel_old[plx, ply, plz, pb_idx, 3] * (1.0f0 - tw) + uz_v * tw
                end
                return (rho_v, ux_v, uy_v, uz_v, true)
            end
        end
        return (1.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    end

    # ── Cubic interpolation of macroscopic fields (rho, u) ──
    # Uses the Palabos-style cubic Lagrange stencil for C1 continuity at
    # refinement interfaces.  Reduces AMR banding artifacts by providing
    # a smoother equilibrium at the coarse-fine boundary.
    # The distribution f_k is still trilinearly interpolated (cost-effective)
    # because f_neq is rescaled via the cubic-interpolated equilibrium anyway.
    use_cubic =
        px0 - Int32(1) >= Int32(1) && px0 + Int32(2) <= parent_nx &&
        py0 - Int32(1) >= Int32(1) && py0 + Int32(2) <= parent_ny &&
        pz0 - Int32(1) >= Int32(1) && pz0 + Int32(2) <= parent_nz

    # ── Trilinear interpolation of f_k (always) ──
    d000 = get_blended(px0, py0, pz0)
    d100 = get_blended(px1, py0, pz0)
    d010 = get_blended(px0, py1, pz0)
    d110 = get_blended(px1, py1, pz0)
    d001 = get_blended(px0, py0, pz1)
    d101 = get_blended(px1, py0, pz1)
    d011 = get_blended(px0, py1, pz1)
    d111 = get_blended(px1, py1, pz1)

    v000 = d000
    v100 = d100[6] ? d100 : v000
    v010 = d010[6] ? d010 : v000
    v110 = d110[6] ? d110 : v000
    v001 = d001[6] ? d001 : v000
    v101 = d101[6] ? d101 : v000
    v011 = d011[6] ? d011 : v000
    v111 = d111[6] ? d111 : v000

    @inline function trilin(i)
        c00 = v000[i]*(1.0f0-wx) + v100[i]*wx
        c01 = v001[i]*(1.0f0-wx) + v101[i]*wx
        c10 = v010[i]*(1.0f0-wx) + v110[i]*wx
        c11 = v011[i]*(1.0f0-wx) + v111[i]*wx
        c0 = c00*(1.0f0-wy) + c10*wy
        c1 = c01*(1.0f0-wy) + c11*wy
        return c0*(1.0f0-wz) + c1*wz
    end

    f_int = trilin(1)

    # Validate cubic stencil: all 4×4×4 parent cells must lie in active parent
    # blocks, otherwise the cubic weighted sum would inject the (rho=1, u=0)
    # fallback from get_macro with non-zero weight — and because the stencil
    # reaches two cells toward +primary and only one toward −primary (it is
    # {px0-1, px0, px0+1, px0+2}), that injection is directional: it biases
    # the prolongated ρ/u on the +X/+Y/+Z faces of the AMR box only. That
    # manifested downstream as a dark-then-bright schlieren dipole at every
    # fine/halo outer face on one side but not the mirror side.
    cubic_all_valid = use_cubic
    if use_cubic
        for ix in Int32(-1):Int32(2), iy in Int32(-1):Int32(2), iz in Int32(-1):Int32(2)
            m = get_macro(px0 + ix, py0 + iy, pz0 + iz)
            if !m[5]
                cubic_all_valid = false
                break
            end
        end
    end

    if cubic_all_valid
        # Cubic Lagrange interpolation of macroscopic fields over 4×4×4 stencil.
        rho_int = 0.0f0
        ux_int = 0.0f0
        uy_int = 0.0f0
        uz_int = 0.0f0
        for ix in Int32(-1):Int32(2)
            px = px0 + ix
            for iy in Int32(-1):Int32(2)
                py = py0 + iy
                for iz in Int32(-1):Int32(2)
                    pz = pz0 + iz
                    m = get_macro(px, py, pz)
                    r, uxv, uyv, uzv, _ = m
                    # Separable cubic weights
                    wxv = ix == Int32(-1) ? (-wx*(wx-1.0f0)*(wx-2.0f0)/6.0f0) :
                          ix == Int32(0)  ? ((wx+1.0f0)*(wx-1.0f0)*(wx-2.0f0)/2.0f0) :
                          ix == Int32(1)  ? (-wx*(wx+1.0f0)*(wx-2.0f0)/2.0f0) :
                                            (wx*(wx+1.0f0)*(wx-1.0f0)/6.0f0)
                    wyv = iy == Int32(-1) ? (-wy*(wy-1.0f0)*(wy-2.0f0)/6.0f0) :
                          iy == Int32(0)  ? ((wy+1.0f0)*(wy-1.0f0)*(wy-2.0f0)/2.0f0) :
                          iy == Int32(1)  ? (-wy*(wy+1.0f0)*(wy-2.0f0)/2.0f0) :
                                            (wy*(wy+1.0f0)*(wy-1.0f0)/6.0f0)
                    wzv = iz == Int32(-1) ? (-wz*(wz-1.0f0)*(wz-2.0f0)/6.0f0) :
                          iz == Int32(0)  ? ((wz+1.0f0)*(wz-1.0f0)*(wz-2.0f0)/2.0f0) :
                          iz == Int32(1)  ? (-wz*(wz+1.0f0)*(wz-2.0f0)/2.0f0) :
                                            (wz*(wz+1.0f0)*(wz-1.0f0)/6.0f0)
                    w3 = wxv * wyv * wzv
                    rho_int += w3 * r
                    ux_int += w3 * uxv
                    uy_int += w3 * uyv
                    uz_int += w3 * uzv
                end
            end
        end
    else
        # Trilinear fallback: the trilinear path above already replaces invalid
        # corners with the central valid sample (v000 substitution), so this is
        # symmetric on +/- faces. Slightly lower order than cubic, but no
        # directional ρ=1/u=0 injection.
        rho_int = trilin(2)
        ux_int = trilin(3)
        uy_int = trilin(4)
        uz_int = trilin(5)
    end


    feq_int = calculate_equilibrium_auto(rho_int, ux_int, uy_int, uz_int, w_k, cx, cy, cz, compressible_corr)
    f_neq = f_int - feq_int

    tau_c = tau_coarse - 0.5f0
    tau_f = tau_fine - 0.5f0
    scale = tau_c > 1.0f-6 ? clamp(tau_f / tau_c, 0.01f0, 100.0f0) : 1.0f0

    # For the entropic (KBC) operator, the standard f_neq rescaling is incorrect
    # because the non-equilibrium part contains both a stress component (s, symmetric)
    # and a higher-order component (h, antisymmetric). The s part scales correctly
    # with tau_f/tau_c, but the h part relaxes at a cell-dependent rate 2*beta*alpha
    # which is unknown at the interface. Rescaling h with the viscous rate introduces
    # an antisymmetric error that produces checkerboard artifacts.
    #
    # entropic_mode == 1: equilibrium-only interpolation (VRAM-constrained fallback).
    #   Zeroes both s and h.  Mildly dissipative at interfaces but zero memory cost.
    #   The fine level's H-theorem solver reconstructs the non-equilibrium in ~1 step.
    #
    # For the full mirror-decomposed interpolation (preserves stress), use
    # interpolate_entropic_mirror() instead — see below.
    if entropic_mode == Int32(1)
        scale = 0.0f0
    end

    return feq_int + f_neq * scale
end


# ────────────────────────────────────────────────────────────────────
# Entropic mirror-decomposed interpolation (non-VRAM-constrained)
# ────────────────────────────────────────────────────────────────────
# This function interpolates BOTH direction k and its opposite k̄ from
# the parent grid, then decomposes f_neq into:
#   s_k = ½(f_neq_k + f_neq_k̄)  — mirror-symmetric (viscous stress)
#   h_k = ½(f_neq_k − f_neq_k̄)  — mirror-antisymmetric (higher-order)
#
# Only the symmetric part s is rescaled by tau_f/tau_c and kept.
# The antisymmetric part h is discarded because:
#   1. It relaxes at rate 2βα (unknown, cell-dependent) → wrong rescaling
#   2. It changes sign between k and k̄ → causes checkerboard if incorrectly scaled
#   3. The fine level's H-theorem solver reconstructs it in one collision step
#
# This is more accurate than equilibrium-only interpolation (entropic_mode=1)
# because it preserves the viscous stress tensor across refinement boundaries.
# Cost: 2× the parent memory reads per interpolated cell (reads both k and k̄).
# ────────────────────────────────────────────────────────────────────
@inline function interpolate_entropic_mirror(
    parent_f_new, parent_rho_new, parent_vel_new,
    parent_f_old, parent_rho_old, parent_vel_old,
    parent_ptr,
    parent_dim_x::Int32, parent_dim_y::Int32, parent_dim_z::Int32,
    fine_gx::Int32, fine_gy::Int32, fine_gz::Int32,
    k::Int32, k_opp::Int32, block_size::Int32,
    w_k::Float32, cx::Float32, cy::Float32, cz::Float32,
    w_kb::Float32, cx_b::Float32, cy_b::Float32, cz_b::Float32,
    tau_coarse::Float32, tau_fine::Float32,
    temporal_weight::Float32,
    use_temporal_interp::Int32,
    compressible_corr::Int32
)
    # ── Common parent coordinate mapping (shared for both k and k̄) ──
    px_cont = _fine_to_parent_interp_coord(fine_gx)
    py_cont = _fine_to_parent_interp_coord(fine_gy)
    pz_cont = _fine_to_parent_interp_coord(fine_gz)

    parent_nx = parent_dim_x * block_size
    parent_ny = parent_dim_y * block_size
    parent_nz = parent_dim_z * block_size
    px0, px1, wx = _parent_interp_bracket(px_cont, parent_nx)
    py0, py1, wy = _parent_interp_bracket(py_cont, parent_ny)
    pz0, pz1, wz = _parent_interp_bracket(pz_cont, parent_nz)

    # ── Fetch and blend for a given parent global position ──
    # Returns (f_k, f_kb, rho, ux, uy, uz, valid)
    @inline function get_blended_pair(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)

        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)

                fk_new  = parent_f_new[plx, ply, plz, pb_idx, k]
                fkb_new = parent_f_new[plx, ply, plz, pb_idx, k_opp]
                rho_new = parent_rho_new[plx, ply, plz, pb_idx]
                ux_new  = parent_vel_new[plx, ply, plz, pb_idx, 1]
                uy_new  = parent_vel_new[plx, ply, plz, pb_idx, 2]
                uz_new  = parent_vel_new[plx, ply, plz, pb_idx, 3]

                if use_temporal_interp == Int32(1) && temporal_weight < 0.99f0
                    fk_old  = parent_f_old[plx, ply, plz, pb_idx, k]
                    fkb_old = parent_f_old[plx, ply, plz, pb_idx, k_opp]
                    rho_old = parent_rho_old[plx, ply, plz, pb_idx]
                    ux_old  = parent_vel_old[plx, ply, plz, pb_idx, 1]
                    uy_old  = parent_vel_old[plx, ply, plz, pb_idx, 2]
                    uz_old  = parent_vel_old[plx, ply, plz, pb_idx, 3]

                    tw = temporal_weight
                    return (fk_old*(1.0f0-tw) + fk_new*tw,
                            fkb_old*(1.0f0-tw) + fkb_new*tw,
                            rho_old*(1.0f0-tw) + rho_new*tw,
                            ux_old*(1.0f0-tw) + ux_new*tw,
                            uy_old*(1.0f0-tw) + uy_new*tw,
                            uz_old*(1.0f0-tw) + uz_new*tw, true)
                end
                return (fk_new, fkb_new, rho_new, ux_new, uy_new, uz_new, true)
            end
        end
        return (w_k, w_kb, 1.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    end

    # ── Fetch macroscopic (rho, u) only from a parent cell ──
    @inline function get_macro_m(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)
        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)
                rho_v = parent_rho_new[plx, ply, plz, pb_idx]
                ux_v = parent_vel_new[plx, ply, plz, pb_idx, 1]
                uy_v = parent_vel_new[plx, ply, plz, pb_idx, 2]
                uz_v = parent_vel_new[plx, ply, plz, pb_idx, 3]
                if use_temporal_interp == Int32(1) && temporal_weight < 0.99f0
                    tw = temporal_weight
                    rho_v = parent_rho_old[plx, ply, plz, pb_idx] * (1.0f0 - tw) + rho_v * tw
                    ux_v = parent_vel_old[plx, ply, plz, pb_idx, 1] * (1.0f0 - tw) + ux_v * tw
                    uy_v = parent_vel_old[plx, ply, plz, pb_idx, 2] * (1.0f0 - tw) + uy_v * tw
                    uz_v = parent_vel_old[plx, ply, plz, pb_idx, 3] * (1.0f0 - tw) + uz_v * tw
                end
                return (rho_v, ux_v, uy_v, uz_v, true)
            end
        end
        return (1.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    end

    use_cubic =
        px0 - Int32(1) >= Int32(1) && px0 + Int32(2) <= parent_nx &&
        py0 - Int32(1) >= Int32(1) && py0 + Int32(2) <= parent_ny &&
        pz0 - Int32(1) >= Int32(1) && pz0 + Int32(2) <= parent_nz

    # ── Trilinear interpolation over 8 parent corners ──
    d000 = get_blended_pair(px0, py0, pz0)
    d100 = get_blended_pair(px1, py0, pz0)
    d010 = get_blended_pair(px0, py1, pz0)
    d110 = get_blended_pair(px1, py1, pz0)
    d001 = get_blended_pair(px0, py0, pz1)
    d101 = get_blended_pair(px1, py0, pz1)
    d011 = get_blended_pair(px0, py1, pz1)
    d111 = get_blended_pair(px1, py1, pz1)

    v000 = d000
    v100 = d100[7] ? d100 : v000
    v010 = d010[7] ? d010 : v000
    v110 = d110[7] ? d110 : v000
    v001 = d001[7] ? d001 : v000
    v101 = d101[7] ? d101 : v000
    v011 = d011[7] ? d011 : v000
    v111 = d111[7] ? d111 : v000

    @inline function trilin_m(i)
        c00 = v000[i]*(1.0f0-wx) + v100[i]*wx
        c01 = v001[i]*(1.0f0-wx) + v101[i]*wx
        c10 = v010[i]*(1.0f0-wx) + v110[i]*wx
        c11 = v011[i]*(1.0f0-wx) + v111[i]*wx
        c0 = c00*(1.0f0-wy) + c10*wy
        c1 = c01*(1.0f0-wy) + c11*wy
        return c0*(1.0f0-wz) + c1*wz
    end

    f_k_int  = trilin_m(1)   # interpolated f for direction k
    f_kb_int = trilin_m(2)   # interpolated f for direction k̄

    if use_cubic
        # Cubic Lagrange interpolation over the 4×4×4 parent stencil.
        # Applied to BOTH the macroscopic fields (ρ, u) and the raw populations
        # (f_k, f_k̄). Lagrava 2012 §3.7 shows that using linear/trilinear on f_neq
        # produces an O(1/N) pressure jump at the refinement interface and breaks
        # the global second-order accuracy of LBM; cubic is required for f_neq as
        # well as for ρ, u. We fetch everything from the blended-pair accessor in
        # a single cubic sweep so the 64 parent reads are shared between the two
        # interpolations (no extra memory traffic vs. the prior cubic-on-macros path).
        rho_int = 0.0f0
        ux_int = 0.0f0
        uy_int = 0.0f0
        uz_int = 0.0f0
        f_k_cubic = 0.0f0
        f_kb_cubic = 0.0f0
        for ix in Int32(-1):Int32(2)
            px = px0 + ix
            wxv = ix == Int32(-1) ? (-wx*(wx-1.0f0)*(wx-2.0f0)/6.0f0) :
                  ix == Int32(0)  ? ((wx+1.0f0)*(wx-1.0f0)*(wx-2.0f0)/2.0f0) :
                  ix == Int32(1)  ? (-wx*(wx+1.0f0)*(wx-2.0f0)/2.0f0) :
                                    (wx*(wx+1.0f0)*(wx-1.0f0)/6.0f0)
            for iy in Int32(-1):Int32(2)
                py = py0 + iy
                wyv = iy == Int32(-1) ? (-wy*(wy-1.0f0)*(wy-2.0f0)/6.0f0) :
                      iy == Int32(0)  ? ((wy+1.0f0)*(wy-1.0f0)*(wy-2.0f0)/2.0f0) :
                      iy == Int32(1)  ? (-wy*(wy+1.0f0)*(wy-2.0f0)/2.0f0) :
                                        (wy*(wy+1.0f0)*(wy-1.0f0)/6.0f0)
                for iz in Int32(-1):Int32(2)
                    pz = pz0 + iz
                    wzv = iz == Int32(-1) ? (-wz*(wz-1.0f0)*(wz-2.0f0)/6.0f0) :
                          iz == Int32(0)  ? ((wz+1.0f0)*(wz-1.0f0)*(wz-2.0f0)/2.0f0) :
                          iz == Int32(1)  ? (-wz*(wz+1.0f0)*(wz-2.0f0)/2.0f0) :
                                            (wz*(wz+1.0f0)*(wz-1.0f0)/6.0f0)
                    fk_p, fkb_p, r, uxv, uyv, uzv, _ = get_blended_pair(px, py, pz)
                    w3 = wxv * wyv * wzv
                    rho_int += w3 * r
                    ux_int += w3 * uxv
                    uy_int += w3 * uyv
                    uz_int += w3 * uzv
                    f_k_cubic  += w3 * fk_p
                    f_kb_cubic += w3 * fkb_p
                end
            end
        end
        f_k_int  = f_k_cubic
        f_kb_int = f_kb_cubic
    else
        rho_int = trilin_m(3)
        ux_int  = trilin_m(4)
        uy_int  = trilin_m(5)
        uz_int  = trilin_m(6)
    end

    # ── Equilibrium for both directions ──
    feq_k  = calculate_equilibrium_auto(rho_int, ux_int, uy_int, uz_int,
                 w_k, cx, cy, cz, compressible_corr)
    feq_kb = calculate_equilibrium_auto(rho_int, ux_int, uy_int, uz_int,
                 w_kb, cx_b, cy_b, cz_b, compressible_corr)

    # ── Non-equilibrium mirror decomposition ──
    # For entropic KBC, only the mirror-symmetric stress component should be
    # rescaled across levels. Rescaling the antisymmetric higher-order part with
    # the viscous factor injects a checkerboard mode that the fine level then
    # amplifies in the supersonic refined zone.
    f_neq_k  = f_k_int  - feq_k
    f_neq_kb = f_kb_int - feq_kb
    s_k = 0.5f0 * (f_neq_k + f_neq_kb)

    tau_c = tau_coarse - 0.5f0
    tau_f = tau_fine - 0.5f0
    scale = tau_c > 1.0f-6 ? clamp(tau_f / tau_c, 0.01f0, 100.0f0) : 1.0f0

    return max(feq_k + scale * s_k, Float32(1e-10))
end


# ────────────────────────────────────────────────────────────────────
# D3Q39 entropic mirror-decomposed interpolation
# ────────────────────────────────────────────────────────────────────
# Same algorithm as D3Q27 version above, but uses the polynomial
# D3Q39 equilibrium (calculate_equilibrium_d3q39) with cs² = 2/3.
# The mirror decomposition into s (symmetric/stress) and h (antisymmetric)
# is identical — only the equilibrium computation differs.
#
# Arguments are the same as interpolate_entropic_mirror(), with the addition
# of cs2 (speed of sound squared for D3Q39).
# ────────────────────────────────────────────────────────────────────
@inline function project_pi_neq_stress_mode(
    wk::Float32,
    cx::Float32, cy::Float32, cz::Float32,
    cs2::Float32,
    pxx::Float32, pyy::Float32, pzz::Float32,
    pxy::Float32, pxz::Float32, pyz::Float32
)
    # Regularized AMR transfers the hydrodynamic viscous stress, not the
    # isotropic second-order/energy residue.  In the athermal D3Q39 path there
    # is no thermal distribution carrying that trace consistently, so retaining
    # it aliases AMR transfer error into pressure/Mach bands.  Use the
    # deviatoric stress tensor for the population projection.
    tr = (pxx + pyy + pzz) * (1.0f0 / 3.0f0)
    pxx_d = pxx - tr
    pyy_d = pyy - tr
    pzz_d = pzz - tr
    qxx = cx * cx - cs2
    qyy = cy * cy - cs2
    qzz = cz * cz - cs2
    qxy = cx * cy
    qxz = cx * cz
    qyz = cy * cz
    contraction = qxx * pxx_d + qyy * pyy_d + qzz * pzz_d +
                  2.0f0 * (qxy * pxy + qxz * pxz + qyz * pyz)
    return wk * contraction / (2.0f0 * cs2 * cs2)
end

@inline function reconstruct_entropic_interface_population(
    feq_k::Float32,
    feq_kb::Float32,
    s_k::Float32,
    h_k::Float32,
    scale_s::Float32,
    scale_h_target::Float32,
    eps_pop::Float32
)
    base_k = feq_k + scale_s * s_k
    base_kb = feq_kb + scale_s * s_k

    if scale_h_target <= 0.0f0 || abs(h_k) <= eps_pop
        return max(base_k, eps_pop)
    end

    h_abs = abs(h_k)
    max_h_scale = scale_h_target

    if h_k > 0.0f0
        max_h_scale = min(max_h_scale, max(0.0f0, (base_kb - eps_pop) / max(h_abs, eps_pop)))
    else
        max_h_scale = min(max_h_scale, max(0.0f0, (base_k - eps_pop) / max(h_abs, eps_pop)))
    end

    return max(base_k + max_h_scale * h_k, eps_pop)
end

@inline function interpolate_entropic_mirror_d3q39(
    parent_f_new, parent_rho_new, parent_vel_new,
    parent_f_old, parent_rho_old, parent_vel_old,
    parent_ptr,
    parent_dim_x::Int32, parent_dim_y::Int32, parent_dim_z::Int32,
    fine_gx::Int32, fine_gy::Int32, fine_gz::Int32,
    k::Int32, k_opp::Int32, block_size::Int32,
    w_k::Float32, cx::Float32, cy::Float32, cz::Float32,
    w_kb::Float32, cx_b::Float32, cy_b::Float32, cz_b::Float32,
    tau_coarse::Float32, tau_fine::Float32,
    temporal_weight::Float32,
    use_temporal_interp::Int32,
    use_macro_temporal_interp::Int32,
    cs2::Float32,
    # Full lattice arrays for 13-moment equilibrium solver
    cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
    # Shifted lattice (Phase 3.2): shift vector for Galilean transform.
    # When shift=(0,0,0), reduces to standard behavior.
    shift_x::Float32=0.0f0, shift_y::Float32=0.0f0, shift_z::Float32=0.0f0,
    # Phase 4: parent temperature arrays for two-way thermal coupling
    use_parent_temperature::Int32=Int32(0),
    parent_temperature_new=nothing, parent_temperature_old=nothing,
    use_parent_pi_neq::Int32=Int32(0),
    parent_pi_neq=nothing,
    interface_h_scale::Float32=0.0f0,
    T_default::Float32=1.0f0,
    monotone_velocity::Int32=Int32(0),
    near_wall_eq_only::Int32=Int32(0),
    # Pass176 (Tier A item A2 — quadratic temporal interpolation).
    # Older snapshots of the parent macros: state at t=-dt_c (one parent step
    # ago). Combined with parent_rho_old (t=0) and parent_rho_new (t=+dt_c),
    # these give 3 anchor points for quadratic Lagrange temporal interpolation
    # at fine sub-cycle times. When nothing (default), the macro_temporal
    # branch falls back to standard linear blending — backward-compatible.
    parent_rho_older=nothing, parent_vel_older=nothing,
    parent_temperature_older=nothing,
    use_quadratic_temporal::Int32=Int32(0)
)
    px_cont = _fine_to_parent_interp_coord(fine_gx)
    py_cont = _fine_to_parent_interp_coord(fine_gy)
    pz_cont = _fine_to_parent_interp_coord(fine_gz)

    has_T = use_parent_temperature == Int32(1)
    has_pi = use_parent_pi_neq == Int32(1)
    parent_nx = parent_dim_x * block_size
    parent_ny = parent_dim_y * block_size
    parent_nz = parent_dim_z * block_size
    px0, px1, wx = _parent_interp_bracket(px_cont, parent_nx)
    py0, py1, wy = _parent_interp_bracket(py_cont, parent_ny)
    pz0, pz1, wz = _parent_interp_bracket(pz_cont, parent_nz)
    use_macro_temporal = use_macro_temporal_interp == Int32(1) &&
                         temporal_weight < 0.99f0
    # Pass154: when macro-temporal interpolation is requested, prefer it over
    # raw population time blending. Population blending can carry a parent
    # half-step basis mismatch into child halos; the macro path blends rho/u/T
    # and reconstructs populations from the local non-equilibrium transfer.
    use_full_temporal = use_temporal_interp == Int32(1) &&
                        temporal_weight < 0.99f0 &&
                        !use_macro_temporal

    # Returns (f_k, f_kb, rho, ux, uy, uz, T, valid) — 8-tuple
    @inline function get_parent_pair_direct_39(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)

        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)

                fk_new  = parent_f_new[plx, ply, plz, pb_idx, k]
                fkb_new = parent_f_new[plx, ply, plz, pb_idx, k_opp]
                rho_new = parent_rho_new[plx, ply, plz, pb_idx]
                ux_new  = parent_vel_new[plx, ply, plz, pb_idx, 1]
                uy_new  = parent_vel_new[plx, ply, plz, pb_idx, 2]
                uz_new  = parent_vel_new[plx, ply, plz, pb_idx, 3]
                T_new   = has_T ? parent_temperature_new[plx, ply, plz, pb_idx] : T_default

                if use_full_temporal
                    fk_old  = parent_f_old[plx, ply, plz, pb_idx, k]
                    fkb_old = parent_f_old[plx, ply, plz, pb_idx, k_opp]
                    rho_old = parent_rho_old[plx, ply, plz, pb_idx]
                    ux_old  = parent_vel_old[plx, ply, plz, pb_idx, 1]
                    uy_old  = parent_vel_old[plx, ply, plz, pb_idx, 2]
                    uz_old  = parent_vel_old[plx, ply, plz, pb_idx, 3]
                    T_old   = has_T ? parent_temperature_old[plx, ply, plz, pb_idx] : T_default

                    tw = temporal_weight
                    return (fk_old*(1.0f0-tw) + fk_new*tw,
                            fkb_old*(1.0f0-tw) + fkb_new*tw,
                            rho_old*(1.0f0-tw) + rho_new*tw,
                            ux_old*(1.0f0-tw) + ux_new*tw,
                            uy_old*(1.0f0-tw) + uy_new*tw,
                            uz_old*(1.0f0-tw) + uz_new*tw,
                            T_old*(1.0f0-tw) + T_new*tw, true)
                end
                if use_macro_temporal
                    rho_old = parent_rho_old[plx, ply, plz, pb_idx]
                    ux_old  = parent_vel_old[plx, ply, plz, pb_idx, 1]
                    uy_old  = parent_vel_old[plx, ply, plz, pb_idx, 2]
                    uz_old  = parent_vel_old[plx, ply, plz, pb_idx, 3]
                    T_old   = has_T ? parent_temperature_old[plx, ply, plz, pb_idx] : T_default
                    tw = temporal_weight
                    # Pass176: quadratic Lagrange in time through 3 anchors:
                    #   parent_*_older at t = -dt_c (1 parent step ago)
                    #   parent_*_old   at t =  0    (start of current step)
                    #   parent_*_new   at t = +dt_c (end of current step)
                    # Evaluate at t = tw·dt_c (fine substep time, tw ∈ [0,1]).
                    # Weights: w_older = tw(tw-1)/2, w_old = 1−tw², w_new = (tw+1)tw/2
                    # At tw=0.5: {-0.125, 0.75, 0.375} vs linear {0, 0.5, 0.5}.
                    # The difference is proportional to the 2nd time derivative
                    # of the parent state (zero for steady flow). Raises temporal
                    # continuity at substep boundaries from C⁰ to C¹.
                    if use_quadratic_temporal == Int32(1) && parent_rho_older !== nothing
                        rho_older_v = parent_rho_older[plx, ply, plz, pb_idx]
                        ux_older_v  = parent_vel_older[plx, ply, plz, pb_idx, 1]
                        uy_older_v  = parent_vel_older[plx, ply, plz, pb_idx, 2]
                        uz_older_v  = parent_vel_older[plx, ply, plz, pb_idx, 3]
                        T_older_v   = (has_T && parent_temperature_older !== nothing) ?
                                      parent_temperature_older[plx, ply, plz, pb_idx] : T_default
                        # Quadratic Lagrange weights: w_older negative (-0.125 at tw=0.5).
                        # This is mathematically interpolation but BEHAVIORALLY extrapolation
                        # when |∂²/∂t²| is large (e.g., during smoothstep ramp's curvature
                        # phase). Pass182: apply a per-field SOFT CLAMP to limit quadratic
                        # result to [min(old,new) − δ, max(old,new) + δ] with δ = 10% of
                        # |old−new|. This bounds the extrapolation overshoot while
                        # preserving full C¹ continuity in smooth temporal regions where
                        # the quadratic value naturally lies inside the bounded range.
                        # No step-gate needed — the clamp self-disables in transients.
                        w_older = tw * (tw - 1.0f0) * 0.5f0
                        w_old   = 1.0f0 - tw * tw
                        w_new   = (tw + 1.0f0) * tw * 0.5f0
                        @inline function _soft_clamp(q::Float32, v_old::Float32, v_new::Float32)
                            v_min = min(v_old, v_new)
                            v_max = max(v_old, v_new)
                            delta = 0.1f0 * max(v_max - v_min, 1.0f-6)
                            return clamp(q, v_min - delta, v_max + delta)
                        end
                        rho_q = w_older*rho_older_v + w_old*rho_old + w_new*rho_new
                        ux_q  = w_older*ux_older_v  + w_old*ux_old  + w_new*ux_new
                        uy_q  = w_older*uy_older_v  + w_old*uy_old  + w_new*uy_new
                        uz_q  = w_older*uz_older_v  + w_old*uz_old  + w_new*uz_new
                        T_q   = w_older*T_older_v   + w_old*T_old   + w_new*T_new
                        return (fk_new,
                                fkb_new,
                                max(_soft_clamp(rho_q, rho_old, rho_new), 0.01f0),
                                _soft_clamp(ux_q, ux_old, ux_new),
                                _soft_clamp(uy_q, uy_old, uy_new),
                                _soft_clamp(uz_q, uz_old, uz_new),
                                _soft_clamp(T_q,  T_old,  T_new), true)
                    end
                    # Linear fallback (no older array provided).
                    return (fk_new,
                            fkb_new,
                            rho_old*(1.0f0-tw) + rho_new*tw,
                            ux_old*(1.0f0-tw) + ux_new*tw,
                            uy_old*(1.0f0-tw) + uy_new*tw,
                            uz_old*(1.0f0-tw) + uz_new*tw,
                            T_old*(1.0f0-tw) + T_new*tw, true)
                end
                return (fk_new, fkb_new, rho_new, ux_new, uy_new, uz_new, T_new, true)
            end
        end
        return (w_k, w_kb, 1.0f0, 0.0f0, 0.0f0, 0.0f0, T_default, false)
    end

    @inline function get_blended_pair_39(pgx::Int32, pgy::Int32, pgz::Int32)
        fk_v, fkb_v, rho_v, ux_v, uy_v, uz_v, T_v, valid =
            get_parent_pair_direct_39(pgx, pgy, pgz)
        if valid
            return (fk_v, fkb_v, rho_v, ux_v, uy_v, uz_v, T_v, true)
        end

        # When the direct coarse donor is missing, keep the fallback centered on
        # the *nearest* valid parent shell only. Averaging over all surviving
        # context neighbors is symmetric only if the missing stencil is itself
        # symmetric; on truncated AMR frontiers it can lean toward the populated
        # side and produce upper/lower edge bias in the fine-level imprint.
        best_dist = Int32(4)
        @inbounds for dx in Int32(-1):Int32(1), dy in Int32(-1):Int32(1), dz in Int32(-1):Int32(1)
            if dx == Int32(0) && dy == Int32(0) && dz == Int32(0)
                continue
            end
            _, _, _, _, _, _, _, valid_n =
                get_parent_pair_direct_39(pgx + dx, pgy + dy, pgz + dz)
            if valid_n
                dist = abs(dx) + abs(dy) + abs(dz)
                best_dist = min(best_dist, dist)
            end
        end

        best_dist == Int32(4) && return (fk_v, fkb_v, rho_v, ux_v, uy_v, uz_v, T_v, false)

        fk_acc = 0.0f0
        fkb_acc = 0.0f0
        rho_acc = 0.0f0
        ux_acc = 0.0f0
        uy_acc = 0.0f0
        uz_acc = 0.0f0
        T_acc = 0.0f0
        donor_count = Int32(0)
        @inbounds for dx in Int32(-1):Int32(1), dy in Int32(-1):Int32(1), dz in Int32(-1):Int32(1)
            if dx == Int32(0) && dy == Int32(0) && dz == Int32(0)
                continue
            end
            dist = abs(dx) + abs(dy) + abs(dz)
            dist == best_dist || continue
            fk_n, fkb_n, rho_n, ux_n, uy_n, uz_n, T_n, valid_n =
                get_parent_pair_direct_39(pgx + dx, pgy + dy, pgz + dz)
            if valid_n
                fk_acc += fk_n
                fkb_acc += fkb_n
                rho_acc += rho_n
                ux_acc += ux_n
                uy_acc += uy_n
                uz_acc += uz_n
                T_acc += T_n
                donor_count += Int32(1)
            end
        end
        if donor_count > Int32(0)
            inv_w = 1.0f0 / Float32(donor_count)
            return (
                fk_acc * inv_w,
                fkb_acc * inv_w,
                rho_acc * inv_w,
                ux_acc * inv_w,
                uy_acc * inv_w,
                uz_acc * inv_w,
                T_acc * inv_w,
                true
            )
        end
        return (fk_v, fkb_v, rho_v, ux_v, uy_v, uz_v, T_v, false)
    end

    # Fetch (rho, ux, uy, uz, T) only from a parent cell
    @inline function get_macro_m_39(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)
        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)
                rho_v = parent_rho_new[plx, ply, plz, pb_idx]
                ux_v  = parent_vel_new[plx, ply, plz, pb_idx, 1]
                uy_v  = parent_vel_new[plx, ply, plz, pb_idx, 2]
                uz_v  = parent_vel_new[plx, ply, plz, pb_idx, 3]
                T_v   = has_T ? parent_temperature_new[plx, ply, plz, pb_idx] : T_default
                if use_macro_temporal
                    tw = temporal_weight
                    rho_v = parent_rho_old[plx, ply, plz, pb_idx] * (1.0f0 - tw) + rho_v * tw
                    ux_v  = parent_vel_old[plx, ply, plz, pb_idx, 1] * (1.0f0 - tw) + ux_v * tw
                    uy_v  = parent_vel_old[plx, ply, plz, pb_idx, 2] * (1.0f0 - tw) + uy_v * tw
                    uz_v  = parent_vel_old[plx, ply, plz, pb_idx, 3] * (1.0f0 - tw) + uz_v * tw
                    if has_T
                        T_v = parent_temperature_old[plx, ply, plz, pb_idx] * (1.0f0 - tw) + T_v * tw
                    end
                end
                return (rho_v, ux_v, uy_v, uz_v, T_v, true)
            end
        end
        return (1.0f0, 0.0f0, 0.0f0, 0.0f0, T_default, false)
    end

    @inline function get_pi_direct_39(pgx::Int32, pgy::Int32, pgz::Int32)
        if !has_pi
            return (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, false)
        end

        pbx = div(pgx - Int32(1), block_size) + Int32(1)
        pby = div(pgy - Int32(1), block_size) + Int32(1)
        pbz = div(pgz - Int32(1), block_size) + Int32(1)
        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)
                return (
                    parent_pi_neq[plx, ply, plz, pb_idx, 1],
                    parent_pi_neq[plx, ply, plz, pb_idx, 2],
                    parent_pi_neq[plx, ply, plz, pb_idx, 3],
                    parent_pi_neq[plx, ply, plz, pb_idx, 4],
                    parent_pi_neq[plx, ply, plz, pb_idx, 5],
                    parent_pi_neq[plx, ply, plz, pb_idx, 6],
                    true
                )
            end
        end
        return (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    end

    @inline function get_pi_m_39(pgx::Int32, pgy::Int32, pgz::Int32)
        pxx_v, pyy_v, pzz_v, pxy_v, pxz_v, pyz_v, valid =
            get_pi_direct_39(pgx, pgy, pgz)
        if valid
            return (pxx_v, pyy_v, pzz_v, pxy_v, pxz_v, pyz_v, true)
        end

        best_dist = Int32(4)
        @inbounds for dx in Int32(-1):Int32(1), dy in Int32(-1):Int32(1), dz in Int32(-1):Int32(1)
            if dx == Int32(0) && dy == Int32(0) && dz == Int32(0)
                continue
            end
            _, _, _, _, _, _, valid_n =
                get_pi_direct_39(pgx + dx, pgy + dy, pgz + dz)
            if valid_n
                dist = abs(dx) + abs(dy) + abs(dz)
                best_dist = min(best_dist, dist)
            end
        end

        best_dist == Int32(4) && return (pxx_v, pyy_v, pzz_v, pxy_v, pxz_v, pyz_v, false)

        pxx_acc = 0.0f0
        pyy_acc = 0.0f0
        pzz_acc = 0.0f0
        pxy_acc = 0.0f0
        pxz_acc = 0.0f0
        pyz_acc = 0.0f0
        donor_count = Int32(0)
        @inbounds for dx in Int32(-1):Int32(1), dy in Int32(-1):Int32(1), dz in Int32(-1):Int32(1)
            if dx == Int32(0) && dy == Int32(0) && dz == Int32(0)
                continue
            end
            dist = abs(dx) + abs(dy) + abs(dz)
            dist == best_dist || continue
            pxx_n, pyy_n, pzz_n, pxy_n, pxz_n, pyz_n, valid_n =
                get_pi_direct_39(pgx + dx, pgy + dy, pgz + dz)
            if valid_n
                pxx_acc += pxx_n
                pyy_acc += pyy_n
                pzz_acc += pzz_n
                pxy_acc += pxy_n
                pxz_acc += pxz_n
                pyz_acc += pyz_n
                donor_count += Int32(1)
            end
        end
        if donor_count > Int32(0)
            inv_w = 1.0f0 / Float32(donor_count)
            return (
                pxx_acc * inv_w,
                pyy_acc * inv_w,
                pzz_acc * inv_w,
                pxy_acc * inv_w,
                pxz_acc * inv_w,
                pyz_acc * inv_w,
                true
            )
        end
        return (pxx_v, pyy_v, pzz_v, pxy_v, pxz_v, pyz_v, false)
    end

    # Cubic Lagrange is always attempted — the accumulator now tracks the
    # per-stencil weight mass of valid parents (`cubic_w_sum`) and
    # normalizes at the end. Previously a boolean `use_cubic` guard cut
    # the cubic path entirely whenever the 4×4×4 stencil extended past
    # the parent grid (px0−1 < 1 or px0+2 > parent_nx), dropping to
    # trilinear for that cell. Trilinear has an O(1) pressure jump at
    # coarse–fine interfaces (Lagrava 2012 §3.7), so the fallback showed
    # up as stripes at the transverse domain walls and at the upstream
    # corners of every refinement level. Weighted renormalization keeps
    # the cubic accuracy everywhere except the pathological case where
    # the entire stencil is invalid (wsum → 0), in which case trilinear
    # is still a safe last resort.

    d000 = get_blended_pair_39(px0, py0, pz0)
    d100 = get_blended_pair_39(px1, py0, pz0)
    d010 = get_blended_pair_39(px0, py1, pz0)
    d110 = get_blended_pair_39(px1, py1, pz0)
    d001 = get_blended_pair_39(px0, py0, pz1)
    d101 = get_blended_pair_39(px1, py0, pz1)
    d011 = get_blended_pair_39(px0, py1, pz1)
    d111 = get_blended_pair_39(px1, py1, pz1)
    p000 = get_pi_m_39(px0, py0, pz0)
    p100 = get_pi_m_39(px1, py0, pz0)
    p010 = get_pi_m_39(px0, py1, pz0)
    p110 = get_pi_m_39(px1, py1, pz0)
    p001 = get_pi_m_39(px0, py0, pz1)
    p101 = get_pi_m_39(px1, py0, pz1)
    p011 = get_pi_m_39(px0, py1, pz1)
    p111 = get_pi_m_39(px1, py1, pz1)

    w000 = (1.0f0 - wx) * (1.0f0 - wy) * (1.0f0 - wz)
    w100 = wx * (1.0f0 - wy) * (1.0f0 - wz)
    w010 = (1.0f0 - wx) * wy * (1.0f0 - wz)
    w110 = wx * wy * (1.0f0 - wz)
    w001 = (1.0f0 - wx) * (1.0f0 - wy) * wz
    w101 = wx * (1.0f0 - wy) * wz
    w011 = (1.0f0 - wx) * wy * wz
    w111 = wx * wy * wz

    if near_wall_eq_only == Int32(1) &&
       d000[8] && d100[8] && d010[8] && d110[8] &&
       d001[8] && d101[8] && d011[8] && d111[8]
        rho_const = 0.125f0 * (d000[3] + d100[3] + d010[3] + d110[3] +
                               d001[3] + d101[3] + d011[3] + d111[3])
        ux_const = 0.125f0 * (d000[4] + d100[4] + d010[4] + d110[4] +
                              d001[4] + d101[4] + d011[4] + d111[4])
        uy_const = 0.125f0 * (d000[5] + d100[5] + d010[5] + d110[5] +
                              d001[5] + d101[5] + d011[5] + d111[5])
        uz_const = 0.125f0 * (d000[6] + d100[6] + d010[6] + d110[6] +
                              d001[6] + d101[6] + d011[6] + d111[6])
        T_const = 0.125f0 * (d000[7] + d100[7] + d010[7] + d110[7] +
                             d001[7] + d101[7] + d011[7] + d111[7])

        max_const_dev = 0.0f0
        max_const_dev = max(max_const_dev, abs(d000[3] - rho_const)); max_const_dev = max(max_const_dev, abs(d100[3] - rho_const))
        max_const_dev = max(max_const_dev, abs(d010[3] - rho_const)); max_const_dev = max(max_const_dev, abs(d110[3] - rho_const))
        max_const_dev = max(max_const_dev, abs(d001[3] - rho_const)); max_const_dev = max(max_const_dev, abs(d101[3] - rho_const))
        max_const_dev = max(max_const_dev, abs(d011[3] - rho_const)); max_const_dev = max(max_const_dev, abs(d111[3] - rho_const))
        max_const_dev = max(max_const_dev, abs(d000[4] - ux_const));  max_const_dev = max(max_const_dev, abs(d100[4] - ux_const))
        max_const_dev = max(max_const_dev, abs(d010[4] - ux_const));  max_const_dev = max(max_const_dev, abs(d110[4] - ux_const))
        max_const_dev = max(max_const_dev, abs(d001[4] - ux_const));  max_const_dev = max(max_const_dev, abs(d101[4] - ux_const))
        max_const_dev = max(max_const_dev, abs(d011[4] - ux_const));  max_const_dev = max(max_const_dev, abs(d111[4] - ux_const))
        max_const_dev = max(max_const_dev, abs(d000[5] - uy_const));  max_const_dev = max(max_const_dev, abs(d100[5] - uy_const))
        max_const_dev = max(max_const_dev, abs(d010[5] - uy_const));  max_const_dev = max(max_const_dev, abs(d110[5] - uy_const))
        max_const_dev = max(max_const_dev, abs(d001[5] - uy_const));  max_const_dev = max(max_const_dev, abs(d101[5] - uy_const))
        max_const_dev = max(max_const_dev, abs(d011[5] - uy_const));  max_const_dev = max(max_const_dev, abs(d111[5] - uy_const))
        max_const_dev = max(max_const_dev, abs(d000[6] - uz_const));  max_const_dev = max(max_const_dev, abs(d100[6] - uz_const))
        max_const_dev = max(max_const_dev, abs(d010[6] - uz_const));  max_const_dev = max(max_const_dev, abs(d110[6] - uz_const))
        max_const_dev = max(max_const_dev, abs(d001[6] - uz_const));  max_const_dev = max(max_const_dev, abs(d101[6] - uz_const))
        max_const_dev = max(max_const_dev, abs(d011[6] - uz_const));  max_const_dev = max(max_const_dev, abs(d111[6] - uz_const))
        max_const_dev = max(max_const_dev, abs(d000[7] - T_const));   max_const_dev = max(max_const_dev, abs(d100[7] - T_const))
        max_const_dev = max(max_const_dev, abs(d010[7] - T_const));   max_const_dev = max(max_const_dev, abs(d110[7] - T_const))
        max_const_dev = max(max_const_dev, abs(d001[7] - T_const));   max_const_dev = max(max_const_dev, abs(d101[7] - T_const))
        max_const_dev = max(max_const_dev, abs(d011[7] - T_const));   max_const_dev = max(max_const_dev, abs(d111[7] - T_const))

        if max_const_dev <= 2.0f-6
            lambda_const = solve_13mom_lambdas_d3q39(
                max(rho_const, 0.01f0),
                ux_const - shift_x,
                uy_const - shift_y,
                uz_const - shift_z,
                cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
                cs2, Int32(80), T_const, shift_x, shift_y, shift_z,
                100.0f0
            )
            mass_corr_const = compute_13mom_mass_correction_d3q39(
                max(rho_const, 0.01f0), lambda_const,
                cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
                cs2, shift_x, shift_y, shift_z
            )
            return max(
                mass_corr_const * eval_13mom_feq_single(
                    max(rho_const, 0.01f0),
                    lambda_const,
                    cx - shift_x,
                    cy - shift_y,
                    cz - shift_z,
                    w_k,
                    cs2
                ),
                Float32(1e-10)
            )
        end
    end

    @inline function trilin_39(i)
        accum = 0.0f0
        wsum = 0.0f0
        if d000[8]; accum += w000 * d000[i]; wsum += w000; end
        if d100[8]; accum += w100 * d100[i]; wsum += w100; end
        if d010[8]; accum += w010 * d010[i]; wsum += w010; end
        if d110[8]; accum += w110 * d110[i]; wsum += w110; end
        if d001[8]; accum += w001 * d001[i]; wsum += w001; end
        if d101[8]; accum += w101 * d101[i]; wsum += w101; end
        if d011[8]; accum += w011 * d011[i]; wsum += w011; end
        if d111[8]; accum += w111 * d111[i]; wsum += w111; end
        if wsum > Float32(1e-12)
            return accum / wsum
        end
        return d000[i]
    end

    @inline function trilin_pi_39(i)
        accum = 0.0f0
        wsum = 0.0f0
        if p000[7]; accum += w000 * p000[i]; wsum += w000; end
        if p100[7]; accum += w100 * p100[i]; wsum += w100; end
        if p010[7]; accum += w010 * p010[i]; wsum += w010; end
        if p110[7]; accum += w110 * p110[i]; wsum += w110; end
        if p001[7]; accum += w001 * p001[i]; wsum += w001; end
        if p101[7]; accum += w101 * p101[i]; wsum += w101; end
        if p011[7]; accum += w011 * p011[i]; wsum += w011; end
        if p111[7]; accum += w111 * p111[i]; wsum += w111; end
        if wsum > Float32(1e-12)
            return accum / wsum
        end
        return 0.0f0
    end

    f_k_int  = trilin_39(1)
    f_kb_int = trilin_39(2)
    rho_trilin = max(trilin_39(3), 0.01f0)
    ux_trilin = trilin_39(4)
    uy_trilin = trilin_39(5)
    uz_trilin = trilin_39(6)
    T_trilin = trilin_39(7)

    cubic_all_valid_39 =
        px0 - Int32(1) >= Int32(1) && px0 + Int32(2) <= parent_nx &&
        py0 - Int32(1) >= Int32(1) && py0 + Int32(2) <= parent_ny &&
        pz0 - Int32(1) >= Int32(1) && pz0 + Int32(2) <= parent_nz
    cubic_pi_all_valid_39 = cubic_all_valid_39
    if cubic_all_valid_39
        for ix in Int32(-1):Int32(2), iy in Int32(-1):Int32(2), iz in Int32(-1):Int32(2)
            _, _, _, _, _, _, _, valid = get_parent_pair_direct_39(px0 + ix, py0 + iy, pz0 + iz)
            if !valid
                cubic_all_valid_39 = false
                cubic_pi_all_valid_39 = false
                break
            end
            if has_pi
                _, _, _, _, _, _, pi_valid = get_pi_direct_39(px0 + ix, py0 + iy, pz0 + iz)
                if !pi_valid
                    cubic_pi_all_valid_39 = false
                end
            end
        end
    end

    have_cubic_macros = false
    have_cubic_pi = false
    pxx_cubic = 0.0f0
    pyy_cubic = 0.0f0
    pzz_cubic = 0.0f0
    pxy_cubic = 0.0f0
    pxz_cubic = 0.0f0
    pyz_cubic = 0.0f0
    # Cubic Lagrange interpolation over the 4×4×4 parent stencil.
    # Applied in a SINGLE sweep to: ρ, u, T (macros), f_k, f_k̄ (populations),
    # and Π_neq (stress tensor, 6 components) — so the 64 parent reads are
    # shared across all three. Lagrava 2012 §3.7 shows that trilinear/linear
    # interpolation of f_neq-equivalent quantities breaks global 2nd-order
    # LBM accuracy and produces an O(1/N) pressure jump at the refinement
    # interface; cubic is mandatory wherever at least part of the stencil is
    # inside the parent domain.
    #
    # Stencil cells that fall outside the parent grid or inside an inactive
    # block are substituted by the *center* parent (px0, py0, pz0), which is
    # guaranteed valid (px0/py0/pz0 are clamped to ≥ 1 above and every fine
    # cell has an active parent by `ensure_complete_parent_coverage!`).
    # Effect: the 1-D cubic weights continue to sum to exactly 1.0 (no
    # renormalization), so the interpolant is amplitude-preserving and
    # approaches the anchor value smoothly at the stencil edge.
    #
    # The earlier scheme excluded invalid cells from the sum and divided by
    # the remaining `cubic_w_sum`. Because cubic Lagrange weights include
    # negative lobes (w_{-1}, w_{+2} < 0 for wx ∈ (0,1)), dropping those
    # lobes makes Σw > 1 — so the renormalized interpolant undershoots the
    # true value at rate (Σw − 1). This bias repeated every 8 fine cells
    # (one coarse-cell spacing) and produced a visible comb pattern at the
    # top/bottom edges of every refinement box in x-direction slices.
    anchor_fk  = d000[1]
    anchor_fkb = d000[2]
    anchor_r   = d000[3]
    anchor_ux  = d000[4]
    anchor_uy  = d000[5]
    anchor_uz  = d000[6]
    anchor_T   = d000[7]
    anchor_valid = d000[8]
    anchor_pxx = p000[1]
    anchor_pyy = p000[2]
    anchor_pzz = p000[3]
    anchor_pxy = p000[4]
    anchor_pxz = p000[5]
    anchor_pyz = p000[6]
    anchor_pi_valid = p000[7]
    rho_cubic = 0.0f0
    ux_cubic = 0.0f0
    uy_cubic = 0.0f0
    uz_cubic = 0.0f0
    T_cubic = 0.0f0
    f_k_cubic = 0.0f0
    f_kb_cubic = 0.0f0
    cubic_any_valid = false
    cubic_pi_any_valid = false
    cubic_truncated_x = false
    for ix in Int32(-1):Int32(2)
        px = px0 + ix
        wxv = ix == Int32(-1) ? (-wx*(wx-1.0f0)*(wx-2.0f0)/6.0f0) :
              ix == Int32(0)  ? ((wx+1.0f0)*(wx-1.0f0)*(wx-2.0f0)/2.0f0) :
              ix == Int32(1)  ? (-wx*(wx+1.0f0)*(wx-2.0f0)/2.0f0) :
                                (wx*(wx+1.0f0)*(wx-1.0f0)/6.0f0)
        for iy in Int32(-1):Int32(2)
            py = py0 + iy
            wyv = iy == Int32(-1) ? (-wy*(wy-1.0f0)*(wy-2.0f0)/6.0f0) :
                  iy == Int32(0)  ? ((wy+1.0f0)*(wy-1.0f0)*(wy-2.0f0)/2.0f0) :
                  iy == Int32(1)  ? (-wy*(wy+1.0f0)*(wy-2.0f0)/2.0f0) :
                                    (wy*(wy+1.0f0)*(wy-1.0f0)/6.0f0)
            for iz in Int32(-1):Int32(2)
                pz = pz0 + iz
                wzv = iz == Int32(-1) ? (-wz*(wz-1.0f0)*(wz-2.0f0)/6.0f0) :
                      iz == Int32(0)  ? ((wz+1.0f0)*(wz-1.0f0)*(wz-2.0f0)/2.0f0) :
                      iz == Int32(1)  ? (-wz*(wz+1.0f0)*(wz-2.0f0)/2.0f0) :
                                        (wz*(wz+1.0f0)*(wz-1.0f0)/6.0f0)
                w3 = wxv * wyv * wzv
                fk_p, fkb_p, r, uxv, uyv, uzv, Tv, valid =
                    get_parent_pair_direct_39(px, py, pz)
                if !valid
                    if px < px0 || px > px1
                        cubic_truncated_x = true
                    end
                    # Higher-order cubic lobes should not borrow shell-averaged
                    # donors from outside the active parent patch. On truncated
                    # AMR x-faces that prints a one-coarse-cell cadence into the
                    # fine halo. Collapse the missing lobe back onto the nearest
                    # donor inside the local 2x2x2 parent cube instead; this
                    # preserves the cubic weight sum and degrades smoothly to a
                    # lower-order extension exactly on the truncated axis.
                    cpx = px < px0 ? px0 : (px > px1 ? px1 : px)
                    cpy = py < py0 ? py0 : (py > py1 ? py1 : py)
                    cpz = pz < pz0 ? pz0 : (pz > pz1 ? pz1 : pz)
                    fk_p, fkb_p, r, uxv, uyv, uzv, Tv, valid =
                        get_parent_pair_direct_39(cpx, cpy, cpz)
                    if !valid
                        fk_p, fkb_p, r, uxv, uyv, uzv, Tv, valid =
                            get_blended_pair_39(cpx, cpy, cpz)
                    end
                end
                if !valid
                    fk_p  = anchor_fk
                    fkb_p = anchor_fkb
                    r     = anchor_r
                    uxv   = anchor_ux
                    uyv   = anchor_uy
                    uzv   = anchor_uz
                    Tv    = anchor_T
                else
                    cubic_any_valid = true
                end
                rho_cubic += w3 * r
                ux_cubic  += w3 * uxv
                uy_cubic  += w3 * uyv
                uz_cubic  += w3 * uzv
                T_cubic   += w3 * Tv
                f_k_cubic  += w3 * fk_p
                f_kb_cubic += w3 * fkb_p
                if has_pi
                    pxx_p, pyy_p, pzz_p, pxy_p, pxz_p, pyz_p, pi_valid =
                        get_pi_direct_39(px, py, pz)
                    if !pi_valid
                        if px < px0 || px > px1
                            cubic_truncated_x = true
                        end
                        cpx = px < px0 ? px0 : (px > px1 ? px1 : px)
                        cpy = py < py0 ? py0 : (py > py1 ? py1 : py)
                        cpz = pz < pz0 ? pz0 : (pz > pz1 ? pz1 : pz)
                        pxx_p, pyy_p, pzz_p, pxy_p, pxz_p, pyz_p, pi_valid =
                            get_pi_direct_39(cpx, cpy, cpz)
                        if !pi_valid
                            pxx_p, pyy_p, pzz_p, pxy_p, pxz_p, pyz_p, pi_valid =
                                get_pi_m_39(cpx, cpy, cpz)
                        end
                    end
                    if !pi_valid
                        pxx_p = anchor_pxx
                        pyy_p = anchor_pyy
                        pzz_p = anchor_pzz
                        pxy_p = anchor_pxy
                        pxz_p = anchor_pxz
                        pyz_p = anchor_pyz
                    else
                        cubic_pi_any_valid = true
                    end
                    pxx_cubic += w3 * pxx_p
                    pyy_cubic += w3 * pyy_p
                    pzz_cubic += w3 * pzz_p
                    pxy_cubic += w3 * pxy_p
                    pxz_cubic += w3 * pxz_p
                    pyz_cubic += w3 * pyz_p
                end
            end
        end
    end
    # Weights sum to exactly 1 by construction, so no division is needed.
    # Cubic output is accepted below only when every direct parent donor exists;
    # otherwise the already-computed trilinear fallback is used.
    # Only use the D3Q39 cubic path when the entire parent stencil is direct
    # and active.  Truncated/anchor-extended cubic looked smooth in scalar
    # fields but left a derivative-level AMR footprint in vorticity/schlieren.
    # The domain builder now adds a parent donor halo around refined patches,
    # so valid AMR interfaces keep cubic support without one-sided substitutes.
    accept_cubic_macros = cubic_all_valid_39 && cubic_any_valid && anchor_valid
    accept_cubic_pi = has_pi && cubic_pi_all_valid_39 && cubic_pi_any_valid && anchor_pi_valid

    # Pass157: extend pass155's 4x2x4 support fallback to every single
    # truncated axis. The current YZ/XZ images show the strongest residual on
    # top/bottom AMR rails, i.e. the complementary 4x4x2 support case. Keep
    # cubic interpolation in the two fully-supported axes and use linear only
    # in the axis whose 4-point parent stencil is unavailable.
    #
    # Pass174g (SOTA roadmap Tier 3 / item 14, sub-task a): replaced cubic
    # Lagrange with Catmull-Rom cubic Hermite. Same 4-point stencil cost,
    # same call signature, but C¹ globally at parent cell boundaries instead
    # of C⁰. The Catmull-Rom slope at every parent cell center is the
    # central-difference (v[i+1] - v[i-1])/2, which is identical whether
    # computed from the left or right sliding stencil — so derivatives match
    # across stencil shifts (the source of the previous C⁰ break).
    #
    # Hermite basis at fractional position q ∈ [0,1] in the [v0, v1] interval:
    #   h00(q) = 2q³ − 3q² + 1     (value at v0)
    #   h10(q) = q³ − 2q² + q      (slope at v0)
    #   h01(q) = −2q³ + 3q²        (value at v1)
    #   h11(q) = q³ − q²           (slope at v1)
    # With Catmull-Rom slopes m0 = (v1−v(-1))/2, m1 = (v2−v0)/2, the per-axis
    # weight on each of the 4 stencil cells is:
    #   w(-1) = −h10/2          = (−q³ + 2q² − q) / 2
    #   w( 0) = h00 − h11/2     = (3q³ − 5q² + 2) / 2
    #   w( 1) = h01 + h10/2     = (−3q³ + 4q² + q) / 2
    #   w( 2) = h11/2           = (q³ − q²) / 2
    # At q=0.5 these reduce to {−1/16, 9/16, 9/16, −1/16}, identical to
    # cubic Lagrange at the midpoint (so old "Palabos midpoint" tests
    # remain bit-identical). At q=0.25 / 0.75 they differ: Hermite gives
    # MORE weight on the nearer point and LESS on the far points, which is
    # exactly what makes the result C¹ at parent cell boundaries.
    @inline function _lagrange4_axis_weight(q::Float32, offset::Int32)
        q2 = q * q
        q3 = q2 * q
        return offset == Int32(-1) ? ((-q3 + 2.0f0*q2 - q) * 0.5f0) :
               offset == Int32(0)  ? ((3.0f0*q3 - 5.0f0*q2 + 2.0f0) * 0.5f0) :
               offset == Int32(1)  ? ((-3.0f0*q3 + 4.0f0*q2 + q) * 0.5f0) :
                                      ((q3 - q2) * 0.5f0)
    end

    @inline function _tensor_axis_bounds_ok(linear_axis::Int32)
        x_ok = linear_axis == Int32(1) ?
               (px0 >= Int32(1) && px1 <= parent_nx) :
               (px0 - Int32(1) >= Int32(1) && px0 + Int32(2) <= parent_nx)
        y_ok = linear_axis == Int32(2) ?
               (py0 >= Int32(1) && py1 <= parent_ny) :
               (py0 - Int32(1) >= Int32(1) && py0 + Int32(2) <= parent_ny)
        z_ok = linear_axis == Int32(3) ?
               (pz0 >= Int32(1) && pz1 <= parent_nz) :
               (pz0 - Int32(1) >= Int32(1) && pz0 + Int32(2) <= parent_nz)
        return x_ok && y_ok && z_ok
    end

    @inline function _tensor_offset_active(offset::Int32, linear_axis::Int32, axis::Int32)
        return axis == linear_axis ? (offset == Int32(0) || offset == Int32(1)) : true
    end

    @inline function _tensor_axis_weight(q::Float32, offset::Int32,
                                         linear_axis::Int32, axis::Int32)
        return axis == linear_axis ?
               (offset == Int32(0) ? (1.0f0 - q) : q) :
               _lagrange4_axis_weight(q, offset)
    end

    @inline function _tensor_direct_valid(linear_axis::Int32)
        _tensor_axis_bounds_ok(linear_axis) || return false
        @inbounds for ix in Int32(-1):Int32(2), iy in Int32(-1):Int32(2), iz in Int32(-1):Int32(2)
            _tensor_offset_active(ix, linear_axis, Int32(1)) || continue
            _tensor_offset_active(iy, linear_axis, Int32(2)) || continue
            _tensor_offset_active(iz, linear_axis, Int32(3)) || continue
            _, _, _, _, _, _, _, valid =
                get_parent_pair_direct_39(px0 + ix, py0 + iy, pz0 + iz)
            valid || return false
        end
        return true
    end

    @inline function _tensor_pi_direct_valid(linear_axis::Int32)
        has_pi || return false
        _tensor_axis_bounds_ok(linear_axis) || return false
        @inbounds for ix in Int32(-1):Int32(2), iy in Int32(-1):Int32(2), iz in Int32(-1):Int32(2)
            _tensor_offset_active(ix, linear_axis, Int32(1)) || continue
            _tensor_offset_active(iy, linear_axis, Int32(2)) || continue
            _tensor_offset_active(iz, linear_axis, Int32(3)) || continue
            _, _, _, _, _, _, pi_valid =
                get_pi_direct_39(px0 + ix, py0 + iy, pz0 + iz)
            pi_valid || return false
        end
        return true
    end

    tensor_macro_axis_count = Int32(0)
    tensor_pi_axis_count = Int32(0)
    rho_tensor_sum = 0.0f0
    ux_tensor_sum = 0.0f0
    uy_tensor_sum = 0.0f0
    uz_tensor_sum = 0.0f0
    T_tensor_sum = 0.0f0
    fk_tensor_sum = 0.0f0
    fkb_tensor_sum = 0.0f0
    pxx_tensor_sum = 0.0f0
    pyy_tensor_sum = 0.0f0
    pzz_tensor_sum = 0.0f0
    pxy_tensor_sum = 0.0f0
    pxz_tensor_sum = 0.0f0
    pyz_tensor_sum = 0.0f0

    # Pass178 REVERTED: the "symmetric corner stencil" change (`if false` to
    # skip the tensor-product axis-degraded fallback and fall directly to
    # pure trilinear) was a REGRESSION. It eliminated the original corner
    # lumps but introduced WORSE continuous halo bands along every AMR edge,
    # because trading C¹-in-2-axes (the old edge behavior) for C⁰-everywhere
    # at boundaries dragged ALL boundary cells down instead of pulling the
    # corners up. Restored to the original `!accept_cubic_macros` gate so
    # edges retain the cubic-in-2-axes fallback. Corner lumps remain — the
    # true fix is the Tier 3 mortar coupling (SOTA_ROADMAP item 14).
    if !accept_cubic_macros
        @inbounds for tensor_linear_axis in Int32(1):Int32(3)
            _tensor_direct_valid(tensor_linear_axis) || continue
            rho_tensor = 0.0f0
            ux_tensor = 0.0f0
            uy_tensor = 0.0f0
            uz_tensor = 0.0f0
            T_tensor = 0.0f0
            fk_tensor = 0.0f0
            fkb_tensor = 0.0f0
            pxx_tensor = 0.0f0
            pyy_tensor = 0.0f0
            pzz_tensor = 0.0f0
            pxy_tensor = 0.0f0
            pxz_tensor = 0.0f0
            pyz_tensor = 0.0f0
            tensor_any_valid = false
            tensor_pi_any_valid = false
            tensor_axis_pi_valid = _tensor_pi_direct_valid(tensor_linear_axis)

            @inbounds for ix in Int32(-1):Int32(2)
                _tensor_offset_active(ix, tensor_linear_axis, Int32(1)) || continue
                px = px0 + ix
                wxv = _tensor_axis_weight(wx, ix, tensor_linear_axis, Int32(1))
                for iy in Int32(-1):Int32(2)
                    _tensor_offset_active(iy, tensor_linear_axis, Int32(2)) || continue
                    py = py0 + iy
                    wyv = _tensor_axis_weight(wy, iy, tensor_linear_axis, Int32(2))
                    for iz in Int32(-1):Int32(2)
                        _tensor_offset_active(iz, tensor_linear_axis, Int32(3)) || continue
                        pz = pz0 + iz
                        wzv = _tensor_axis_weight(wz, iz, tensor_linear_axis, Int32(3))
                        w3 = wxv * wyv * wzv
                        fk_p, fkb_p, r, uxv, uyv, uzv, Tv, valid =
                            get_parent_pair_direct_39(px, py, pz)
                        if valid
                            tensor_any_valid = true
                            rho_tensor += w3 * r
                            ux_tensor += w3 * uxv
                            uy_tensor += w3 * uyv
                            uz_tensor += w3 * uzv
                            T_tensor += w3 * Tv
                            fk_tensor += w3 * fk_p
                            fkb_tensor += w3 * fkb_p
                        end
                        if tensor_axis_pi_valid
                            pxx_p, pyy_p, pzz_p, pxy_p, pxz_p, pyz_p, pi_valid =
                                get_pi_direct_39(px, py, pz)
                            if pi_valid
                                tensor_pi_any_valid = true
                                pxx_tensor += w3 * pxx_p
                                pyy_tensor += w3 * pyy_p
                                pzz_tensor += w3 * pzz_p
                                pxy_tensor += w3 * pxy_p
                                pxz_tensor += w3 * pxz_p
                                pyz_tensor += w3 * pyz_p
                            end
                        end
                    end
                end
            end

            if tensor_any_valid
                tensor_macro_axis_count += Int32(1)
                rho_tensor_sum += rho_tensor
                ux_tensor_sum += ux_tensor
                uy_tensor_sum += uy_tensor
                uz_tensor_sum += uz_tensor
                T_tensor_sum += T_tensor
                fk_tensor_sum += fk_tensor
                fkb_tensor_sum += fkb_tensor
            end
            if tensor_axis_pi_valid && tensor_pi_any_valid
                tensor_pi_axis_count += Int32(1)
                pxx_tensor_sum += pxx_tensor
                pyy_tensor_sum += pyy_tensor
                pzz_tensor_sum += pzz_tensor
                pxy_tensor_sum += pxy_tensor
                pxz_tensor_sum += pxz_tensor
                pyz_tensor_sum += pyz_tensor
            end
        end
    end

    if tensor_macro_axis_count > Int32(0) && anchor_valid
        inv_tensor_axes = 1.0f0 / Float32(tensor_macro_axis_count)
        rho_cubic = rho_tensor_sum * inv_tensor_axes
        ux_cubic = ux_tensor_sum * inv_tensor_axes
        uy_cubic = uy_tensor_sum * inv_tensor_axes
        uz_cubic = uz_tensor_sum * inv_tensor_axes
        T_cubic = T_tensor_sum * inv_tensor_axes
        f_k_cubic = fk_tensor_sum * inv_tensor_axes
        f_kb_cubic = fkb_tensor_sum * inv_tensor_axes
        cubic_any_valid = true
        accept_cubic_macros = true
    end
    if tensor_pi_axis_count > Int32(0) && anchor_pi_valid
        inv_tensor_pi_axes = 1.0f0 / Float32(tensor_pi_axis_count)
        pxx_cubic = pxx_tensor_sum * inv_tensor_pi_axes
        pyy_cubic = pyy_tensor_sum * inv_tensor_pi_axes
        pzz_cubic = pzz_tensor_sum * inv_tensor_pi_axes
        pxy_cubic = pxy_tensor_sum * inv_tensor_pi_axes
        pxz_cubic = pxz_tensor_sum * inv_tensor_pi_axes
        pyz_cubic = pyz_tensor_sum * inv_tensor_pi_axes
        cubic_pi_any_valid = true
        accept_cubic_pi = true
    end

    if accept_cubic_macros
        rho_int  = max(rho_cubic, 0.01f0)
        ux_int   = ux_cubic
        uy_int   = uy_cubic
        uz_int   = uz_cubic
        T_int    = T_cubic
        f_k_int  = f_k_cubic
        f_kb_int = f_kb_cubic
        have_cubic_macros = true
    else
        rho_int = rho_trilin
        ux_int  = ux_trilin
        uy_int  = uy_trilin
        uz_int  = uz_trilin
        T_int   = T_trilin
    end
    if accept_cubic_pi
        have_cubic_pi = true
    end

    # ── Monotone bounds preservation (local maximum principle) ──────────
    # Cubic Lagrange has negative outer lobes (weights −1/16) that produce
    # a small over/undershoot on any non-monotone parent profile. For a
    # transonic Ma=0.84 freestream the amplitude is O(1e-4), but flow-aligned
    # convection (Pe ≈ 80 along x) carries that seam across ~80 fine cells
    # before viscosity can smear it — producing the visible vertical band
    # at every refinement-box upstream face. The fix is to eliminate the
    # overshoot at its source rather than dampen it after the fact.
    #
    # Clamp every interpolated quantity to [min, max] across the 8 parents
    # of the local 2x2x2 inner cube. This is the standard finite-volume
    # "local bounds preserving" monotone-cubic result: the fine value is
    # always a convex combination of its 8 closest parents, so it cannot
    # overshoot. In smooth regions where the cubic already lies within
    # these bounds the clamp is a no-op and 3rd-order accuracy is preserved.
    # At non-monotone regions the clamp tightens the interpolant toward
    # trilinear, which is the correct behaviour (cubic isn't appropriate
    # there anyway).
    #
    # This supersedes the previous x-only "truncated-stencil fallback" and
    # "streamwise monotone-profile limiter": both were partial fixes that
    # only acted in x; bounds preservation acts in all directions simultaneously
    # and is symmetric in +x/-x/+y/-y/+z/-z. It does NOT touch Π_neq (stress
    # has no monotonicity property — it's a signed derivative tensor).
    if have_cubic_macros
        # Seed min/max with the anchor value, then fold in the other 7 cells
        # if they are valid. d000 is guaranteed valid by anchor_valid above.
        @inline function _mm(vmin, vmax, d, idx)
            if d[8]
                v = d[idx]
                return (min(vmin, v), max(vmax, v))
            end
            return (vmin, vmax)
        end

        # ρ bounds
        rho_min = d000[3]; rho_max = d000[3]
        rho_min, rho_max = _mm(rho_min, rho_max, d100, 3)
        rho_min, rho_max = _mm(rho_min, rho_max, d010, 3)
        rho_min, rho_max = _mm(rho_min, rho_max, d110, 3)
        rho_min, rho_max = _mm(rho_min, rho_max, d001, 3)
        rho_min, rho_max = _mm(rho_min, rho_max, d101, 3)
        rho_min, rho_max = _mm(rho_min, rho_max, d011, 3)
        rho_min, rho_max = _mm(rho_min, rho_max, d111, 3)
        rho_int = max(clamp(rho_int, rho_min, rho_max), 0.01f0)

        if monotone_velocity == Int32(1)
            ux_min = d000[4]; ux_max = d000[4]
            ux_min, ux_max = _mm(ux_min, ux_max, d100, 4)
            ux_min, ux_max = _mm(ux_min, ux_max, d010, 4)
            ux_min, ux_max = _mm(ux_min, ux_max, d110, 4)
            ux_min, ux_max = _mm(ux_min, ux_max, d001, 4)
            ux_min, ux_max = _mm(ux_min, ux_max, d101, 4)
            ux_min, ux_max = _mm(ux_min, ux_max, d011, 4)
            ux_min, ux_max = _mm(ux_min, ux_max, d111, 4)
            ux_int = clamp(ux_int, ux_min, ux_max)

            uy_min = d000[5]; uy_max = d000[5]
            uy_min, uy_max = _mm(uy_min, uy_max, d100, 5)
            uy_min, uy_max = _mm(uy_min, uy_max, d010, 5)
            uy_min, uy_max = _mm(uy_min, uy_max, d110, 5)
            uy_min, uy_max = _mm(uy_min, uy_max, d001, 5)
            uy_min, uy_max = _mm(uy_min, uy_max, d101, 5)
            uy_min, uy_max = _mm(uy_min, uy_max, d011, 5)
            uy_min, uy_max = _mm(uy_min, uy_max, d111, 5)
            uy_int = clamp(uy_int, uy_min, uy_max)

            uz_min = d000[6]; uz_max = d000[6]
            uz_min, uz_max = _mm(uz_min, uz_max, d100, 6)
            uz_min, uz_max = _mm(uz_min, uz_max, d010, 6)
            uz_min, uz_max = _mm(uz_min, uz_max, d110, 6)
            uz_min, uz_max = _mm(uz_min, uz_max, d001, 6)
            uz_min, uz_max = _mm(uz_min, uz_max, d101, 6)
            uz_min, uz_max = _mm(uz_min, uz_max, d011, 6)
            uz_min, uz_max = _mm(uz_min, uz_max, d111, 6)
            uz_int = clamp(uz_int, uz_min, uz_max)
        end

        # Optional monotone velocity reconstruction: bounds each component by
        # the enclosing parent values. This is a maximum-principle limiter
        # for parent-to-child halo reconstruction; it is disabled by default
        # — a fine halo cell sampled at a velocity extremum would lose cubic
        # and enabled only for AMR checkerboard isolation cases.
        # ρ still clamped (positivity required); T and f_k/f_kb still clamped.
        # The same block still clamps rho, T, and paired populations.
        # field smoothness (O(dx³·∂⁴u/∂x⁴), <1% of u_max in the worst-case
        # wing wake at SR=384). The collision step's α solver and variable_sigma
        # It does not alter Pi_neq or add artificial damping.

        # T bounds (index 7)
        T_min = d000[7]; T_max = d000[7]
        T_min, T_max = _mm(T_min, T_max, d100, 7)
        T_min, T_max = _mm(T_min, T_max, d010, 7)
        T_min, T_max = _mm(T_min, T_max, d110, 7)
        T_min, T_max = _mm(T_min, T_max, d001, 7)
        T_min, T_max = _mm(T_min, T_max, d101, 7)
        T_min, T_max = _mm(T_min, T_max, d011, 7)
        T_min, T_max = _mm(T_min, T_max, d111, 7)
        T_int = clamp(T_int, T_min, T_max)

        # f_k, f_k̄ bounds (indices 1, 2)
        fk_min = d000[1]; fk_max = d000[1]
        fk_min, fk_max = _mm(fk_min, fk_max, d100, 1)
        fk_min, fk_max = _mm(fk_min, fk_max, d010, 1)
        fk_min, fk_max = _mm(fk_min, fk_max, d110, 1)
        fk_min, fk_max = _mm(fk_min, fk_max, d001, 1)
        fk_min, fk_max = _mm(fk_min, fk_max, d101, 1)
        fk_min, fk_max = _mm(fk_min, fk_max, d011, 1)
        fk_min, fk_max = _mm(fk_min, fk_max, d111, 1)
        f_k_int = clamp(f_k_int, fk_min, fk_max)

        fkb_min = d000[2]; fkb_max = d000[2]
        fkb_min, fkb_max = _mm(fkb_min, fkb_max, d100, 2)
        fkb_min, fkb_max = _mm(fkb_min, fkb_max, d010, 2)
        fkb_min, fkb_max = _mm(fkb_min, fkb_max, d110, 2)
        fkb_min, fkb_max = _mm(fkb_min, fkb_max, d001, 2)
        fkb_min, fkb_max = _mm(fkb_min, fkb_max, d101, 2)
        fkb_min, fkb_max = _mm(fkb_min, fkb_max, d011, 2)
        fkb_min, fkb_max = _mm(fkb_min, fkb_max, d111, 2)
        f_kb_int = clamp(f_kb_int, fkb_min, fkb_max)
    end

    # Use the same 13-moment equilibrium path as the collision kernel so the
    # interface interpolation stays consistent with the entropic update.
    ux_rel = ux_int - shift_x
    uy_rel = uy_int - shift_y
    uz_rel = uz_int - shift_z
    # Relaxed Newton tolerance (100× looser than the collision kernel).
    # Tested vs. 1× (collision-kernel default) in the Step-200
    # diagnostic: the tight tolerance slightly WORSENED the seam
    # (8.8e-5 → 9.2e-5), so f_eq accuracy is not the bottleneck.
    # Keeping the fast tolerance for GPU throughput.
    lambda_eq = solve_13mom_lambdas_d3q39(
        rho_int, ux_rel, uy_rel, uz_rel,
        cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
        cs2, Int32(80), T_int, shift_x, shift_y, shift_z,
        100.0f0
    )
    mass_corr_eq = compute_13mom_mass_correction_d3q39(
        rho_int, lambda_eq,
        cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
        cs2, shift_x, shift_y, shift_z
    )

    feq_k = mass_corr_eq * eval_13mom_feq_single(
        rho_int, lambda_eq,
        cx - shift_x, cy - shift_y, cz - shift_z,
        w_k, cs2
    )
    feq_kb = mass_corr_eq * eval_13mom_feq_single(
        rho_int, lambda_eq,
        cx_b - shift_x, cy_b - shift_y, cz_b - shift_z,
        w_kb, cs2
    )

    if near_wall_eq_only == Int32(1)
        return max(feq_k, Float32(1e-10))
    end

    # ── Phase 1.2 — Moment-based temporal interpolation (Lagrava 2012 §3.5) ──
    # When temporal_interpolation is on, ρ, u, T are time-blended via
    # get_blended_pair_39 (returns values at t + temporal_weight·δt_c). The
    # fine-cell populations are then reconstructed from those time-blended
    # moments + the current Π_neq stress projection — NOT by blending raw
    # populations, which would inject non-equilibrium inconsistent with the
    # interpolated macros (Lagrava's explicit warning, §3.5 last paragraph).
    #
    # This replaces the earlier early-return at `use_macro_temporal` (which
    # dropped the stress entirely, leaving pure equilibrium) and the
    # `!use_full_temporal` gate on the Π path. Whenever Π_neq is available,
    # the projection is the right reconstruction regardless of temporal mode.
    # The small remaining O(δt) inaccuracy in Π_neq (not time-blended — we
    # use current Π, not pi_neq_old) is bounded and symmetric; vs. the
    # O(1) penalty of mixing populations across timesteps, this is a huge
    # net win.
    s_k = if has_pi
        if have_cubic_pi
            pxx_int = pxx_cubic
            pyy_int = pyy_cubic
            pzz_int = pzz_cubic
            pxy_int = pxy_cubic
            pxz_int = pxz_cubic
            pyz_int = pyz_cubic
        else
            pxx_int = trilin_pi_39(1)
            pyy_int = trilin_pi_39(2)
            pzz_int = trilin_pi_39(3)
            pxy_int = trilin_pi_39(4)
            pxz_int = trilin_pi_39(5)
            pyz_int = trilin_pi_39(6)
        end
        project_pi_neq_stress_mode(
            w_k,
            cx - shift_x, cy - shift_y, cz - shift_z,
            cs2,
            pxx_int, pyy_int, pzz_int,
            pxy_int, pxz_int, pyz_int
        )
    else
        # Fallback when Π_neq isn't tracked (rare with STRESS_TENSOR_TRANSFER=true).
        # Population mirror decomposition — works but carries temporal-blend
        # inconsistency when temporal_interpolation is on.
        f_neq_k  = f_k_int  - feq_k
        f_neq_kb = f_kb_int - feq_kb
        0.5f0 * (f_neq_k + f_neq_kb)
    end
    h_k = 0.5f0 * ((f_k_int - feq_k) - (f_kb_int - feq_kb))

    tau_c = tau_coarse - 0.5f0
    tau_f = tau_fine - 0.5f0
    scale = tau_c > 1.0f-6 ? clamp(tau_f / tau_c, 0.01f0, 100.0f0) : 1.0f0

    eps_pop = Float32(1e-10)
    if s_k < 0.0f0
        denom = max(-s_k, eps_pop)
        theta_k = (feq_k - eps_pop) / denom
        theta_kb = (feq_kb - eps_pop) / denom
        positivity_theta = max(0.0f0, min(theta_k, theta_kb))
        scale = min(scale, positivity_theta)
    end

    # Regularized AMR coupling: when Pi_neq is available the interface
    # transfers conserved moments plus second-order stress only. The mirror
    # h-mode is non-hydrodynamic; carrying it across refinement levels seeds
    # the level-local ringing seen in uniform-flow AMR tests.
    h_scale = has_pi ? 0.0f0 : clamp(interface_h_scale, 0.0f0, 1.0f0)
    return reconstruct_entropic_interface_population(
        feq_k,
        feq_kb,
        s_k,
        h_k,
        scale,
        h_scale,
        eps_pop
    )
end


# ────────────────────────────────────────────────────────────────────
# Thermal DDF interpolation (Phase 2/4b Frapolli)
# Same trilinear + non-equilibrium rescaling as flow, but uses the
# thermal equilibrium.
# Phase 4b: supports Frapolli D3Q39 model (frapolli_mode=1) where
#   g_eq = (Cv - D*cs²/2) * T * f_eq_D3Q39
# Legacy D3Q27 (frapolli_mode=0): g_eq = w_k * T * (1 + 3*c·u)
# ────────────────────────────────────────────────────────────────────
@inline function frapolli_thermal_targets(
    T::Float32, rho_raw::Float32,
    ux::Float32, uy::Float32, uz::Float32,
    Cv::Float32, cs2_thermal::Float32,
    shift_x::Float32, shift_y::Float32, shift_z::Float32
)
    coeff_g = Cv - 1.5f0 * cs2_thermal
    rho = max(rho_raw, 0.01f0)
    ux_rel = ux - shift_x
    uy_rel = uy - shift_y
    uz_rel = uz - shift_z
    K_eq = coeff_g * T * rho
    qx_eq = K_eq * ux_rel
    qy_eq = K_eq * uy_rel
    qz_eq = K_eq * uz_rel
    return K_eq, qx_eq, qy_eq, qz_eq
end

@inline function frapolli_noneq_moments_from_populations(
    parent_g,
    plx::Int32, ply::Int32, plz::Int32, pb_idx::Int32,
    T::Float32, rho::Float32,
    ux::Float32, uy::Float32, uz::Float32,
    Cv::Float32, cs2_thermal::Float32,
    shift_x::Float32, shift_y::Float32, shift_z::Float32,
    cx_arr_full, cy_arr_full, cz_arr_full
)
    g_sum = 0.0f0
    qx = 0.0f0
    qy = 0.0f0
    qz = 0.0f0
    for i in Int32(1):Int32(39)
        gi = parent_g[plx, ply, plz, pb_idx, i]
        cx_i = Float32(cx_arr_full[i]) - shift_x
        cy_i = Float32(cy_arr_full[i]) - shift_y
        cz_i = Float32(cz_arr_full[i]) - shift_z
        g_sum += gi
        qx += cx_i * gi
        qy += cy_i * gi
        qz += cz_i * gi
    end

    K_eq, qx_eq, qy_eq, qz_eq = frapolli_thermal_targets(
        T, rho, ux, uy, uz,
        Cv, cs2_thermal,
        shift_x, shift_y, shift_z
    )
    return g_sum - K_eq, qx - qx_eq, qy - qy_eq, qz - qz_eq
end

@inline function rescale_frapolli_kq_mode(
    geq_k::Float32, g_k::Float32, w_k::Float32,
    cx_k::Float32, cy_k::Float32, cz_k::Float32,
    T::Float32,
    ux::Float32, uy::Float32, uz::Float32,
    shift_x::Float32, shift_y::Float32, shift_z::Float32,
    K_neq::Float32, qx_neq::Float32, qy_neq::Float32, qz_neq::Float32,
    scale_f::Float32, scale_g::Float32
)
    _ = (g_k, ux, uy, uz, shift_x, shift_y, shift_z, K_neq, scale_f)

    # Pass106 showed that transferring the scalar K residual and the raw
    # population residual can amplify long-wavelength thermal columns at the
    # AMR boundary. Keep the equilibrium energy from the interpolated macro
    # state and transfer only a small odd heat-flux correction.
    q_transfer_strength = 0.25f0
    max_correction_fraction = 0.12f0
    T_safe = max(T, 0.05f0)
    scale_q = min(scale_g, 1.0f0) * q_transfer_strength
    q_corr = scale_q * w_k * (cx_k*qx_neq + cy_k*qy_neq + cz_k*qz_neq) / T_safe
    corr_cap = max_correction_fraction * max(abs(geq_k), Float32(1e-10))
    q_corr = clamp(q_corr, -corr_cap, corr_cap)
    return max(geq_k + q_corr, Float32(1e-10))
end

@inline function interpolate_thermal_with_rescaling(
    parent_g_new, parent_temperature_new, parent_rho_new, parent_vel_new, parent_kinetic_energy_new,
    parent_g_old, parent_temperature_old, parent_rho_old, parent_vel_old,
    parent_ptr,
    parent_dim_x::Int32, parent_dim_y::Int32, parent_dim_z::Int32,
    fine_gx::Int32, fine_gy::Int32, fine_gz::Int32,
    k::Int32, k_opp::Int32, block_size::Int32,
    w_k::Float32, cx::Float32, cy::Float32, cz::Float32,
    w_kb::Float32, cx_b::Float32, cy_b::Float32, cz_b::Float32,
    tau_g_coarse::Float32, tau_g_fine::Float32,
    tau_flow_coarse::Float32, tau_flow_fine::Float32,
    temporal_weight::Float32,
    use_temporal_interp::Int32,
    use_macro_temporal_interp::Int32,
    frapolli_mode::Int32 = Int32(0),
    Cv::Float32 = 0.0f0,
    cs2_thermal::Float32 = Float32(1.0 / 3.0),
    shift_x::Float32 = 0.0f0,
    shift_y::Float32 = 0.0f0,
    shift_z::Float32 = 0.0f0,
    cx_arr_full=nothing, cy_arr_full=nothing, cz_arr_full=nothing, w_arr_full=nothing
)
    px_cont = _fine_to_parent_interp_coord(fine_gx)
    py_cont = _fine_to_parent_interp_coord(fine_gy)
    pz_cont = _fine_to_parent_interp_coord(fine_gz)

    parent_nx = parent_dim_x * block_size
    parent_ny = parent_dim_y * block_size
    parent_nz = parent_dim_z * block_size
    px0, px1, wx = _parent_interp_bracket(px_cont, parent_nx)
    py0, py1, wy = _parent_interp_bracket(py_cont, parent_ny)
    pz0, pz1, wz = _parent_interp_bracket(pz_cont, parent_nz)

    shifted_lattice = abs(shift_x) + abs(shift_y) + abs(shift_z) > 1.0f-6
    use_macro_temporal = use_macro_temporal_interp == Int32(1) &&
                         temporal_weight < 0.99f0
    # Match flow prolongation: time-smooth thermal macros and reconstruct the
    # thermal populations instead of blending raw parent populations directly.
    use_full_temporal = use_temporal_interp == Int32(1) &&
                        temporal_weight < 0.99f0 &&
                        !use_macro_temporal
    @inline function get_blended_thermal_pair(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)

        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            pb_idx = parent_ptr[pbx, pby, pbz]
            if pb_idx > Int32(0)
                plx = (pgx - Int32(1)) % block_size + Int32(1)
                ply = (pgy - Int32(1)) % block_size + Int32(1)
                plz = (pgz - Int32(1)) % block_size + Int32(1)

                g_new = parent_g_new[plx, ply, plz, pb_idx, k]
                gk_new = parent_g_new[plx, ply, plz, pb_idx, k_opp]
                T_new = parent_temperature_new[plx, ply, plz, pb_idx]
                rho_new = parent_rho_new[plx, ply, plz, pb_idx]
                ux_new = parent_vel_new[plx, ply, plz, pb_idx, 1]
                uy_new = parent_vel_new[plx, ply, plz, pb_idx, 2]
                uz_new = parent_vel_new[plx, ply, plz, pb_idx, 3]
                Ekin_new = parent_kinetic_energy_new[plx, ply, plz, pb_idx]
                # Carry Frapolli thermal non-equilibrium diagnostics in moment
                # space. The reconstruction below keeps K equilibrium-only and
                # transfers a capped q correction; pass106 showed that moving
                # raw g_neq/K through this interface imprints thermal columns.
                need_kq_split = frapolli_mode == Int32(1)
                if use_full_temporal
                    g_old = parent_g_old[plx, ply, plz, pb_idx, k]
                    gk_old = parent_g_old[plx, ply, plz, pb_idx, k_opp]
                    T_old = parent_temperature_old[plx, ply, plz, pb_idx]
                    rho_old = parent_rho_old[plx, ply, plz, pb_idx]
                    ux_old = parent_vel_old[plx, ply, plz, pb_idx, 1]
                    uy_old = parent_vel_old[plx, ply, plz, pb_idx, 2]
                    uz_old = parent_vel_old[plx, ply, plz, pb_idx, 3]
                    tw = temporal_weight
                    if need_kq_split
                        K_new, qx_new, qy_new, qz_new = frapolli_noneq_moments_from_populations(
                            parent_g_new,
                            plx, ply, plz, pb_idx,
                            T_new, rho_new, ux_new, uy_new, uz_new,
                            Cv, cs2_thermal, shift_x, shift_y, shift_z,
                            cx_arr_full, cy_arr_full, cz_arr_full
                        )
                        K_old, qx_old, qy_old, qz_old = frapolli_noneq_moments_from_populations(
                            parent_g_old,
                            plx, ply, plz, pb_idx,
                            T_old, rho_old, ux_old, uy_old, uz_old,
                            Cv, cs2_thermal, shift_x, shift_y, shift_z,
                            cx_arr_full, cy_arr_full, cz_arr_full
                        )
                        return (g_old * (1.0f0 - tw) + g_new * tw,
                                gk_old * (1.0f0 - tw) + gk_new * tw,
                                T_old * (1.0f0 - tw) + T_new * tw,
                                rho_old * (1.0f0 - tw) + rho_new * tw,
                                ux_old * (1.0f0 - tw) + ux_new * tw,
                                uy_old * (1.0f0 - tw) + uy_new * tw,
                                uz_old * (1.0f0 - tw) + uz_new * tw,
                                Ekin_new,
                                K_old * (1.0f0 - tw) + K_new * tw,
                                qx_old * (1.0f0 - tw) + qx_new * tw,
                                qy_old * (1.0f0 - tw) + qy_new * tw,
                                qz_old * (1.0f0 - tw) + qz_new * tw,
                                true)
                    end
                    return (g_old * (1.0f0 - tw) + g_new * tw,
                            gk_old * (1.0f0 - tw) + gk_new * tw,
                            T_old * (1.0f0 - tw) + T_new * tw,
                            rho_old * (1.0f0 - tw) + rho_new * tw,
                            ux_old * (1.0f0 - tw) + ux_new * tw,
                            uy_old * (1.0f0 - tw) + uy_new * tw,
                            uz_old * (1.0f0 - tw) + uz_new * tw,
                            Ekin_new, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                            true)
                end
                if use_macro_temporal
                    T_old = parent_temperature_old[plx, ply, plz, pb_idx]
                    rho_old = parent_rho_old[plx, ply, plz, pb_idx]
                    ux_old = parent_vel_old[plx, ply, plz, pb_idx, 1]
                    uy_old = parent_vel_old[plx, ply, plz, pb_idx, 2]
                    uz_old = parent_vel_old[plx, ply, plz, pb_idx, 3]
                    tw = temporal_weight
                    if need_kq_split
                        K_new, qx_new, qy_new, qz_new = frapolli_noneq_moments_from_populations(
                            parent_g_new,
                            plx, ply, plz, pb_idx,
                            T_new, rho_new, ux_new, uy_new, uz_new,
                            Cv, cs2_thermal, shift_x, shift_y, shift_z,
                            cx_arr_full, cy_arr_full, cz_arr_full
                        )
                        K_old, qx_old, qy_old, qz_old = frapolli_noneq_moments_from_populations(
                            parent_g_old,
                            plx, ply, plz, pb_idx,
                            T_old, rho_old, ux_old, uy_old, uz_old,
                            Cv, cs2_thermal, shift_x, shift_y, shift_z,
                            cx_arr_full, cy_arr_full, cz_arr_full
                        )
                        return (g_new, gk_new,
                                T_old * (1.0f0 - tw) + T_new * tw,
                                rho_old * (1.0f0 - tw) + rho_new * tw,
                                ux_old * (1.0f0 - tw) + ux_new * tw,
                                uy_old * (1.0f0 - tw) + uy_new * tw,
                                uz_old * (1.0f0 - tw) + uz_new * tw,
                                Ekin_new,
                                K_old * (1.0f0 - tw) + K_new * tw,
                                qx_old * (1.0f0 - tw) + qx_new * tw,
                                qy_old * (1.0f0 - tw) + qy_new * tw,
                                qz_old * (1.0f0 - tw) + qz_new * tw,
                                true)
                    end
                    return (g_new, gk_new,
                            T_old * (1.0f0 - tw) + T_new * tw,
                            rho_old * (1.0f0 - tw) + rho_new * tw,
                            ux_old * (1.0f0 - tw) + ux_new * tw,
                            uy_old * (1.0f0 - tw) + uy_new * tw,
                            uz_old * (1.0f0 - tw) + uz_new * tw,
                            Ekin_new, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                            true)
                end
                if need_kq_split
                    K_new, qx_new, qy_new, qz_new = frapolli_noneq_moments_from_populations(
                        parent_g_new,
                        plx, ply, plz, pb_idx,
                        T_new, rho_new, ux_new, uy_new, uz_new,
                        Cv, cs2_thermal, shift_x, shift_y, shift_z,
                        cx_arr_full, cy_arr_full, cz_arr_full
                    )
                    return (g_new, gk_new, T_new, rho_new, ux_new, uy_new, uz_new, Ekin_new,
                            K_new, qx_new, qy_new, qz_new, true)
                end

                return (g_new, gk_new, T_new, rho_new, ux_new, uy_new, uz_new, Ekin_new,
                        0.0f0, 0.0f0, 0.0f0, 0.0f0, true)
            end
        end

        return (w_k, w_kb, 1.0f0, 1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                0.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    end

    @inline function direct_parent_thermal_valid(pgx::Int32, pgy::Int32, pgz::Int32)
        pbx = (pgx - Int32(1)) ÷ block_size + Int32(1)
        pby = (pgy - Int32(1)) ÷ block_size + Int32(1)
        pbz = (pgz - Int32(1)) ÷ block_size + Int32(1)

        if pbx >= Int32(1) && pbx <= parent_dim_x &&
           pby >= Int32(1) && pby <= parent_dim_y &&
           pbz >= Int32(1) && pbz <= parent_dim_z
            return parent_ptr[pbx, pby, pbz] > Int32(0)
        end

        return false
    end

    # Pass174g: replaced cubic Lagrange with Catmull-Rom cubic Hermite for C¹
    # continuity at parent cell boundaries. See the long comment on
    # _lagrange4_axis_weight above for the derivation. Function name kept as
    # `lagrange4_weights` so call sites and any external references don't
    # break. Returns 4 axis weights for stencil cells {i0-1, i0, i0+1, i0+2}.
    @inline function lagrange4_weights(x::Float32, i0::Int32)
        q = x - Float32(i0)             # fractional position in [0, 1]
        q2 = q * q
        q3 = q2 * q
        w0 = (-q3 + 2.0f0*q2 - q) * 0.5f0          # cell i0-1
        w1 = (3.0f0*q3 - 5.0f0*q2 + 2.0f0) * 0.5f0 # cell i0
        w2 = (-3.0f0*q3 + 4.0f0*q2 + q) * 0.5f0    # cell i0+1
        w3 = (q3 - q2) * 0.5f0                      # cell i0+2
        return (w0, w1, w2, w3)
    end

    @inline function thermal_geq_from_macro(T_int::Float32, rho_raw::Float32,
                                            ux_int::Float32, uy_int::Float32, uz_int::Float32)
        if frapolli_mode == Int32(1)
            rho_i = max(rho_raw, 0.01f0)
            ux_rel_i = ux_int - shift_x
            uy_rel_i = uy_int - shift_y
            uz_rel_i = uz_int - shift_z
            lambda_i = solve_13mom_lambdas_d3q39(
                rho_i, ux_rel_i, uy_rel_i, uz_rel_i,
                cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
                cs2_thermal, Int32(200), T_int, shift_x, shift_y, shift_z
            )
            mass_corr_i = compute_13mom_mass_correction_d3q39(
                rho_i, lambda_i,
                cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
                cs2_thermal, shift_x, shift_y, shift_z
            )
            f_eq_i = mass_corr_i * eval_13mom_feq_single(
                rho_i, lambda_i,
                cx - shift_x, cy - shift_y, cz - shift_z,
                w_k, cs2_thermal
            )
            coeff_g_i = Cv - 1.5f0 * cs2_thermal
            return max(coeff_g_i * T_int * f_eq_i, Float32(1e-10))
        end

        return max(calculate_thermal_equilibrium(T_int, ux_int, uy_int, uz_int,
                                                 w_k, cx, cy, cz), Float32(1e-10))
    end

    use_lagrange4 =
        px0 - Int32(1) >= Int32(1) && px0 + Int32(2) <= parent_nx &&
        py0 - Int32(1) >= Int32(1) && py0 + Int32(2) <= parent_ny &&
        pz0 - Int32(1) >= Int32(1) && pz0 + Int32(2) <= parent_nz

    lagrange4_all_direct_valid = use_lagrange4
    if lagrange4_all_direct_valid
        for iz in Int32(0):Int32(3), iy in Int32(0):Int32(3), ix in Int32(0):Int32(3)
            pgx = px0 - Int32(1) + ix
            pgy = py0 - Int32(1) + iy
            pgz = pz0 - Int32(1) + iz
            if !direct_parent_thermal_valid(pgx, pgy, pgz)
                lagrange4_all_direct_valid = false
            end
        end
    end

    if lagrange4_all_direct_valid
        wxs = lagrange4_weights(px_cont, px0)
        wys = lagrange4_weights(py_cont, py0)
        wzs = lagrange4_weights(pz_cont, pz0)

        g_int = 0.0f0
        gk_int = 0.0f0
        T_int = 0.0f0
        rho_int = 0.0f0
        ux_int = 0.0f0
        uy_int = 0.0f0
        uz_int = 0.0f0
        Ekin_int = 0.0f0
        Kneq_int = 0.0f0
        qxneq_int = 0.0f0
        qyneq_int = 0.0f0
        qzneq_int = 0.0f0
        all_valid = true

        for iz in Int32(0):Int32(3)
            pz = pz0 - Int32(1) + iz
            wzv = iz == Int32(0) ? wzs[1] : (iz == Int32(1) ? wzs[2] : (iz == Int32(2) ? wzs[3] : wzs[4]))
            for iy in Int32(0):Int32(3)
                py = py0 - Int32(1) + iy
                wyv = iy == Int32(0) ? wys[1] : (iy == Int32(1) ? wys[2] : (iy == Int32(2) ? wys[3] : wys[4]))
                for ix in Int32(0):Int32(3)
                    px = px0 - Int32(1) + ix
                    wxv = ix == Int32(0) ? wxs[1] : (ix == Int32(1) ? wxs[2] : (ix == Int32(2) ? wxs[3] : wxs[4]))
                    d = get_blended_thermal_pair(px, py, pz)
                    if d[13]
                        wxyz = wxv * wyv * wzv
                        g_int += wxyz * d[1]
                        gk_int += wxyz * d[2]
                        T_int += wxyz * d[3]
                        rho_int += wxyz * d[4]
                        ux_int += wxyz * d[5]
                        uy_int += wxyz * d[6]
                        uz_int += wxyz * d[7]
                        Ekin_int += wxyz * d[8]
                        Kneq_int += wxyz * d[9]
                        qxneq_int += wxyz * d[10]
                        qyneq_int += wxyz * d[11]
                        qzneq_int += wxyz * d[12]
                    else
                        all_valid = false
                    end
                end
            end
        end

        if all_valid
            if frapolli_mode == Int32(1)
                coeff_g = Cv - 1.5f0 * cs2_thermal
                ux_rel = ux_int - shift_x
                uy_rel = uy_int - shift_y
                uz_rel = uz_int - shift_z
                rho_int = max(rho_int, 0.01f0)
                lambda_eq = solve_13mom_lambdas_d3q39(
                    rho_int, ux_rel, uy_rel, uz_rel,
                    cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
                    cs2_thermal, Int32(200), T_int, shift_x, shift_y, shift_z
                )
                mass_corr_eq = compute_13mom_mass_correction_d3q39(
                    rho_int, lambda_eq,
                    cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
                    cs2_thermal, shift_x, shift_y, shift_z
                )
                f_eq_int = mass_corr_eq * eval_13mom_feq_single(
                    rho_int, lambda_eq,
                    cx - shift_x, cy - shift_y, cz - shift_z,
                    w_k, cs2_thermal
                )
                geq_int = coeff_g * T_int * f_eq_int
                f_eq_int_opp = mass_corr_eq * eval_13mom_feq_single(
                    rho_int, lambda_eq,
                    cx_b - shift_x, cy_b - shift_y, cz_b - shift_z,
                    w_kb, cs2_thermal
                )
                geq_int_opp = coeff_g * T_int * f_eq_int_opp
            else
                geq_int = calculate_thermal_equilibrium(T_int, ux_int, uy_int, uz_int, w_k, cx, cy, cz)
                geq_int_opp = calculate_thermal_equilibrium(T_int, ux_int, uy_int, uz_int, w_kb, cx_b, cy_b, cz_b)
            end

            g_neq = g_int - geq_int
            gk_neq = gk_int - geq_int_opp
            tau_gc = tau_g_coarse - 0.5f0
            tau_gf = tau_g_fine - 0.5f0
            scale_g = tau_gc > 1.0f-6 ? clamp(tau_gf / tau_gc, 0.01f0, 100.0f0) : 1.0f0
            tau_fc = tau_flow_coarse - 0.5f0
            tau_ff = tau_flow_fine - 0.5f0
            scale_f = tau_fc > 1.0f-6 ? clamp(tau_ff / tau_fc, 0.01f0, 100.0f0) : 1.0f0
            if shifted_lattice
                if frapolli_mode == Int32(1)
                    return rescale_frapolli_kq_mode(
                        geq_int, g_int, w_k,
                        cx - shift_x, cy - shift_y, cz - shift_z,
                        T_int, ux_int, uy_int, uz_int,
                        shift_x, shift_y, shift_z,
                        Kneq_int, qxneq_int, qyneq_int, qzneq_int,
                        scale_f, scale_g
                    )
                end
                odd_pair = 0.5f0 * (g_neq - gk_neq)
                odd_scaled = limit_pair_odd_mode(odd_pair * scale_g, geq_int, geq_int_opp, 0.8f0)
                return max(geq_int + odd_scaled, Float32(1e-10))
            end

            if frapolli_mode == Int32(1)
                return rescale_frapolli_kq_mode(
                    geq_int, g_int, w_k,
                    cx - shift_x, cy - shift_y, cz - shift_z,
                    T_int, ux_int, uy_int, uz_int,
                    shift_x, shift_y, shift_z,
                    Kneq_int, qxneq_int, qyneq_int, qzneq_int,
                    scale_f, scale_g
                )
            end

            odd_pair = 0.5f0 * (g_neq - gk_neq)
            odd_scaled = limit_pair_odd_mode(odd_pair * scale_g, geq_int, geq_int_opp, 0.8f0)
            return max(geq_int + odd_scaled, Float32(1e-10))
        end
    end

    # Match the flow path: if exactly one parent-stencil direction is support
    # limited, keep cubic in the two supported axes and linear only in the
    # limited axis. When more than one such tensor stencil is valid, average the
    # candidates so the fallback has no x/y/z precedence.
    # Pass174g: Catmull-Rom cubic Hermite (C¹ at parent cell boundaries),
    # matching the entropic D3Q39 flow path _lagrange4_axis_weight above.
    # Same 4-point stencil, same cost; C⁰ → C¹ globally. Keeps the function
    # name for call-site compatibility.
    @inline function _thermal_lagrange4_axis_weight(q::Float32, offset::Int32)
        q2 = q * q
        q3 = q2 * q
        return offset == Int32(-1) ? ((-q3 + 2.0f0*q2 - q) * 0.5f0) :
               offset == Int32(0)  ? ((3.0f0*q3 - 5.0f0*q2 + 2.0f0) * 0.5f0) :
               offset == Int32(1)  ? ((-3.0f0*q3 + 4.0f0*q2 + q) * 0.5f0) :
                                      ((q3 - q2) * 0.5f0)
    end

    @inline function _thermal_tensor_axis_bounds_ok(linear_axis::Int32)
        x_ok = linear_axis == Int32(1) ?
               (px0 >= Int32(1) && px1 <= parent_nx) :
               (px0 - Int32(1) >= Int32(1) && px0 + Int32(2) <= parent_nx)
        y_ok = linear_axis == Int32(2) ?
               (py0 >= Int32(1) && py1 <= parent_ny) :
               (py0 - Int32(1) >= Int32(1) && py0 + Int32(2) <= parent_ny)
        z_ok = linear_axis == Int32(3) ?
               (pz0 >= Int32(1) && pz1 <= parent_nz) :
               (pz0 - Int32(1) >= Int32(1) && pz0 + Int32(2) <= parent_nz)
        return x_ok && y_ok && z_ok
    end

    @inline function _thermal_tensor_offset_active(offset::Int32, linear_axis::Int32, axis::Int32)
        return axis == linear_axis ? (offset == Int32(0) || offset == Int32(1)) : true
    end

    @inline function _thermal_tensor_axis_weight(q::Float32, offset::Int32,
                                                 linear_axis::Int32, axis::Int32)
        return axis == linear_axis ?
               (offset == Int32(0) ? (1.0f0 - q) : q) :
               _thermal_lagrange4_axis_weight(q, offset)
    end

    thermal_tensor_axis_count = Int32(0)
    g_tensor_sum = 0.0f0
    gk_tensor_sum = 0.0f0
    T_tensor_sum = 0.0f0
    rho_tensor_sum = 0.0f0
    ux_tensor_sum = 0.0f0
    uy_tensor_sum = 0.0f0
    uz_tensor_sum = 0.0f0
    Ekin_tensor_sum = 0.0f0
    Kneq_tensor_sum = 0.0f0
    qxneq_tensor_sum = 0.0f0
    qyneq_tensor_sum = 0.0f0
    qzneq_tensor_sum = 0.0f0

    if !lagrange4_all_direct_valid
        @inbounds for linear_axis in Int32(1):Int32(3)
            _thermal_tensor_axis_bounds_ok(linear_axis) || continue
            axis_valid = true
            g_axis = 0.0f0
            gk_axis = 0.0f0
            T_axis = 0.0f0
            rho_axis = 0.0f0
            ux_axis = 0.0f0
            uy_axis = 0.0f0
            uz_axis = 0.0f0
            Ekin_axis = 0.0f0
            Kneq_axis = 0.0f0
            qxneq_axis = 0.0f0
            qyneq_axis = 0.0f0
            qzneq_axis = 0.0f0

            for ix in Int32(-1):Int32(2)
                _thermal_tensor_offset_active(ix, linear_axis, Int32(1)) || continue
                px = px0 + ix
                wxv = _thermal_tensor_axis_weight(wx, ix, linear_axis, Int32(1))
                for iy in Int32(-1):Int32(2)
                    _thermal_tensor_offset_active(iy, linear_axis, Int32(2)) || continue
                    py = py0 + iy
                    wyv = _thermal_tensor_axis_weight(wy, iy, linear_axis, Int32(2))
                    for iz in Int32(-1):Int32(2)
                        _thermal_tensor_offset_active(iz, linear_axis, Int32(3)) || continue
                        pz = pz0 + iz
                        wzv = _thermal_tensor_axis_weight(wz, iz, linear_axis, Int32(3))
                        d = get_blended_thermal_pair(px, py, pz)
                        if d[13]
                            wxyz = wxv * wyv * wzv
                            g_axis += wxyz * d[1]
                            gk_axis += wxyz * d[2]
                            T_axis += wxyz * d[3]
                            rho_axis += wxyz * d[4]
                            ux_axis += wxyz * d[5]
                            uy_axis += wxyz * d[6]
                            uz_axis += wxyz * d[7]
                            Ekin_axis += wxyz * d[8]
                            Kneq_axis += wxyz * d[9]
                            qxneq_axis += wxyz * d[10]
                            qyneq_axis += wxyz * d[11]
                            qzneq_axis += wxyz * d[12]
                        else
                            axis_valid = false
                        end
                    end
                end
            end

            if axis_valid
                thermal_tensor_axis_count += Int32(1)
                g_tensor_sum += g_axis
                gk_tensor_sum += gk_axis
                T_tensor_sum += T_axis
                rho_tensor_sum += rho_axis
                ux_tensor_sum += ux_axis
                uy_tensor_sum += uy_axis
                uz_tensor_sum += uz_axis
                Ekin_tensor_sum += Ekin_axis
                Kneq_tensor_sum += Kneq_axis
                qxneq_tensor_sum += qxneq_axis
                qyneq_tensor_sum += qyneq_axis
                qzneq_tensor_sum += qzneq_axis
            end
        end
    end

    if thermal_tensor_axis_count > Int32(0)
        inv_tensor_axes = 1.0f0 / Float32(thermal_tensor_axis_count)
        g_int = g_tensor_sum * inv_tensor_axes
        gk_int = gk_tensor_sum * inv_tensor_axes
        T_int = T_tensor_sum * inv_tensor_axes
        rho_int = rho_tensor_sum * inv_tensor_axes
        ux_int = ux_tensor_sum * inv_tensor_axes
        uy_int = uy_tensor_sum * inv_tensor_axes
        uz_int = uz_tensor_sum * inv_tensor_axes
        Ekin_int = Ekin_tensor_sum * inv_tensor_axes
        Kneq_int = Kneq_tensor_sum * inv_tensor_axes
        qxneq_int = qxneq_tensor_sum * inv_tensor_axes
        qyneq_int = qyneq_tensor_sum * inv_tensor_axes
        qzneq_int = qzneq_tensor_sum * inv_tensor_axes

        if frapolli_mode == Int32(1)
            coeff_g = Cv - 1.5f0 * cs2_thermal
            ux_rel = ux_int - shift_x
            uy_rel = uy_int - shift_y
            uz_rel = uz_int - shift_z
            rho_int = max(rho_int, 0.01f0)
            lambda_eq = solve_13mom_lambdas_d3q39(
                rho_int, ux_rel, uy_rel, uz_rel,
                cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
                cs2_thermal, Int32(200), T_int, shift_x, shift_y, shift_z
            )
            mass_corr_eq = compute_13mom_mass_correction_d3q39(
                rho_int, lambda_eq,
                cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
                cs2_thermal, shift_x, shift_y, shift_z
            )
            f_eq_int = mass_corr_eq * eval_13mom_feq_single(
                rho_int, lambda_eq,
                cx - shift_x, cy - shift_y, cz - shift_z,
                w_k, cs2_thermal
            )
            geq_int = coeff_g * T_int * f_eq_int
            tau_gc = tau_g_coarse - 0.5f0
            tau_gf = tau_g_fine - 0.5f0
            scale_g = tau_gc > 1.0f-6 ? clamp(tau_gf / tau_gc, 0.01f0, 100.0f0) : 1.0f0
            tau_fc = tau_flow_coarse - 0.5f0
            tau_ff = tau_flow_fine - 0.5f0
            scale_f = tau_fc > 1.0f-6 ? clamp(tau_ff / tau_fc, 0.01f0, 100.0f0) : 1.0f0
            return rescale_frapolli_kq_mode(
                geq_int, g_int, w_k,
                cx - shift_x, cy - shift_y, cz - shift_z,
                T_int, ux_int, uy_int, uz_int,
                shift_x, shift_y, shift_z,
                Kneq_int, qxneq_int, qyneq_int, qzneq_int,
                scale_f, scale_g
            )
        end

        geq_int = calculate_thermal_equilibrium(T_int, ux_int, uy_int, uz_int, w_k, cx, cy, cz)
        geq_opp = calculate_thermal_equilibrium(T_int, ux_int, uy_int, uz_int, w_kb, cx_b, cy_b, cz_b)
        if use_macro_temporal
            return max(geq_int, Float32(1e-10))
        end
        tau_gc = tau_g_coarse - 0.5f0
        tau_gf = tau_g_fine - 0.5f0
        scale_g = tau_gc > 1.0f-6 ? clamp(tau_gf / tau_gc, 0.01f0, 100.0f0) : 1.0f0
        odd_pair = 0.5f0 * ((g_int - geq_int) - (gk_int - geq_opp))
        odd_scaled = limit_pair_odd_mode(odd_pair * scale_g, geq_int, geq_opp, 0.8f0)
        return max(geq_int + odd_scaled, Float32(1e-10))
    end

    d000 = get_blended_thermal_pair(px0, py0, pz0)
    d100 = get_blended_thermal_pair(px1, py0, pz0)
    d010 = get_blended_thermal_pair(px0, py1, pz0)
    d110 = get_blended_thermal_pair(px1, py1, pz0)
    d001 = get_blended_thermal_pair(px0, py0, pz1)
    d101 = get_blended_thermal_pair(px1, py0, pz1)
    d011 = get_blended_thermal_pair(px0, py1, pz1)
    d111 = get_blended_thermal_pair(px1, py1, pz1)

    w000 = (1.0f0 - wx) * (1.0f0 - wy) * (1.0f0 - wz)
    w100 = wx * (1.0f0 - wy) * (1.0f0 - wz)
    w010 = (1.0f0 - wx) * wy * (1.0f0 - wz)
    w110 = wx * wy * (1.0f0 - wz)
    w001 = (1.0f0 - wx) * (1.0f0 - wy) * wz
    w101 = wx * (1.0f0 - wy) * wz
    w011 = (1.0f0 - wx) * wy * wz
    w111 = wx * wy * wz

    @inline function trilin_t(i)
        accum = 0.0f0
        wsum = 0.0f0
        if d000[13]; accum += w000 * d000[i]; wsum += w000; end
        if d100[13]; accum += w100 * d100[i]; wsum += w100; end
        if d010[13]; accum += w010 * d010[i]; wsum += w010; end
        if d110[13]; accum += w110 * d110[i]; wsum += w110; end
        if d001[13]; accum += w001 * d001[i]; wsum += w001; end
        if d101[13]; accum += w101 * d101[i]; wsum += w101; end
        if d011[13]; accum += w011 * d011[i]; wsum += w011; end
        if d111[13]; accum += w111 * d111[i]; wsum += w111; end
        if wsum > Float32(1e-12)
            return accum / wsum
        end
        return d000[i]
    end

    g_int = trilin_t(1)
    gk_int = trilin_t(2)
    T_int = trilin_t(3)
    rho_int = trilin_t(4)
    ux_int = trilin_t(5)
    uy_int = trilin_t(6)
    uz_int = trilin_t(7)
    Ekin_int = trilin_t(8)
    Kneq_int = trilin_t(9)
    qxneq_int = trilin_t(10)
    qyneq_int = trilin_t(11)
    qzneq_int = trilin_t(12)

    if frapolli_mode == Int32(1)
        coeff_g = Cv - 1.5f0 * cs2_thermal
        ux_rel = ux_int - shift_x
        uy_rel = uy_int - shift_y
        uz_rel = uz_int - shift_z
        rho_int = max(rho_int, 0.01f0)
        lambda_eq = solve_13mom_lambdas_d3q39(
            rho_int, ux_rel, uy_rel, uz_rel,
            cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
            cs2_thermal, Int32(200), T_int, shift_x, shift_y, shift_z
        )
        mass_corr_eq = compute_13mom_mass_correction_d3q39(
            rho_int, lambda_eq,
            cx_arr_full, cy_arr_full, cz_arr_full, w_arr_full,
            cs2_thermal, shift_x, shift_y, shift_z
        )
        f_eq_int = mass_corr_eq * eval_13mom_feq_single(
            rho_int, lambda_eq,
            cx - shift_x, cy - shift_y, cz - shift_z,
            w_k, cs2_thermal
        )
        geq_int = coeff_g * T_int * f_eq_int
        f_eq_int_opp = mass_corr_eq * eval_13mom_feq_single(
            rho_int, lambda_eq,
            cx_b - shift_x, cy_b - shift_y, cz_b - shift_z,
            w_kb, cs2_thermal
        )
        geq_int_opp = coeff_g * T_int * f_eq_int_opp
    else
        geq_int = calculate_thermal_equilibrium(T_int, ux_int, uy_int, uz_int, w_k, cx, cy, cz)
        geq_int_opp = calculate_thermal_equilibrium(T_int, ux_int, uy_int, uz_int, w_kb, cx_b, cy_b, cz_b)
    end

    # Same rationale as flow interpolation above: with macro-only temporal
    # blending, the thermal populations are not time-interpolated consistently
    # with T/rho/u. Use the equilibrium reconstructed from the smoothed
    # macroscopic state to avoid interface heat-flux ringing.
    if use_macro_temporal
        return max(geq_int, Float32(1e-10))
    end

    g_neq = g_int - geq_int
    gk_neq = gk_int - geq_int_opp
    tau_gc = tau_g_coarse - 0.5f0
    tau_gf = tau_g_fine - 0.5f0
    scale_g = tau_gc > 1.0f-6 ? clamp(tau_gf / tau_gc, 0.01f0, 100.0f0) : 1.0f0
    tau_fc = tau_flow_coarse - 0.5f0
    tau_ff = tau_flow_fine - 0.5f0
    scale_f = tau_fc > 1.0f-6 ? clamp(tau_ff / tau_fc, 0.01f0, 100.0f0) : 1.0f0
    if shifted_lattice
        if frapolli_mode == Int32(1)
            return rescale_frapolli_kq_mode(
                geq_int, g_int, w_k,
                cx - shift_x, cy - shift_y, cz - shift_z,
                T_int, ux_int, uy_int, uz_int,
                shift_x, shift_y, shift_z,
                Kneq_int, qxneq_int, qyneq_int, qzneq_int,
                scale_f, scale_g
            )
        end
        odd_pair = 0.5f0 * (g_neq - gk_neq)
        odd_scaled = limit_pair_odd_mode(odd_pair * scale_g, geq_int, geq_int_opp, 0.8f0)
        return max(geq_int + odd_scaled, Float32(1e-10))
    end

    if frapolli_mode == Int32(1)
        return rescale_frapolli_kq_mode(
            geq_int, g_int, w_k,
            cx - shift_x, cy - shift_y, cz - shift_z,
            T_int, ux_int, uy_int, uz_int,
            shift_x, shift_y, shift_z,
            Kneq_int, qxneq_int, qyneq_int, qzneq_int,
            scale_f, scale_g
        )
    end

    odd_pair = 0.5f0 * (g_neq - gk_neq)
    odd_scaled = limit_pair_odd_mode(odd_pair * scale_g, geq_int, geq_int_opp, 0.8f0)
    return max(geq_int + odd_scaled, Float32(1e-10))
end
