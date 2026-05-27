# ==============================================================================
# SPECTRAL VANISHING VISCOSITY (SVV) — Y-Z plane bi-Laplacian for D3Q39
# ==============================================================================
# Pure spatial high-wavenumber damping per:
#   Tadmor 1989, SIAM J. Numer. Anal. 26, 30 (SVV theory, original)
#   Karamanos & Karniadakis 2000, J. Comput. Phys. 163, 22 (SVV for LES)
#   Pasquetti 2006, J. Sci. Comput. 27, 365 (SVV cutoff design)
#   Lallemand & Luo 2000, Phys. Rev. E 61, 6546 (LBM generalized hydrodynamics —
#     theoretical justification for damping high-k ghost modes)
#
# This routine addresses spatial Nyquist modes (e.g., the (-1)^(y+z) checkerboard
# in the wake of ONERA M6 cases) that have NONZERO macroscopic Hermite moments
# and therefore CANNOT be annihilated by Hermite projection / RR-LBM. They live
# IN the physical 35-dimensional subspace, just at the highest representable
# wavenumber. RR-LBM and SVV are complementary:
#   - RR-LBM (kernel_regularization_d3q39.jl) kills direction-space ghosts
#     (population patterns with zero macroscopic moments).
#   - SVV (this file) kills SPATIAL high-wavenumber modes that have real
#     macroscopic content but are aliased / under-resolved.
#
# Theory: Karamanos-Karniadakis 2000 §2 specifies SVV via three properties:
#   (1) viscosity amplitude vanishing with mode number (ε → 0 as N → ∞),
#   (2) viscosity-free spectrum at low, energetic modes (k < M),
#   (3) appropriate kernel for high wavenumbers (k ≥ M).
# In real-space (collocated) LBM, this is realized as a HYPERVISCOSITY operator:
# the n-th order Laplacian. The k-eigenvalue scales as k^(2n) — sharper cutoff
# for higher n. We use n=2 (bi-Laplacian, ∇⁴): k⁴ scaling, 47× selectivity
# between Nyquist (k=π) and 4-cell wavelength (k=π/4).
#
# Discrete bi-Laplacian 5-point stencil:
#   ∂⁴f/∂y⁴ ≈ f(y-2) − 4·f(y-1) + 6·f(y) − 4·f(y+1) + f(y+2)
# Y-Z plane: total = ∂⁴/∂y⁴ + ∂⁴/∂z⁴. X-axis (streamwise) is left untouched.
#
# k-space eigenvalues of the 5-point bi-Laplacian (per axis): 4·(cos(k)−1)²
#   k=π     (Nyquist):       16    ← target
#   k=π/2   (4 cells):         4
#   k=π/4   (8 cells):         0.343
#   k=π/8   (16 cells):        0.023
# Y-Z combined: 2× these for the (-1)^(y+z) eigenmode → 32 at Nyquist.
#
# Conservation: bi-Laplacian on each population is independently symmetric.
# Globally, Σ_k f^reg = Σ_k f via integration-by-parts of the bi-Laplacian.
# Locally, a 4-moment correction (Lagrava 2012 §3.5 style) is applied AFTER
# the filter to restore mass and momentum EXACTLY per cell. The correction
# uses the equilibrium projection: `f_corrected[k] = f_filt[k] − w_k·(Δρ +
# c_k·Δj/cs²)`. This zeroes the changes to Σf and Σc·f per cell while
# preserving the higher-moment content (stress, heat-flux, …) that the filter
# was designed to damp.
#
# Implementation note: neighbor reads use f_in (pre-collision) for the 8 Y-Z
# neighbors. This introduces a 1-step temporal lag in the filter — acceptable
# for small ε since the spatial pattern (the checkerboard) evolves slowly
# compared to the collision step.
# ==============================================================================

using StaticArrays

"""
    get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, dy, dz, k, block_size, neighbor_table)

Fetch population `k` from cell (x, y+dy, z+dz). Handles cross-block lookups via
`neighbor_table` for offsets that exit the current block. Supports |dy|, |dz| ≤ 2
(BLOCK_SIZE = 8 ensures at most one block hop).

When the neighbor block is outside the domain (neighbor_table returns 0), falls
back to the center value — equivalent to a Neumann (zero-flux) boundary for
the bi-Laplacian operator at domain edges.
"""
@inline function get_pop_neighbor_yz(
    f_in,
    obstacle,
    x, y, z, b_idx,
    dy, dz, k,
    block_size, neighbor_table
)
    @inbounds begin
        ny = y + dy
        nz = z + dz

        nb_off_y = ny < Int32(1) ? Int32(-1) : (ny > block_size ? Int32(1) : Int32(0))
        nb_off_z = nz < Int32(1) ? Int32(-1) : (nz > block_size ? Int32(1) : Int32(0))

        if nb_off_y == Int32(0) && nb_off_z == Int32(0)
            # Same block (most common case for interior cells).
            # Obstacle-aware Neumann fallback: if the neighbor is solid, use the
            # center value so the bi-Laplacian sees a zero-flux wall.
            if obstacle[x, ny, nz, b_idx]
                return f_in[x, y, z, b_idx, k]
            end
            return f_in[x, ny, nz, b_idx, k]
        end

        # Cross-block: lookup neighbor block via neighbor_table.
        # Index convention: dir_idx = (off_x+1) + (off_y+1)*3 + (off_z+1)*9 + 1
        # with off_x = 0 (Y-Z filter only): dir_idx = 1 + (off_y+1)*3 + (off_z+1)*9 + 1
        dir_idx = Int32(1) + (nb_off_y + Int32(1)) * Int32(3) + (nb_off_z + Int32(1)) * Int32(9) + Int32(1)
        nb_b_idx = neighbor_table[b_idx, dir_idx]

        if nb_b_idx == Int32(0)
            # Out of domain — Neumann fallback (use center value).
            return f_in[x, y, z, b_idx, k]
        end

        # Wrap local indices into the neighbor block.
        ny_local = ny < Int32(1)        ? ny + block_size :
                   ny > block_size      ? ny - block_size : ny
        nz_local = nz < Int32(1)        ? nz + block_size :
                   nz > block_size      ? nz - block_size : nz

        # Obstacle-aware Neumann fallback for cross-block neighbors too.
        if obstacle[x, ny_local, nz_local, nb_b_idx]
            return f_in[x, y, z, b_idx, k]
        end
        return f_in[x, ny_local, nz_local, nb_b_idx, k]
    end
end

"""
    apply_svv_yz_d3q39_inline!(f_post, f_in, obstacle, neighbor_table,
                                x, y, z, b_idx, block_size,
                                epsilon, n_d, w_arr, cx_arr, cy_arr, cz_arr,
                                cs2_val, shift_x, shift_y, shift_z)

Apply Y-Z bi-Laplacian SVV to `f_post` (39-element MVector) in place, using
pre-collision populations in `f_in` for the 8 Y-Z neighbors per direction.

Step 1: for each direction k, compute the discrete 5-point bi-Laplacian in Y
and in Z and update `f_post[k] -= epsilon · (biLap_y + biLap_z)`.

Step 2: compute the cell-integrated changes to mass (Δρ) and momentum (Δj) and
apply a 4-moment correction `f_post[k] -= w_k · (Δρ + (c_k − shift) · Δj / cs²)`
so that the post-filter populations have EXACTLY the same ρ and ρu as before
the filter. Higher moments (stress, heat-flux) retain the SVV damping.

The neighbor offsets used are (0, ±1, 0), (0, ±2, 0), (0, 0, ±1), (0, 0, ±2)
— X-axis (streamwise) is intentionally NOT touched.

No-op when `epsilon == 0`.
"""
@inline function apply_svv_yz_d3q39_inline!(
    f_post::MVector{39, Float32},
    f_in,
    obstacle, neighbor_table,
    x, y, z, b_idx, block_size,
    epsilon::Float32,
    n_d,
    w_arr, cx_arr, cy_arr, cz_arr,
    cs2_val::Float32,
    shift_x::Float32, shift_y::Float32, shift_z::Float32
)
    @inbounds begin
        if epsilon == 0.0f0
            return nothing
        end

        # ── STEP 1: Apply bi-Laplacian to each direction ────────────────────
        delta_rho = 0.0f0
        delta_jx  = 0.0f0
        delta_jy  = 0.0f0
        delta_jz  = 0.0f0

        for k in Int32(1):n_d
            f_center = f_post[k]

            # Y-axis 5-point stencil: f(y-2) − 4f(y-1) + 6f(y) − 4f(y+1) + f(y+2)
            f_ym2 = get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, Int32(-2), Int32(0), k, block_size, neighbor_table)
            f_ym1 = get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, Int32(-1), Int32(0), k, block_size, neighbor_table)
            f_yp1 = get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, Int32( 1), Int32(0), k, block_size, neighbor_table)
            f_yp2 = get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, Int32( 2), Int32(0), k, block_size, neighbor_table)
            biLap_y = f_ym2 - 4.0f0 * f_ym1 + 6.0f0 * f_center - 4.0f0 * f_yp1 + f_yp2

            # Z-axis 5-point stencil
            f_zm2 = get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, Int32(0), Int32(-2), k, block_size, neighbor_table)
            f_zm1 = get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, Int32(0), Int32(-1), k, block_size, neighbor_table)
            f_zp1 = get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, Int32(0), Int32( 1), k, block_size, neighbor_table)
            f_zp2 = get_pop_neighbor_yz(f_in, obstacle, x, y, z, b_idx, Int32(0), Int32( 2), k, block_size, neighbor_table)
            biLap_z = f_zm2 - 4.0f0 * f_zm1 + 6.0f0 * f_center - 4.0f0 * f_zp1 + f_zp2

            # SVV update — damps high-k modes by ε·k⁴ (per axis).
            # Sign convention: bi-Laplacian eigenvalue is POSITIVE for oscillatory
            # modes (e.g., +16 at Nyquist). To DAMP, subtract: f_new = f − ε·biLap.
            f_filtered = f_center - epsilon * (biLap_y + biLap_z)

            # Track cell-integrated changes for the conservation correction.
            # Use unshifted velocities for the macroscopic moments (Galilean shift
            # is an internal lattice transformation; macros are computed in the
            # lab frame after un-shifting).
            diff = f_filtered - f_center
            delta_rho += diff
            delta_jx  += diff * (Float32(cx_arr[k]) - shift_x)
            delta_jy  += diff * (Float32(cy_arr[k]) - shift_y)
            delta_jz  += diff * (Float32(cz_arr[k]) - shift_z)

            f_post[k] = f_filtered
        end

        # ── STEP 2: 4-moment conservation correction ──────────────────────
        # Restore exact local mass and momentum (Lagrava 2012 §3.5 style):
        #   f_corrected[k] = f_filtered[k] − w_k · (Δρ + (c_k − shift) · Δj / cs²)
        # The correction lives in the equilibrium subspace (mass + momentum)
        # by construction, so the SVV-damped higher moments (stress, heat-flux)
        # are preserved exactly.
        inv_cs2 = 1.0f0 / cs2_val
        for k in Int32(1):n_d
            w_k = Float32(w_arr[k])
            cx_lab = Float32(cx_arr[k]) - shift_x
            cy_lab = Float32(cy_arr[k]) - shift_y
            cz_lab = Float32(cz_arr[k]) - shift_z
            cu_delta = cx_lab * delta_jx + cy_lab * delta_jy + cz_lab * delta_jz
            correction = w_k * (delta_rho + inv_cs2 * cu_delta)
            f_post[k] -= correction
        end
    end
    return nothing
end
