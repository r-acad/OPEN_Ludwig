// # FILE: .\src\blocks.jl
"""
BLOCKS.JL - Block-Level Data Structures with Temporal Interpolation Support

Added f_old, rho_old, vel_old arrays for temporal interpolation at refinement interfaces.
This enables smooth boundary conditions for fine grids instead of discontinuous jumps.
"""

using KernelAbstractions
using CUDA
using Adapt
using StaticArrays

const BLOCK_SIZE = 8

mutable struct BlockLevel{T_P4, T_P5, T_BlockPtr, T_NbTable, T_Obst, T_F16, T_I8, T_IntVec, T_MapVec, T_TriMap}
    level_id::Int
    dx::Float64
    dt::Float32
    tau::Float32

    grid_dim_x::Int
    grid_dim_y::Int
    grid_dim_z::Int

    block_pointer::T_BlockPtr
    active_block_coords::Vector{Tuple{Int, Int, Int}}

    # -- MACROSCOPIC VARS --
    rho::T_P4
    vel::T_P5
    vel_temp::T_P5

    # -- TEMPORAL INTERPOLATION STORAGE --
    # Pass176 (Tier A item A2 - quadratic temporal interpolation):
    # `*_older` arrays hold the parent's state from ONE parent step prior to
    # `*_old`. Combined with `_old` (current parent step start) and the
    # current arrays (= new, parent step end), they give 3 anchor points for
    # quadratic Lagrange temporal interpolation at fine sub-cycle times,
    # raising temporal continuity from C⁰ to C¹. Only macros are tracked
    # in `older` to keep memory cost ~40MB at SR=256 (full population older
    # would cost ~310MB which doesn't fit the 4 GB target).
    rho_older::T_P4
    vel_older::T_P5
    rho_old::T_P4
    vel_old::T_P5

    # -- DISTRIBUTIONS --
    f::T_P5
    f_temp::T_P5
    f_post_collision::T_P5
    f_old::T_P5

    # -- THERMAL DDF (Phase 2/4b Frapolli) --
    tau_g::Float32
    g::T_P5
    g_temp::T_P5
    g_post_collision::T_P5
    g_old::T_P5
    temperature::T_P4
    temperature_old::T_P4
    temperature_older::T_P4   # Pass176: 2-step-old temperature for quadratic temporal blend
    kinetic_energy::T_P4        # Phase 4b: Σf·|c|² from flow kernel (for energy-based T recovery)
    temperature_filter_scratch::T_P4   # Scratch buffer for post-recovery T laplacian filter (stub when disabled)

    # -- Π_neq (Phase B): persistent non-equilibrium stress tensor field --
    # Layout (BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, 6): components (xx,yy,zz,xy,xz,yz).
    # Allocated only when VARIABLE_NU_SGS=true OR STRESS_TENSOR_TRANSFER=true; otherwise a stub.
    # Refreshed every timestep (post-collision) and consumed by the next collision
    # and by the cross-level prolongation (moment-based stress carrier).
    pi_neq::T_P5
    # Scratch buffer for the Lagrava q-direction filter (item 5, paper-quality).
    # Same shape as pi_neq when allocated; filter reads pi_neq → writes scratch,
    # then pi_neq is overwritten with the filtered field. Allocated only when
    # pi_neq itself is full-sized.
    pi_neq_scratch::T_P5

    # -- GEOMETRY / SPONGE --
    wall_dist::T_P4
    obstacle::T_Obst
    sponge::T_P4
    amr_covered::T_Obst

    # -- AMR-interface feather band --
    # Per-cell Float32 in [0, 1]. Nonzero only in an N-cell-thick band
    # adjacent to the fine-level's outer boundary (cells whose block has
    # at least one inactive neighbor block). 1.0 at the boundary face,
    # decays linearly to 0 at distance `feather_depth`. Collision kernel
    # uses this as a weight on an extra viscous dissipation contribution
    # (layered via max() with WALE / variable_ν_sgs / Knudsen-τ) so the
    # O(1e-4) density seam that the prolongation-streaming mix injects
    # at the halo is damped out before it can propagate inward into the
    # wake or stagnation region. Allocated as a 1×1×1×1 stub when
    # feather_depth=0 to avoid memory overhead on cases that disable it.
    feather_weight::T_P4

    # -- AMR GPU face budget --
    # Optional x-face space-time register. Component layout:
    # x+ parent mass, child mass, parent mom, child mom, parent time, child time,
    # then the same six quantities for x-. Allocated only when a guarded
    # GPU face-budget path needs the register.
    amr_face_budget::T_P5

    # -- CONNECTIVITY --
    neighbor_table::T_NbTable
    map_x::T_MapVec
    map_y::T_MapVec
    map_z::T_MapVec

    # -- BOUZIDI IBM DATA --
    bouzidi_enabled::Bool
    bouzidi_q_map::T_F16
    bouzidi_cell_block::T_IntVec
    bouzidi_cell_x::T_I8
    bouzidi_cell_y::T_I8
    bouzidi_cell_z::T_I8
    # MAPPING TO SURFACE TRIANGLES (New)
    bouzidi_tri_map::T_TriMap
    n_boundary_cells::Int
end

function Adapt.adapt_structure(to, level::BlockLevel)
    BlockLevel(
        level.level_id, level.dx, level.dt, level.tau,
        level.grid_dim_x, level.grid_dim_y, level.grid_dim_z,
        adapt(to, level.block_pointer),
        level.active_block_coords,
        adapt(to, level.rho), adapt(to, level.vel), adapt(to, level.vel_temp),
        adapt(to, level.rho_older), adapt(to, level.vel_older),
        adapt(to, level.rho_old), adapt(to, level.vel_old),
        adapt(to, level.f), adapt(to, level.f_temp),
        adapt(to, level.f_post_collision), adapt(to, level.f_old),
        level.tau_g,
        adapt(to, level.g), adapt(to, level.g_temp),
        adapt(to, level.g_post_collision), adapt(to, level.g_old),
        adapt(to, level.temperature), adapt(to, level.temperature_old), adapt(to, level.temperature_older),
        adapt(to, level.kinetic_energy),
        adapt(to, level.temperature_filter_scratch),
        adapt(to, level.pi_neq),
        adapt(to, level.pi_neq_scratch),
        adapt(to, level.wall_dist), adapt(to, level.obstacle), adapt(to, level.sponge),
        adapt(to, level.amr_covered),
        adapt(to, level.feather_weight),
        adapt(to, level.amr_face_budget),
        adapt(to, level.neighbor_table),
        adapt(to, level.map_x), adapt(to, level.map_y), adapt(to, level.map_z),
        level.bouzidi_enabled,
        adapt(to, level.bouzidi_q_map),
        adapt(to, level.bouzidi_cell_block),
        adapt(to, level.bouzidi_cell_x), adapt(to, level.bouzidi_cell_y), adapt(to, level.bouzidi_cell_z),
        adapt(to, level.bouzidi_tri_map),
        level.n_boundary_cells
    )
end

function BlockLevel(level_id::Int,
                    active_coords::Vector{Tuple{Int, Int, Int}},
                    neighbor_table::Matrix{Int32},
                    dx::AbstractFloat, dt::AbstractFloat, tau::AbstractFloat;
                    bouzidi_q_map = nothing,
                    bouzidi_cell_block = nothing,
                    bouzidi_cell_x = nothing,
                    bouzidi_cell_y = nothing,
                    bouzidi_cell_z = nothing,
                    bouzidi_tri_map = nothing,
                    n_boundary_cells = 0,
                    enable_temporal_interpolation = true,
                    enable_macro_temporal_interpolation = false)

    n_blocks = length(active_coords)
    
    if isempty(active_coords)
        bx_max, by_max, bz_max = 0, 0, 0
    else
        bx_max = maximum(c[1] for c in active_coords)
        by_max = maximum(c[2] for c in active_coords)
        bz_max = maximum(c[3] for c in active_coords)
    end
    
    block_pointer = fill(Int32(0), bx_max, by_max, bz_max)
    for (i, (bx, by, bz)) in enumerate(active_coords)
        block_pointer[bx, by, bz] = Int32(i)
    end

    # --- Allocation ---
    rho = ones(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
    vel = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, 3)
    vel_temp = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, 3)
    
    # Temporal interpolation
    if (enable_temporal_interpolation || enable_macro_temporal_interpolation) && n_blocks > 0
        rho_old = ones(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
        vel_old = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, 3)
        # Pass176: `_older` arrays for quadratic temporal interp. Initialized
        # to same as `_old` so the first 2 parent steps fall back to linear
        # blend (the quadratic correction term is proportional to the second
        # time derivative of the parent state, which is small at startup).
        rho_older = ones(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
        vel_older = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, 3)
    else
        rho_old = ones(Float32, 1, 1, 1, 1)
        vel_old = zeros(Float32, 1, 1, 1, 1, 3)
        rho_older = ones(Float32, 1, 1, 1, 1)
        vel_older = zeros(Float32, 1, 1, 1, 1, 3)
    end
    
    # Distributions — N_DIRS directions (27 for D3Q27, 39 for D3Q39)
    n_dirs = Int(N_DIRS)
    f = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, n_dirs)
    f_temp = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, n_dirs)

    if n_boundary_cells > 0
        f_post_collision = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, n_dirs)
    else
        f_post_collision = zeros(Float32, 1, 1, 1, 1, n_dirs)
    end

    if enable_temporal_interpolation && n_blocks > 0
        f_old = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, n_dirs)
    else
        f_old = zeros(Float32, 1, 1, 1, 1, n_dirs)
    end

    # Thermal DDF arrays (Phase 2/4b Frapolli)
    # N_DIRS_THERMAL = 39 for D3Q39 flow (Frapolli model), 27 for D3Q27 flow
    n_dirs_g = Int(N_DIRS_THERMAL)
    tau_g = 0.0f0
    if DDF_ENABLED && n_blocks > 0
        g = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, n_dirs_g)
        g_temp = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, n_dirs_g)
        temperature = fill(Float32(DDF_T_INITIAL), BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
        temperature_old = fill(Float32(DDF_T_INITIAL), BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
        temperature_older = fill(Float32(DDF_T_INITIAL), BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)  # Pass176: quadratic temporal anchor
        kinetic_energy = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
        if THERMAL_FILTER_ENABLED
            temperature_filter_scratch = fill(Float32(DDF_T_INITIAL), BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
        else
            temperature_filter_scratch = ones(Float32, 1, 1, 1, 1)
        end
        if n_boundary_cells > 0
            g_post_collision = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, n_dirs_g)
        else
            g_post_collision = zeros(Float32, 1, 1, 1, 1, n_dirs_g)
        end
        if enable_temporal_interpolation
            g_old = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, n_dirs_g)
        else
            g_old = zeros(Float32, 1, 1, 1, 1, n_dirs_g)
        end
    else
        g = zeros(Float32, 1, 1, 1, 1, n_dirs_g)
        g_temp = zeros(Float32, 1, 1, 1, 1, n_dirs_g)
        g_post_collision = zeros(Float32, 1, 1, 1, 1, n_dirs_g)
        g_old = zeros(Float32, 1, 1, 1, 1, n_dirs_g)
        temperature = ones(Float32, 1, 1, 1, 1)
        temperature_old = ones(Float32, 1, 1, 1, 1)
        temperature_older = ones(Float32, 1, 1, 1, 1)  # Pass176: stub when DDF disabled
        kinetic_energy = zeros(Float32, 1, 1, 1, 1)
        temperature_filter_scratch = ones(Float32, 1, 1, 1, 1)
    end

    # Π_neq persistent field. Allocated when:
    #   - variable ν_sgs is active (per-cell adaptive eddy viscosity), OR
    #   - Π_neq is used as the coarse↔fine stress carrier (STRESS_TENSOR_TRANSFER,
    #     default true for entropic). Prolongation reads parent Π_neq and projects
    #     it onto the lattice directions to reconstruct fine populations without
    #     interpolating raw f_k — significantly more stable at high Mach.
    _alloc_pi_neq = (VARIABLE_NU_SGS || STRESS_TENSOR_TRANSFER) && n_blocks > 0
    if _alloc_pi_neq
        pi_neq = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, 6)
        pi_neq_scratch = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, 6)
    else
        pi_neq = zeros(Float32, 1, 1, 1, 1, 6)
        pi_neq_scratch = zeros(Float32, 1, 1, 1, 1, 6)
    end

    # Geometry arrays
    wall_dist = fill(100.0f0, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
    obstacle = zeros(Bool, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
    sponge = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks)
    amr_covered = n_blocks > 0 ? fill(false, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks) :
                                 fill(false, 1, 1, 1, 1)
    # AMR feather band — populated post-allocation by compute_feather_weights!
    # when FEATHER_DEPTH > 0. Allocated even when disabled so the kernel
    # argument list is uniform; a zero field means no extra dissipation.
    feather_weight = zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, max(n_blocks, 1))
    amr_face_budget_components = AMR_POPULATION_STREAM_REGISTER ?
        (AMR_POPULATION_STREAM_REGISTER_FACE_RESOLVED ?
            12 + 3 * 39 + 6 * 3 * 39 +
                (AMR_POPULATION_STREAM_REGISTER_XFACE_GLOBAL_APPLY ? 10 : 0) :
            12 + 3 * 39) :
        12
    _alloc_amr_face_budget =
        (AMR_GPU_FACE_BUDGET_REFLUX ||
         AMR_SHELL_PAIRED_REFLUX_BUDGET_MEAN_PRESERVING ||
         AMR_POPULATION_STREAM_REGISTER) &&
        n_blocks > 0
    amr_face_budget = _alloc_amr_face_budget ?
        zeros(Float32, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n_blocks, amr_face_budget_components) :
        zeros(Float32, 1, 1, 1, 1, amr_face_budget_components)
    
    map_x = Int32[c[1] for c in active_coords]
    map_y = Int32[c[2] for c in active_coords]
    map_z = Int32[c[3] for c in active_coords]
    
    bouzidi_enabled = (n_boundary_cells > 0) && (bouzidi_q_map !== nothing)
    
    if bouzidi_enabled
        q_map_final = convert(Array{Float16, 5}, bouzidi_q_map)
        c_block_final = convert(Vector{Int32}, bouzidi_cell_block)
        c_x_final = convert(Vector{Int8}, bouzidi_cell_x)
        c_y_final = convert(Vector{Int8}, bouzidi_cell_y)
        c_z_final = convert(Vector{Int8}, bouzidi_cell_z)
        # Convert tri map to int32 
        tri_map_final = convert(Array{Int32, 5}, bouzidi_tri_map)
    else
        q_map_final = zeros(Float16, 1, 1, 1, 1, n_dirs)
        c_block_final = Int32[]
        c_x_final = Int8[]
        c_y_final = Int8[]
        c_z_final = Int8[]
        tri_map_final = zeros(Int32, 1, 1, 1, 1, n_dirs)
    end

    return BlockLevel(
        level_id, Float64(dx), Float32(dt), Float32(tau),
        bx_max, by_max, bz_max,
        block_pointer, active_coords,
        rho, vel, vel_temp,
        rho_older, vel_older,    # Pass176: quadratic temporal anchors (2-step-old)
        rho_old, vel_old,
        f, f_temp, f_post_collision, f_old,
        tau_g, g, g_temp, g_post_collision, g_old,
        temperature, temperature_old, temperature_older,   # Pass176: quadratic temporal anchor for T
        kinetic_energy,
        temperature_filter_scratch,
        pi_neq,
        pi_neq_scratch,
        wall_dist, obstacle, sponge,
        amr_covered,
        feather_weight,
        amr_face_budget,
        neighbor_table, map_x, map_y, map_z,
        bouzidi_enabled,
        q_map_final, c_block_final, c_x_final, c_y_final, c_z_final, tri_map_final,
        n_boundary_cells
    )
end

mutable struct SolverMesh
    levels::Vector{BlockLevel}
    domain_dims::Tuple{Int, Int, Int}
end

"""
Copy current state to old arrays for temporal interpolation.
Call BEFORE advancing the coarse level.
Optionally pass `g_current` for thermal DDF temporal storage.
"""
function copy_to_old!(level::BlockLevel, f_current, vel_current; g_current=nothing)
    # Pass176 (Tier A item A2 - quadratic temporal interpolation):
    # Rotate the snapshot chain BEFORE updating `_old`:
    #   `_older` (2 steps ago) <- `_old` (1 step ago)
    #   `_old`   (1 step ago)  <- `current`
    # Combined with the current arrays = `_new` (this step's end state, after
    # collision), this gives 3 anchor points {older, old, new} at times
    # {-dt_c, 0, +dt_c} for quadratic Lagrange temporal interpolation at fine
    # sub-cycle times in the AMR halo prolongation. The quadratic correction
    # term is proportional to the second time derivative of the parent state,
    # which is zero for steady flow and small for slowly-evolving fields.
    if length(level.rho_old) > 1
        # Rotation: `_older` <- `_old` (must happen before `_old` is overwritten)
        if length(level.rho_older) > 1
            copyto!(level.rho_older, level.rho_old)
            copyto!(level.vel_older, level.vel_old)
        end
        copyto!(level.rho_old, level.rho)
        copyto!(level.vel_old, vel_current)
    end
    if length(level.f_old) > N_DIRS
        copyto!(level.f_old, f_current)
    end
    # Thermal DDF temporal storage (N_DIRS_THERMAL directions: 27 for D3Q27, 39 for Frapolli D3Q39)
    if g_current !== nothing && has_thermal(level)
        if length(level.g_old) > N_DIRS_THERMAL
            copyto!(level.g_old, g_current)
        end
        # Same rotation for the thermal field.
        if length(level.temperature_older) > 1
            copyto!(level.temperature_older, level.temperature_old)
        end
        copyto!(level.temperature_old, level.temperature)
    end
end

"""Check if level has temporal interpolation storage allocated."""
has_temporal_storage(level::BlockLevel) = length(level.f_old) > N_DIRS

"""Check if level has macro-only temporal storage allocated (rho_old/vel_old)."""
has_macro_temporal_storage(level::BlockLevel) = length(level.rho_old) > 1

"""Check if level has thermal DDF arrays allocated (not stubs). Uses N_DIRS_THERMAL (27 or 39)."""
has_thermal(level::BlockLevel) = length(level.g) > N_DIRS_THERMAL

"""Check if level has the persistent Π_neq field allocated (not a 1×1×1×1×6 stub)."""
has_pi_neq(level::BlockLevel) = length(level.pi_neq) > 6

"""Check if level has the thermal T-filter scratch buffer allocated (not a 1×1×1×1 stub)."""
has_thermal_filter(level::BlockLevel) = length(level.temperature_filter_scratch) > 1

"""
Mark coarse cells that are topologically covered by the next finer level.

Each coarse cell belongs to one of the 2×2×2 child octants of its parent block.
If that child block exists on the finer level, the coarse cell is fully covered
and should not evolve as an independent coarse fluid cell during the coarse step.
"""
function compute_amr_covered_mask!(parent_level::BlockLevel, child_level::BlockLevel)
    length(parent_level.amr_covered) > 1 && fill!(parent_level.amr_covered, false)

    n_parent_blocks = length(parent_level.active_block_coords)
    n_parent_blocks == 0 && return 0

    child_ptr = child_level.block_pointer
    child_dim_x, child_dim_y, child_dim_z = size(child_ptr)
    half_bs = BLOCK_SIZE ÷ 2
    covered_cells = 0

    @inbounds for (pb_idx, (pbx, pby, pbz)) in enumerate(parent_level.active_block_coords)
        child_base_x = 2 * pbx - 1
        child_base_y = 2 * pby - 1
        child_base_z = 2 * pbz - 1

        for z in 1:BLOCK_SIZE
            cbz = child_base_z + (z > half_bs ? 1 : 0)
            for y in 1:BLOCK_SIZE
                cby = child_base_y + (y > half_bs ? 1 : 0)
                for x in 1:BLOCK_SIZE
                    cbx = child_base_x + (x > half_bs ? 1 : 0)
                    covered = cbx >= 1 && cbx <= child_dim_x &&
                              cby >= 1 && cby <= child_dim_y &&
                              cbz >= 1 && cbz <= child_dim_z &&
                              child_ptr[cbx, cby, cbz] != Int32(0)
                    parent_level.amr_covered[x, y, z, pb_idx] = covered
                    covered_cells += covered ? 1 : 0
                end
            end
        end
    end

    return covered_cells
end

"""Populate the covered-by-fine mask for the whole AMR hierarchy."""
function compute_all_amr_covered_masks!(grids::Vector{BlockLevel})
    n_levels = length(grids)
    counts = zeros(Int, n_levels)

    for lvl in 1:n_levels
        length(grids[lvl].amr_covered) > 1 && fill!(grids[lvl].amr_covered, false)
    end

    for lvl in 1:(n_levels - 1)
        counts[lvl] = compute_amr_covered_mask!(grids[lvl], grids[lvl + 1])
    end

    return counts
end
