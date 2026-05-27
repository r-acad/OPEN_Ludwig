# FILE: src/domain_topology.jl
using Base.Threads
using StaticArrays

"""
DOMAIN_TOPOLOGY.JL - Block Connectivity and Hierarchy Management
"""

function get_active_blocks_for_level(mesh::Geometry.SolverMesh,
                                     dx::Float64,
                                     mesh_offset::SVector{3,Float64},
                                     bx_max::Int, by_max::Int, bz_max::Int)
    bs = BLOCK_SIZE
    block_span = bs * dx
    block_half = SVector(0.5 * block_span, 0.5 * block_span, 0.5 * block_span)
    search_margin = max(dx * 1.0e-6, eps(block_span))

    thread_sets = [Set{Tuple{Int, Int, Int}}() for _ in 1:Base.Threads.maxthreadid()]

    @threads for tri_idx in eachindex(mesh.triangles)
        tri = mesh.triangles[tri_idx]
        local_set = thread_sets[threadid()]
        v1, v2, v3, t_min, t_max = triangle_bounds_with_offset(tri, mesh_offset)
        min_bx, max_bx, min_by, max_by, min_bz, max_bz =
            block_index_bounds_from_aabb(t_min, t_max, block_span, bx_max, by_max, bz_max;
                                         margin=search_margin)

        for bz in min_bz:max_bz
            cz = (bz - 0.5) * block_span
            for by in min_by:max_by
                cy = (by - 0.5) * block_span
                for bx in min_bx:max_bx
                    center = SVector((bx - 0.5) * block_span, cy, cz)
                    if triangle_intersects_aabb(center, block_half, v1, v2, v3)
                        push!(local_set, (bx, by, bz))
                    end
                end
            end
        end
    end

    active_set = Set{Tuple{Int, Int, Int}}()
    for local_set in thread_sets
        union!(active_set, local_set)
    end

    return active_set
end

@inline function _add_child_family!(target::Set{Tuple{Int, Int, Int}},
                                    bx::Int, by::Int, bz::Int,
                                    bx_max::Int, by_max::Int, bz_max::Int)
    pbx = fld(bx + 1, 2)
    pby = fld(by + 1, 2)
    pbz = fld(bz + 1, 2)

    for dbz in 0:1, dby in 0:1, dbx in 0:1
        sbx = 2 * pbx - 1 + dbx
        sby = 2 * pby - 1 + dby
        sbz = 2 * pbz - 1 + dbz
        if sbx >= 1 && sbx <= bx_max && sby >= 1 && sby <= by_max && sbz >= 1 && sbz <= bz_max
            push!(target, (sbx, sby, sbz))
        end
    end
end

@inline function _parent_coord(bx::Int, by::Int, bz::Int)
    return (fld(bx + 1, 2), fld(by + 1, 2), fld(bz + 1, 2))
end

@inline function _has_active_parent(bx::Int, by::Int, bz::Int,
                                    parent_set::Set{Tuple{Int, Int, Int}})
    return _parent_coord(bx, by, bz) in parent_set
end

@inline function _axis_halo_metric(delta::Int, neg_layers::Int, pos_layers::Int)
    delta == 0 && return 0.0
    layers = delta < 0 ? neg_layers : pos_layers
    layers <= 0 && return Inf
    return (abs(delta) / layers)^2
end

function add_directional_halo_blocks_with_siblings!(active_set::Set{Tuple{Int, Int, Int}},
                                                    upstream_layers::Int,
                                                    downstream_layers::Int,
                                                    span_layers::Int,
                                                    up_layers::Int,
                                                    down_layers::Int,
                                                    bx_max::Int, by_max::Int, bz_max::Int;
                                                    parent_set::Union{Nothing, Set{Tuple{Int, Int, Int}}}=nothing)
    max(upstream_layers, downstream_layers, span_layers, up_layers, down_layers) <= 0 && return

    seed_blocks = collect(active_set)
    halo_blocks = Set{Tuple{Int, Int, Int}}()

    for dz in -down_layers:up_layers, dy in -span_layers:span_layers, dx in -upstream_layers:downstream_layers
        metric = _axis_halo_metric(dx, upstream_layers, downstream_layers) +
                 _axis_halo_metric(dy, span_layers, span_layers) +
                 _axis_halo_metric(dz, down_layers, up_layers)
        if metric == 0.0 || metric > 1.0
            continue
        end

        for (bx, by, bz) in seed_blocks
            nbx = bx + dx
            nby = by + dy
            nbz = bz + dz
            if !(1 <= nbx <= bx_max && 1 <= nby <= by_max && 1 <= nbz <= bz_max)
                continue
            end
            if parent_set !== nothing && !_has_active_parent(nbx, nby, nbz, parent_set)
                continue
            end
            push!(halo_blocks, (nbx, nby, nbz))
        end
    end

    union!(active_set, halo_blocks)

    siblings_to_add = Set{Tuple{Int, Int, Int}}()
    for (bx, by, bz) in halo_blocks
        if parent_set !== nothing && !_has_active_parent(bx, by, bz, parent_set)
            continue
        end
        _add_child_family!(siblings_to_add, bx, by, bz, bx_max, by_max, bz_max)
    end

    union!(active_set, siblings_to_add)
end

function filter_orphan_blocks!(active_set::Set{Tuple{Int, Int, Int}},
                               parent_set::Set{Tuple{Int, Int, Int}})
    orphan_blocks = Tuple{Int, Int, Int}[]
    for (bx, by, bz) in active_set
        _has_active_parent(bx, by, bz, parent_set) || push!(orphan_blocks, (bx, by, bz))
    end
    isempty(orphan_blocks) && return 0
    for coord in orphan_blocks
        delete!(active_set, coord)
    end
    return length(orphan_blocks)
end

function add_halo_blocks_with_siblings!(active_set::Set{Tuple{Int, Int, Int}},
                                        layers::Int,
                                        bx_max::Int, by_max::Int, bz_max::Int)
    layers <= 0 && return

    seed_blocks = collect(active_set)
    halo_blocks = Set{Tuple{Int, Int, Int}}()
    radius_sq = layers * layers

    # Grow a rounded halo in block space instead of repeated 26-neighbor dilation.
    # This avoids turning every refinement frontier into a hard axis-aligned box.
    for dz in -layers:layers, dy in -layers:layers, dx in -layers:layers
        dist_sq = dx * dx + dy * dy + dz * dz
        if dist_sq == 0 || dist_sq > radius_sq
            continue
        end

        for (bx, by, bz) in seed_blocks
            nbx = bx + dx
            nby = by + dy
            nbz = bz + dz
            if nbx >= 1 && nbx <= bx_max && nby >= 1 && nby <= by_max && nbz >= 1 && nbz <= bz_max
                push!(halo_blocks, (nbx, nby, nbz))
            end
        end
    end

    union!(active_set, halo_blocks)

    siblings_to_add = Set{Tuple{Int, Int, Int}}()
    for (bx, by, bz) in halo_blocks
        _add_child_family!(siblings_to_add, bx, by, bz, bx_max, by_max, bz_max)
    end

    union!(active_set, siblings_to_add)
end

function ensure_complete_parent_coverage!(active_set::Set{Tuple{Int, Int, Int}},
                                          bx_max::Int, by_max::Int, bz_max::Int)
    added = true
    iterations = 0
    max_iterations = 10

    while added && iterations < max_iterations
        added = false
        iterations += 1
        siblings_to_add = Set{Tuple{Int, Int, Int}}()

        for (bx, by, bz) in active_set
            before = length(siblings_to_add)
            _add_child_family!(siblings_to_add, bx, by, bz, bx_max, by_max, bz_max)
            added = added || (length(siblings_to_add) > before)
        end

        union!(active_set, siblings_to_add)
    end
end

"""
    ensure_prolongation_donor_halos!(level_sets, bx_maxes, by_maxes, bz_maxes; layers=2)

Add a coarse donor halo around every refined child footprint.  The fine-grid
prolongation uses a four-point parent stencil; if the parent level ends exactly
at the child footprint, the stencil is forced into one-sided fallbacks that
leave visible vorticity/schlieren seams.  Two parent-block layers give D3Q39
max-speed links and cubic stencils real coarse data on both sides of the
refinement interface.
"""
function ensure_prolongation_donor_halos!(level_sets::Vector{Set{Tuple{Int,Int,Int}}},
                                          bx_maxes::Vector{Int},
                                          by_maxes::Vector{Int},
                                          bz_maxes::Vector{Int};
                                          layers::Int=2)
    num_levels = length(level_sets)
    num_levels < 2 && return 0

    total_added = 0

    for child_lvl in num_levels:-1:2
        parent_lvl = child_lvl - 1
        child_set = level_sets[child_lvl]
        parent_set = level_sets[parent_lvl]
        parent_bx_max = bx_maxes[parent_lvl]
        parent_by_max = by_maxes[parent_lvl]
        parent_bz_max = bz_maxes[parent_lvl]

        new_parent_blocks = Set{Tuple{Int,Int,Int}}()

        for (fbx, fby, fbz) in child_set
            pbx = fld(fbx + 1, 2)
            pby = fld(fby + 1, 2)
            pbz = fld(fbz + 1, 2)

            for dz in -layers:layers, dy in -layers:layers, dx in -layers:layers
                nbx = pbx + dx
                nby = pby + dy
                nbz = pbz + dz

                if nbx < 1 || nbx > parent_bx_max ||
                   nby < 1 || nby > parent_by_max ||
                   nbz < 1 || nbz > parent_bz_max
                    continue
                end

                if parent_lvl > 1 &&
                   is_wall_adjacent(nbx, nby, nbz,
                                    parent_bx_max, parent_by_max, parent_bz_max;
                                    skip_y_min=HALF_Y_DOMAIN)
                    continue
                end

                if (nbx, nby, nbz) ∉ parent_set
                    push!(new_parent_blocks, (nbx, nby, nbz))
                end
            end
        end

        if !isempty(new_parent_blocks)
            before = length(parent_set)
            union!(parent_set, new_parent_blocks)
            ensure_complete_parent_coverage!(parent_set, parent_bx_max, parent_by_max, parent_bz_max)
            total_added += length(parent_set) - before
        end
    end

    return total_added
end

"""
    ensure_level_grading!(level_sets, bx_maxes, by_maxes, bz_maxes)

Enforce the AMR grading constraint: adjacent blocks must differ by at most
one refinement level.  Without this, a level N+2 block can border a level N
block directly, creating a 4:1 resolution jump that causes density banding
and spurious reflections.

Algorithm — propagate from finest to coarsest:
  For every block at level L (L ≥ 3), find its parent at level L-1.
  For each of the 26 neighbours of that parent block, if the neighbour
  exists at level L-2 but has NO children at level L-1, create children
  at level L-1 to bridge the gap.

The function modifies `level_sets` in-place and iterates until no new
blocks are added.
"""
# Wall-buffer width in block indices at each level (matches domain.jl:352-364).
# Blocks at indices 1, 2, N-1, N on any axis are considered wall-adjacent.
const WALL_BUFFER_BLOCKS = 4

@inline function is_wall_adjacent(bx::Int, by::Int, bz::Int,
                                  bx_max::Int, by_max::Int, bz_max::Int;
                                  skip_y_min::Bool=false)
    # Per-axis "room check": only apply the wall buffer on an axis if that
    # axis has at least 2*WALL_BUFFER_BLOCKS + 1 blocks. Otherwise the
    # buffer would cover the entire axis and strip every block — which
    # empties the level on coarse grids with many refinement levels and
    # crashes downstream code (flood fill on an empty block list).
    needs_x = bx_max >= 2 * WALL_BUFFER_BLOCKS + 1
    needs_y = by_max >= 2 * WALL_BUFFER_BLOCKS + 1
    needs_z = bz_max >= 2 * WALL_BUFFER_BLOCKS + 1

    # In half-domain mode the y=0 face is a physical boundary (slip symmetry
    # plane or no-slip ground), not a farfield outer wall. Refinement MUST be
    # allowed to extend down to y=0 there — otherwise the wing root / ground
    # boundary layer is rendered at the coarsest level and the geometry never
    # gets a Bouzidi cell at the symmetry plane.
    in_x = needs_x && (bx <= WALL_BUFFER_BLOCKS || bx >= bx_max - (WALL_BUFFER_BLOCKS - 1))
    in_y = needs_y && (((!skip_y_min) && by <= WALL_BUFFER_BLOCKS) || by >= by_max - (WALL_BUFFER_BLOCKS - 1))
    in_z = needs_z && (bz <= WALL_BUFFER_BLOCKS || bz >= bz_max - (WALL_BUFFER_BLOCKS - 1))
    return in_x || in_y || in_z
end

"""
Strip wall-adjacent blocks from every refined level (>1) and cascade the
removal to finer levels (drop orphans whose parent no longer exists).

This guarantees that only the coarsest level (level 1) touches the outer
domain walls, so every face of the domain sees identical physics. Called
after `ensure_level_grading!` to undo any wall-adjacent blocks grading may
have reintroduced. Because removing refined blocks only ever makes the mesh
coarser near the wall, grading constraints are preserved automatically.

Returns the total number of blocks removed across all levels.
"""
function strip_wall_adjacent_refinement!(level_sets::Vector{Set{Tuple{Int,Int,Int}}},
                                         bx_maxes::Vector{Int},
                                         by_maxes::Vector{Int},
                                         bz_maxes::Vector{Int})
    num_levels = length(level_sets)
    num_levels < 2 && return 0

    total_removed = 0

    # Pass 1: strip wall-adjacent blocks at every refined level.
    for lvl in 2:num_levels
        s = level_sets[lvl]
        bxm, bym, bzm = bx_maxes[lvl], by_maxes[lvl], bz_maxes[lvl]
        before = length(s)
        filter!(bc -> !is_wall_adjacent(bc[1], bc[2], bc[3], bxm, bym, bzm;
                                        skip_y_min=HALF_Y_DOMAIN), s)
        total_removed += before - length(s)
    end

    # Pass 2: cascade orphan removal from coarse to fine. After a level has
    # lost wall-adjacent blocks, any child at the next level whose parent no
    # longer exists becomes an orphan and must be removed too.
    for lvl in 2:num_levels
        parent_set = level_sets[lvl - 1]
        s = level_sets[lvl]
        before = length(s)
        filter!(s) do bc
            pbx = fld(bc[1] + 1, 2)
            pby = fld(bc[2] + 1, 2)
            pbz = fld(bc[3] + 1, 2)
            (pbx, pby, pbz) in parent_set
        end
        total_removed += before - length(s)
    end

    return total_removed
end

function ensure_level_grading!(level_sets::Vector{Set{Tuple{Int,Int,Int}}},
                                bx_maxes::Vector{Int},
                                by_maxes::Vector{Int},
                                bz_maxes::Vector{Int})
    num_levels = length(level_sets)
    num_levels < 3 && return 0

    total_added = 0
    changed = true
    pass = 0

    while changed
        changed = false
        pass += 1
        pass > 20 && break   # safety valve

        for lvl in num_levels:-1:3
            fine_set = level_sets[lvl]
            mid_set = level_sets[lvl - 1]
            coarse_set = level_sets[lvl - 2]
            mid_bx = bx_maxes[lvl - 1]
            mid_by = by_maxes[lvl - 1]
            mid_bz = bz_maxes[lvl - 1]

            new_mid_blocks = Set{Tuple{Int,Int,Int}}()

            for (fbx, fby, fbz) in fine_set
                # Parent at level lvl-1
                pbx = fld(fbx + 1, 2)
                pby = fld(fby + 1, 2)
                pbz = fld(fbz + 1, 2)

                # Grandparent at level lvl-2
                gpbx = fld(pbx + 1, 2)
                gpby = fld(pby + 1, 2)
                gpbz = fld(pbz + 1, 2)

                # Check 26 neighbours of grandparent at level lvl-2
                for dz in -1:1, dy in -1:1, dx in -1:1
                    (dx == 0 && dy == 0 && dz == 0) && continue
                    ngpx = gpbx + dx
                    ngpy = gpby + dy
                    ngpz = gpbz + dz
                    # Neighbour grandparent must exist at coarse level
                    (ngpx, ngpy, ngpz) in coarse_set || continue

                    # Check whether this coarse neighbour already has children at mid level
                    has_mid_child = false
                    for dbz in 0:1, dby in 0:1, dbx in 0:1
                        mcx = 2 * ngpx - 1 + dbx
                        mcy = 2 * ngpy - 1 + dby
                        mcz = 2 * ngpz - 1 + dbz
                        if (mcx, mcy, mcz) in mid_set || (mcx, mcy, mcz) in new_mid_blocks
                            has_mid_child = true
                            break
                        end
                    end
                    has_mid_child && continue

                    # No mid-level coverage → create all 8 children at mid level
                    for dbz in 0:1, dby in 0:1, dbx in 0:1
                        mcx = 2 * ngpx - 1 + dbx
                        mcy = 2 * ngpy - 1 + dby
                        mcz = 2 * ngpz - 1 + dbz
                        if mcx >= 1 && mcx <= mid_bx && mcy >= 1 && mcy <= mid_by && mcz >= 1 && mcz <= mid_bz
                            # Honour the wall buffer: grading must never
                            # introduce refined blocks adjacent to the outer
                            # domain walls, otherwise two different levels
                            # would touch the boundary in different regions
                            # and break wall symmetry.
                            # Grading is non-negotiable: a 2:1 jump produces density
                            # banding and spurious reflections, far worse than letting
                            # a refined block sit one row closer to a farfield wall.
                            # The wall buffer is enforced separately and won't override
                            # grading-required blocks.
                            if (mcx, mcy, mcz) ∉ mid_set
                                push!(new_mid_blocks, (mcx, mcy, mcz))
                            end
                        end
                    end
                end
            end

            if !isempty(new_mid_blocks)
                union!(mid_set, new_mid_blocks)
                total_added += length(new_mid_blocks)
                changed = true
            end
        end
    end

    return total_added
end

function build_neighbor_table(active_coords::Vector{Tuple{Int, Int, Int}},
                              bx_max::Int, by_max::Int, bz_max::Int)
    n_blocks = length(active_coords)
    table = zeros(Int32, n_blocks, 27)

    temp_ptr = zeros(Int32, bx_max, by_max, bz_max)
    for (i, (bx, by, bz)) in enumerate(active_coords)
        if bx >= 1 && bx <= bx_max && by >= 1 && by <= by_max && bz >= 1 && bz <= bz_max
            temp_ptr[bx, by, bz] = Int32(i)
        end
    end

    for i in 1:n_blocks
        (bx, by, bz) = active_coords[i]
        for dz in -1:1, dy in -1:1, dx in -1:1
            dir_idx = (dx + 1) + (dy + 1) * 3 + (dz + 1) * 9 + 1
            nbx = bx + dx
            nby = by + dy
            nbz = bz + dz
            if nbx >= 1 && nbx <= bx_max && nby >= 1 && nby <= by_max && nbz >= 1 && nbz <= bz_max
                table[i, dir_idx] = temp_ptr[nbx, nby, nbz]
            else
                table[i, dir_idx] = 0
            end
        end
    end
    return table
end
