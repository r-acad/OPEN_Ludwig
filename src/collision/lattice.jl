using StaticArrays

const F = Float32

function build_d3q27_static()
    cx_list = Int32[]
    cy_list = Int32[]
    cz_list = Int32[]
    w_list = F[]

    for z in -1:1, y in -1:1, x in -1:1
        push!(cx_list, x)
        push!(cy_list, y)
        push!(cz_list, z)

        d2 = x^2 + y^2 + z^2
        if d2 == 0
            push!(w_list, F(8/27))
        elseif d2 == 1
            push!(w_list, F(2/27))
        elseif d2 == 2
            push!(w_list, F(1/54))
        elseif d2 == 3
            push!(w_list, F(1/216))
        end
    end

    opp_list = zeros(Int32, 27)
    mirror_y_list = zeros(Int32, 27)

    for i in 1:27
        for j in 1:27
            if cx_list[j] == -cx_list[i] &&
               cy_list[j] == -cy_list[i] &&
               cz_list[j] == -cz_list[i]
                opp_list[i] = j
            end
            if cx_list[j] == cx_list[i] &&
               cy_list[j] == -cy_list[i] &&
               cz_list[j] == cz_list[i]
                mirror_y_list[i] = j
            end
        end
    end

    return (
        SVector{27, Int32}(cx_list),
        SVector{27, Int32}(cy_list),
        SVector{27, Int32}(cz_list),
        SVector{27, F}(w_list),
        SVector{27, Int32}(opp_list),
        SVector{27, Int32}(mirror_y_list)
    )
end

"""
    build_d3q39_static()

Build D3Q39 Variant B (Frapolli/Chikatamarla/Karlin, Phys. Rev. E 2015) lattice.

6 velocity shells (39 directions total):
  Shell 0: (0,0,0)           ×1    ε=0   w=1/12
  Shell 1: (±1,0,0) perms    ×6    ε=1   w=1/12
  Shell 2: (±1,±1,±1)        ×8    ε=3   w=1/27
  Shell 3: (±2,0,0) perms    ×6    ε=4   w=2/135
  Shell 4: (±2,±2,0) perms   ×12   ε=8   w=1/432
  Shell 5: (±3,0,0) perms    ×6    ε=9   w=1/1620

cs² = 2/3 (not 1/3). Drops D3Q27 edge shell (±1,±1,0), adds shells at ε=4,8,9.
Max |c| = 3, fits within BLOCK_SIZE=8 neighbor table.
"""
function build_d3q39_static()
    cx_list = Int32[]
    cy_list = Int32[]
    cz_list = Int32[]
    w_list  = F[]

    # Shell 0: rest (0,0,0) — 1 direction
    push!(cx_list, Int32(0)); push!(cy_list, Int32(0)); push!(cz_list, Int32(0))
    push!(w_list, F(1/12))

    # Shell 1: (±1,0,0) permutations — 6 directions
    for dim in 1:3
        for s in (-1, 1)
            c = [Int32(0), Int32(0), Int32(0)]
            c[dim] = Int32(s)
            push!(cx_list, c[1]); push!(cy_list, c[2]); push!(cz_list, c[3])
            push!(w_list, F(1/12))
        end
    end

    # Shell 2: (±1,±1,±1) — 8 directions
    for sx in (-1, 1), sy in (-1, 1), sz in (-1, 1)
        push!(cx_list, Int32(sx)); push!(cy_list, Int32(sy)); push!(cz_list, Int32(sz))
        push!(w_list, F(1/27))
    end

    # Shell 3: (±2,0,0) permutations — 6 directions
    for dim in 1:3
        for s in (-1, 1)
            c = [Int32(0), Int32(0), Int32(0)]
            c[dim] = Int32(2*s)
            push!(cx_list, c[1]); push!(cy_list, c[2]); push!(cz_list, c[3])
            push!(w_list, F(2/135))
        end
    end

    # Shell 4: (±2,±2,0) permutations — 12 directions
    # All axis pairs (xy, xz, yz), each with 4 sign combos
    for d1 in 1:3, d2 in (d1+1):3
        for s1 in (-1, 1), s2 in (-1, 1)
            c = [Int32(0), Int32(0), Int32(0)]
            c[d1] = Int32(2*s1)
            c[d2] = Int32(2*s2)
            push!(cx_list, c[1]); push!(cy_list, c[2]); push!(cz_list, c[3])
            push!(w_list, F(1/432))
        end
    end

    # Shell 5: (±3,0,0) permutations — 6 directions
    for dim in 1:3
        for s in (-1, 1)
            c = [Int32(0), Int32(0), Int32(0)]
            c[dim] = Int32(3*s)
            push!(cx_list, c[1]); push!(cy_list, c[2]); push!(cz_list, c[3])
            push!(w_list, F(1/1620))
        end
    end

    @assert length(cx_list) == 39 "D3Q39 must have exactly 39 directions, got $(length(cx_list))"

    # Verify weight sum = 1
    w_sum = sum(w_list)
    @assert abs(w_sum - 1.0f0) < 1.0f-5 "D3Q39 weights must sum to 1, got $w_sum"

    # Verify isotropy: Σ w_i c_ix c_jx = cs² δ_ij  (cs² = 2/3)
    cs2_check = sum(w_list[k] * F(cx_list[k])^2 for k in 1:39)
    @assert abs(cs2_check - F(2/3)) < 1.0f-5 "D3Q39 cs² must be 2/3, got $cs2_check"
    cross_check = sum(w_list[k] * F(cx_list[k]) * F(cy_list[k]) for k in 1:39)
    @assert abs(cross_check) < 1.0f-7 "D3Q39 cross-moment Σw*cx*cy must be 0, got $cross_check"

    # Build opposite and mirror mappings
    opp_list = zeros(Int32, 39)
    mirror_y_list = zeros(Int32, 39)

    for i in 1:39
        for j in 1:39
            if cx_list[j] == -cx_list[i] &&
               cy_list[j] == -cy_list[i] &&
               cz_list[j] == -cz_list[i]
                opp_list[i] = j
            end
            if cx_list[j] == cx_list[i] &&
               cy_list[j] == -cy_list[i] &&
               cz_list[j] == cz_list[i]
                mirror_y_list[i] = j
            end
        end
    end

    # Verify all opposites found
    for i in 1:39
        @assert opp_list[i] > 0 "D3Q39: no opposite found for direction $i = ($(cx_list[i]),$(cy_list[i]),$(cz_list[i]))"
        @assert mirror_y_list[i] > 0 "D3Q39: no y-mirror found for direction $i = ($(cx_list[i]),$(cy_list[i]),$(cz_list[i]))"
    end

    return (
        SVector{39, Int32}(cx_list),
        SVector{39, Int32}(cy_list),
        SVector{39, Int32}(cz_list),
        SVector{39, F}(w_list),
        SVector{39, Int32}(opp_list),
        SVector{39, Int32}(mirror_y_list)
    )
end

# ── Build the active lattice ─────────────────────────────────────────────────
# D3Q27 constants are always built (used for thermal DDF, initial defaults)
const C_X_D3Q27, C_Y_D3Q27, C_Z_D3Q27, W_D3Q27, OPP_D3Q27, MIRROR_Y_D3Q27 = build_d3q27_static()

# Active lattice — defaults to D3Q27, can be overridden at startup for D3Q39
# These are used by kernels and must match the lattice selected in config
global C_X      = C_X_D3Q27
global C_Y      = C_Y_D3Q27
global C_Z      = C_Z_D3Q27
global W         = W_D3Q27
global OPP       = OPP_D3Q27
global MIRROR_Y  = MIRROR_Y_D3Q27

# Speed of sound in lattice units — D3Q27: 1/3, D3Q39: 0.6
global CS2_LATTICE::Float32 = F(1/3)
global CS4_LATTICE::Float32 = CS2_LATTICE * CS2_LATTICE

"""
    initialize_lattice!(lattice_type::Symbol; shift_x=0, shift_y=0, shift_z=0)

Set up the active lattice constants (C_X, C_Y, C_Z, W, OPP, MIRROR_Y, CS2_LATTICE)
based on the selected lattice type. Called once at startup after config loading.

For D3Q39, an optional Galilean shift (Phase 3.2) can be applied to the velocity set.
The shift adds integer vector U = (shift_x, shift_y, shift_z) to all discrete velocities.
Weights, OPP, and mirror mappings are index-based and remain invariant under the shift
(Frapolli/Chikatamarla/Karlin, PRL 2016).
"""
function initialize_lattice!(lattice_type::Symbol;
                             shift_x::Int32=Int32(0), shift_y::Int32=Int32(0), shift_z::Int32=Int32(0))
    if lattice_type == :d3q39
        cx, cy, cz, w, opp, my = build_d3q39_static()

        # Apply Galilean shift to velocities (weights, OPP, mirror are invariant)
        if shift_x != 0 || shift_y != 0 || shift_z != 0
            cx = SVector{39, Int32}(cx .+ shift_x)
            cy = SVector{39, Int32}(cy .+ shift_y)
            cz = SVector{39, Int32}(cz .+ shift_z)
            max_c = maximum(abs.([cx..., cy..., cz...]))
            println("[Lattice] Applied Galilean shift: U = ($shift_x, $shift_y, $shift_z)")
            println("[Lattice] Max |c'| = $max_c (BLOCK_SIZE must be > $max_c)")
        end

        global C_X      = cx
        global C_Y      = cy
        global C_Z      = cz
        global W         = w
        global OPP       = opp
        global MIRROR_Y  = my
        global CS2_LATTICE = F(2/3)
        global CS4_LATTICE = CS2_LATTICE * CS2_LATTICE
        println("[Lattice] Initialized D3Q39 Variant B (Frapolli/Karlin): 39 dirs, cs²=2/3")
    else
        # Reset to D3Q27 defaults (already set, but explicit for clarity)
        global C_X      = C_X_D3Q27
        global C_Y      = C_Y_D3Q27
        global C_Z      = C_Z_D3Q27
        global W         = W_D3Q27
        global OPP       = OPP_D3Q27
        global MIRROR_Y  = MIRROR_Y_D3Q27
        global CS2_LATTICE = F(1/3)
        global CS4_LATTICE = CS2_LATTICE * CS2_LATTICE
        println("[Lattice] Initialized D3Q27: 27 dirs, cs²=1/3")
    end
end
