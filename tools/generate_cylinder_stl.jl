#!/usr/bin/env julia
# Generates a binary STL of a finite-length cylinder for the cylinder validation
# case (Strouhal frequency at Re=200). Writes to the chosen output path.
#
# Usage:
#   julia --project=src tools/generate_cylinder_stl.jl OUTPUT.stl [DIAMETER LENGTH N_FACETS]
#
# Defaults: diameter=1.0 m, length=4.0 m, n_facets=128 (around the perimeter).
# The cylinder axis is along Y. The flow direction is +X. Top and bottom
# end-caps are included so the geometry is closed (required by Bouzidi).

using Printf

function write_binary_stl(path::String, triangles::Vector{NTuple{3, NTuple{3,Float32}}};
                          header::String = "LUDWIG cylinder STL")
    open(path, "w") do io
        # 80-byte header (zero-padded) + uint32 triangle count.
        hdr_bytes = Vector{UInt8}(undef, 80)
        fill!(hdr_bytes, UInt8(' '))
        for (i, c) in enumerate(header[1:min(end, 80)])
            hdr_bytes[i] = UInt8(c)
        end
        write(io, hdr_bytes)
        write(io, UInt32(length(triangles)))

        for (v1, v2, v3) in triangles
            # Compute facet normal (right-hand rule).
            ax = v2[1] - v1[1]; ay = v2[2] - v1[2]; az = v2[3] - v1[3]
            bx = v3[1] - v1[1]; by = v3[2] - v1[2]; bz = v3[3] - v1[3]
            nx = ay*bz - az*by
            ny = az*bx - ax*bz
            nz = ax*by - ay*bx
            nl = sqrt(nx*nx + ny*ny + nz*nz)
            if nl > 0
                nx /= nl; ny /= nl; nz /= nl
            end
            for f in (Float32(nx), Float32(ny), Float32(nz))
                write(io, f)
            end
            for v in (v1, v2, v3)
                for c in v
                    write(io, Float32(c))
                end
            end
            # Per-facet attribute byte count (must be 0 per STL spec).
            write(io, UInt16(0))
        end
    end
end

function generate_cylinder_triangles(D::Float64, L::Float64, n::Int)
    R = 0.5 * D
    triangles = NTuple{3, NTuple{3, Float32}}[]
    angles = [2π * (i / n) for i in 0:n-1]
    y_top = +0.5 * L
    y_bot = -0.5 * L

    # Side wall: a fan of triangles wrapping around the cylinder.
    for i in 1:n
        a1 = angles[i]
        a2 = angles[mod(i, n) + 1]
        c1 = (R*cos(a1), 0.0, R*sin(a1))
        c2 = (R*cos(a2), 0.0, R*sin(a2))
        # Two triangles per quad face.
        v_bot1 = (Float32(c1[1]), Float32(y_bot), Float32(c1[3]))
        v_bot2 = (Float32(c2[1]), Float32(y_bot), Float32(c2[3]))
        v_top1 = (Float32(c1[1]), Float32(y_top), Float32(c1[3]))
        v_top2 = (Float32(c2[1]), Float32(y_top), Float32(c2[3]))
        push!(triangles, (v_bot1, v_bot2, v_top2))
        push!(triangles, (v_bot1, v_top2, v_top1))
    end

    # End caps: two triangle fans (top and bottom).
    center_top = (Float32(0), Float32(y_top), Float32(0))
    center_bot = (Float32(0), Float32(y_bot), Float32(0))
    for i in 1:n
        a1 = angles[i]
        a2 = angles[mod(i, n) + 1]
        c1 = (Float32(R*cos(a1)), Float32(0), Float32(R*sin(a1)))
        c2 = (Float32(R*cos(a2)), Float32(0), Float32(R*sin(a2)))
        v_top1 = (c1[1], Float32(y_top), c1[3])
        v_top2 = (c2[1], Float32(y_top), c2[3])
        v_bot1 = (c1[1], Float32(y_bot), c1[3])
        v_bot2 = (c2[1], Float32(y_bot), c2[3])
        # Top cap (winding so normal points +Y).
        push!(triangles, (center_top, v_top1, v_top2))
        # Bottom cap (winding so normal points -Y).
        push!(triangles, (center_bot, v_bot2, v_bot1))
    end

    return triangles
end

if abspath(PROGRAM_FILE) == @__FILE__
    path = length(ARGS) >= 1 ? ARGS[1] : "cylinder.stl"
    D = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1.0
    L = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 4.0
    n = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 128

    @printf("Generating cylinder STL: D=%.3f m, L=%.3f m, %d facets/perimeter\n", D, L, n)
    tris = generate_cylinder_triangles(D, L, n)
    write_binary_stl(path, tris; header="LUDWIG cylinder D=$(D) L=$(L) n=$(n)")
    @printf("Wrote %d triangles to %s\n", length(tris), path)
end
