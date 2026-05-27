#!/usr/bin/env julia
# =============================================================================
# extract_oneram6_cp.jl  —  Schmitt & Charpin 1979 (AGARD AR-138) Cp validation
# =============================================================================
#
# Given a LUDWIG surface VTU (produced by save_surface_vtk), extract the
# pressure coefficient along constant-y/b (spanwise-station) cuts on the upper
# and lower surfaces of the ONERA M6 wing, and write one CSV per station plus
# a combined summary. Output ready to overlay on Schmitt/Charpin's AGARD data.
#
# Usage:
#     julia extract_oneram6_cp.jl <surface.vtu> [--span b=1.2163]
#                                               [--chord c=1.0]
#                                               [--stations 0.20,0.44,0.65,0.80,0.90,0.95,0.99]
#                                               [--field Cp]
#                                               [--outdir schmitt_cp/]
#
# Algorithm (kept simple and robust):
#   1. Read triangle vertices + per-triangle Cp (or requested field).
#   2. For each station y/b_i, take triangles whose centroid y is within
#      tolerance Δy of y_i. Tolerance = 0.5 · dx_L_finest by default (passed
#      on the command line or auto-estimated from triangle size).
#   3. Split the band triangles into "upper" and "lower" by sign of the
#      z-component of the outward normal (n_z > 0 = upper suction side).
#   4. Sort by x/c; write CSV with columns x/c, Cp, upper/lower flag.
#
# Uses only Julia stdlib (no WriteVTK read path available; we parse the
# VTU XML directly). Keeps dependencies to Base + Printf + Statistics.
#
# Output CSVs:
#   <outdir>/cp_yb_<station>.csv   — one file per station
#   <outdir>/cp_all_stations.csv   — combined, station column included
#
# AGARD AR-138 / Schmitt & Charpin canonical stations (for reference):
#   y/b ∈ {0.20, 0.44, 0.65, 0.80, 0.90, 0.95, 0.99}
# =============================================================================

using Printf
using Statistics

# ----- minimal VTU (XML UnstructuredGrid) parser, ASCII or appended_encoded --

function parse_vtu(path::String)
    raw = read(path, String)
    # Find the DataArray blocks for points, connectivity, and the chosen
    # CellData scalars. This parser is deliberately dumb: it handles the
    # "append=false" / compressed=true VTU that WriteVTK emits by default,
    # which stores arrays inline as base64-encoded binary. We instead assume
    # the user runs with a tool that converts the VTU to ASCII first, OR we
    # parse the XML structure and rely on WriteVTK's "raw" appendix.
    error("""
    This script requires an ASCII VTU. WriteVTK's default is binary/compressed.
    Convert with ParaView File > Save As > VTU (ASCII), or pass a legacy VTK.
    For binary VTUs, use ReadVTK.jl or VTKDataIO.jl (both small, optional deps).
    """)
end

# ----- ReadVTK.jl-based reader (preferred path when the dep is available) ---

function read_surface_vtu(path::String)
    # Try ReadVTK first (small, Julia-native, handles binary/compressed VTU).
    try
        @eval using ReadVTK
        vtk = ReadVTK.VTKFile(path)
        points = ReadVTK.get_points(vtk)                # 3 × n_pts Float64 matrix
        cells  = ReadVTK.get_cells(vtk)                 # triangle connectivity
        data   = ReadVTK.get_cell_data(vtk)
        return points, cells, data
    catch err
        @warn "ReadVTK.jl not available or failed: $err. Install with `import Pkg; Pkg.add(\"ReadVTK\")`."
        rethrow(err)
    end
end

# ----- core extraction logic ------------------------------------------------

struct CpSample
    x_c::Float64
    z::Float64
    Cp::Float64
    side::Symbol   # :upper or :lower
    tri_idx::Int
end

"""
Extract triangle centroids + normals + per-triangle field value from a VTU
surface file. Returns (centroids::Matrix 3×N, normals::Matrix 3×N, fld::Vector N).
Uses the Normal CellData array if present, otherwise computes normals from
the triangle vertices.
"""
function extract_triangle_data(path::String, fieldname::String="Cp")
    pts, cells, data = read_surface_vtu(path)

    # WriteVTK stores cells as a VTKCells object; get the triangle indices.
    # cells.connectivity is a 1-based Int vector of length 3·N; cells.offsets
    # is a cumulative offset. For triangles only, conn[3i-2:3i] are verts of tri i.
    conn   = Int.(cells.connectivity)
    offset = Int.(cells.offsets)
    n_tri  = length(offset)

    centroids = zeros(Float64, 3, n_tri)
    normals_comp = zeros(Float64, 3, n_tri)
    @inbounds for i in 1:n_tri
        start_idx = i == 1 ? 1 : offset[i-1] + 1
        end_idx   = offset[i]
        (end_idx - start_idx + 1) == 3 || continue  # skip non-triangles
        a = conn[start_idx]
        b = conn[start_idx + 1]
        c = conn[start_idx + 2]
        # VTU connectivity is 0-based; convert to 1-based for column indexing.
        a += 1; b += 1; c += 1
        pa = @view pts[:, a]; pb = @view pts[:, b]; pc = @view pts[:, c]
        centroids[:, i] .= (pa .+ pb .+ pc) ./ 3
        # Normal from cross product of two edges
        e1 = pb - pa
        e2 = pc - pa
        nx = e1[2]*e2[3] - e1[3]*e2[2]
        ny = e1[3]*e2[1] - e1[1]*e2[3]
        nz = e1[1]*e2[2] - e1[2]*e2[1]
        nmag = sqrt(nx*nx + ny*ny + nz*nz)
        if nmag > 1e-30
            normals_comp[1, i] = nx / nmag
            normals_comp[2, i] = ny / nmag
            normals_comp[3, i] = nz / nmag
        end
    end

    # Override with stored Normal if present (WriteVTK save_surface_vtk writes it).
    if haskey(data, "Normal")
        stored_normals = data["Normal"]
        if size(stored_normals, 1) == 3 && size(stored_normals, 2) == n_tri
            normals_comp .= Float64.(stored_normals)
        end
    end

    # Extract the requested scalar field.
    if !haskey(data, fieldname)
        error("Field '$(fieldname)' not found in $(path). " *
              "Available CellData fields: $(collect(keys(data)))")
    end
    fld = Float64.(vec(data[fieldname]))
    length(fld) == n_tri || error("Field '$(fieldname)' length mismatch: got $(length(fld)), expected $(n_tri)")

    return centroids, normals_comp, fld
end

"""
Extract Cp samples at a spanwise station y/b = y_frac ± tol_y (physical).
"""
function extract_station(centroids, normals_comp, fld;
                         y_station::Float64, tol_y::Float64,
                         x_min::Float64, x_max::Float64, chord::Float64)
    samples = CpSample[]
    n_tri = size(centroids, 2)
    inv_chord = 1.0 / max(chord, 1e-12)
    @inbounds for i in 1:n_tri
        cy = centroids[2, i]
        if abs(cy - y_station) <= tol_y
            # Normalize x by chord (x_LE taken as x_min — caller passes wing bounds).
            x_c = (centroids[1, i] - x_min) * inv_chord
            # Upper vs lower surface: outward normal's z-sign. For standard
            # ONERA M6 orientation (z upward), n_z > 0 means the triangle
            # faces up (suction/upper side), n_z < 0 means lower.
            nz_ = normals_comp[3, i]
            side = nz_ >= 0 ? :upper : :lower
            push!(samples, CpSample(x_c, centroids[3, i], fld[i], side, i))
        end
    end
    return samples
end

function write_station_csv(path::String, samples::Vector{CpSample}, y_frac::Float64)
    sort!(samples, by = s -> (s.side == :upper ? 0 : 1, s.x_c))
    open(path, "w") do io
        println(io, "# y/b=$(y_frac), n_samples=$(length(samples))")
        println(io, "x_c,z,Cp,side")
        for s in samples
            @printf(io, "%.6f,%.6f,%.6f,%s\n", s.x_c, s.z, s.Cp, String(s.side))
        end
    end
end

function write_combined_csv(path::String, stations::Vector{Tuple{Float64, Vector{CpSample}}})
    open(path, "w") do io
        println(io, "y_b,x_c,z,Cp,side")
        for (yb, samples) in stations
            for s in samples
                @printf(io, "%.4f,%.6f,%.6f,%.6f,%s\n", yb, s.x_c, s.z, s.Cp, String(s.side))
            end
        end
    end
end

# ----- main -----------------------------------------------------------------

function main(args::Vector{String})
    if length(args) < 1
        println("Usage: julia extract_oneram6_cp.jl <surface.vtu> [options]")
        println("Options:")
        println("  --span b=<value>         semi-span of the wing in meters (default 1.2163 for ONERA M6)")
        println("  --chord c=<value>        root chord of the wing in meters (default 1.0)")
        println("  --xmin x=<value>         LE x-coordinate in domain frame (auto-detected from STL bounds if omitted)")
        println("  --stations y1,y2,...     y/b fractions (default Schmitt/Charpin 7-station set)")
        println("  --field NAME             CellData field name (default 'Cp'; try 'Cp_mean' for time-averaged)")
        println("  --outdir PATH            output directory (default 'schmitt_cp/')")
        return 1
    end

    vtu_path = args[1]
    span     = 1.2163   # ONERA M6 semi-span (m)
    chord    = 1.0      # root chord (m)
    xmin     = nothing  # auto-detect
    stations = [0.20, 0.44, 0.65, 0.80, 0.90, 0.95, 0.99]
    fieldname = "Cp"
    outdir    = "schmitt_cp/"

    i = 2
    while i <= length(args)
        a = args[i]
        if startswith(a, "--span")
            span = parse(Float64, split(a, "=", limit=2)[2])
        elseif startswith(a, "--chord")
            chord = parse(Float64, split(a, "=", limit=2)[2])
        elseif startswith(a, "--xmin")
            xmin = parse(Float64, split(a, "=", limit=2)[2])
        elseif startswith(a, "--stations")
            stations = parse.(Float64, split(split(a, "=", limit=2)[2], ","))
        elseif startswith(a, "--field")
            fieldname = String(split(a, "=", limit=2)[2])
        elseif startswith(a, "--outdir")
            outdir = String(split(a, "=", limit=2)[2])
        end
        i += 1
    end

    isdir(outdir) || mkpath(outdir)

    println("[Cp extraction] reading $(vtu_path)")
    centroids, normals_comp, fld = extract_triangle_data(vtu_path, fieldname)
    n_tri = size(centroids, 2)
    println("[Cp extraction] $(n_tri) triangles; field '$(fieldname)' range = [$(minimum(fld)), $(maximum(fld))]")

    # Auto-detect x_LE from centroids if not given
    if xmin === nothing
        xmin = minimum(centroids[1, :])
    end

    # Per-triangle tolerance in y: half of the median triangle edge length in y.
    # A triangle at a spanwise station contributes if its centroid is within this.
    tri_size_y = median(abs.(diff(sort(unique(round.(centroids[2, :], digits=4))))))
    tol_y = max(tri_size_y * 0.6, span * 0.005)

    station_data = Tuple{Float64, Vector{CpSample}}[]
    for y_frac in stations
        y_station = y_frac * span
        samples = extract_station(centroids, normals_comp, fld;
                                   y_station=y_station, tol_y=tol_y,
                                   x_min=xmin, x_max=xmin+chord, chord=chord)
        push!(station_data, (y_frac, samples))
        out_csv = joinpath(outdir, @sprintf("cp_yb_%02d.csv", round(Int, y_frac * 100)))
        write_station_csv(out_csv, samples, y_frac)
        upper_ct = count(s -> s.side == :upper, samples)
        lower_ct = count(s -> s.side == :lower, samples)
        @printf("  y/b = %.2f: %d upper + %d lower samples  →  %s\n",
                y_frac, upper_ct, lower_ct, out_csv)
    end

    combined = joinpath(outdir, "cp_all_stations.csv")
    write_combined_csv(combined, station_data)
    println("[Cp extraction] combined: $(combined)")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
