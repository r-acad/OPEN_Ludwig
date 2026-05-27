#!/usr/bin/env julia
# Summarize the read-only AMR face-register diagnostic.
#
# Usage:
#   julia tools/amr_face_register_summary.jl RESULT_DIR [--top N]
#   julia tools/amr_face_register_summary.jl path/to/amr_face_register_history.csv [--top N]

using Printf
using Dates

function usage()
    println("Usage: julia tools/amr_face_register_summary.jl RESULT_DIR_OR_CSV [--top N]")
    exit(1)
end

isempty(ARGS) && usage()

input_path = ARGS[1]
top_n = 12
i = 2
while i <= length(ARGS)
    if ARGS[i] == "--top" && i < length(ARGS)
        global top_n = parse(Int, ARGS[i + 1])
        global i += 2
    else
        usage()
    end
end

csv_path = isdir(input_path) ? joinpath(input_path, "amr_face_register_history.csv") : input_path
isfile(csv_path) || error("AMR face-register CSV not found: $csv_path")
result_dir = dirname(csv_path)

function parse_cell(s::AbstractString)
    t = strip(s)
    isempty(t) && return missing
    try
        occursin(r"[\.eE+\-]", t) && return parse(Float64, t)
        return parse(Int, t)
    catch
        return t
    end
end

function read_csv_rows(path::String)
    lines = readlines(path)
    isempty(lines) && return String[], Dict{String,Any}[]
    header = split(lines[1], ',')
    rows = Vector{Dict{String,Any}}()
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(line, ',')
        row = Dict{String,Any}()
        for (j, name) in enumerate(header)
            row[name] = j <= length(parts) ? parse_cell(parts[j]) : missing
        end
        push!(rows, row)
    end
    return header, rows
end

asfloat(x; default=NaN) = x === missing ? default :
    x isa Number ? Float64(x) :
    try parse(Float64, string(x)) catch; default end

asint(x; default=0) = x === missing ? default :
    x isa Integer ? Int(x) :
    x isa Number ? Int(round(x)) :
    try parse(Int, string(x)) catch; default end

function fmt(x)
    !isfinite(x) && return "n/a"
    return @sprintf("%.3e", x)
end

mutable struct Accum
    n::Int
    mass_signed::Float64
    mass_abs::Float64
    mass_sq::Float64
    mass_max::Float64
    mom_signed::Float64
    mom_abs::Float64
    mom_sq::Float64
    mom_max::Float64
    trap_mass_signed::Float64
    trap_mass_abs::Float64
    trap_mass_sq::Float64
    trap_mass_max::Float64
    trap_mom_signed::Float64
    trap_mom_abs::Float64
    trap_mom_sq::Float64
    trap_mom_max::Float64
    drho_abs::Float64
    du_abs::Float64
    has_trap::Bool
end

Accum() = Accum(
    0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, false,
)

function update!(a::Accum, r)
    dm = asfloat(get(r, "dmass_flux", missing))
    dp = asfloat(get(r, "dmom_flux", missing))
    dm_trap_raw = get(r, "dmass_flux_trap", missing)
    dp_trap_raw = get(r, "dmom_flux_trap", missing)
    dm_trap = asfloat(dm_trap_raw)
    dp_trap = asfloat(dp_trap_raw)
    drho = asfloat(get(r, "drho", missing))
    du = asfloat(get(r, "du", missing))
    a.n += 1
    if isfinite(dm)
        adm = abs(dm)
        a.mass_signed += dm
        a.mass_abs += adm
        a.mass_sq += dm * dm
        a.mass_max = max(a.mass_max, adm)
    end
    if isfinite(dp)
        adp = abs(dp)
        a.mom_signed += dp
        a.mom_abs += adp
        a.mom_sq += dp * dp
        a.mom_max = max(a.mom_max, adp)
    end
    if isfinite(dm_trap)
        a.has_trap = true
        adm = abs(dm_trap)
        a.trap_mass_signed += dm_trap
        a.trap_mass_abs += adm
        a.trap_mass_sq += dm_trap * dm_trap
        a.trap_mass_max = max(a.trap_mass_max, adm)
    elseif isfinite(dm)
        adm = abs(dm)
        a.trap_mass_signed += dm
        a.trap_mass_abs += adm
        a.trap_mass_sq += dm * dm
        a.trap_mass_max = max(a.trap_mass_max, adm)
    end
    if isfinite(dp_trap)
        a.has_trap = true
        adp = abs(dp_trap)
        a.trap_mom_signed += dp_trap
        a.trap_mom_abs += adp
        a.trap_mom_sq += dp_trap * dp_trap
        a.trap_mom_max = max(a.trap_mom_max, adp)
    elseif isfinite(dp)
        adp = abs(dp)
        a.trap_mom_signed += dp
        a.trap_mom_abs += adp
        a.trap_mom_sq += dp * dp
        a.trap_mom_max = max(a.trap_mom_max, adp)
    end
    isfinite(drho) && (a.drho_abs += abs(drho))
    isfinite(du) && (a.du_abs += abs(du))
    return a
end

mean_abs_mass(a::Accum) = a.n > 0 ? a.mass_abs / a.n : NaN
mean_mass(a::Accum) = a.n > 0 ? a.mass_signed / a.n : NaN
rms_mass(a::Accum) = a.n > 0 ? sqrt(a.mass_sq / a.n) : NaN
mean_abs_mom(a::Accum) = a.n > 0 ? a.mom_abs / a.n : NaN
mean_mom(a::Accum) = a.n > 0 ? a.mom_signed / a.n : NaN
rms_mom(a::Accum) = a.n > 0 ? sqrt(a.mom_sq / a.n) : NaN
mean_abs_mass_trap(a::Accum) = a.n > 0 ? a.trap_mass_abs / a.n : NaN
mean_mass_trap(a::Accum) = a.n > 0 ? a.trap_mass_signed / a.n : NaN
rms_mass_trap(a::Accum) = a.n > 0 ? sqrt(a.trap_mass_sq / a.n) : NaN
mean_abs_mom_trap(a::Accum) = a.n > 0 ? a.trap_mom_abs / a.n : NaN
mean_mom_trap(a::Accum) = a.n > 0 ? a.trap_mom_signed / a.n : NaN
rms_mom_trap(a::Accum) = a.n > 0 ? sqrt(a.trap_mom_sq / a.n) : NaN
mean_abs_drho(a::Accum) = a.n > 0 ? a.drho_abs / a.n : NaN
mean_abs_du(a::Accum) = a.n > 0 ? a.du_abs / a.n : NaN

header, rows = read_csv_rows(csv_path)
isempty(rows) && error("AMR face-register CSV has no rows: $csv_path")

latest_step = maximum(asfloat(get(r, "step", missing); default=-Inf) for r in rows)
latest_rows = [r for r in rows if asfloat(get(r, "step", missing); default=-Inf) == latest_step]

by_axis = Dict{Tuple{Int,Int,String,Int},Accum}()
for r in latest_rows
    key = (
        asint(get(r, "parent_level", missing); default=-1),
        asint(get(r, "child_level", missing); default=-1),
        string(get(r, "axis", "")),
        asint(get(r, "normal_sign", missing); default=0),
    )
    update!(get!(by_axis, key, Accum()), r)
end

by_face = Dict{String,Accum}()
for r in rows
    face_id = string(get(r, "face_id", ""))
    isempty(face_id) && continue
    update!(get!(by_face, face_id, Accum()), r)
end

function top_faces(by_face::Dict{String,Accum}, field::Symbol, n::Int)
    pairs = collect(by_face)
    if field == :mass
        sort!(pairs, by = p -> p.second.mass_abs, rev=true)
    else
        sort!(pairs, by = p -> p.second.mom_abs, rev=true)
    end
    return pairs[1:min(n, length(pairs))]
end

out_md = joinpath(result_dir, "AMR_face_register_summary.md")
open(out_md, "w") do io
    println(io, "# AMR Face Register Summary")
    println(io)
    println(io, "- Source: `$(basename(csv_path))`")
    println(io, "- Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
    println(io, "- Rows: $(length(rows))")
    println(io, "- Latest step: $(Int(round(latest_step)))")
    println(io, "- Latest-step rows: $(length(latest_rows))")
    if any(a -> a.has_trap, values(by_axis))
        println(io, "- Trap columns: available `_old` macro snapshots, useful as a time-anchor audit but not a true conservative coarse-step flux register when child levels are subcycled.")
    end
    println(io)

    println(io, "## Latest Step By Axis")
    println(io)
    println(io, "| Parent | Child | Axis | Sign | Faces | mean dmass | mean abs dmass | trap mean abs dmass | mean dmom | mean abs dmom | trap mean abs dmom | mean abs drho | mean abs du |")
    println(io, "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sort(collect(keys(by_axis)))
        a = by_axis[key]
        parent, child, axis, sign = key
        @printf(io, "| %d | %d | %s | %+d | %d | %s | %s | %s | %s | %s | %s | %s | %s |\n",
            parent, child, axis, sign, a.n,
            fmt(mean_mass(a)), fmt(mean_abs_mass(a)), fmt(mean_abs_mass_trap(a)),
            fmt(mean_mom(a)), fmt(mean_abs_mom(a)), fmt(mean_abs_mom_trap(a)),
            fmt(mean_abs_drho(a)), fmt(mean_abs_du(a)))
    end
    println(io)

    println(io, "## Worst Faces By Integrated Mass Residual")
    println(io)
    println(io, "| Face | Samples | sum abs dmass | mean dmass | mean abs dmass | sum abs dmom | mean abs dmom |")
    println(io, "|:---|---:|---:|---:|---:|---:|---:|")
    for (face, a) in top_faces(by_face, :mass, top_n)
        @printf(io, "| `%s` | %d | %s | %s | %s | %s | %s |\n",
            face, a.n, fmt(a.mass_abs), fmt(mean_mass(a)), fmt(mean_abs_mass(a)),
            fmt(a.mom_abs), fmt(mean_abs_mom(a)))
    end
    println(io)

    println(io, "## Worst Faces By Integrated Momentum Residual")
    println(io)
    println(io, "| Face | Samples | sum abs dmom | mean dmom | mean abs dmom | sum abs dmass | mean abs dmass |")
    println(io, "|:---|---:|---:|---:|---:|---:|---:|")
    for (face, a) in top_faces(by_face, :mom, top_n)
        @printf(io, "| `%s` | %d | %s | %s | %s | %s | %s |\n",
            face, a.n, fmt(a.mom_abs), fmt(mean_mom(a)), fmt(mean_abs_mom(a)),
            fmt(a.mass_abs), fmt(mean_abs_mass(a)))
    end
end

println("Wrote ", out_md)
println("Latest step: ", Int(round(latest_step)), " rows=", length(latest_rows))
for key in sort(collect(keys(by_axis)))
    a = by_axis[key]
    parent, child, axis, sign = key
    @printf("L%d->L%d %s%+d n=%d mean|dmass|=%s trap=%s mean|dmom|=%s trap=%s mean|drho|=%s mean|du|=%s\n",
        parent, child, axis, sign, a.n,
        fmt(mean_abs_mass(a)), fmt(mean_abs_mass_trap(a)),
        fmt(mean_abs_mom(a)), fmt(mean_abs_mom_trap(a)),
        fmt(mean_abs_drho(a)), fmt(mean_abs_du(a)))
end
