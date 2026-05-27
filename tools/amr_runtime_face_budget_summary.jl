#!/usr/bin/env julia
# Summarize the subcycle-aware AMR runtime face-budget diagnostic.
#
# Usage:
#   julia tools/amr_runtime_face_budget_summary.jl RESULT_DIR_OR_CSV [--top N]

using Printf
using Dates

function usage()
    println("Usage: julia tools/amr_runtime_face_budget_summary.jl RESULT_DIR_OR_CSV [--top N]")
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

csv_path = isdir(input_path) ? joinpath(input_path, "amr_runtime_face_budget_history.csv") : input_path
isfile(csv_path) || error("AMR runtime face-budget CSV not found: $csv_path")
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
    dmass_signed::Float64
    dmass_abs::Float64
    dmass_sq::Float64
    dmom_signed::Float64
    dmom_abs::Float64
    dmom_sq::Float64
    parent_time::Float64
    child_time::Float64
end

Accum() = Accum(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

function update!(a::Accum, r)
    dm = asfloat(get(r, "dmass_flux_rate", missing))
    dp = asfloat(get(r, "dmom_flux_rate", missing))
    a.n += 1
    if isfinite(dm)
        a.dmass_signed += dm
        a.dmass_abs += abs(dm)
        a.dmass_sq += dm * dm
    end
    if isfinite(dp)
        a.dmom_signed += dp
        a.dmom_abs += abs(dp)
        a.dmom_sq += dp * dp
    end
    a.parent_time += asfloat(get(r, "parent_time", missing); default=0.0)
    a.child_time += asfloat(get(r, "child_time", missing); default=0.0)
    return a
end

mean_abs_mass(a::Accum) = a.n > 0 ? a.dmass_abs / a.n : NaN
mean_mass(a::Accum) = a.n > 0 ? a.dmass_signed / a.n : NaN
rms_mass(a::Accum) = a.n > 0 ? sqrt(a.dmass_sq / a.n) : NaN
mean_abs_mom(a::Accum) = a.n > 0 ? a.dmom_abs / a.n : NaN
mean_mom(a::Accum) = a.n > 0 ? a.dmom_signed / a.n : NaN
rms_mom(a::Accum) = a.n > 0 ? sqrt(a.dmom_sq / a.n) : NaN

header, rows = read_csv_rows(csv_path)
isempty(rows) && error("AMR runtime face-budget CSV has no rows: $csv_path")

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
for r in latest_rows
    face_id = string(get(r, "face_id", ""))
    isempty(face_id) && continue
    update!(get!(by_face, face_id, Accum()), r)
end

function top_faces(by_face::Dict{String,Accum}, field::Symbol, n::Int)
    pairs = collect(by_face)
    if field == :mass
        sort!(pairs, by = p -> p.second.dmass_abs, rev=true)
    else
        sort!(pairs, by = p -> p.second.dmom_abs, rev=true)
    end
    return pairs[1:min(n, length(pairs))]
end

out_md = joinpath(result_dir, "AMR_runtime_face_budget_summary.md")
open(out_md, "w") do io
    println(io, "# AMR Runtime Face Budget Summary")
    println(io)
    println(io, "- Source: `$(basename(csv_path))`")
    println(io, "- Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
    println(io, "- Rows: $(length(rows))")
    println(io, "- Latest step: $(Int(round(latest_step)))")
    println(io, "- Latest-step rows: $(length(latest_rows))")
    println(io)
    println(io, "## Latest Step By Axis")
    println(io)
    println(io, "| Parent | Child | Axis | Sign | Faces | mean dmass rate | mean abs dmass rate | rms dmass rate | mean dmom rate | mean abs dmom rate | rms dmom rate | parent time | child time |")
    println(io, "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sort(collect(keys(by_axis)))
        a = by_axis[key]
        parent, child, axis, sign = key
        @printf(io, "| %d | %d | %s | %+d | %d | %s | %s | %s | %s | %s | %s | %s | %s |\n",
            parent, child, axis, sign, a.n,
            fmt(mean_mass(a)), fmt(mean_abs_mass(a)), fmt(rms_mass(a)),
            fmt(mean_mom(a)), fmt(mean_abs_mom(a)), fmt(rms_mom(a)),
            fmt(a.parent_time), fmt(a.child_time))
    end
    println(io)
    println(io, "## Worst Faces By Momentum Budget")
    println(io)
    println(io, "| Face | mean abs dmom rate | mean dmom rate | mean abs dmass rate |")
    println(io, "|:---|---:|---:|---:|")
    for (face, a) in top_faces(by_face, :mom, top_n)
        @printf(io, "| `%s` | %s | %s | %s |\n",
            face, fmt(mean_abs_mom(a)), fmt(mean_mom(a)), fmt(mean_abs_mass(a)))
    end
end

println("Wrote ", out_md)
println("Latest step: ", Int(round(latest_step)), " rows=", length(latest_rows))
for key in sort(collect(keys(by_axis)))
    a = by_axis[key]
    parent, child, axis, sign = key
    @printf("L%d->L%d %s%+d n=%d mean|dmass_rate|=%s mean|dmom_rate|=%s parent_time=%s child_time=%s\n",
        parent, child, axis, sign, a.n,
        fmt(mean_abs_mass(a)), fmt(mean_abs_mom(a)),
        fmt(a.parent_time), fmt(a.child_time))
end
