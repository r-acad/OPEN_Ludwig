#!/usr/bin/env julia
# Summarize the face-resolved D3Q population stream register.
#
# Usage:
#   julia tools/amr_population_face_register_summary.jl RESULT_DIR_OR_CSV [--top N]

using Printf
using Dates

function usage()
    println("Usage: julia tools/amr_population_face_register_summary.jl RESULT_DIR_OR_CSV [--top N]")
    exit(1)
end

isempty(ARGS) && usage()

input_path = ARGS[1]
top_n = 16
i = 2
while i <= length(ARGS)
    if ARGS[i] == "--top" && i < length(ARGS)
        global top_n = parse(Int, ARGS[i + 1])
        global i += 2
    else
        usage()
    end
end

csv_path = isdir(input_path) ? joinpath(input_path, "amr_population_stream_face_register_history.csv") : input_path
isfile(csv_path) || error("face-resolved population register CSV not found: $csv_path")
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
    rows = Dict{String,Any}[]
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
    return @sprintf("%.6e", x)
end

mutable struct Accum
    n::Int
    abs_delta::Float64
    signed_delta::Float64
    coarse::Float64
    fine::Float64
    m_normal::Float64
    abs_m_normal::Float64
    m_t1::Float64
    abs_m_t1::Float64
    m_t2::Float64
    abs_m_t2::Float64
    m_nn::Float64
    abs_m_nn::Float64
end

Accum() = Accum(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

function components(axis::String, sign::Int, cx::Float64, cy::Float64, cz::Float64)
    if axis == "x"
        return sign * cx, cy, cz
    elseif axis == "y"
        return sign * cy, cx, cz
    end
    return sign * cz, cx, cy
end

function update!(a::Accum, r)
    axis = string(get(r, "axis", ""))
    sign = asint(get(r, "normal_sign", missing); default=0)
    cx = asfloat(get(r, "cx", missing))
    cy = asfloat(get(r, "cy", missing))
    cz = asfloat(get(r, "cz", missing))
    delta = asfloat(get(r, "stream_delta", missing))
    coarse = asfloat(get(r, "coarse_stream", missing))
    fine = asfloat(get(r, "fine_stream", missing))
    isfinite(delta) || return a
    cn, ct1, ct2 = components(axis, sign, cx, cy, cz)
    a.n += 1
    a.signed_delta += delta
    a.abs_delta += abs(delta)
    isfinite(coarse) && (a.coarse += coarse)
    isfinite(fine) && (a.fine += fine)
    a.m_normal += delta * cn
    a.abs_m_normal += abs(delta * cn)
    a.m_t1 += delta * ct1
    a.abs_m_t1 += abs(delta * ct1)
    a.m_t2 += delta * ct2
    a.abs_m_t2 += abs(delta * ct2)
    a.m_nn += delta * cn * cn
    a.abs_m_nn += abs(delta * cn * cn)
    return a
end

_, rows = read_csv_rows(csv_path)
isempty(rows) && error("CSV has no rows: $csv_path")

latest_step = maximum(asfloat(get(r, "step", missing); default=-Inf) for r in rows)
latest_rows = [r for r in rows if asfloat(get(r, "step", missing); default=-Inf) == latest_step]

by_face = Dict{Tuple{Int,Int,String,Int},Accum}()
by_dir = Dict{Tuple{Int,Int,String,Int,Int},Accum}()
for r in latest_rows
    parent = asint(get(r, "parent_level", missing); default=-1)
    child = asint(get(r, "child_level", missing); default=-1)
    axis = string(get(r, "axis", ""))
    sign = asint(get(r, "normal_sign", missing); default=0)
    k = asint(get(r, "k", missing); default=0)
    update!(get!(by_face, (parent, child, axis, sign), Accum()), r)
    update!(get!(by_dir, (parent, child, axis, sign, k), Accum()), r)
end

function rel(a::Accum)
    denom = max(abs(a.coarse) + abs(a.fine), 1.0e-30)
    return a.abs_delta / denom
end

function bias(signed, absval)
    return absval > 0.0 ? abs(signed) / absval : NaN
end

out_md = joinpath(result_dir, "AMR_population_face_register_summary.md")
open(out_md, "w") do io
    println(io, "# AMR Population Face Register Summary")
    println(io)
    println(io, "- Source: `$(basename(csv_path))`")
    println(io, "- Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
    println(io, "- Latest step: $(Int(round(latest_step)))")
    println(io, "- Latest rows: $(length(latest_rows))")
    println(io)
    println(io, "## By Oriented Face")
    println(io)
    println(io, "| Parent | Child | Axis | Sign | Rows | abs delta | rel | signed/abs | normal moment | normal bias | nn moment |")
    println(io, "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sort(collect(keys(by_face)))
        parent, child, axis, sign = key
        a = by_face[key]
        @printf(io, "| %d | %d | %s | %+d | %d | %s | %.4f%% | %.1f%% | %s | %.1f%% | %s |\n",
            parent, child, axis, sign, a.n,
            fmt(a.abs_delta), 100 * rel(a), 100 * bias(a.signed_delta, a.abs_delta),
            fmt(a.m_normal), 100 * bias(a.m_normal, a.abs_m_normal), fmt(a.m_nn))
    end
    println(io)
    println(io, "## Worst Direction Rows")
    println(io)
    println(io, "| Parent | Child | Axis | Sign | k | abs delta | signed delta | normal moment | nn moment |")
    println(io, "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|")
    pairs = collect(by_dir)
    sort!(pairs, by = p -> p.second.abs_delta, rev=true)
    for (key, a) in pairs[1:min(top_n, length(pairs))]
        parent, child, axis, sign, k = key
        @printf(io, "| %d | %d | %s | %+d | %d | %s | %s | %s | %s |\n",
            parent, child, axis, sign, k,
            fmt(a.abs_delta), fmt(a.signed_delta), fmt(a.m_normal), fmt(a.m_nn))
    end
end

println("Wrote ", out_md)
for key in sort(collect(keys(by_face)))
    parent, child, axis, sign = key
    a = by_face[key]
    @printf("L%d->L%d %s%+d rows=%d abs=%s rel=%.4f%% signed/abs=%.1f%% normal=%s normal_bias=%.1f%% nn=%s\n",
        parent, child, axis, sign, a.n, fmt(a.abs_delta), 100 * rel(a),
        100 * bias(a.signed_delta, a.abs_delta), fmt(a.m_normal),
        100 * bias(a.m_normal, a.abs_m_normal), fmt(a.m_nn))
end
