#!/usr/bin/env julia
# Summarize signed AMR face flux budgets from amr_interface_history.csv.

using Printf

function usage()
    println("Usage: julia tools/amr_flux_budget_summary.jl RESULT_DIR")
    exit(1)
end

length(ARGS) == 1 || usage()

result_dir = abspath(ARGS[1])
csv_path = joinpath(result_dir, "amr_interface_history.csv")
isfile(csv_path) || error("Missing $csv_path")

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

lines = readlines(csv_path)
isempty(lines) && error("Empty $csv_path")
header = split(lines[1], ',')
rows = Dict{String,Any}[]
for line in lines[2:end]
    isempty(strip(line)) && continue
    parts = split(line, ',')
    row = Dict{String,Any}()
    for (i, name) in enumerate(header)
        row[name] = i <= length(parts) ? parse_cell(parts[i]) : missing
    end
    push!(rows, row)
end

asfloat(x; default=NaN) = x === missing ? default :
    x isa Number ? Float64(x) :
    try parse(Float64, string(x)) catch; default end
asint(x; default=0) = x === missing ? default :
    x isa Integer ? Int(x) :
    x isa Number ? Int(round(x)) :
    try parse(Int, string(x)) catch; default end

isempty(rows) && error("No data rows in $csv_path")
latest_step = maximum(asint(get(r, "step", missing); default=-1) for r in rows)
latest = [r for r in rows if asint(get(r, "step", missing); default=-1) == latest_step]

budget_cols = [
    "face_mean_dmass_flux_x_pos", "face_mean_dmass_flux_x_neg",
    "face_mean_dmass_flux_y_pos", "face_mean_dmass_flux_y_neg",
    "face_mean_dmass_flux_z_pos", "face_mean_dmass_flux_z_neg",
    "face_mean_dmom_flux_x_pos", "face_mean_dmom_flux_x_neg",
    "face_mean_dmom_flux_y_pos", "face_mean_dmom_flux_y_neg",
    "face_mean_dmom_flux_z_pos", "face_mean_dmom_flux_z_neg",
]

function strongest(row, cols)
    pairs = [(c, asfloat(get(row, c, missing))) for c in cols]
    filter!(p -> isfinite(p[2]), pairs)
    isempty(pairs) && return ("n/a", NaN)
    return pairs[argmax(abs(p[2]) for p in pairs)]
end

println("result,step,parent_level,child_level,strongest_budget,value,dmass_x_pos,dmass_x_neg,dmass_y_pos,dmass_y_neg,dmass_z_pos,dmass_z_neg,dmom_x_pos,dmom_x_neg,dmom_y_pos,dmom_y_neg,dmom_z_pos,dmom_z_neg")
for r in sort(latest, by = r -> asint(get(r, "parent_level", missing); default=0))
    col, val = strongest(r, budget_cols)
    @printf("%s,%d,%d,%d,%s,%.9e",
            basename(result_dir),
            latest_step,
            asint(get(r, "parent_level", missing)),
            asint(get(r, "child_level", missing)),
            col,
            val)
    for c in budget_cols
        @printf(",%.9e", asfloat(get(r, c, missing)))
    end
    println()
end
