#!/usr/bin/env julia
# ==============================================================================
# convergence_study.jl
# ==============================================================================
# Run the same case at multiple surface resolutions and aggregate seam metrics
# vs the AMR-boundary diagnostic. The output is a CSV table that can be plotted
# directly to verify that AMR-coupling artifacts scale as 1/Δx² (i.e., they're
# resolution-related, NOT architecture bugs) — which is the validation curve
# every LBM-AMR paper requires.
#
# Usage (from repo root):
#   julia --project=src tools/convergence_study.jl ONERAM6_M0_8395 128 192 256 384
#
# What it does:
#   1. For each resolution, copies the case into a temp dir, edits
#      surface_resolution + output_dir, and points cases_to_run.yaml at it.
#   2. Runs `julia --project=src src/main.jl` for each.
#   3. After each run, reads the seam-summary CSVs (steps 200, 400) and
#      records mean_abs_jump for x-owner, x-mode, y-owner, y-mode buckets.
#   4. Writes `convergence_study.csv` with columns:
#         resolution, dx_l4_mm, step, x_owner, x_mode, y_owner, y_mode, ratio_to_smallest
#
# Plotting:
#   The ratio_to_smallest column should follow (Δx_min/Δx)² for an SOTA scheme.
#   Linear plot ratio vs Δx² should give a straight line through (0,0).
# ==============================================================================

using YAML
using Printf
using Dates

const REPO_ROOT = dirname(@__DIR__)

function usage()
    println("Usage: julia --project=src tools/convergence_study.jl CASE_NAME RES1 RES2 [RES3 ...]")
    println()
    println("  CASE_NAME : a directory under CASES/ (e.g. ONERAM6_M0_8395)")
    println("  RESi      : surface_resolution values to sweep (e.g. 128 192 256 384)")
    println()
    println("Output: convergence_study_<CASE_NAME>_<TIMESTAMP>.csv next to this script.")
    exit(1)
end

length(ARGS) < 2 && usage()

const CASE_NAME = ARGS[1]
const RESOLUTIONS = parse.(Int, ARGS[2:end])

const CASE_DIR = joinpath(REPO_ROOT, "CASES", CASE_NAME)
isdir(CASE_DIR) || error("Case directory not found: $CASE_DIR")

const ORIG_CFG_PATH = joinpath(CASE_DIR, "config.yaml")
const ORIG_CFG_BACKUP = joinpath(CASE_DIR, "config.yaml.convergence_study_backup")
const ORIG_RUN_LIST = joinpath(REPO_ROOT, "cases_to_run.yaml")
const ORIG_RUN_LIST_BACKUP = joinpath(REPO_ROOT, "cases_to_run.yaml.convergence_study_backup")

# Back up files we'll modify so the original config isn't permanently changed.
cp(ORIG_CFG_PATH, ORIG_CFG_BACKUP, force=true)
cp(ORIG_RUN_LIST, ORIG_RUN_LIST_BACKUP, force=true)

# Restore at exit no matter what.
atexit(() -> begin
    println("[restore] Reverting config.yaml and cases_to_run.yaml")
    isfile(ORIG_CFG_BACKUP) && cp(ORIG_CFG_BACKUP, ORIG_CFG_PATH, force=true)
    isfile(ORIG_RUN_LIST_BACKUP) && cp(ORIG_RUN_LIST_BACKUP, ORIG_RUN_LIST, force=true)
    isfile(ORIG_CFG_BACKUP) && rm(ORIG_CFG_BACKUP)
    isfile(ORIG_RUN_LIST_BACKUP) && rm(ORIG_RUN_LIST_BACKUP)
end)

# Make cases_to_run.yaml point only at our case.
open(ORIG_RUN_LIST, "w") do io
    println(io, "case_folders:")
    println(io, "  - \"$CASE_NAME\"")
end

const TS = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
const OUTPUT_CSV = joinpath(@__DIR__, "convergence_study_$(CASE_NAME)_$TS.csv")

function read_seam_summary(path::String)
    isfile(path) || return nothing
    rows = Dict{Tuple{String,String}, Float64}()  # (axis, bucket) -> mean_abs_jump
    open(path, "r") do io
        readline(io)  # header
        for line in eachline(io)
            isempty(strip(line)) && continue
            parts = split(line, ',')
            length(parts) >= 4 || continue
            axis = strip(parts[1])
            bucket = strip(parts[2])
            v = tryparse(Float64, strip(parts[4]))
            v === nothing && continue
            rows[(axis, bucket)] = v
        end
    end
    return rows
end

function compute_dx_l4_mm(cfg::Dict, sr::Int)
    # Best-effort estimate: dx_L1 = ref_length / surface_resolution (matches LUDWIG's
    # SR convention). dx_L4 = dx_L1 / 2^(num_levels - 1).
    ref_len_m = Float64(get(cfg["basic"], "reference_length_for_meshing", 1.0))
    n_lev = Int(get(cfg["basic"], "num_levels", 1))
    dx_l1_m = ref_len_m / sr
    dx_l4_m = dx_l1_m / 2^(n_lev - 1)
    return 1000.0 * dx_l4_m
end

results = Vector{Dict{String,Any}}()

for sr in RESOLUTIONS
    println("="^72)
    @printf("Convergence study: %s @ surface_resolution = %d\n", CASE_NAME, sr)
    println("="^72)
    tag = "convstudy_sr$(sr)"

    cfg = YAML.load_file(ORIG_CFG_BACKUP)
    cfg["basic"]["surface_resolution"] = sr
    cfg["basic"]["simulation"]["output_dir"] = "RESULTS_$(tag)"
    # Force to a moderate length sufficient to reach the seam diagnostic at step 400.
    # Don't override if user already set steps >= 400.
    if get(cfg["basic"]["simulation"], "steps", 0) < 400
        cfg["basic"]["simulation"]["steps"] = 400
    end
    open(ORIG_CFG_PATH, "w") do io
        YAML.write(io, cfg)
    end

    out_dir = joinpath(CASE_DIR, cfg["basic"]["simulation"]["output_dir"])
    log_path = joinpath(CASE_DIR, "$(tag).log")
    cmd = `julia --project=src src/main.jl`
    println("[run] $sr: writing log to $log_path")
    run(pipeline(cmd, stdout=log_path, stderr=log_path))

    for step in (200, 400)
        seam_path = joinpath(out_dir, @sprintf("amr_seam_%06d_summary_raw.csv", step))
        rows = read_seam_summary(seam_path)
        rows === nothing && (println("  step $step: missing seam file; skipping"); continue)
        push!(results, Dict(
            "resolution" => sr,
            "dx_l4_mm" => compute_dx_l4_mm(cfg, sr),
            "step" => step,
            "x_owner" => get(rows, ("x", "owner"), NaN),
            "x_mode"  => get(rows, ("x", "mode"),  NaN),
            "x_plain" => get(rows, ("x", "plain"), NaN),
            "y_owner" => get(rows, ("y", "owner"), NaN),
            "y_mode"  => get(rows, ("y", "mode"),  NaN),
            "y_plain" => get(rows, ("y", "plain"), NaN),
        ))
    end
end

# Compute ratio_to_smallest using the smallest dx_l4_mm as reference.
if !isempty(results)
    smallest = minimum(r["dx_l4_mm"] for r in results)
    for r in results
        r["dx_l4_mm_ratio"] = r["dx_l4_mm"] / smallest
    end
    smallest_x_owner_step400 = NaN
    for r in results
        if r["step"] == 400 && abs(r["dx_l4_mm"] - smallest) < 1e-9
            smallest_x_owner_step400 = r["x_owner"]
            break
        end
    end
    for r in results
        r["x_owner_ratio"] = isnan(smallest_x_owner_step400) ? NaN : r["x_owner"] / smallest_x_owner_step400
    end
end

open(OUTPUT_CSV, "w") do io
    println(io, "resolution,dx_l4_mm,dx_l4_mm_ratio,step,x_owner,x_owner_ratio_step400_smallest,x_mode,x_plain,y_owner,y_mode,y_plain")
    for r in results
        @printf(io, "%d,%.6f,%.4f,%d,%.6e,%.4f,%.6e,%.6e,%.6e,%.6e,%.6e\n",
                r["resolution"], r["dx_l4_mm"], get(r, "dx_l4_mm_ratio", NaN),
                r["step"], r["x_owner"], get(r, "x_owner_ratio", NaN),
                r["x_mode"], r["x_plain"], r["y_owner"], r["y_mode"], r["y_plain"])
    end
end

println()
println("="^72)
println("Convergence study complete.")
@printf("Output: %s\n", OUTPUT_CSV)
println("="^72)
println()
println("Expected for an SOTA AMR coupling: x_owner should scale as (Δx)² i.e.")
println("ratio_smallest_to_R should equal (Δx_smallest/Δx_R)². If it scales weaker")
println("than (Δx)¹, an architecture-level issue remains beyond resolution.")
