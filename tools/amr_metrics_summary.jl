#!/usr/bin/env julia
# Summarize AMR regression metrics from one or more result directories.
#
# Usage:
#   julia tools/amr_metrics_summary.jl CASES/AcousticPulse_Outlet/RESULTS_x [...]
#
# Output:
#   Writes AMR_metrics_summary.md inside each result directory and prints a
#   compact table to stdout. Uses only Base/Printf so it can run in this repo's
#   minimal project environment.

using Printf
using Dates

const DEFAULT_LIMITS = (
    face_mean_abs_drho = 2.0e-7,
    face_mean_abs_du = 1.0e-6,
    pi_mean_abs_dpi = 5.0e-7,
    prolong_incomplete_cubic = 0.0,
    prolong_anchor_invalid = 0.0,
    l2_fine_boundary_hp_mean = 1.0e-7,
    l1_coarse_shell_hp_mean = 3.0e-7,
    mass_drift_rel = 5.0e-6,
    energy_drift_rel = 5.0e-6,
)

function usage()
    println("Usage: julia tools/amr_metrics_summary.jl RESULT_DIR [RESULT_DIR ...]")
    exit(1)
end

isempty(ARGS) && usage()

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
    isfile(path) || return nothing
    lines = readlines(path)
    isempty(lines) && return nothing
    header = split(lines[1], ',')
    rows = Vector{Dict{String,Any}}()
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(line, ',')
        row = Dict{String,Any}()
        for (i, name) in enumerate(header)
            row[name] = i <= length(parts) ? parse_cell(parts[i]) : missing
        end
        push!(rows, row)
    end
    return rows
end

asfloat(x; default=NaN) = x === missing ? default :
    x isa Number ? Float64(x) :
    try parse(Float64, string(x)) catch; default end

asint(x; default=0) = x === missing ? default :
    x isa Integer ? Int(x) :
    x isa Number ? Int(round(x)) :
    try parse(Int, string(x)) catch; default end

function latest_row(rows)
    rows === nothing && return nothing
    isempty(rows) && return nothing
    return rows[argmax([asfloat(get(r, "step", missing); default=-Inf) for r in rows])]
end

function latest_step_rows(rows)
    rows === nothing && return Dict{String,Any}[]
    isempty(rows) && return Dict{String,Any}[]
    latest_step = maximum([asfloat(get(r, "step", missing); default=-Inf) for r in rows])
    return [r for r in rows if asfloat(get(r, "step", missing); default=-Inf) == latest_step]
end

function latest_level_row(rows, level::Int)
    rows === nothing && return nothing
    candidates = [r for r in rows if asint(get(r, "level", missing); default=-1) == level]
    isempty(candidates) && return nothing
    return candidates[argmax([asfloat(get(r, "step", missing); default=-Inf) for r in candidates])]
end

function spacetime_flux_budget(rows)
    rows === nothing && return (
        mass_signed_mean = NaN,
        mass_abs_mean = NaN,
        mass_bias_ratio = NaN,
        mom_signed_mean = NaN,
        mom_abs_mean = NaN,
        mom_bias_ratio = NaN,
        face_step_samples = NaN,
    )
    isempty(rows) && return (
        mass_signed_mean = NaN,
        mass_abs_mean = NaN,
        mass_bias_ratio = NaN,
        mom_signed_mean = NaN,
        mom_abs_mean = NaN,
        mom_bias_ratio = NaN,
        face_step_samples = NaN,
    )

    # Guzik/Colella-style AMR coupling is a space-time conservation problem.
    # The instantaneous face jump can be small while a persistent signed bias
    # accumulates over many coarse steps.  Integrate each parent/child interface
    # pair over diagnostic intervals, using face_count as the quadrature weight.
    sorted_rows = sort(rows, by = r -> (
        asfloat(get(r, "step", missing); default=Inf),
        asint(get(r, "parent_level", missing); default=typemax(Int)),
        asint(get(r, "child_level", missing); default=typemax(Int)),
    ))
    last_step = Dict{Tuple{Int,Int},Float64}()
    mass_signed = 0.0
    mass_abs = 0.0
    mom_signed = 0.0
    mom_abs = 0.0
    face_step_samples = 0.0

    for r in sorted_rows
        step = asfloat(get(r, "step", missing); default=NaN)
        isfinite(step) || continue
        parent = asint(get(r, "parent_level", missing); default=-1)
        child = asint(get(r, "child_level", missing); default=-1)
        parent > 0 && child > 0 || continue
        key = (parent, child)
        prev = get(last_step, key, 0.0)
        dt = max(step - prev, 0.0)
        last_step[key] = step
        dt > 0.0 || continue

        n_faces = asfloat(get(r, "face_count", missing); default=NaN)
        isfinite(n_faces) && n_faces > 0.0 || continue
        w = n_faces * dt

        dm = asfloat(get(r, "face_mean_dmass_flux", missing); default=NaN)
        dam = asfloat(get(r, "face_mean_abs_dmass_flux", missing); default=NaN)
        dp = asfloat(get(r, "face_mean_dmom_flux", missing); default=NaN)
        dap = asfloat(get(r, "face_mean_abs_dmom_flux", missing); default=NaN)
        if isfinite(dm)
            mass_signed += dm * w
        end
        if isfinite(dam)
            mass_abs += dam * w
        end
        if isfinite(dp)
            mom_signed += dp * w
        end
        if isfinite(dap)
            mom_abs += dap * w
        end
        face_step_samples += w
    end

    denom = face_step_samples > 0.0 ? face_step_samples : NaN
    return (
        mass_signed_mean = mass_signed / denom,
        mass_abs_mean = mass_abs / denom,
        mass_bias_ratio = mass_abs > 0.0 ? abs(mass_signed) / mass_abs : NaN,
        mom_signed_mean = mom_signed / denom,
        mom_abs_mean = mom_abs / denom,
        mom_bias_ratio = mom_abs > 0.0 ? abs(mom_signed) / mom_abs : NaN,
        face_step_samples = face_step_samples,
    )
end

function verdict(value::Float64, limit::Float64; lower_is_better=true)
    !isfinite(value) && return "n/a"
    ok = lower_is_better ? value <= limit : value >= limit
    return ok ? "PASS" : "FAIL"
end

function fmt(x)
    !isfinite(x) && return "n/a"
    return @sprintf("%.3e", x)
end

function summarize_result(dir::String)
    result_dir = abspath(dir)
    isdir(result_dir) || error("Result directory not found: $result_dir")

    iface_rows = read_csv_rows(joinpath(result_dir, "amr_interface_history.csv"))
    st_flux = spacetime_flux_budget(iface_rows)
    iface_latest = latest_step_rows(iface_rows)
    hp_rows = read_csv_rows(joinpath(result_dir, "amr_highpass_history.csv"))
    audit = latest_row(read_csv_rows(joinpath(result_dir, "compressible_audit_history.csv")))
    hpl1 = latest_level_row(hp_rows, 1)
    hpl2 = latest_level_row(hp_rows, 2)

    step = isempty(iface_latest) ? -1 : asint(get(iface_latest[1], "step", missing); default=-1)
    face_drho = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_drho", missing)) for r in iface_latest)
    face_du = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_du", missing)) for r in iface_latest)
    face_dmass_flux = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_dmass_flux", missing)) for r in iface_latest)
    face_dmom_flux = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_dmom_flux", missing)) for r in iface_latest)
    face_drho_single = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_drho_single", missing)) for r in iface_latest)
    face_drho_multi = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_drho_multi", missing)) for r in iface_latest)
    face_du_single = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_du_single", missing)) for r in iface_latest)
    face_du_multi = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_du_multi", missing)) for r in iface_latest)
    face_flux_single = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_dmass_flux_single", missing)) for r in iface_latest)
    face_flux_multi = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "face_mean_abs_dmass_flux_multi", missing)) for r in iface_latest)
    pi_jump = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "pi_mean_abs_dpi", missing)) for r in iface_latest)
    prolong_bad = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "prolong_incomplete_cubic", missing)) for r in iface_latest)
    prolong_anchor = isempty(iface_latest) ? NaN : maximum(asfloat(get(r, "prolong_anchor_invalid", missing)) for r in iface_latest)
    n_pairs = length(iface_latest)

    l1_coarse = hpl1 === nothing ? NaN : asfloat(get(hpl1, "mean_coarse_shell", missing))
    l1_xneg = hpl1 === nothing ? NaN : asfloat(get(hpl1, "mean_coarse_xneg", missing))
    l1_xpos = hpl1 === nothing ? NaN : asfloat(get(hpl1, "mean_coarse_xpos", missing))
    l2_fine = hpl2 === nothing ? NaN : asfloat(get(hpl2, "mean_fine_boundary", missing))

    mass_drift = audit === nothing ? NaN : abs(asfloat(get(audit, "mass_drift_rel", missing)))
    energy_drift = audit === nothing ? NaN : abs(asfloat(get(audit, "energy_drift_rel", missing)))

    out_md = joinpath(result_dir, "AMR_metrics_summary.md")
    open(out_md, "w") do io
        println(io, "# AMR Metrics Summary")
        println(io)
        println(io, "- Result: `$(basename(result_dir))`")
        println(io, "- Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
        println(io, "- Step: $step")
        println(io, "- AMR interface rows at latest step: $n_pairs")
        println(io, "- Interface metrics use worst value across latest-step pairs.")
        println(io)
        println(io, "| Metric | Value | Limit | Verdict |")
        println(io, "|---|---:|---:|---|")
        @printf(io, "| mean abs(drho) face jump | %s | %.3e | %s |\n", fmt(face_drho), DEFAULT_LIMITS.face_mean_abs_drho, verdict(face_drho, DEFAULT_LIMITS.face_mean_abs_drho))
        @printf(io, "| mean abs(du) face jump | %s | %.3e | %s |\n", fmt(face_du), DEFAULT_LIMITS.face_mean_abs_du, verdict(face_du, DEFAULT_LIMITS.face_mean_abs_du))
        @printf(io, "| mean abs(dPi) face jump | %s | %.3e | %s |\n", fmt(pi_jump), DEFAULT_LIMITS.pi_mean_abs_dpi, verdict(pi_jump, DEFAULT_LIMITS.pi_mean_abs_dpi))
        @printf(io, "| mean abs(face mass flux jump) | %s | observe | n/a |\n", fmt(face_dmass_flux))
        @printf(io, "| mean abs(normal momentum flux jump) | %s | observe | n/a |\n", fmt(face_dmom_flux))
        @printf(io, "| space-time signed mass flux bias | %s | observe | n/a |\n", fmt(abs(st_flux.mass_signed_mean)))
        @printf(io, "| space-time signed momentum flux bias | %s | observe | n/a |\n", fmt(abs(st_flux.mom_signed_mean)))
        @printf(io, "| space-time mass/momentum bias ratio | %.3f / %.3f | observe | n/a |\n",
                st_flux.mass_bias_ratio, st_flux.mom_bias_ratio)
        @printf(io, "| single-face mean abs(drho/du/flux) | %s / %s / %s | observe | n/a |\n", fmt(face_drho_single), fmt(face_du_single), fmt(face_flux_single))
        @printf(io, "| multi-face mean abs(drho/du/flux) | %s / %s / %s | observe | n/a |\n", fmt(face_drho_multi), fmt(face_du_multi), fmt(face_flux_multi))
        @printf(io, "| incomplete cubic prolongation | %s | %.0f | %s |\n", fmt(prolong_bad), DEFAULT_LIMITS.prolong_incomplete_cubic, verdict(prolong_bad, DEFAULT_LIMITS.prolong_incomplete_cubic))
        @printf(io, "| invalid prolongation anchors | %s | %.0f | %s |\n", fmt(prolong_anchor), DEFAULT_LIMITS.prolong_anchor_invalid, verdict(prolong_anchor, DEFAULT_LIMITS.prolong_anchor_invalid))
        @printf(io, "| L1 coarse-shell speed HP mean | %s | %.3e | %s |\n", fmt(l1_coarse), DEFAULT_LIMITS.l1_coarse_shell_hp_mean, verdict(l1_coarse, DEFAULT_LIMITS.l1_coarse_shell_hp_mean))
        @printf(io, "| L2 fine-boundary speed HP mean | %s | %.3e | %s |\n", fmt(l2_fine), DEFAULT_LIMITS.l2_fine_boundary_hp_mean, verdict(l2_fine, DEFAULT_LIMITS.l2_fine_boundary_hp_mean))
        @printf(io, "| mass drift rel | %s | %.3e | %s |\n", fmt(mass_drift), DEFAULT_LIMITS.mass_drift_rel, verdict(mass_drift, DEFAULT_LIMITS.mass_drift_rel))
        @printf(io, "| energy drift rel | %s | %.3e | %s |\n", fmt(energy_drift), DEFAULT_LIMITS.energy_drift_rel, verdict(energy_drift, DEFAULT_LIMITS.energy_drift_rel))
        println(io)
        println(io, "## Face Split")
        println(io)
        @printf(io, "- L1 coarse-shell x-/x+ mean speed HP: `%s / %s`\n", fmt(l1_xneg), fmt(l1_xpos))
        if isfinite(l1_xneg) && isfinite(l1_xpos) && l1_xpos > 0
            @printf(io, "- L1 x-/x+ ratio: `%.3f`\n", l1_xneg / l1_xpos)
        end
        println(io)
        println(io, "## Space-Time Flux Budget")
        println(io)
        println(io, "Integrated signed flux defects use all AMR interface diagnostic rows, weighted by face count and diagnostic step interval. This catches persistent conservative bias that may be hidden in latest-step absolute jump metrics.")
        @printf(io, "- face-step samples: `%s`\n", fmt(st_flux.face_step_samples))
        @printf(io, "- mass flux signed/abs mean: `%s / %s`\n",
                fmt(st_flux.mass_signed_mean), fmt(st_flux.mass_abs_mean))
        @printf(io, "- normal momentum flux signed/abs mean: `%s / %s`\n",
                fmt(st_flux.mom_signed_mean), fmt(st_flux.mom_abs_mean))
        @printf(io, "- mass/momentum signed bias ratio: `%.3f / %.3f`\n",
                st_flux.mass_bias_ratio, st_flux.mom_bias_ratio)
    end

    return (
        result = basename(result_dir),
        step = step,
        n_pairs = n_pairs,
        face_drho = face_drho,
        face_du = face_du,
        face_dmass_flux = face_dmass_flux,
        face_dmom_flux = face_dmom_flux,
        face_drho_single = face_drho_single,
        face_drho_multi = face_drho_multi,
        face_du_single = face_du_single,
        face_du_multi = face_du_multi,
        face_flux_single = face_flux_single,
        face_flux_multi = face_flux_multi,
        pi_jump = pi_jump,
        l1_coarse = l1_coarse,
        l2_fine = l2_fine,
        mass_drift = mass_drift,
        st_mass_bias = abs(st_flux.mass_signed_mean),
        st_mom_bias = abs(st_flux.mom_signed_mean),
        st_mass_ratio = st_flux.mass_bias_ratio,
        st_mom_ratio = st_flux.mom_bias_ratio,
        summary = out_md,
    )
end

summaries = [summarize_result(arg) for arg in ARGS]

println("result,step,n_pairs,worst_mean_abs_drho,worst_mean_abs_du,worst_mean_abs_dpi,worst_mean_abs_dmass_flux,worst_mean_abs_dmom_flux,st_mass_flux_bias,st_mom_flux_bias,st_mass_bias_ratio,st_mom_bias_ratio,single_drho,single_du,single_flux,multi_drho,multi_du,multi_flux,l1_coarse_hp,l2_fine_hp,mass_drift_rel,summary")
for s in summaries
    println(join((
        s.result,
        string(s.step),
        string(s.n_pairs),
        fmt(s.face_drho),
        fmt(s.face_du),
        fmt(s.pi_jump),
        fmt(s.face_dmass_flux),
        fmt(s.face_dmom_flux),
        fmt(s.st_mass_bias),
        fmt(s.st_mom_bias),
        @sprintf("%.3f", s.st_mass_ratio),
        @sprintf("%.3f", s.st_mom_ratio),
        fmt(s.face_drho_single),
        fmt(s.face_du_single),
        fmt(s.face_flux_single),
        fmt(s.face_drho_multi),
        fmt(s.face_du_multi),
        fmt(s.face_flux_multi),
        fmt(s.l1_coarse),
        fmt(s.l2_fine),
        fmt(s.mass_drift),
        s.summary,
    ), ","))
end
