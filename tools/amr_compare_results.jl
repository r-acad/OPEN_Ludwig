#!/usr/bin/env julia
# Compare AMR result directories with metric gates.
#
# Usage:
#   julia tools/amr_compare_results.jl [--step N] BASELINE_RESULT CANDIDATE_RESULT [...]
#
# The first result is the reference. Each candidate is marked ACCEPT/REJECT
# using conservative AMR-development gates:
#   - topology must stay exact;
#   - primary continuity metrics may not regress beyond a small tolerance;
#   - at least one primary metric must improve meaningfully;
#   - mass drift may not regress materially.

using Printf

const PRIMARY_METRICS = (
    :face_du,
    :face_drho,
    :pi_jump,
    :face_dmass_flux,
    :face_dmom_flux,
    :st_mass_bias,
    :st_mom_bias,
    :l1_coarse,
    :l2_fine,
)

const METRIC_LABELS = Dict(
    :face_du => "worst mean |du|",
    :face_drho => "worst mean |drho|",
    :pi_jump => "worst mean |dPi|",
    :face_dmass_flux => "worst mean |d(rho*u_n)|",
    :face_dmom_flux => "worst mean |d normal mom flux|",
    :st_mass_bias => "space-time signed mass flux bias",
    :st_mom_bias => "space-time signed momentum flux bias",
    :l1_coarse => "L1 coarse HP",
    :l2_fine => "L2 fine HP",
    :mass_drift => "mass drift",
    :prolong_bad => "incomplete prolongation",
    :prolong_anchor => "invalid anchors",
)

function usage()
    println("Usage: julia tools/amr_compare_results.jl [--step N] BASELINE_RESULT CANDIDATE_RESULT [...]")
    exit(1)
end

function parse_args(args)
    paths = String[]
    target_step = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--step"
            i == length(args) && usage()
            target_step = parse(Int, args[i + 1])
            i += 2
        elseif startswith(arg, "--step=")
            target_step = parse(Int, split(arg, "=", limit=2)[2])
            i += 1
        else
            push!(paths, arg)
            i += 1
        end
    end
    length(paths) < 2 && usage()
    return paths, target_step
end

paths, target_step = parse_args(ARGS)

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
    isfile(path) || return Dict{String,Any}[]
    lines = readlines(path)
    isempty(lines) && return Dict{String,Any}[]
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
    return rows
end

asfloat(x; default=NaN) = x === missing ? default :
    x isa Number ? Float64(x) :
    try parse(Float64, string(x)) catch; default end

asint(x; default=0) = x === missing ? default :
    x isa Integer ? Int(x) :
    x isa Number ? Int(round(x)) :
    try parse(Int, string(x)) catch; default end

function selected_step_rows(rows, target_step)
    isempty(rows) && return Dict{String,Any}[]
    step = target_step === nothing ?
        maximum(asfloat(get(r, "step", missing); default=-Inf) for r in rows) :
        Float64(target_step)
    return [r for r in rows if asfloat(get(r, "step", missing); default=-Inf) == step]
end

function selected_level_row(rows, level::Int, target_step)
    candidates = [r for r in rows if asint(get(r, "level", missing); default=-1) == level]
    isempty(candidates) && return nothing
    if target_step !== nothing
        candidates = [r for r in candidates if asint(get(r, "step", missing); default=-1) == target_step]
        isempty(candidates) && return nothing
    end
    return candidates[argmax([asfloat(get(r, "step", missing); default=-Inf) for r in candidates])]
end

function selected_row(rows, target_step)
    isempty(rows) && return nothing
    if target_step !== nothing
        candidates = [r for r in rows if asint(get(r, "step", missing); default=-1) == target_step]
        isempty(candidates) && return nothing
        return candidates[1]
    end
    return rows[argmax([asfloat(get(r, "step", missing); default=-Inf) for r in rows])]
end

function spacetime_flux_budget(rows)
    isempty(rows) && return (
        mass_signed_mean = NaN,
        mass_abs_mean = NaN,
        mass_bias_ratio = NaN,
        mom_signed_mean = NaN,
        mom_abs_mean = NaN,
        mom_bias_ratio = NaN,
    )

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
        isfinite(dm) && (mass_signed += dm * w)
        isfinite(dam) && (mass_abs += dam * w)
        isfinite(dp) && (mom_signed += dp * w)
        isfinite(dap) && (mom_abs += dap * w)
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
    )
end

function metric_tuple(dir::String)
    result_dir = abspath(dir)
    isdir(result_dir) || error("Result directory not found: $result_dir")

    iface_rows = read_csv_rows(joinpath(result_dir, "amr_interface_history.csv"))
    iface_budget_rows = target_step === nothing ? iface_rows :
        [r for r in iface_rows if asint(get(r, "step", missing); default=typemax(Int)) <= target_step]
    iface = selected_step_rows(iface_rows, target_step)
    st_flux = spacetime_flux_budget(iface_budget_rows)
    hp_rows = read_csv_rows(joinpath(result_dir, "amr_highpass_history.csv"))
    audit = selected_row(read_csv_rows(joinpath(result_dir, "compressible_audit_history.csv")), target_step)
    hpl1 = selected_level_row(hp_rows, 1, target_step)
    hpl2 = selected_level_row(hp_rows, 2, target_step)

    worst(col) = isempty(iface) ? NaN : maximum(asfloat(get(r, col, missing)) for r in iface)
    return (
        path = result_dir,
        name = basename(result_dir),
        step = isempty(iface) ? -1 : asint(get(iface[1], "step", missing); default=-1),
        n_pairs = length(iface),
        face_drho = worst("face_mean_abs_drho"),
        face_du = worst("face_mean_abs_du"),
        pi_jump = worst("pi_mean_abs_dpi"),
        face_dmass_flux = worst("face_mean_abs_dmass_flux"),
        face_dmom_flux = worst("face_mean_abs_dmom_flux"),
        st_mass_bias = abs(st_flux.mass_signed_mean),
        st_mom_bias = abs(st_flux.mom_signed_mean),
        st_mass_ratio = st_flux.mass_bias_ratio,
        st_mom_ratio = st_flux.mom_bias_ratio,
        prolong_bad = worst("prolong_incomplete_cubic"),
        prolong_anchor = worst("prolong_anchor_invalid"),
        l1_coarse = hpl1 === nothing ? NaN : asfloat(get(hpl1, "mean_coarse_shell", missing)),
        l2_fine = hpl2 === nothing ? NaN : asfloat(get(hpl2, "mean_fine_boundary", missing)),
        mass_drift = audit === nothing ? NaN : abs(asfloat(get(audit, "mass_drift_rel", missing))),
    )
end

function fmt(x)
    !isfinite(x) && return "n/a"
    @sprintf("%.3e", x)
end

function rel_delta(candidate, baseline)
    (!isfinite(candidate) || !isfinite(baseline) || baseline == 0.0) && return NaN
    return (candidate - baseline) / abs(baseline)
end

function judge(base, cand)
    reasons = String[]
    cand.step == base.step || push!(reasons, "diagnostic step differs $(base.step) -> $(cand.step); compare equal horizons for acceptance")
    cand.n_pairs == base.n_pairs || push!(reasons, "AMR pair count changed $(base.n_pairs) -> $(cand.n_pairs)")
    cand.prolong_bad <= 0 || push!(reasons, "incomplete prolongation is nonzero")
    cand.prolong_anchor <= 0 || push!(reasons, "invalid prolongation anchors are nonzero")

    regress_tol = 0.03
    improve_need = 0.05
    meaningful_improvements = 0

    for key in PRIMARY_METRICS
        d = rel_delta(getproperty(cand, key), getproperty(base, key))
        !isfinite(d) && continue
        d > regress_tol && push!(reasons, "$(METRIC_LABELS[key]) regressed by $(@sprintf("%.1f", 100d))%")
        d < -improve_need && (meaningful_improvements += 1)
    end

    md = rel_delta(cand.mass_drift, base.mass_drift)
    if isfinite(md) && md > 0.10
        push!(reasons, "mass drift regressed by $(@sprintf("%.1f", 100md))%")
    end
    meaningful_improvements == 0 && push!(reasons, "no primary metric improved by at least $(Int(round(100 * improve_need)))%")

    return isempty(reasons), reasons
end

baseline = metric_tuple(paths[1])
println("baseline,$(baseline.name),step=$(baseline.step),du=$(fmt(baseline.face_du)),drho=$(fmt(baseline.face_drho)),dPi=$(fmt(baseline.pi_jump)),stMass=$(fmt(baseline.st_mass_bias)),stMom=$(fmt(baseline.st_mom_bias)),mass=$(fmt(baseline.mass_drift))")

for arg in paths[2:end]
    cand = metric_tuple(arg)
    accepted, reasons = judge(baseline, cand)
    status = accepted ? "ACCEPT" : "REJECT"
    @printf("%s,%s,step=%d,du=%s (%+.1f%%),drho=%s (%+.1f%%),dPi=%s (%+.1f%%),flux=%s (%+.1f%%),stMass=%s (%+.1f%%),stMom=%s (%+.1f%%),L2HP=%s (%+.1f%%),mass=%s (%+.1f%%)\n",
        status,
        cand.name,
        cand.step,
        fmt(cand.face_du), 100 * rel_delta(cand.face_du, baseline.face_du),
        fmt(cand.face_drho), 100 * rel_delta(cand.face_drho, baseline.face_drho),
        fmt(cand.pi_jump), 100 * rel_delta(cand.pi_jump, baseline.pi_jump),
        fmt(cand.face_dmass_flux), 100 * rel_delta(cand.face_dmass_flux, baseline.face_dmass_flux),
        fmt(cand.st_mass_bias), 100 * rel_delta(cand.st_mass_bias, baseline.st_mass_bias),
        fmt(cand.st_mom_bias), 100 * rel_delta(cand.st_mom_bias, baseline.st_mom_bias),
        fmt(cand.l2_fine), 100 * rel_delta(cand.l2_fine, baseline.l2_fine),
        fmt(cand.mass_drift), 100 * rel_delta(cand.mass_drift, baseline.mass_drift))
    for reason in reasons
        println("  - $reason")
    end
end
