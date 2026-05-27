#!/usr/bin/env julia
# ==============================================================================
# strouhal_analysis.jl
# ==============================================================================
# Post-processing for the Cylinder Re=200 validation case.
# Reads forces.csv, computes the dominant lift-fluctuation frequency via FFT,
# and reports the Strouhal number St = f·D/U.
#
# Usage (from repo root):
#   julia tools/strouhal_analysis.jl CASES/Cylinder_Re200/RESULTS/forces.csv [D U skip_steps]
#
# Defaults: D=1.0 m, U=0.003 m/s (matching CASES/Cylinder_Re200/config.yaml),
# skip_steps=5000 (discard ramp + initial transient).
#
# The reference value at Re_D=200 is St ≈ 0.198 (Williamson 1996, JFM 328).
# A pass/fail tolerance of 5% catches most regression-worthy issues.
# ==============================================================================

using Printf

length(ARGS) >= 1 || begin
    println("Usage: julia tools/strouhal_analysis.jl <forces.csv> [D U skip_steps]")
    println("  D=cylinder diameter (m, default 1.0)")
    println("  U=freestream velocity (m/s, default 0.003)")
    println("  skip_steps=initial steps to discard (default 5000)")
    exit(1)
end

const FORCES_PATH = ARGS[1]
const D_REF = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1.0
const U_REF = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.003
const SKIP_STEPS = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 5000

const ST_REFERENCE = 0.198          # Williamson 1996, JFM 328
const ST_TOLERANCE_PCT = 5.0        # ±5% pass/fail

isfile(FORCES_PATH) || error("forces.csv not found: $FORCES_PATH")

# Read CSV manually to avoid a CSV.jl dependency for a simple use case.
function _read_forces(path::String)
    header = String[]
    rows = Vector{Vector{Float64}}()
    open(path, "r") do io
        first = true
        for line in eachline(io)
            s = strip(line)
            isempty(s) && continue
            if first
                header = String.(strip.(split(s, ",")))
                first = false
                continue
            end
            parts = split(s, ",")
            try
                push!(rows, parse.(Float64, parts))
            catch
                # skip malformed rows
            end
        end
    end
    return header, rows
end
header, rows = _read_forces(FORCES_PATH)

length(rows) > 50 || error("forces.csv has too few rows ($(length(rows))) for FFT analysis")
@assert !isempty(header)

# Locate Step, Time_phys_s, Cl columns.
function col_index(name::String)
    idx = findfirst(==(name), header)
    idx === nothing && error("column '$name' not found in forces.csv. Found: $(header)")
    return idx
end
i_step = col_index("Step")
i_time = col_index("Time_phys_s")
i_cl   = col_index("Cl")
i_cd   = col_index("Cd")

step = [r[i_step] for r in rows]
t    = [r[i_time] for r in rows]
Cl   = [r[i_cl]   for r in rows]
Cd   = [r[i_cd]   for r in rows]

# Discard ramp + transient.
mask = step .> SKIP_STEPS
sum(mask) > 50 || error("Too few rows after skip_steps=$SKIP_STEPS — the run was too short")
t = t[mask]; Cl = Cl[mask]; Cd = Cd[mask]
N = length(Cl)
@printf("Loaded %d data rows (%d retained after step > %d).\n", length(rows), N, SKIP_STEPS)

# Detrend by removing the mean.
Cl_mean = sum(Cl) / N
Cl_var = Cl .- Cl_mean
Cd_mean = sum(Cd) / N
Cl_rms = sqrt(sum(Cl_var .^ 2) / N)

# Estimate dt as median of consecutive step times.
dts = diff(t)
dt = sort(dts)[length(dts) ÷ 2 + 1]   # median; resilient to occasional gaps
T_total = t[end] - t[1]

# Naive DFT — for the typical 50,000-sample case this finishes in <1 s without
# pulling in FFTW.jl. If you need this for huge series, add `using FFTW` and
# replace this loop with `abs.(fft(Cl_var))[1:N÷2]`.
function naive_dft_magnitude(x::Vector{Float64})
    N = length(x)
    n_freq = N ÷ 2
    amps = zeros(n_freq)
    for k in 1:n_freq
        s_re = 0.0; s_im = 0.0
        for n in 1:N
            θ = -2π * (k-1) * (n-1) / N
            s_re += x[n] * cos(θ)
            s_im += x[n] * sin(θ)
        end
        amps[k] = sqrt(s_re*s_re + s_im*s_im) / N
    end
    return amps
end

# Use FFTW if it's available (much faster); otherwise naive DFT.
function _compute_amps(x::Vector{Float64})
    try
        @eval using FFTW
        amps_complex = Base.invokelatest(FFTW.fft, x)
        println("[FFT] Using FFTW.jl")
        return abs.(amps_complex[1:length(x)÷2]) ./ length(x)
    catch
        println("[FFT] Using naive DFT (FFTW not available)")
        return naive_dft_magnitude(x)
    end
end
amps = _compute_amps(Cl_var)

# Find dominant frequency (skip DC = bin 1).
peak_bin = argmax(amps[2:end]) + 1
peak_freq = (peak_bin - 1) / (N * dt)
peak_amp = amps[peak_bin]
St_measured = peak_freq * D_REF / U_REF

@printf("\n%s\n", "="^72)
@printf("Cylinder Re=%.1f Strouhal analysis\n", U_REF * D_REF / 1.5e-5)
@printf("%s\n", "="^72)
@printf("  Diameter D       : %.4f m\n", D_REF)
@printf("  Freestream U     : %.4e m/s\n", U_REF)
@printf("  Time-series span : %.4f s (%d samples, dt=%.4e s)\n", T_total, N, dt)
@printf("  C_d  mean        : %.4f\n", Cd_mean)
@printf("  C_l  mean        : %.4f\n", Cl_mean)
@printf("  C_l  rms         : %.4f\n", Cl_rms)
@printf("  Peak frequency   : %.6f Hz\n", peak_freq)
@printf("  Peak amplitude   : %.4e (Cl scale)\n", peak_amp)
@printf("\n  Measured St      : %.4f\n", St_measured)
@printf("  Reference St     : %.4f (Williamson 1996)\n", ST_REFERENCE)

err_pct = 100.0 * abs(St_measured - ST_REFERENCE) / ST_REFERENCE
@printf("  Error            : %+.2f%%\n", 100.0 * (St_measured - ST_REFERENCE) / ST_REFERENCE)

println()
if err_pct <= ST_TOLERANCE_PCT
    @printf("  PASS — within ±%.1f%% tolerance.\n", ST_TOLERANCE_PCT)
    exit(0)
else
    @printf("  FAIL — exceeds ±%.1f%% tolerance.\n", ST_TOLERANCE_PCT)
    exit(2)
end
