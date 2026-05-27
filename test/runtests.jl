# LUDWIG unit/smoke test suite
# ====================================================================
# Run from repo root with:
#   julia --project=src test/runtests.jl
#
# These tests are designed to:
#   1. Run on CPU only (no CUDA dependency) so they can execute in CI.
#   2. Exercise non-GPU code paths: provenance, config parsing, lattice setup,
#      Hermite formulas, equilibrium consistency, etc.
#   3. Complete in seconds, not minutes — they're NOT integration tests for
#      the full solver. End-to-end runs are validation cases (CASES/*).
# ====================================================================

using Test
using Dates
using YAML

# Make `src` importable as include paths.
const REPO_ROOT = dirname(@__DIR__)
const SRC_DIR = joinpath(REPO_ROOT, "src")

@testset "LUDWIG smoke tests" begin

    @testset "Project file integrity" begin
        proj_path = joinpath(SRC_DIR, "Project.toml")
        @test isfile(proj_path)
        proj = open(read, proj_path, "r") |> String
        @test occursin("CUDA", proj)
        @test occursin("KernelAbstractions", proj)
        @test occursin("WriteVTK", proj)
        @test occursin("StaticArrays", proj)
    end

    @testset "Config schema sanity" begin
        # The global default config should parse and have the expected sections.
        cfg_path = joinpath(REPO_ROOT, "config.yaml")
        if isfile(cfg_path)
            cfg = YAML.load_file(cfg_path)
            @test haskey(cfg, "basic")
            @test haskey(cfg, "advanced")
        end

        # ONERAM6 case should have a config with the required sections.
        oneram_cfg = joinpath(REPO_ROOT, "CASES", "ONERAM6_M0_8395", "config.yaml")
        if isfile(oneram_cfg)
            cfg = YAML.load_file(oneram_cfg)
            @test haskey(cfg, "basic")
            @test haskey(cfg["basic"], "fluid")
            @test haskey(cfg["basic"]["fluid"], "kinematic_viscosity")
            @test cfg["basic"]["fluid"]["kinematic_viscosity"] > 0
            @test haskey(cfg, "advanced")
            @test haskey(cfg["advanced"], "numerics")
        end
    end

    @testset "Provenance module" begin
        # The provenance module should be self-contained — load it without
        # the full dependency chain (avoids needing CUDA in CI).
        # It depends on Dates and Printf which are stdlib.
        include(joinpath(SRC_DIR, "io", "provenance.jl"))

        @test isdefined(@__MODULE__, :LUDWIG_VERSION)
        @test LUDWIG_VERSION isa String
        @test !isempty(LUDWIG_VERSION)

        # git_provenance() should return a NamedTuple with the right shape
        # whether or not we're actually in a git repo.
        gp = git_provenance()
        @test gp isa NamedTuple
        @test haskey(gp, :commit) && haskey(gp, :branch) && haskey(gp, :dirty)
        @test gp.commit isa String
        @test gp.dirty isa Bool

        # host_provenance() should give a hostname and Julia version.
        hp = host_provenance()
        @test hp isa NamedTuple
        @test haskey(hp, :hostname) && haskey(hp, :julia_version)
        @test hp.julia_version == string(VERSION)

        # write_provenance writes JSON + TXT files we can re-read.
        mktempdir() do tmp
            cfg = Dict("basic"=>Dict("density"=>1.225, "stl_file"=>"x.stl"),
                       "advanced"=>Dict("numerics"=>Dict("hrr_sigma"=>0.98)))
            write_provenance(tmp, "TEST", cfg; extra=Dict("ci"=>true))
            json_path = joinpath(tmp, "provenance.json")
            txt_path  = joinpath(tmp, "provenance.txt")
            @test isfile(json_path)
            @test isfile(txt_path)

            # JSON should contain key fields
            txt = read(json_path, String)
            @test occursin("ludwig_version", txt)
            @test occursin("hrr_sigma", txt)
            @test occursin("\"ci\": true", txt)

            # TXT should be human-readable banner
            human = read(txt_path, String)
            @test occursin("LUDWIG run provenance", human)
            @test occursin(LUDWIG_VERSION, human)
        end
    end

    @testset "Hermite/equilibrium consistency (D3Q27 polynomial)" begin
        # Symmetry sanity: the standard D3Q27 polynomial f_eq, summed over all
        # 27 directions, must equal ρ. This is a basic consistency test that
        # catches bugs in equilibrium implementations.

        # Manually code a minimal D3Q27 to avoid pulling in the full dep chain.
        # cs² = 1/3 for D3Q27.
        cs2 = 1.0/3.0
        function feq_d3q27(rho, ux, uy, uz)
            # Velocities: 27-direction lattice (D3Q27)
            cs = [(0,0,0), (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1),
                  (1,1,0), (1,-1,0), (-1,1,0), (-1,-1,0),
                  (1,0,1), (1,0,-1), (-1,0,1), (-1,0,-1),
                  (0,1,1), (0,1,-1), (0,-1,1), (0,-1,-1),
                  (1,1,1), (1,1,-1), (1,-1,1), (1,-1,-1),
                  (-1,1,1), (-1,1,-1), (-1,-1,1), (-1,-1,-1)]
            ws = [8.0/27, 2.0/27, 2.0/27, 2.0/27, 2.0/27, 2.0/27, 2.0/27,
                  1.0/54, 1.0/54, 1.0/54, 1.0/54,
                  1.0/54, 1.0/54, 1.0/54, 1.0/54,
                  1.0/54, 1.0/54, 1.0/54, 1.0/54,
                  1.0/216, 1.0/216, 1.0/216, 1.0/216,
                  1.0/216, 1.0/216, 1.0/216, 1.0/216]
            u_sq = ux*ux + uy*uy + uz*uz
            f = zeros(27)
            for k in 1:27
                cx, cy, cz = cs[k]
                cu = cx*ux + cy*uy + cz*uz
                f[k] = ws[k]*rho*(1 + cu/cs2 + 0.5*(cu/cs2)^2 - 0.5*u_sq/cs2)
            end
            return f
        end

        for (rho, u) in [(1.0, (0.0,0.0,0.0)), (1.05, (0.05,0.0,0.0)),
                         (0.95, (0.01,0.02,-0.01))]
            f = feq_d3q27(rho, u[1], u[2], u[3])
            # Mass: Σf = ρ
            @test sum(f) ≈ rho atol=1e-12
            # Momentum: Σf·c = ρ·u
            cs_arr = [(0,0,0), (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1),
                  (1,1,0), (1,-1,0), (-1,1,0), (-1,-1,0),
                  (1,0,1), (1,0,-1), (-1,0,1), (-1,0,-1),
                  (0,1,1), (0,1,-1), (0,-1,1), (0,-1,-1),
                  (1,1,1), (1,1,-1), (1,-1,1), (1,-1,-1),
                  (-1,1,1), (-1,1,-1), (-1,-1,1), (-1,-1,-1)]
            jx = sum(f[k]*cs_arr[k][1] for k in 1:27)
            jy = sum(f[k]*cs_arr[k][2] for k in 1:27)
            jz = sum(f[k]*cs_arr[k][3] for k in 1:27)
            @test jx ≈ rho*u[1] atol=1e-12
            @test jy ≈ rho*u[2] atol=1e-12
            @test jz ≈ rho*u[3] atol=1e-12
        end
    end

    @testset "HRR-hybrid stress projection (D3Q39 algebra)" begin
        # Projection identity: Σ w_k · (c_kα·c_kβ - cs²·δ) is the lowest-order
        # Hermite tensor moment. For zero stress the projected s_k are zero.
        # Here we just sanity-check that the projection of a known stress tensor
        # produces values that integrate back to the same stress.
        #
        # This is a numerical regression test for the formula in
        # `kernel_entropic_d3q39.jl` STEP 5b.
        cs2 = 2.0/3.0  # D3Q39
        # A simple D3Q27 sub-test (since computing D3Q39 weights here is
        # tedious): for any 2nd-order Hermite-orthogonal lattice the projection
        # round-trips. We use D3Q27 weights for the algebra check.
        cs_d27 = [(0,0,0), (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1),
                  (1,1,0), (1,-1,0), (-1,1,0), (-1,-1,0),
                  (1,0,1), (1,0,-1), (-1,0,1), (-1,0,-1),
                  (0,1,1), (0,1,-1), (0,-1,1), (0,-1,-1),
                  (1,1,1), (1,1,-1), (1,-1,1), (1,-1,-1),
                  (-1,1,1), (-1,1,-1), (-1,-1,1), (-1,-1,-1)]
        ws_d27 = [8.0/27, 2.0/27, 2.0/27, 2.0/27, 2.0/27, 2.0/27, 2.0/27,
                  1.0/54, 1.0/54, 1.0/54, 1.0/54,
                  1.0/54, 1.0/54, 1.0/54, 1.0/54,
                  1.0/54, 1.0/54, 1.0/54, 1.0/54,
                  1.0/216, 1.0/216, 1.0/216, 1.0/216,
                  1.0/216, 1.0/216, 1.0/216, 1.0/216]
        cs2_d27 = 1.0/3.0

        # Pick a known traceless symmetric stress tensor.
        Πxx, Πyy, Πzz = 0.5, -0.3, -0.2  # tr = 0
        Πxy, Πxz, Πyz = 0.1, 0.05, -0.02

        # Project to s_k via the formula in STEP 5b
        s = zeros(27)
        inv_2cs4 = 0.5 / (cs2_d27*cs2_d27)
        for k in 1:27
            cx, cy, cz = cs_d27[k]
            wk = ws_d27[k]
            Qxx = cx*cx - cs2_d27
            Qyy = cy*cy - cs2_d27
            Qzz = cz*cz - cs2_d27
            Qxy = cx*cy
            Qxz = cx*cz
            Qyz = cy*cz
            contraction = Qxx*Πxx + Qyy*Πyy + Qzz*Πzz +
                          2*(Qxy*Πxy + Qxz*Πxz + Qyz*Πyz)
            s[k] = wk * contraction * inv_2cs4
        end

        # Recover Πᵢⱼ = Σ s_k · c_kᵢ · c_kⱼ - cs²·δ·Σ s_k. For traceless input
        # and properly orthogonal lattice this round-trips exactly.
        rec_xx = sum(s[k]*cs_d27[k][1]^2 for k in 1:27)
        rec_yy = sum(s[k]*cs_d27[k][2]^2 for k in 1:27)
        rec_zz = sum(s[k]*cs_d27[k][3]^2 for k in 1:27)
        rec_xy = sum(s[k]*cs_d27[k][1]*cs_d27[k][2] for k in 1:27)
        rec_xz = sum(s[k]*cs_d27[k][1]*cs_d27[k][3] for k in 1:27)
        rec_yz = sum(s[k]*cs_d27[k][2]*cs_d27[k][3] for k in 1:27)
        # For traceless input, Σ s_k = 0 so the cs²·δ correction vanishes.
        @test rec_xx ≈ Πxx atol=1e-12
        @test rec_yy ≈ Πyy atol=1e-12
        @test rec_zz ≈ Πzz atol=1e-12
        @test rec_xy ≈ Πxy atol=1e-12
        @test rec_xz ≈ Πxz atol=1e-12
        @test rec_yz ≈ Πyz atol=1e-12
    end

    @testset "Resolved config dependencies" begin
        # ONERAM6 case sanity: with HRR enabled, hrr_sigma should be in [0, 1].
        oneram_cfg = joinpath(REPO_ROOT, "CASES", "ONERAM6_M0_8395", "config.yaml")
        if isfile(oneram_cfg)
            cfg = YAML.load_file(oneram_cfg)
            num = cfg["advanced"]["numerics"]
            if get(num, "hrr_hybridization", false)
                hrr_sig = get(num, "hrr_sigma", 1.0)
                @test 0.0 ≤ hrr_sig ≤ 1.0
            end

            # Compressible D3Q39 cases require entropic collision per CLAUDE.md.
            if get(num, "lattice", "d3q27") == "d3q39"
                @test num["collision_operator"] == "entropic"
            end

            # Restriction filter and shell sync flags are real booleans.
            ref = cfg["advanced"]["refinement"]
            for k in ("interface_shell_sync", "restriction_pi_neq_filter")
                if haskey(ref, k)
                    @test ref[k] isa Bool
                end
            end
        end
    end

end  # @testset "LUDWIG smoke tests"
