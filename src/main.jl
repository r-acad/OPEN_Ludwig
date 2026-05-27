ENV["LC_ALL"] = "C"

include("dependencies.jl")


const SIMULATION_START_TIME = Ref(time())

walltime_str() = begin
    e = time() - SIMULATION_START_TIME[]
    @sprintf("%02d:%02d:%05.2f", floor(Int, e/3600), floor(Int, (e%3600)/60), e%60)
end

log_walltime(msg::String) = println("[$(walltime_str())] $msg")

@inline function ramp_shape(x::Float32, profile::Symbol)
    s = clamp(x, 0.0f0, 1.0f0)
    if profile === :linear
        return s
    elseif profile === :smoothstep
        return s * s * (3.0f0 - 2.0f0 * s)
    elseif profile === :smootherstep
        return s * s * s * (s * (s * 6.0f0 - 15.0f0) + 10.0f0)
    elseif profile === :smoothstep7
        s2 = s * s
        s4 = s2 * s2
        return s4 * (35.0f0 + s * (-84.0f0 + s * (70.0f0 - 20.0f0 * s)))
    else
        return 0.5f0 * (1.0f0 - cos(Float32(pi) * s))
    end
end

@inline function ramp_progress(batch_end::Int, ramp_steps::Int, profile::Symbol)
    ramp_steps <= 0 && return 1.0f0
    batch_end >= ramp_steps && return 1.0f0
    return ramp_shape(Float32(batch_end) / Float32(ramp_steps), profile)
end

function force_cleanup()
    if CUDA.functional()
        GC.gc(true); GC.gc(true); CUDA.reclaim()
        free_mem, total_mem = CUDA.memory_info()
        @printf("[Memory] VRAM: %.2f GB free / %.2f GB total\n", free_mem/1024^3, total_mem/1024^3)
        return free_mem
    end
    return 0
end


function solve_main()
    SIMULATION_START_TIME[] = time()
    sim_start_datetime = Dates.now()

    println("\n" * "="^70)
    lattice_label = LATTICE_TYPE == :d3q39 ? "D3Q39" : "D3Q27"
    if COMPRESSIBLE_MODE
        solver_mode = "$(lattice_label) | COMPRESSIBLE SUPERSONIC"
    elseif COMPRESSIBILITY_CORRECTION
        solver_mode = "$(lattice_label) | Compressible"
    else
        solver_mode = "$(lattice_label) | Incompressible"
    end
    println("    LBM SOLVER | $(solver_mode) | WALE LES | SURFACE FORCE METHOD")
    println("    Case: $(basename(CASE_DIR)) | $(sim_start_datetime)")
    println("="^70)
    
    # Initialize lattice type and speed of sound
    initialize_lattice!(LATTICE_TYPE;
                        shift_x=LATTICE_SHIFT_X, shift_y=LATTICE_SHIFT_Y, shift_z=LATTICE_SHIFT_Z)
    global CS2_PHYSICS = CS2_LATTICE
    global CS4_PHYSICS = CS2_PHYSICS * CS2_PHYSICS

    c_wale = haskey(CFG["advanced"]["numerics"], "c_wale") ? Float32(CFG["advanced"]["numerics"]["c_wale"]) : C_SMAGO
    inlet_turb = INLET_TURBULENCE_INTENSITY
    nu_sgs_bg = NU_SGS_BACKGROUND
    use_temporal = TEMPORAL_INTERPOLATION
    sponge_blend = SPONGE_BLEND_DISTRIBUTIONS
    
    println("\n[Config] Stability Settings:")
    @printf("          Background Î½_sgs: %.6f â†’ Ï„_eff_min â‰ˆ %.4f\n", nu_sgs_bg, 0.5 + Float64(nu_sgs_bg)/Float64(CS2_PHYSICS))
    println("          Sponge f-blending: $sponge_blend")
    println("          Temporal interpolation: $use_temporal")
    
    force_cleanup()
    
    gpu_device_name = CUDA.functional() ? string(CUDA.name(CUDA.device())) : "CPU"
    backend = CUDA.functional() ? (println("[Backend] CUDA: $(gpu_device_name)"); CUDABackend()) : (println("[Backend] CPU"); CPU())
    if CUDA.functional(); CUDA.allowscalar(false); end
    
    output_dir = OUT_DIR
    isdir(output_dir) ? (for f in readdir(output_dir); rm(joinpath(output_dir, f); recursive=true, force=true); end) : mkdir(output_dir)

    # Provenance: capture solver version, git hash, host, GPUs, and full
    # resolved config so an external reader can reproduce the run. Written
    # before any compute so even crashed runs have a provenance file.
    print_provenance_banner(stdout)
    write_provenance(output_dir, basename(CASE_DIR), CFG;
                     extra=Dict(
                         "lattice_type" => string(LATTICE_TYPE),
                         "collision_operator" => string(COLLISION_OPERATOR),
                         "compressible_mode" => COMPRESSIBLE_MODE,
                         "compressibility_correction" => COMPRESSIBILITY_CORRECTION,
                         "ddf_enabled" => DDF_ENABLED,
                         "hrr_hybrid_enabled" => HRR_HYBRID_ENABLED,
                         "hrr_sigma" => HRR_SIGMA,
                         "hrr_sigma_per_level" => HRR_SIGMA_PER_LEVEL,
                          "amr_interface_shell_sync" => AMR_INTERFACE_SHELL_SYNC,
                          "amr_shell_well_balanced_rebuild" => AMR_SHELL_WELL_BALANCED_REBUILD,
                          "amr_shell_sync_include_x" => AMR_SHELL_SYNC_INCLUDE_X,
                         "amr_shell_vel_normal_only" => AMR_SHELL_VEL_NORMAL_ONLY,
                         "amr_shell_flux_alpha_x" => AMR_SHELL_FLUX_ALPHA_X,
                         "amr_shell_flux_alpha_t" => AMR_SHELL_FLUX_ALPHA_T,
                         "amr_shell_flux_du_cap_abs" => AMR_SHELL_FLUX_DU_CAP_ABS,
                         "amr_shell_flux_du_cap_rel" => AMR_SHELL_FLUX_DU_CAP_REL,
                         "amr_shell_momflux_alpha_x" => AMR_SHELL_MOMFLUX_ALPHA_X,
                         "amr_shell_momflux_stress_alpha_x" => AMR_SHELL_MOMFLUX_STRESS_ALPHA_X,
                         "amr_shell_momflux_stress_cap_abs" => AMR_SHELL_MOMFLUX_STRESS_CAP_ABS,
                         "amr_shell_momflux_stress_cap_rel" => AMR_SHELL_MOMFLUX_STRESS_CAP_REL,
                         "amr_shell_highpass_damper_rho_alpha" => AMR_SHELL_HIGHPASS_DAMPER_RHO_ALPHA,
                         "amr_shell_highpass_damper_drho_cap_abs" => AMR_SHELL_HIGHPASS_DAMPER_DRHO_CAP_ABS,
                         "amr_shell_highpass_damper_drho_cap_rel" => AMR_SHELL_HIGHPASS_DAMPER_DRHO_CAP_REL,
                         "amr_halo_fullcell_recomposition" => AMR_HALO_FULLCELL_RECOMPOSITION,
                         "amr_halo_fullcell_macro_alpha" => AMR_HALO_FULLCELL_MACRO_ALPHA,
                         "amr_halo_fullcell_pop_alpha" => AMR_HALO_FULLCELL_POP_ALPHA,
                         "amr_prolongation_monotone_velocity" => AMR_PROLONGATION_MONOTONE_VELOCITY,
                         "amr_halo_temporal_macro_closure" => AMR_HALO_TEMPORAL_MACRO_CLOSURE,
                         "amr_halo_eq_projection" => AMR_HALO_EQ_PROJECTION,
                         "amr_halo_constrained_completion" => AMR_HALO_CONSTRAINED_COMPLETION,
                         "coarse_side_feather_scale" => COARSE_SIDE_FEATHER_SCALE,
                         "interface_temporal_weight_bias" => INTERFACE_TEMPORAL_WEIGHT_BIAS,
                         "interface_temporal_weight_bias_rise_u_start" => INTERFACE_TEMPORAL_WEIGHT_BIAS_RISE_U_START,
                         "interface_temporal_weight_bias_rise_u_end" => INTERFACE_TEMPORAL_WEIGHT_BIAS_RISE_U_END,
                         "interface_temporal_weight_bias_decay_u_start" => INTERFACE_TEMPORAL_WEIGHT_BIAS_DECAY_U_START,
                         "interface_temporal_weight_bias_decay_u_end" => INTERFACE_TEMPORAL_WEIGHT_BIAS_DECAY_U_END,
                         "amr_shell_eq_shift" => AMR_SHELL_EQ_SHIFT,
                         "amr_restriction_pi_neq_filter" => AMR_RESTRICTION_PI_NEQ_FILTER,
                         "sim_start" => string(sim_start_datetime),
                     ))

    function run_startup_stage(stage_fn::Function, label::String)
        log_walltime("$label START")
        flush(stdout)
        flush(stderr)
        t_stage = time()
        result = stage_fn()
        dt_stage = time() - t_stage
        log_walltime("$label DONE in $(round(dt_stage, digits=2)) s")
        flush(stdout)
        flush(stderr)
        return result
    end

    run_startup_stage(label::String, stage_fn::Function) = run_startup_stage(stage_fn, label)
    
    csv_path = joinpath(output_dir, "convergence.csv")
    open(csv_path, "w") do io; println(io, "Step,Time_phys_s,Domain_travel_pct,u_inlet_lattice,Rho_min,MLUPS,Cd,Cl,Cs"); end
    
    force_csv = joinpath(output_dir, "forces.csv")
    if FORCE_COMPUTATION_ENABLED; write_force_csv_header(force_csv); end

    amr_interface_csv = joinpath(output_dir, "amr_interface_history.csv")
    if AMR_INTERFACE_DIAGNOSTICS; write_amr_interface_csv_header(amr_interface_csv); end
    amr_highpass_csv = joinpath(output_dir, "amr_highpass_history.csv")
    if AMR_INTERFACE_DIAGNOSTICS; write_amr_highpass_csv_header(amr_highpass_csv); end
    # Pass 260 — per-block modal decomposition. Separates block-scale standing
    # mode from 1-cell Nyquist checkerboard to disambiguate the L3 interior
    # instability source.
    amr_block_modal_csv = joinpath(output_dir, "amr_block_modal_history.csv")
    if AMR_INTERFACE_DIAGNOSTICS; write_amr_block_modal_csv_header(amr_block_modal_csv); end
    amr_face_register_csv = joinpath(output_dir, "amr_face_register_history.csv")
    if AMR_FACE_REGISTER_DIAGNOSTICS; write_amr_face_register_csv_header(amr_face_register_csv); end
    amr_population_stream_register_csv = joinpath(output_dir, "amr_population_stream_register_history.csv")
    if AMR_FACE_REGISTER_DIAGNOSTICS && AMR_POPULATION_STREAM_REGISTER
        write_amr_population_stream_register_csv_header(amr_population_stream_register_csv)
    end
    amr_population_stream_face_register_csv = joinpath(output_dir, "amr_population_stream_face_register_history.csv")
    if AMR_FACE_REGISTER_DIAGNOSTICS &&
       AMR_POPULATION_STREAM_REGISTER &&
       AMR_POPULATION_STREAM_REGISTER_FACE_RESOLVED
        write_amr_population_stream_face_register_csv_header(amr_population_stream_face_register_csv)
    end
    amr_runtime_face_budget_csv = joinpath(output_dir, "amr_runtime_face_budget_history.csv")
    if AMR_RUNTIME_FACE_BUDGET_DIAGNOSTICS; write_amr_runtime_face_budget_csv_header(amr_runtime_face_budget_csv); end

    # Pass 190 — Compressible audit diagnostic (read-only, default off).
    # Header written here so the file exists from step 0 even if the run
    # fails before the first diagnostic tick. Number of level columns is
    # NUM_LEVELS_CONFIG which is locked at this point.
    compressible_audit_csv = joinpath(output_dir, "compressible_audit_history.csv")
    if COMPRESSIBLE_AUDIT_DIAGNOSTICS
        write_compressible_audit_csv_header(compressible_audit_csv, NUM_LEVELS_CONFIG)
    end
    
    # Resolve STL paths (supports both single and multiple STL files)
    stl_paths = String[]
    for sf in STL_FILES
        isfile(sf) ? push!(stl_paths, sf) : error("STL file not found: $sf")
    end
    if isempty(stl_paths)
        fallback = joinpath(CASE_DIR, "model.stl")
        isfile(fallback) ? push!(stl_paths, fallback) : error("No STL files found")
    end

    cpu_grids, geometry_mesh, unrotated_mesh, unrotated_centers, object_names =
        run_startup_stage("Domain build") do
            setup_multilevel_domain(stl_paths; num_levels=NUM_LEVELS_CONFIG)
        end

    params = get_domain_params()

    # Export AMR block structure for standalone Babylon.js visualization.
    # Written BEFORE the GPU upload so the viewer is available even if the
    # simulation fails to reach step 1.
    try
        export_amr_viz(cpu_grids, params.mesh_offset, output_dir; case_name=basename(CASE_DIR))
    catch e
        @printf("[AMR Viz] Warning: export failed: %s\n", e)
    end
    domain_nx, domain_ny, domain_nz = params.nx_coarse, params.ny_coarse, params.nz_coarse

    # â”€â”€ Compute STEPS from domain_length_covered if specified â”€â”€
    if DOMAIN_LENGTH_COVERED > 0.0
        domain_x_phys = params.domain_size[1]
        physical_time_needed = DOMAIN_LENGTH_COVERED * domain_x_phys / params.u_physical
        dt_fine = params.time_scale
        computed_steps = Int(ceil(physical_time_needed / dt_fine))
        # Round up to nearest multiple of DIAG_FREQ for clean output
        computed_steps = Int(ceil(computed_steps / DIAG_FREQ)) * DIAG_FREQ
        global STEPS = computed_steps
        @printf("[Info] domain_length_covered = %.2f â†’ physical time = %.4f s â†’ STEPS = %d\n",
                DOMAIN_LENGTH_COVERED, physical_time_needed, STEPS)
    end
    if STEPS <= 0
        error("STEPS must be > 0. Set either 'steps' or 'domain_length_covered' in config.")
    end

    Ma_lattice = Float64(U_TARGET) / sqrt(Float64(CS2_PHYSICS))
    Ma_physical = params.u_physical / 343.0
    @printf("[Info] Re = %.0f, Ma_phys = %.4f, Ma_lat = %.4f\n", params.re_number, Ma_physical, Ma_lattice)
    println("[Info] Ï„_levels = $(join([@sprintf("%.6f", t) for t in params.tau_levels], ", "))")
    if COMPRESSIBILITY_CORRECTION
        println("[Info] Compressible solver active: O(uâ´) equilibrium + thermal DDF")
    end
    if DDF_ENABLED && COMPRESSIBLE_MODE && !COMPRESSIBILITY_CORRECTION
        println("[Info] *** THERMAL DDF auto-enabled for compressible mode (Phase 4: two-way coupling) ***")
    end
    
    # â”€â”€ Multi-GPU setup (Strategy C) â”€â”€
    local mgpu = nothing
    if MULTI_GPU_ENABLED && CUDA.functional() && CUDA.ndevices() >= 2
        log_walltime("Multi-GPU mode: setting up $(CUDA.ndevices()) GPUs (Strategy C)...")
        mgpu = run_startup_stage("Multi-GPU setup") do
            setup_multi_gpu(cpu_grids, GPU_SPLIT_LEVEL)
        end
        # Use GPU 0's grids as the primary reference (for diagnostics, forces, VTK)
        grids = mgpu.grids[1]
        cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, mirror_y_gpu, mirror_z_gpu = mgpu.lattice_arrays[1]
        CUDA.device!(0)
        gpu_mesh = run_startup_stage("Mesh upload") do
            Geometry.upload_mesh_to_gpu(geometry_mesh, backend)
        end
        cpu_grids = nothing; GC.gc()
    else
        if MULTI_GPU_ENABLED
            println("[MultiGPU] WARNING: multi_gpu enabled but not enough GPUs ($(CUDA.functional() ? CUDA.ndevices() : 0)). Falling back to single-GPU.")
        end
        grids = run_startup_stage("Grid upload") do
            [adapt(backend, g) for g in cpu_grids]
        end
        gpu_mesh = run_startup_stage("Mesh upload") do
            Geometry.upload_mesh_to_gpu(geometry_mesh, backend)
        end
        cpu_grids = nothing; GC.gc()
        cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, mirror_y_gpu, mirror_z_gpu =
            run_startup_stage("Lattice array upload") do
                build_lattice_arrays_gpu(backend)
            end
    end

    # Phase 4b: Thermal DDF now uses the SAME lattice as flow (Frapolli model)
    # No separate D3Q27 thermal arrays needed â€” g uses D3Q39 when flow is D3Q39
    if DDF_ENABLED && LATTICE_TYPE == :d3q39
        println("[Thermal] Frapolli model: g uses same D3Q39 lattice as flow ($(N_DIRS_THERMAL) directions)")
    elseif DDF_ENABLED
        println("[Thermal] D3Q27 advection-diffusion model ($(N_DIRS_THERMAL) directions)")
    end

    if mgpu !== nothing
        run_startup_stage("Equilibrium initialization") do
            # Multi-GPU: initialize equilibrium on both GPUs
            init_equilibrium_multi_gpu!(mgpu, params)
            nothing
        end
    else
        # Single-GPU: original initialization
        @kernel function init_eq!(f, f_temp, f_old, rho, vel, vel_temp, rho_old, vel_old, W,
                                  cx_arr, cy_arr, cz_arr,
                                  has_old::Int32, n_dirs::Int32,
                                  rho_init::Float32,
                                  u_init_x::Float32, u_init_y::Float32, u_init_z::Float32,
                                  cs2::Float32, cs4::Float32)
            x, y, z, b = @index(Global, NTuple)
            @inbounds begin
                usq = u_init_x*u_init_x + u_init_y*u_init_y + u_init_z*u_init_z
                inv_cs2 = 1.0f0 / cs2
                inv_2cs4 = 0.5f0 / cs4
                inv_2cs2 = 0.5f0 / cs2
                for k in 1:n_dirs
                    cx = Float32(cx_arr[k])
                    cy = Float32(cy_arr[k])
                    cz = Float32(cz_arr[k])
                    cu = cx*u_init_x + cy*u_init_y + cz*u_init_z
                    feq = rho_init * W[k] * (1.0f0 + inv_cs2*cu + inv_2cs4*cu*cu - inv_2cs2*usq)
                    f[x, y, z, b, k] = feq
                    f_temp[x, y, z, b, k] = feq
                end
                rho[x, y, z, b] = rho_init
                vel[x, y, z, b, 1] = u_init_x
                vel[x, y, z, b, 2] = u_init_y
                vel[x, y, z, b, 3] = u_init_z
                vel_temp[x, y, z, b, 1] = u_init_x
                vel_temp[x, y, z, b, 2] = u_init_y
                vel_temp[x, y, z, b, 3] = u_init_z
                if has_old == Int32(1)
                    for k in 1:n_dirs
                        cx = Float32(cx_arr[k])
                        cy = Float32(cy_arr[k])
                        cz = Float32(cz_arr[k])
                        cu = cx*u_init_x + cy*u_init_y + cz*u_init_z
                        f_old[x, y, z, b, k] = rho_init * W[k] *
                            (1.0f0 + inv_cs2*cu + inv_2cs4*cu*cu - inv_2cs2*usq)
                    end
                    rho_old[x, y, z, b] = rho_init
                    vel_old[x, y, z, b, 1] = u_init_x
                    vel_old[x, y, z, b, 2] = u_init_y
                    vel_old[x, y, z, b, 3] = u_init_z
                end
            end
        end

        # Pass 192a — Riemann initial condition along X. Each cell is
        # assigned the "left" or "right" state by comparing its global
        # lattice-units X index against `split_idx_x`. Populations are
        # initialized to the 2nd-order polynomial equilibrium of the
        # selected state (the first collision will refine to the proper
        # higher-order / Frapolli form). For Sod where u=0 on both sides
        # this reduces to f_k = ρ · w_k, which is exact for either lattice.
        @kernel function init_eq_riemann_x!(f, f_temp, f_old, rho, vel, vel_temp, rho_old, vel_old,
                                            cx_arr, cy_arr, cz_arr, W, map_x,
                                            has_old::Int32, n_dirs::Int32,
                                            split_idx_x::Int32, block_size::Int32,
                                            rho_L::Float32, ux_L::Float32, uy_L::Float32, uz_L::Float32,
                                            rho_R::Float32, ux_R::Float32, uy_R::Float32, uz_R::Float32,
                                            cs2::Float32, cs4::Float32)
            x, y, z, b = @index(Global, NTuple)
            @inbounds begin
                gx = (map_x[b] - Int32(1)) * block_size + Int32(x)
                left = gx <= split_idx_x
                rho_l = left ? rho_L : rho_R
                ux_l  = left ? ux_L  : ux_R
                uy_l  = left ? uy_L  : uy_R
                uz_l  = left ? uz_L  : uz_R
                usq = ux_l*ux_l + uy_l*uy_l + uz_l*uz_l
                inv_cs2 = 1.0f0 / cs2
                inv_2cs4 = 0.5f0 / cs4
                inv_2cs2 = 0.5f0 / cs2
                for k in 1:n_dirs
                    cx = Float32(cx_arr[k])
                    cy = Float32(cy_arr[k])
                    cz = Float32(cz_arr[k])
                    cu = cx*ux_l + cy*uy_l + cz*uz_l
                    feq = rho_l * W[k] * (1.0f0 + inv_cs2*cu + inv_2cs4*cu*cu - inv_2cs2*usq)
                    f[x, y, z, b, k]      = feq
                    f_temp[x, y, z, b, k] = feq
                end
                rho[x, y, z, b]       = rho_l
                vel[x, y, z, b, 1]    = ux_l
                vel[x, y, z, b, 2]    = uy_l
                vel[x, y, z, b, 3]    = uz_l
                vel_temp[x, y, z, b, 1] = ux_l
                vel_temp[x, y, z, b, 2] = uy_l
                vel_temp[x, y, z, b, 3] = uz_l
                if has_old == Int32(1)
                    for k in 1:n_dirs
                        cx = Float32(cx_arr[k])
                        cy = Float32(cy_arr[k])
                        cz = Float32(cz_arr[k])
                        cu = cx*ux_l + cy*uy_l + cz*uz_l
                        f_old[x, y, z, b, k] = rho_l * W[k] *
                            (1.0f0 + inv_cs2*cu + inv_2cs4*cu*cu - inv_2cs2*usq)
                    end
                    rho_old[x, y, z, b]    = rho_l
                    vel_old[x, y, z, b, 1] = ux_l
                    vel_old[x, y, z, b, 2] = uy_l
                    vel_old[x, y, z, b, 3] = uz_l
                end
            end
        end

        @kernel function init_eq_from_feq!(f, f_temp, f_old, rho, vel, vel_temp, rho_old, vel_old, f_eq_arr,
                                           has_old::Int32, n_dirs::Int32,
                                           rho_init::Float32,
                                           u_init_x::Float32, u_init_y::Float32, u_init_z::Float32)
            x, y, z, b = @index(Global, NTuple)
            @inbounds begin
                for k in 1:n_dirs
                    feq = f_eq_arr[k]
                    f[x, y, z, b, k] = feq
                    f_temp[x, y, z, b, k] = feq
                    if has_old == Int32(1)
                        f_old[x, y, z, b, k] = feq
                    end
                end
                rho[x, y, z, b] = rho_init
                vel[x, y, z, b, 1] = u_init_x
                vel[x, y, z, b, 2] = u_init_y
                vel[x, y, z, b, 3] = u_init_z
                vel_temp[x, y, z, b, 1] = u_init_x
                vel_temp[x, y, z, b, 2] = u_init_y
                vel_temp[x, y, z, b, 3] = u_init_z
                if has_old == Int32(1)
                    rho_old[x, y, z, b] = rho_init
                    vel_old[x, y, z, b, 1] = u_init_x
                    vel_old[x, y, z, b, 2] = u_init_y
                    vel_old[x, y, z, b, 3] = u_init_z
                end
            end
        end

        @kernel function init_eq_gaussian_axis!(f, f_temp, f_old, rho, vel, vel_temp, rho_old, vel_old,
                                             cx_arr, cy_arr, cz_arr, W, map_x, map_y, map_z,
                                             has_old::Int32, n_dirs::Int32,
                                             block_size::Int32, dx::Float32,
                                             offset_x::Float32, offset_y::Float32, offset_z::Float32,
                                             rho_base::Float32, ux_base::Float32, uy_base::Float32, uz_base::Float32,
                                             center_x::Float32, center_y::Float32, center_z::Float32,
                                             sigma_x::Float32, sigma_y::Float32, sigma_z::Float32,
                                             axis::Int32, ellipsoidal::Int32,
                                             rho_amp::Float32, ux_amp::Float32, uy_amp::Float32, uz_amp::Float32,
                                             cs2::Float32, cs4::Float32)
            x, y, z, b = @index(Global, NTuple)
            @inbounds begin
                gx = (map_x[b] - Int32(1)) * block_size + Int32(x)
                gy = (map_y[b] - Int32(1)) * block_size + Int32(y)
                gz = (map_z[b] - Int32(1)) * block_size + Int32(z)
                x_phys = offset_x + (Float32(gx) - 0.5f0) * dx
                y_phys = offset_y + (Float32(gy) - 0.5f0) * dx
                z_phys = offset_z + (Float32(gz) - 0.5f0) * dx
                coord = axis == Int32(2) ? y_phys : (axis == Int32(3) ? z_phys : x_phys)
                center = axis == Int32(2) ? center_y : (axis == Int32(3) ? center_z : center_x)
                sigma = axis == Int32(2) ? sigma_y : (axis == Int32(3) ? sigma_z : sigma_x)
                xi = (coord - center) / max(sigma, 1.0f-12)
                xi_x = (x_phys - center_x) / max(sigma_x, 1.0f-12)
                xi_y = (y_phys - center_y) / max(sigma_y, 1.0f-12)
                xi_z = (z_phys - center_z) / max(sigma_z, 1.0f-12)
                r2 = ellipsoidal == Int32(1) ? (xi_x*xi_x + xi_y*xi_y + xi_z*xi_z) : (xi * xi)
                g = exp(-0.5f0 * r2)
                rho_l = max(rho_base + rho_amp * g, 0.01f0)
                ux_l = ux_base + ux_amp * g
                uy_l = uy_base + uy_amp * g
                uz_l = uz_base + uz_amp * g
                usq = ux_l*ux_l + uy_l*uy_l + uz_l*uz_l
                inv_cs2 = 1.0f0 / cs2
                inv_2cs4 = 0.5f0 / cs4
                inv_2cs2 = 0.5f0 / cs2
                for k in 1:n_dirs
                    cx = Float32(cx_arr[k])
                    cy = Float32(cy_arr[k])
                    cz = Float32(cz_arr[k])
                    cu = cx*ux_l + cy*uy_l + cz*uz_l
                    feq = rho_l * W[k] * (1.0f0 + inv_cs2*cu + inv_2cs4*cu*cu - inv_2cs2*usq)
                    f[x, y, z, b, k] = feq
                    f_temp[x, y, z, b, k] = feq
                end
                rho[x, y, z, b] = rho_l
                vel[x, y, z, b, 1] = ux_l
                vel[x, y, z, b, 2] = uy_l
                vel[x, y, z, b, 3] = uz_l
                vel_temp[x, y, z, b, 1] = ux_l
                vel_temp[x, y, z, b, 2] = uy_l
                vel_temp[x, y, z, b, 3] = uz_l
                if has_old == Int32(1)
                    for k in 1:n_dirs
                        cx = Float32(cx_arr[k])
                        cy = Float32(cy_arr[k])
                        cz = Float32(cz_arr[k])
                        cu = cx*ux_l + cy*uy_l + cz*uz_l
                        f_old[x, y, z, b, k] = rho_l * W[k] *
                            (1.0f0 + inv_cs2*cu + inv_2cs4*cu*cu - inv_2cs2*usq)
                    end
                    rho_old[x, y, z, b] = rho_l
                    vel_old[x, y, z, b, 1] = ux_l
                    vel_old[x, y, z, b, 2] = uy_l
                    vel_old[x, y, z, b, 3] = uz_l
                end
            end
        end

        @kernel function init_thermal_eq!(g, g_temp, g_old, g_post_collision,
                                           temperature, temperature_old, kinetic_energy,
                                           W, T_init::Float32, has_old::Int32, has_bouzidi::Int32,
                                           n_dirs_g::Int32, coeff_g::Float32)
            x, y, z, b = @index(Global, NTuple)
            @inbounds begin
                for k in 1:n_dirs_g
                    g_eq = coeff_g * T_init * W[k]
                    g[x, y, z, b, k] = g_eq
                    g_temp[x, y, z, b, k] = g_eq
                end
                temperature[x, y, z, b] = T_init
                temperature_old[x, y, z, b] = T_init
                kinetic_energy[x, y, z, b] = 0.0f0
                if has_old == Int32(1)
                    for k in 1:n_dirs_g; g_old[x, y, z, b, k] = coeff_g * T_init * W[k]; end
                end
                if has_bouzidi == Int32(1)
                    for k in 1:n_dirs_g; g_post_collision[x, y, z, b, k] = coeff_g * T_init * W[k]; end
                end
            end
        end

        # Pass 192a — Riemann initial condition for the thermal DDF.
        # Splits on the same X index as init_eq_riemann_x! so f and g are
        # consistent. kinetic_energy is initialized to ρ·|u|² (consistent
        # with the flow's f_eq second moment for the chosen u state), so
        # the first Frapolli T-recovery on the next step is well-posed
        # without a transient.
        @kernel function init_thermal_eq_riemann_x!(g, g_temp, g_old, g_post_collision,
                                                     temperature, temperature_old, kinetic_energy,
                                                     W, map_x,
                                                     has_old::Int32, has_bouzidi::Int32,
                                                     n_dirs_g::Int32, coeff_g::Float32,
                                                     split_idx_x::Int32, block_size::Int32,
                                                     T_L::Float32, T_R::Float32,
                                                     rho_L::Float32, ux_L::Float32, uy_L::Float32, uz_L::Float32,
                                                     rho_R::Float32, ux_R::Float32, uy_R::Float32, uz_R::Float32)
            x, y, z, b = @index(Global, NTuple)
            @inbounds begin
                gx = (map_x[b] - Int32(1)) * block_size + Int32(x)
                left = gx <= split_idx_x
                T_l   = left ? T_L   : T_R
                rho_l = left ? rho_L : rho_R
                ux_l  = left ? ux_L  : ux_R
                uy_l  = left ? uy_L  : uy_R
                uz_l  = left ? uz_L  : uz_R
                for k in 1:n_dirs_g
                    g_eq = coeff_g * T_l * W[k]
                    g[x, y, z, b, k]      = g_eq
                    g_temp[x, y, z, b, k] = g_eq
                end
                temperature[x, y, z, b]     = T_l
                temperature_old[x, y, z, b] = T_l
                kinetic_energy[x, y, z, b]  = rho_l * (ux_l*ux_l + uy_l*uy_l + uz_l*uz_l)
                if has_old == Int32(1)
                    for k in 1:n_dirs_g; g_old[x, y, z, b, k] = coeff_g * T_l * W[k]; end
                end
                if has_bouzidi == Int32(1)
                    for k in 1:n_dirs_g; g_post_collision[x, y, z, b, k] = coeff_g * T_l * W[k]; end
                end
            end
        end

        @kernel function init_thermal_eq_gaussian_axis!(g, g_temp, g_old, g_post_collision,
                                                      temperature, temperature_old, kinetic_energy,
                                                      W, map_x, map_y, map_z,
                                                      has_old::Int32, has_bouzidi::Int32,
                                                      n_dirs_g::Int32, coeff_g::Float32,
                                                      block_size::Int32, dx::Float32,
                                                      offset_x::Float32, offset_y::Float32, offset_z::Float32,
                                                      T_base::Float32,
                                                      center_x::Float32, center_y::Float32, center_z::Float32,
                                                      sigma_x::Float32, sigma_y::Float32, sigma_z::Float32,
                                                      axis::Int32, ellipsoidal::Int32,
                                                      T_amp::Float32, rho_base::Float32,
                                                      rho_amp::Float32,
                                                      ux_base::Float32, ux_amp::Float32,
                                                      uy_base::Float32, uy_amp::Float32,
                                                      uz_base::Float32, uz_amp::Float32)
            x, y, z, b = @index(Global, NTuple)
            @inbounds begin
                gx = (map_x[b] - Int32(1)) * block_size + Int32(x)
                gy = (map_y[b] - Int32(1)) * block_size + Int32(y)
                gz = (map_z[b] - Int32(1)) * block_size + Int32(z)
                x_phys = offset_x + (Float32(gx) - 0.5f0) * dx
                y_phys = offset_y + (Float32(gy) - 0.5f0) * dx
                z_phys = offset_z + (Float32(gz) - 0.5f0) * dx
                coord = axis == Int32(2) ? y_phys : (axis == Int32(3) ? z_phys : x_phys)
                center = axis == Int32(2) ? center_y : (axis == Int32(3) ? center_z : center_x)
                sigma = axis == Int32(2) ? sigma_y : (axis == Int32(3) ? sigma_z : sigma_x)
                xi = (coord - center) / max(sigma, 1.0f-12)
                xi_x = (x_phys - center_x) / max(sigma_x, 1.0f-12)
                xi_y = (y_phys - center_y) / max(sigma_y, 1.0f-12)
                xi_z = (z_phys - center_z) / max(sigma_z, 1.0f-12)
                r2 = ellipsoidal == Int32(1) ? (xi_x*xi_x + xi_y*xi_y + xi_z*xi_z) : (xi * xi)
                pulse = exp(-0.5f0 * r2)
                T_l = max(T_base + T_amp * pulse, 0.01f0)
                rho_l = max(rho_base + rho_amp * pulse, 0.01f0)
                ux_l = ux_base + ux_amp * pulse
                uy_l = uy_base + uy_amp * pulse
                uz_l = uz_base + uz_amp * pulse
                for k in 1:n_dirs_g
                    g_eq = coeff_g * T_l * W[k]
                    g[x, y, z, b, k] = g_eq
                    g_temp[x, y, z, b, k] = g_eq
                end
                temperature[x, y, z, b] = T_l
                temperature_old[x, y, z, b] = T_l
                kinetic_energy[x, y, z, b] = rho_l * (ux_l*ux_l + uy_l*uy_l + uz_l*uz_l)
                if has_old == Int32(1)
                    for k in 1:n_dirs_g; g_old[x, y, z, b, k] = coeff_g * T_l * W[k]; end
                end
                if has_bouzidi == Int32(1)
                    for k in 1:n_dirs_g; g_post_collision[x, y, z, b, k] = coeff_g * T_l * W[k]; end
                end
            end
        end

        run_startup_stage("Equilibrium initialization") do
            # Pass 192a — Riemann IC dispatch. :uniform (default) keeps the
            # legacy single-state initialization; :riemann_x splits along X
            # at IC_RIEMANN_SPLIT_X (physical meters) and assigns left/right
            # states from config.
            is_riemann = (INITIAL_CONDITION_TYPE === :riemann_x)
            is_gaussian = INITIAL_CONDITION_TYPE in (:gaussian_x, :gaussian_y, :gaussian_z)
            use_numerical_uniform_d3q39 = (INITIAL_CONDITION_TYPE === :uniform) && (LATTICE_TYPE == :d3q39)
            f_eq_uniform_gpu = nothing
            if use_numerical_uniform_d3q39
                cx_s, cy_s, cz_s, w_s, _, _ = build_d3q39_static()
                f_eq_uniform_cpu = MVector{39, Float32}(undef)
                calculate_equilibrium_numerical_d3q39!(
                    f_eq_uniform_cpu,
                    Float32(IC_UNIFORM_RHO),
                    Float32(IC_UNIFORM_UX),
                    Float32(IC_UNIFORM_UY),
                    Float32(IC_UNIFORM_UZ),
                    cx_s, cy_s, cz_s, w_s, CS2_PHYSICS, Int32(200),
                    DDF_ENABLED ? Float32(DDF_T_INLET) : 1.0f0
                )
                mass_correct_feq39!(f_eq_uniform_cpu, Float32(IC_UNIFORM_RHO))
                for k in 1:39
                    f_eq_uniform_cpu[k] = max(f_eq_uniform_cpu[k], Float32(1e-10))
                end
                f_eq_uniform_gpu = adapt(backend, Vector{Float32}(f_eq_uniform_cpu))
                @printf("[Init]    D3Q39 numerical uniform equilibrium: rho=%.6f u=(%.6f,%.6f,%.6f)\n",
                        IC_UNIFORM_RHO, IC_UNIFORM_UX, IC_UNIFORM_UY, IC_UNIFORM_UZ)
            end
            mesh_offset_x = Float64(params.mesh_offset[1])
            mesh_offset_y = Float64(params.mesh_offset[2])
            mesh_offset_z = Float64(params.mesh_offset[3])
            for lvl in 1:length(grids)
                level = grids[lvl]
                n = length(level.active_block_coords)
                if n > 0
                    has_old = has_temporal_storage(level) ? Int32(1) : Int32(0)
                    # Per-level split index in lattice units. Cell with global
                    # lattice index gx has center at (gx-0.5)·dx + offset, so
                    # the left set is gx <= floor((split_x_phys - offset)/dx + 0.5).
                    split_cont = (IC_RIEMANN_SPLIT_X - mesh_offset_x) / level.dx + 0.5
                    split_idx_x = Int32(floor(split_cont))
                    # vel_old stores lab-frame velocity; with shifted lattice, f=w_k
                    # gives u_lab = shift (since u = Î£ fÂ·c'/Ï = Î£ wÂ·(c+shift) = shift)
                    u_init_x = Float32(IC_UNIFORM_UX + Float64(LATTICE_SHIFT_X))
                    u_init_y = Float32(IC_UNIFORM_UY + Float64(LATTICE_SHIFT_Y))
                    u_init_z = Float32(IC_UNIFORM_UZ + Float64(LATTICE_SHIFT_Z))
                    if is_riemann
                        init_eq_riemann_x!(backend)(
                            level.f, level.f_temp, level.f_old, level.rho, level.vel, level.vel_temp,
                            level.rho_old, level.vel_old,
                            cx_gpu, cy_gpu, cz_gpu, w_gpu, level.map_x,
                            has_old, N_DIRS,
                            split_idx_x, Int32(BLOCK_SIZE),
                            Float32(IC_RIEMANN_LEFT_RHO),  Float32(IC_RIEMANN_LEFT_UX),
                            Float32(IC_RIEMANN_LEFT_UY),   Float32(IC_RIEMANN_LEFT_UZ),
                            Float32(IC_RIEMANN_RIGHT_RHO), Float32(IC_RIEMANN_RIGHT_UX),
                            Float32(IC_RIEMANN_RIGHT_UY),  Float32(IC_RIEMANN_RIGHT_UZ),
                            Float32(CS2_PHYSICS), Float32(CS4_PHYSICS),
                            ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n))
                    elseif is_gaussian
                        init_eq_gaussian_axis!(backend)(
                            level.f, level.f_temp, level.f_old, level.rho, level.vel, level.vel_temp,
                            level.rho_old, level.vel_old,
                            cx_gpu, cy_gpu, cz_gpu, w_gpu, level.map_x, level.map_y, level.map_z,
                            has_old, N_DIRS,
                            Int32(BLOCK_SIZE), Float32(level.dx),
                            0.0f0, 0.0f0, 0.0f0,
                            Float32(IC_UNIFORM_RHO),
                            u_init_x, u_init_y, u_init_z,
                            Float32(IC_GAUSSIAN_CENTER_X), Float32(IC_GAUSSIAN_CENTER_Y), Float32(IC_GAUSSIAN_CENTER_Z),
                            Float32(IC_GAUSSIAN_SIGMA_X), Float32(IC_GAUSSIAN_SIGMA_Y), Float32(IC_GAUSSIAN_SIGMA_Z),
                            Int32(IC_GAUSSIAN_AXIS), IC_GAUSSIAN_ELLIPSOIDAL ? Int32(1) : Int32(0),
                            Float32(IC_GAUSSIAN_RHO_AMPLITUDE),
                            Float32(IC_GAUSSIAN_UX_AMPLITUDE), Float32(IC_GAUSSIAN_UY_AMPLITUDE), Float32(IC_GAUSSIAN_UZ_AMPLITUDE),
                            Float32(CS2_PHYSICS), Float32(CS4_PHYSICS),
                            ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n))
                    else
                        if use_numerical_uniform_d3q39
                            init_eq_from_feq!(backend)(level.f, level.f_temp, level.f_old,
                                                       level.rho, level.vel, level.vel_temp,
                                                       level.rho_old, level.vel_old,
                                                       f_eq_uniform_gpu,
                                                       has_old, N_DIRS, Float32(IC_UNIFORM_RHO),
                                                       u_init_x, u_init_y, u_init_z,
                                                       ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n))
                        else
                            init_eq!(backend)(level.f, level.f_temp, level.f_old,
                                              level.rho, level.vel, level.vel_temp,
                                              level.rho_old, level.vel_old, w_gpu,
                                              cx_gpu, cy_gpu, cz_gpu,
                                              has_old, N_DIRS, Float32(IC_UNIFORM_RHO),
                                              u_init_x, u_init_y, u_init_z,
                                              Float32(CS2_PHYSICS), Float32(CS4_PHYSICS),
                                              ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n))
                        end
                    end

                    if DDF_ENABLED && has_thermal(level)
                        level.tau_g = params.tau_g_levels[lvl]
                        has_old_g = (length(level.g_old) > N_DIRS_THERMAL) ? Int32(1) : Int32(0)
                        has_bouz_g = (level.bouzidi_enabled && level.n_boundary_cells > 0) ? Int32(1) : Int32(0)
                        coeff_g_init = (LATTICE_TYPE == :d3q39) ? Float32(DDF_CV - 1.5 * Float64(CS2_PHYSICS)) : 1.0f0
                        if is_riemann
                            init_thermal_eq_riemann_x!(backend)(
                                level.g, level.g_temp, level.g_old, level.g_post_collision,
                                level.temperature, level.temperature_old, level.kinetic_energy,
                                w_gpu, level.map_x,
                                has_old_g, has_bouz_g,
                                N_DIRS_THERMAL, coeff_g_init,
                                split_idx_x, Int32(BLOCK_SIZE),
                                Float32(IC_RIEMANN_LEFT_T), Float32(IC_RIEMANN_RIGHT_T),
                                Float32(IC_RIEMANN_LEFT_RHO),  Float32(IC_RIEMANN_LEFT_UX),
                                Float32(IC_RIEMANN_LEFT_UY),   Float32(IC_RIEMANN_LEFT_UZ),
                                Float32(IC_RIEMANN_RIGHT_RHO), Float32(IC_RIEMANN_RIGHT_UX),
                                Float32(IC_RIEMANN_RIGHT_UY),  Float32(IC_RIEMANN_RIGHT_UZ),
                                ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n))
                        elseif is_gaussian
                            init_thermal_eq_gaussian_axis!(backend)(
                                level.g, level.g_temp, level.g_old, level.g_post_collision,
                                level.temperature, level.temperature_old, level.kinetic_energy,
                                w_gpu, level.map_x, level.map_y, level.map_z,
                                has_old_g, has_bouz_g,
                                N_DIRS_THERMAL, coeff_g_init,
                                Int32(BLOCK_SIZE), Float32(level.dx),
                                0.0f0, 0.0f0, 0.0f0,
                                Float32(IC_UNIFORM_T),
                                Float32(IC_GAUSSIAN_CENTER_X), Float32(IC_GAUSSIAN_CENTER_Y), Float32(IC_GAUSSIAN_CENTER_Z),
                                Float32(IC_GAUSSIAN_SIGMA_X), Float32(IC_GAUSSIAN_SIGMA_Y), Float32(IC_GAUSSIAN_SIGMA_Z),
                                Int32(IC_GAUSSIAN_AXIS), IC_GAUSSIAN_ELLIPSOIDAL ? Int32(1) : Int32(0),
                                Float32(IC_GAUSSIAN_T_AMPLITUDE),
                                Float32(IC_UNIFORM_RHO),
                                Float32(IC_GAUSSIAN_RHO_AMPLITUDE),
                                u_init_x, Float32(IC_GAUSSIAN_UX_AMPLITUDE),
                                u_init_y, Float32(IC_GAUSSIAN_UY_AMPLITUDE),
                                u_init_z, Float32(IC_GAUSSIAN_UZ_AMPLITUDE),
                                ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n))
                        else
                            init_thermal_eq!(backend)(level.g, level.g_temp, level.g_old, level.g_post_collision,
                                                      level.temperature, level.temperature_old, level.kinetic_energy,
                                                      w_gpu, Float32(IC_UNIFORM_T), has_old_g, has_bouz_g,
                                                      N_DIRS_THERMAL, coeff_g_init,
                                                      ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, n))
                        end
                    end
                end
            end
            KernelAbstractions.synchronize(backend)
            nothing
        end
    end
    
    total_cells = sum(length(g.active_block_coords) * BLOCK_SIZE^3 for g in grids)
    println("[Info] Total cells: $(round(total_cells/1e6, digits=2)) M")
    
    print_vram_breakdown(grids)
    
    force_data = nothing
    force_accm = nothing
    if FORCE_COMPUTATION_ENABLED
        force_data = ForceData(gpu_mesh.n_triangles, backend; 
                               rho_ref=params.rho_physical, 
                               u_ref=params.u_physical,
                               area_ref=params.reference_area, 
                               chord_ref=params.reference_chord,
                               moment_center=params.moment_center, 
                               force_scale=params.force_scale,
                               length_scale=params.length_scale, 
                               symmetric=SYMMETRIC_ANALYSIS)
        
        force_accm = ForceAccumulator(force_data)
        
        println("[Forces] Initialized surface stress method for $(gpu_mesh.n_triangles) triangles")
        println("          Reference: Ï=$(round(params.rho_physical, digits=3)) kg/mÂ³, U=$(round(params.u_physical, digits=2)) m/s")
        println("          Reference: A=$(round(params.reference_area, digits=4)) mÂ², L=$(round(params.reference_chord, digits=4)) m")
        flush(stdout)
        flush(stderr)
    end
    
    domain_length_x = params.domain_size[1]

    # Use finest level for force probing â€” it has the best block coverage near the geometry.
    force_level = grids[end]
    force_search_radius = max(8, ceil(Int, 0.12 / force_level.dx))
    println("[Forces] Probing on level $(length(grids)) (dx=$(round(force_level.dx, digits=6)) m), search_radius = $(force_search_radius) cells ($(round(force_search_radius * force_level.dx, digits=4)) m physical)")
    flush(stdout)
    flush(stderr)

    crossed_frequency(step_end::Int, batch_size::Int, freq::Int) =
        freq > 0 && (step_end % freq < batch_size || step_end == STEPS)

    function run_export_stage(stage_fn::Function, label::String, export_step::Int)
        stage_start = time()
        println("[$label] START step $export_step")
        flush(stdout)
        flush(stderr)
        try
            stage_fn()
            stage_dt = time() - stage_start
            println("[$label] DONE step $export_step in $(round(stage_dt, digits=2)) s")
            flush(stdout)
            flush(stderr)
            return true
        catch e
            stage_dt = time() - stage_start
            println("[$label] Warning: stage failed at step $export_step after $(round(stage_dt, digits=2)) s: $e")
            flush(stdout)
            flush(stderr)
            return false
        end
    end

    run_export_stage(label::String, export_step::Int, stage_fn::Function) =
        run_export_stage(stage_fn, label, export_step)

    function export_surface_outputs!(export_step::Int; recompute_if_needed::Bool=true)
        if force_data === nothing
            return
        end

        if recompute_if_needed && (export_step % DIAG_FREQ != 0)
            compute_aerodynamics!(force_data, force_level, gpu_mesh, backend, params;
                                  search_radius=force_search_radius,
                                  cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)
            if export_step >= RAMP_STEPS
                accumulate_forces!(force_accm, force_data)
            end
        end

        surf_filename = @sprintf("%s/surface_%06d", output_dir, export_step)
        save_surface_vtk(surf_filename, force_data, geometry_mesh, params;
                         object_names=object_names)

        surf_bin_filename = @sprintf("%s/surface_%06d.lbmp", output_dir, export_step)
        export_surface_pressure_bin(surf_bin_filename, force_data, unrotated_mesh, params;
                                    object_names=object_names,
                                    use_domain_offset=false)

        if NET_FORCE_EXPORT_ENABLED
            net_Fx, net_Fy, net_Fz = compute_net_aerodynamics!(
                force_data, force_level, gpu_mesh, backend, params;
                search_radius=force_search_radius,
                cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu
            )
            export_net_triangle_forces_csv(
                @sprintf("%s/net_forces_%06d.csv", output_dir, export_step),
                net_Fx, net_Fy, net_Fz,
                gpu_mesh, params.mesh_offset;
                unrotated_centers=unrotated_centers,
                alpha_deg=ALPHA_DEG,
                beta_deg=BETA_DEG,
                ground_mode=GROUND_ANALYSIS,
                ground_up_axis=GROUND_UP_AXIS,
                object_names=object_names
            )
            export_net_triangle_forces_vtk(
                @sprintf("%s/net_forces_%06d", output_dir, export_step),
                net_Fx, net_Fy, net_Fz,
                gpu_mesh, params.mesh_offset
            )
        end
    end

    # One-shot export of geometric fields (AMR owner level + slice sampling mode).
    # These don't change across timesteps, so we dump them here and skip them
    # during the time loop to save per-iteration I/O.
    if OUTPUT_STARTUP_SLICES
        run_export_stage("StartupLevelSlice", 0) do
            export_slice_image(0, grids, output_dir, backend; field=:geometric,
                               cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)
        end
        run_export_stage("StartupLevelSliceY025", 0) do
            export_slice_image(0, grids, output_dir, backend; field=:geometric,
                               cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                               y_override=0.25, fname_suffix="_Y0p25")
        end
        run_export_stage("StartupLevelSliceYZ", 0) do
            export_slice_image(0, grids, output_dir, backend; field=:geometric,
                               cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                               plane_override=:yz, fname_suffix="_YZ")
        end
    else
        println("[Startup] Skipping geometric startup slices (output_startup_slices=false)")
    end
    if OUTPUT_STARTUP_VOLUME
        run_export_stage("StartupLevelVolume", 0) do
            export_merged_mesh_sync(0, grids, output_dir, backend;
                                    cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                                    include_level=true)
        end
    else
        println("[Startup] Skipping geometric startup volume (output_startup_volume=false)")
    end

    log_walltime("LBM Analysis STARTED")
    println()
    @printf("%8s | %10s | %7s | %7s | %7s | %6s | %8s | %8s | %8s\n",
            "Step", "Time[s]", "%Domain", "u_in", "Ï_min", "MLUPS", "Cd", "Cl", "Cs")
    println(repeat("-", 100))
    flush(stdout)
    flush(stderr)

    t_start_sim = time()
    last_diag = time()
    batch = GPU_ASYNC_DEPTH
    
    t = 1
    while t <= STEPS
        batch_end = min(t + batch - 1, STEPS)
        actual = batch_end - t + 1
        # Diagnostic: log every batch if BATCH_DIAG env var set, else first 3 batches + every 10th
        verbose_diag = get(ENV, "LUDWIG_BATCH_DIAG", "0") == "1"
        batch_logging = (STEPS <= 32 || t == 1 || verbose_diag || t <= 24 || (t % 80 == 1))
        batch_timer = 0.0
        if batch_logging
            log_walltime("Timestep batch START (steps $t:$batch_end)")
            flush(stdout)
            flush(stderr)
            batch_timer = time()
        end

        prog = ramp_progress(batch_end, RAMP_STEPS, RAMP_PROFILE)
        # Shifted lattice: ramp from U_shift to U_TARGET (not from 0).
        # In the shifted frame, u_rel ramps from 0 to (U_TARGET - U_shift), always subsonic.
        # When shift=0, this reduces to u_curr = U_TARGET * prog (unchanged).
        u_shift_mag = Float32(LATTICE_SHIFT_X)
        u_curr = u_shift_mag + (U_TARGET - u_shift_mag) * prog
        U_INLET_CURRENT[] = u_curr

        if mgpu !== nothing
            execute_timestep_batch_multigpu!(mgpu, t, actual, u_curr,
                                             domain_nx, domain_ny, domain_nz,
                                             params.wall_model_active, c_wale, nu_sgs_bg,
                                             inlet_turb, use_temporal, sponge_blend)
        else
            execute_timestep_batch!(grids, t, actual, u_curr,
                                    cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, mirror_y_gpu, mirror_z_gpu,
                                    domain_nx, domain_ny, domain_nz,
                                    params.wall_model_active, c_wale, nu_sgs_bg,
                                    inlet_turb, use_temporal, sponge_blend)
        end
        if mgpu === nothing
            materialize_current_state_for_io!(grids, batch_end)
        end

        if batch_logging
            if mgpu === nothing
                KernelAbstractions.synchronize(backend)
            end
            batch_dt = time() - batch_timer
            log_walltime("Timestep batch DONE (steps $t:$batch_end) in $(round(batch_dt, digits=2)) s")
            flush(stdout)
            flush(stderr)
        end
        
        if crossed_frequency(batch_end, actual, DIAG_FREQ)
            diag_step = (batch_end ÷ DIAG_FREQ) * DIAG_FREQ
            if diag_step >= t && diag_step <= batch_end
                stats = compute_flow_stats(grids[1])

                # Per-level diagnostics: show u_max and u_mean for each level.
                # u_max catches halo/boundary cells; u_mean reveals the interior bulk.
                # If u_max is high but u_mean is low → flow is at boundary only, interior dead.
                # If both are high → flow fully populated in level.
                print("          Per-level: ")
                for lvl_idx in 1:length(grids)
                    try
                        lvl_stats = compute_flow_stats(grids[lvl_idx])
                        # Compute u_mean directly
                        lvl = grids[lvl_idx]
                        vel_cpu = Array(lvl.vel)
                        obs_cpu = Array(lvl.obstacle)
                        n_fluid = count(!, obs_cpu)
                        u_mag_sum = 0.0
                        for b in 1:size(vel_cpu, 4), z in 1:size(vel_cpu, 3), y in 1:size(vel_cpu, 2), x in 1:size(vel_cpu, 1)
                            if !obs_cpu[x, y, z, b]
                                ux = vel_cpu[x, y, z, b, 1]
                                uy = vel_cpu[x, y, z, b, 2]
                                uz = vel_cpu[x, y, z, b, 3]
                                u_mag_sum += sqrt(ux*ux + uy*uy + uz*uz)
                            end
                        end
                        u_mean = n_fluid > 0 ? u_mag_sum / n_fluid : 0.0
                        @printf("L%d[u_max=%.4f u_mean=%.4f]  ",
                                lvl_idx, lvl_stats.v_max, u_mean)
                    catch e
                        @printf("L%d[stats failed]  ", lvl_idx)
                    end
                end
                println()
                if AMR_INTERFACE_DIAGNOSTICS
                    try
                        full_amr_diag = should_emit_full_amr_diagnostics(batch_end)
                        print_amr_interface_stats(grids; csv_path=amr_interface_csv, step=batch_end, full=full_amr_diag)
                        print_amr_highpass_stats(grids; csv_path=amr_highpass_csv, step=batch_end)
                        # Pass 260: block-modal decomposition (block-standing vs cell-Nyquist).
                        print_amr_block_modal_stats(grids; csv_path=amr_block_modal_csv, step=batch_end)
                    catch e
                        println("          [AMR] diagnostics failed: $e")
                    end
                end
                if AMR_FACE_REGISTER_DIAGNOSTICS
                    try
                        write_amr_face_register(grids; csv_path=amr_face_register_csv, step=batch_end)
                        if AMR_POPULATION_STREAM_REGISTER
                            write_amr_population_stream_register(
                                grids,
                                cx_gpu,
                                cy_gpu,
                                cz_gpu;
                                csv_path=amr_population_stream_register_csv,
                                step=batch_end,
                            )
                            if AMR_POPULATION_STREAM_REGISTER_FACE_RESOLVED
                                write_amr_population_stream_face_register(
                                    grids,
                                    cx_gpu,
                                    cy_gpu,
                                    cz_gpu;
                                    csv_path=amr_population_stream_face_register_csv,
                                    step=batch_end,
                                )
                            end
                        end
                    catch e
                        println("          [AMR-FACE] register failed: $e")
                    end
                end
                if AMR_RUNTIME_FACE_BUDGET_DIAGNOSTICS
                    try
                        write_amr_runtime_face_budget(csv_path=amr_runtime_face_budget_csv, step=batch_end)
                    catch e
                        println("          [AMR-BUDGET] runtime face budget failed: $e")
                    end
                end
                if MASS_CONSERVATION_DIAGNOSTICS
                    try
                        print_mass_conservation(grids, batch_end)
                    catch e
                        println("          [Mass] diagnostic failed: $e")
                    end
                end
                if COMPRESSIBLE_AUDIT_DIAGNOSTICS
                    try
                        print_compressible_audit(grids, batch_end;
                                                  csv_path=compressible_audit_csv)
                    catch e
                        println("          [CompAudit] diagnostic failed: $e")
                    end
                end
                flush(stdout)

                now_t = time()
                mlups = (total_cells * DIAG_FREQ) / ((now_t - last_diag) * 1e6)
                last_diag = now_t
                time_phys = Float64(diag_step) * params.time_scale

                cd_str, cl_str, cs_str = "N/A", "N/A", "N/A"
                if force_data !== nothing
                    compute_aerodynamics!(force_data, force_level, gpu_mesh, backend, params;
                                          search_radius=force_search_radius,
                                          cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)

                    accumulate_forces!(force_accm, force_data)
                    # Running per-triangle and per-scalar means (Tier A-3).
                    # Only post-ramp so the means reflect steady-state physics.
                    if batch_end >= RAMP_STEPS
                        accumulate_force_averages!(force_data)
                    end

                    cd_str = @sprintf("%.4f", force_data.Cd)
                    cl_str = @sprintf("%.4f", force_data.Cl)
                    cs_str = @sprintf("%.4f", force_data.Cs)
                    append_force_csv(force_csv, diag_step, time_phys, force_data, u_curr)
                end

                domain_travel_pct = domain_length_x > 0 ? 100.0 * (time_phys * params.u_physical) / domain_length_x : 0.0

                @printf("%8d | %10.4f | %6.1f%% | %.4f | %.4f | %6.1f | %8s | %8s | %8s\n",
                        diag_step, time_phys, domain_travel_pct, u_curr, stats.rho_min, mlups, cd_str, cl_str, cs_str)
                open(csv_path, "a") do io
                    @printf(io, "%d,%.6e,%.6e,%.4f,%.6f,%.1f,%s,%s,%s\n",
                            diag_step, time_phys, domain_travel_pct, u_curr, stats.rho_min, mlups, cd_str, cl_str, cs_str)
                end
                flush(stdout)
                flush(stderr)
            end
        end
        
        if false && batch_end % OUTPUT_FREQ < actual
            out_step = (batch_end ÷ OUTPUT_FREQ) * OUTPUT_FREQ
            if out_step >= t && out_step <= batch_end
                export_merged_mesh_sync(out_step, grids, output_dir, backend;
                                         cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)

                # â”€â”€ 2D slice export (Mach, density, velocity PNG) â”€â”€
                try
                    export_slice_image(out_step, grids, output_dir, backend; field=:all,
                                       cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)
                catch e
                    println("[Slice] Warning: slice export failed: $e")
                end
                try
                    export_thermal_interface_diagnostics(out_step, grids, output_dir)
                catch e
                    println("[Diag] Warning: thermal interface diagnostics failed: $e")
                end

                if force_data !== nothing && out_step > RAMP_STEPS
                    if out_step != ((out_step ÷ DIAG_FREQ) * DIAG_FREQ)
                        compute_aerodynamics!(force_data, force_level, gpu_mesh, backend, params;
                                              search_radius=force_search_radius,
                                              cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)

                        accumulate_forces!(force_accm, force_data)
                    # Running per-triangle and per-scalar means (Tier A-3).
                    # Only post-ramp so the means reflect steady-state physics.
                    if batch_end >= RAMP_STEPS
                        accumulate_force_averages!(force_data)
                    end
                    end
                    
                    surf_filename = @sprintf("%s/surface_%06d", output_dir, out_step)
                    save_surface_vtk(surf_filename, force_data, geometry_mesh, params;
                                     object_names=object_names)

                    # â”€â”€ Binary surface pressure export (for web viewer) â”€â”€
                    # Uses unrotated mesh (STL frame, no domain offset) so that
                    # pressures and net force vectors share the same coordinate system.
                    surf_bin_filename = @sprintf("%s/surface_%06d.lbmp", output_dir, out_step)
                    export_surface_pressure_bin(surf_bin_filename, force_data, unrotated_mesh, params;
                                                object_names=object_names,
                                                use_domain_offset=false)

                    # â”€â”€ Net surface force export (two-sided) â”€â”€
                    if NET_FORCE_EXPORT_ENABLED
                        net_Fx, net_Fy, net_Fz = compute_net_aerodynamics!(
                            force_data, force_level, gpu_mesh, backend, params;
                            search_radius=force_search_radius,
                            cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu
                        )
                        export_net_triangle_forces_csv(
                            @sprintf("%s/net_forces_%06d.csv", output_dir, out_step),
                            net_Fx, net_Fy, net_Fz,
                            gpu_mesh, params.mesh_offset;
                            unrotated_centers=unrotated_centers,
                            alpha_deg=ALPHA_DEG,
                            beta_deg=BETA_DEG,
                            ground_mode=GROUND_ANALYSIS,
                            ground_up_axis=GROUND_UP_AXIS,
                            object_names=object_names
                        )
                        export_net_triangle_forces_vtk(
                            @sprintf("%s/net_forces_%06d", output_dir, out_step),
                            net_Fx, net_Fy, net_Fz,
                            gpu_mesh, params.mesh_offset
                        )
                    end
                end
            end
        end
        
        if crossed_frequency(batch_end, actual, SLICE_OUTPUT_FREQ)
            slice_step = (batch_end ÷ SLICE_OUTPUT_FREQ) * SLICE_OUTPUT_FREQ
            if slice_step >= t && slice_step <= batch_end
                run_export_stage("Slice", slice_step) do
                    export_slice_image(slice_step, grids, output_dir, backend; field=:all,
                                       cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)
                end
                # Second slice at Y=0.25 to diagnose if L3 deficit is slice-plane dependent
                run_export_stage("SliceY025", slice_step) do
                    export_slice_image(slice_step, grids, output_dir, backend; field=:all,
                                       cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                                       y_override=0.25, fname_suffix="_Y0p25")
                end
                run_export_stage("SliceYZ", slice_step) do
                    export_slice_image(slice_step, grids, output_dir, backend; field=:all,
                                       cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                                       plane_override=:yz, fname_suffix="_YZ")
                end
                if THERMAL_INTERFACE_DIAGNOSTICS
                    run_export_stage("Diag", slice_step) do
                        export_thermal_interface_diagnostics(slice_step, grids, output_dir)
                    end
                end
            end
        end

        if force_data !== nothing && crossed_frequency(batch_end, actual, FORCE_OUTPUT_FREQ)
            surface_step = (batch_end ÷ FORCE_OUTPUT_FREQ) * FORCE_OUTPUT_FREQ
            if surface_step >= t && surface_step <= batch_end
                run_export_stage("Surface", surface_step) do
                    need_surface_recompute = surface_step < RAMP_STEPS ||
                                             (surface_step % DIAG_FREQ != 0)
                    export_surface_outputs!(surface_step; recompute_if_needed=need_surface_recompute)
                end
            end
        end

        if crossed_frequency(batch_end, actual, OUTPUT_FREQ)
            flow_step = (batch_end ÷ OUTPUT_FREQ) * OUTPUT_FREQ
            if flow_step >= t && flow_step <= batch_end
                run_export_stage("Flow", flow_step) do
                    export_merged_mesh_sync(flow_step, grids, output_dir, backend;
                                            cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                                            include_level=false)
                end
            end
        end

        t = batch_end + 1
    end

    # â”€â”€ Final output: ensure results are written even if STEPS < OUTPUT_FREQ â”€â”€
    # Check whether the last step already triggered an output
    last_output_step = (STEPS ÷ OUTPUT_FREQ) * OUTPUT_FREQ
    if false && (last_output_step != STEPS || STEPS < OUTPUT_FREQ)
        final_step = STEPS
        log_walltime("Writing final output at step $final_step...")

        try
            export_merged_mesh_sync(final_step, grids, output_dir, backend;
                                     cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)
        catch e
            println("[Warning] Final VTK export failed: $e")
        end

        try
            export_slice_image(final_step, grids, output_dir, backend; field=:all,
                               cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)
        catch e
            println("[Warning] Final slice export failed: $e")
        end
        try
            export_thermal_interface_diagnostics(final_step, grids, output_dir)
        catch e
            println("[Warning] Final thermal interface diagnostics failed: $e")
        end

        if force_data !== nothing && final_step > RAMP_STEPS
            # Ensure aerodynamics are computed for the final state
            compute_aerodynamics!(force_data, force_level, gpu_mesh, backend, params;
                                  search_radius=force_search_radius,
                                  cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)

            try
                surf_filename = @sprintf("%s/surface_%06d", output_dir, final_step)
                save_surface_vtk(surf_filename, force_data, geometry_mesh, params;
                                 object_names=object_names)

                surf_bin_filename = @sprintf("%s/surface_%06d.lbmp", output_dir, final_step)
                export_surface_pressure_bin(surf_bin_filename, force_data, unrotated_mesh, params;
                                            object_names=object_names,
                                            use_domain_offset=false)
            catch e
                println("[Warning] Final surface export failed: $e")
            end

            if NET_FORCE_EXPORT_ENABLED
                try
                    net_Fx, net_Fy, net_Fz = compute_net_aerodynamics!(
                        force_data, force_level, gpu_mesh, backend, params;
                        search_radius=force_search_radius,
                        cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu
                    )
                    export_net_triangle_forces_csv(
                        @sprintf("%s/net_forces_%06d.csv", output_dir, final_step),
                        net_Fx, net_Fy, net_Fz,
                        gpu_mesh, params.mesh_offset;
                        unrotated_centers=unrotated_centers,
                        alpha_deg=ALPHA_DEG,
                        beta_deg=BETA_DEG,
                        ground_mode=GROUND_ANALYSIS,
                        ground_up_axis=GROUND_UP_AXIS,
                        object_names=object_names
                    )
                    export_net_triangle_forces_vtk(
                        @sprintf("%s/net_forces_%06d", output_dir, final_step),
                        net_Fx, net_Fy, net_Fz,
                        gpu_mesh, params.mesh_offset
                    )
                catch e
                    println("[Warning] Final net forces export failed: $e")
                end
            end
        end
    end

    final_step = STEPS
    need_final_flow = OUTPUT_FREQ <= 0 ||
                      (OUTPUT_FREQ > 0 && STEPS > OUTPUT_FREQ &&
                       (STEPS ÷ OUTPUT_FREQ) * OUTPUT_FREQ != STEPS)
    need_final_slice = SLICE_OUTPUT_FREQ <= 0 ||
                       (SLICE_OUTPUT_FREQ > 0 && STEPS > SLICE_OUTPUT_FREQ &&
                        (STEPS ÷ SLICE_OUTPUT_FREQ) * SLICE_OUTPUT_FREQ != STEPS)
    need_final_surface = force_data !== nothing && final_step >= RAMP_STEPS &&
                         (FORCE_OUTPUT_FREQ <= 0 ||
                          (FORCE_OUTPUT_FREQ > 0 && STEPS > FORCE_OUTPUT_FREQ &&
                           (STEPS ÷ FORCE_OUTPUT_FREQ) * FORCE_OUTPUT_FREQ != STEPS))

    if need_final_flow || need_final_slice || need_final_surface
        log_walltime("Writing final output at step $final_step...")
    end

    if need_final_slice
        run_export_stage("FinalSlice", final_step) do
            export_slice_image(final_step, grids, output_dir, backend; field=:all,
                               cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu)
        end
        run_export_stage("FinalSliceY025", final_step) do
            export_slice_image(final_step, grids, output_dir, backend; field=:all,
                               cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                               y_override=0.25, fname_suffix="_Y0p25")
        end
        run_export_stage("FinalSliceYZ", final_step) do
            export_slice_image(final_step, grids, output_dir, backend; field=:all,
                               cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                               plane_override=:yz, fname_suffix="_YZ")
        end
        if THERMAL_INTERFACE_DIAGNOSTICS
            run_export_stage("FinalDiag", final_step) do
                export_thermal_interface_diagnostics(final_step, grids, output_dir)
            end
        end
    end

    if need_final_surface
        run_export_stage("FinalSurface", final_step) do
            export_surface_outputs!(final_step; recompute_if_needed=true)
        end
    end

    if need_final_flow
        run_export_stage("FinalFlow", final_step) do
            export_merged_mesh_sync(final_step, grids, output_dir, backend;
                                    cx_gpu=cx_gpu, cy_gpu=cy_gpu, cz_gpu=cz_gpu, w_gpu=w_gpu,
                                    include_level=false)
        end
    end

    total_time = time() - t_start_sim
    println("\n" * "="^70)
    @printf("    SIMULATION COMPLETE | Wall time: %.1f s | Performance: %.1f MLUPS\n", total_time, (total_cells * STEPS) / (total_time * 1e6))
    println("="^70)
    flush(stdout)
    flush(stderr)
    
    if force_accm !== nothing
        print_averaged_summary(force_accm; re_number=params.re_number,
                               ma_physical=Ma_physical, ma_lattice=Ma_lattice,
                               compressibility_correction=COMPRESSIBILITY_CORRECTION)
    elseif force_data !== nothing
        print_force_summary(force_data; re_number=params.re_number,
                            ma_physical=Ma_physical, ma_lattice=Ma_lattice,
                            compressibility_correction=COMPRESSIBILITY_CORRECTION)
    end

    # â”€â”€ Write comprehensive analysis summary â”€â”€
    sim_end_datetime = Dates.now()
    try
        write_analysis_summary(output_dir, params, force_data, force_accm,
                               total_cells, total_time,
                               sim_start_datetime, sim_end_datetime;
                               gpu_name=gpu_device_name)
    catch e
        println("[Warning] Failed to write analysis summary: $e")
    end

    # â”€â”€ Build case result for multi-case summary â”€â”€
    case_result = build_case_result(params, force_data, force_accm,
                                     total_cells, total_time,
                                     sim_start_datetime, sim_end_datetime)

    grids = nothing
    force_cleanup()

    return case_result
end


function run_all_cases()
    cases_file = joinpath(@__DIR__, "../cases_to_run.yaml")
    if !isfile(cases_file); error("cases_to_run.yaml not found!"); end
    config = YAML.load_file(cases_file)
    cases = config["case_folders"]

    batch_start_datetime = Dates.now()
    case_results = []

    println("="^70)
    println("      MULTI-CASE EXECUTION: $(length(cases)) cases")
    println("="^70)
    for (i, case_name) in enumerate(cases)
        println("\n>>> CASE $i/$(length(cases)): $case_name")
        try
            load_case_configuration(case_name)
            result = solve_main()
            push!(case_results, result)
        catch e
            println("!!! ERROR: $e")
            showerror(stdout, e, catch_backtrace())
            # Record failed case so it appears in the summary
            push!(case_results, (
                case_name  = case_name,
                status     = :failed,
                error_msg  = string(e),
                re_number  = 0.0,
                u_physical = 0.0,
                alpha_deg  = 0.0,
                beta_deg   = 0.0,
                total_cells = 0,
                wall_time  = 0.0,
                mlups      = 0.0,
                steps      = 0,
                start_time = Dates.now(),
                end_time   = Dates.now(),
                # Final instantaneous
                Cd = 0.0, Cl = 0.0, Cs = 0.0,
                Cdp = 0.0, Cdv = 0.0,
                Cmx = 0.0, Cmy = 0.0, Cmz = 0.0,
                # Averaged
                avg_Cd = 0.0, avg_Cl = 0.0, avg_Cs = 0.0,
                avg_Cdp = 0.0, avg_Cdv = 0.0,
                avg_Cmx = 0.0, avg_Cmy = 0.0, avg_Cmz = 0.0,
                n_samples = 0,
                min_Cd = 0.0, max_Cd = 0.0,
                min_Cl = 0.0, max_Cl = 0.0,
                min_Cs = 0.0, max_Cs = 0.0,
                force_divergence_flag = false,
                force_peak_Cd = 0.0,
                force_peak_Cl = 0.0,
                force_peak_Cs = 0.0,
                force_ratio_Cd = 0.0,
                force_ratio_Cl = 0.0,
                force_ratio_Cs = 0.0,
                collision_operator = :unknown,
                ma_physical = 0.0,
                compressibility_correction = false,
                output_dir = ""
            ))
        end
        GC.gc(true)
        if CUDA.functional(); CUDA.reclaim(); end
    end

    batch_end_datetime = Dates.now()
    println("\n" * "="^70 * "\n      ALL CASES COMPLETED\n" * "="^70)

    # â”€â”€ Write multi-case summary â”€â”€
    cases_dir = dirname(cases_file)
    try
        write_cases_summary(cases_dir, case_results, batch_start_datetime, batch_end_datetime)
    catch e
        println("[Warning] Failed to write cases summary: $e")
        showerror(stdout, e, catch_backtrace())
    end
end

run_all_cases()


