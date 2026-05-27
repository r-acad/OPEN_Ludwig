function perform_timestep_v2!(
    level,
    parent_f, parent_rho, parent_vel, parent_ptr,
    parent_f_old, parent_rho_old, parent_vel_old,
    parent_tau::Float32,
    f_out, f_in, vel_out, vel_in,
    f_post_collision, u_curr,
    cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, mirror_y_gpu, mirror_z_gpu,
    domain_nx, domain_ny, domain_nz,
    wall_model_active::Bool, c_wale_val::Float32, nu_sgs_bg::Float32,
    timestep::Int, inlet_turbulence::Float32,
    temporal_weight::Float32, use_temporal_interp::Bool, sponge_blend_dist::Bool;
    # Thermal DDF (Phase 2/4b) — optional keyword arguments
    g_out=nothing, g_in=nothing, g_post_collision_arr=nothing,
    parent_g=nothing, parent_temperature=nothing,
    parent_g_old=nothing, parent_temperature_old=nothing,
    parent_pi_neq=nothing,
    parent_vel_thermal=nothing, parent_vel_old_thermal=nothing,
    parent_kinetic_energy=nothing,
    parent_tau_g::Float32=0.5f0,
    # Pass178 (Tier A item A2 — quadratic temporal interpolation):
    # Older snapshots of parent macros (state at t = -dt_c, one parent step
    # before parent_rho_old). When non-nothing, the AMR halo prolongation
    # uses quadratic Lagrange in time through {older, old, new} at times
    # {-dt_c, 0, +dt_c}. Default nothing → linear blend (backward-compatible).
    parent_rho_older=nothing, parent_vel_older=nothing,
    parent_temperature_older=nothing,
    # Multi-GPU (Strategy C) — block offset and range override
    block_offset::Int32=Int32(0),
    ndrange_blocks::Int=0
)
    backend = get_backend(f_in)
    n_blocks = length(level.active_block_coords)
    if n_blocks == 0; return; end

    is_l1 = (parent_f === nothing)

    if is_l1
        p_f = f_in; p_rho = level.rho; p_vel = level.vel; p_ptr = level.block_pointer
        p_f_old = f_in; p_rho_old = level.rho; p_vel_old = level.vel
        px, py, pz = Int32(1), Int32(1), Int32(1)
    else
        p_f = parent_f; p_rho = parent_rho; p_vel = parent_vel; p_ptr = parent_ptr
        p_f_old = parent_f_old; p_rho_old = parent_rho_old; p_vel_old = parent_vel_old
        px, py, pz = Int32(size(p_ptr, 1)), Int32(size(p_ptr, 2)), Int32(size(p_ptr, 3))
    end
    # Pass180 (Tier A item A2 — quadratic temporal): resolve "older" parent
    # snapshot arrays. When the parent supplies them AND macro_temporal mode
    # is on, the AMR halo interpolation uses quadratic Lagrange in time
    # through {parent_*_older, parent_*_old, parent_*_new}. Defaults to
    # parent_rho_old/vel_old (degrades quadratic to linear) when older not
    # supplied or is_l1.
    if is_l1 || parent_rho_older === nothing
        p_rho_older = p_rho_old
        p_vel_older = p_vel_old
    else
        p_rho_older = parent_rho_older
        p_vel_older = parent_vel_older
    end
    # Pass182: quadratic temporal is now ALWAYS-ON safe via the bounded-
    # overshoot limiter inside interpolate_entropic_mirror_d3q39 (see
    # physics_interpolation.jl ~L765). The pass180 vorticity bleed during ramp
    # came from the negative w_older=-0.125 weight extrapolating against the
    # trend; the per-cell soft clamp limits any quadratic result to
    # [min(old,new) − δ, max(old,new) + δ] where δ = 10% of |old−new|, so any
    # spurious extrapolation collapses back to bounded interpolation. No
    # step-gate needed — the limiter handles ramp transients automatically.
    use_quadratic_temporal_flow =
        (!is_l1 && INTERFACE_MACRO_TEMPORAL_INTERPOLATION &&
         parent_rho_older !== nothing && parent_vel_older !== nothing &&
         length(parent_rho_older) > 1) ? Int32(1) : Int32(0)

    use_macro_temporal_interp_flow =
        (!is_l1 && INTERFACE_MACRO_TEMPORAL_INTERPOLATION &&
         length(p_rho_old) > 1 && length(p_vel_old) > 1) ? Int32(1) : Int32(0)

    scale = 1 << (level.level_id - 1)
    nx_g, ny_g, nz_g = Int32(domain_nx * scale), Int32(domain_ny * scale), Int32(domain_nz * scale)
    # Pass173: was `exp2(-(level.level_id - 1))` which gave 1.0, 0.5, 0.25, 0.125 for
    # L1..L4. That direction is BACKWARDS for acoustic-correct SGS: in LBM with
    # acoustic scaling (dt proportional to dx), ν_phys = ν_lat · dx · cs.  Holding
    # ν_lat constant across levels (i.e. amr_sgs_scale = 1) gives uniform per-cell
    # Nyquist damping and ν_phys that scales with dx (still asymmetric but a
    # factor of 8 vs the previous 64x at L1/L4).  The exp2(-) version gave L1 64x
    # more ν_phys than L4, which over-damps acoustic propagation in coarse levels
    # — the schlieren visibly showed waves dying in L1/L2 while propagating in
    # L3/L4. The stress-coupled c_pi·|Π_neq|/(ρ·cs²) term is NOT multiplied by
    # this factor, so leaving it at 1 doesn't change the productive damping
    # channel for wake K-H Nyquist content; only the static floor backstop is
    # uniform per cell now.
    amr_sgs_scale = Float32(1.0)

    # Phase 2: Read collision parameters from globals
    # For cumulant: these are the actual omega values.
    # For entropic: the _adaptive_omega4 slot encodes the alpha-solver type,
    #               all other cumulant params are unused (zeroed out by the kernel).
    if COLLISION_OPERATOR == :entropic
        omega_bulk_p  = 0.0f0
        omega_3_p     = 0.0f0
        omega_4_p     = 0.0f0
        # Encode entropic solver type: 0=bisection, 1=newton, 2=approximate, 3=taylor
        adaptive_om4  = ENTROPIC_ALPHA_SOLVER == :newton      ? Int32(1) :
                        ENTROPIC_ALPHA_SOLVER == :approximate ? Int32(2) :
                        ENTROPIC_ALPHA_SOLVER == :taylor      ? Int32(3) : Int32(0)
        lambda_p      = ENTROPIC_SIGMA   # Reuse lambda slot for h-damping sigma
        limiter_i     = Int32(0)
    else
        omega_bulk_p  = CUMULANT_OMEGA_BULK
        omega_3_p     = CUMULANT_OMEGA_3
        omega_4_p     = CUMULANT_OMEGA_4
        adaptive_om4  = CUMULANT_ADAPTIVE_OMEGA4 ? Int32(1) : Int32(0)
        lambda_p      = CUMULANT_LAMBDA_PARAM
        # Encode limiter: 0=none, 1=factored, 2=positivity
        limiter_i     = CUMULANT_LIMITER == :factored ? Int32(1) :
                        CUMULANT_LIMITER == :positivity ? Int32(2) : Int32(0)
    end
    # Compressibility correction flag
    comp_corr_i   = COMPRESSIBILITY_CORRECTION ? Int32(1) : Int32(0)

    kernel! = get_collision_kernel(COLLISION_OPERATOR, backend)

    # ── Phase 5: Pre-compute kernel DISABLED ──
    # The D3Q39 collision kernel now computes O(u⁴) polynomial equilibrium
    # INLINE from post-streaming ρ, u (same as D3Q27 kernel). The pre-compute
    # kernel used old ρ, u from the previous timestep which caused catastrophic
    # diagonal stripe artifacts at transonic speeds due to the one-timestep lag
    # between f_stored (current) and f_eq (previous).
    #
    # The pre-compute kernel is retained in kernel_equilibrium_d3q39.jl for
    # future use with shifted lattice (where fixed-point iteration provides
    # more accurate equilibrium than polynomial at stagnation points).

    # ── Phase 5: Pre-compute inlet/outlet boundary equilibrium on CPU ──
    # The inlet/outlet BCs need equilibrium at u_inlet velocity. For D3Q39,
    # always use Newton-Raphson on CPU (13-moment exact, trivially fast for 39 values).
    # With shifted lattice, polynomial can produce negative values; without shift,
    # NR still provides higher accuracy than polynomial at transonic speeds.
    if LATTICE_TYPE == :d3q39
        cx_s, cy_s, cz_s, w_s, _, _ = build_d3q39_static()
        # Compute inlet equilibrium: rho=1, u = (u_inlet, 0, 0), relative to shift
        u_rel_inlet = u_curr - Float32(LATTICE_SHIFT_X)
        uy_rel_inlet = -Float32(LATTICE_SHIFT_Y)
        uz_rel_inlet = -Float32(LATTICE_SHIFT_Z)
        f_eq_inlet_cpu = MVector{39, Float32}(undef)
        calculate_equilibrium_numerical_d3q39!(
            f_eq_inlet_cpu, 1.0f0, u_rel_inlet, uy_rel_inlet, uz_rel_inlet,
            cx_s, cy_s, cz_s, w_s, CS2_PHYSICS, Int32(200),
            DDF_ENABLED ? Float32(DDF_T_INLET) : 1.0f0
        )
        mass_correct_feq39!(f_eq_inlet_cpu, 1.0f0)
        # Ensure positivity
        for k in 1:39
            f_eq_inlet_cpu[k] = max(f_eq_inlet_cpu[k], Float32(1e-10))
        end
        f_eq_inlet_gpu = adapt(backend, Vector{Float32}(f_eq_inlet_cpu))
    else
        # Dummy array (unused for D3Q27)
        f_eq_inlet_gpu = adapt(backend, zeros(Float32, 39))
    end

    parent_temperature_flow = parent_temperature !== nothing ? parent_temperature :
                              ((DDF_ENABLED && has_thermal(level)) ? level.temperature : level.rho)
    parent_temperature_old_flow = parent_temperature_old !== nothing ? parent_temperature_old :
                                  ((DDF_ENABLED && has_thermal(level)) ? level.temperature_old : level.rho)
    parent_pi_neq_flow = parent_pi_neq !== nothing ? parent_pi_neq : level.pi_neq
    use_parent_pi_neq_flow =
        (!is_l1 && has_pi_neq(level) && parent_pi_neq !== nothing && length(parent_pi_neq) > 6) ? Int32(1) : Int32(0)
    interface_entropic_h_scale_flow =
        (!is_l1 && COLLISION_OPERATOR == :entropic && LATTICE_TYPE == :d3q39) ? Float32(INTERFACE_ENTROPIC_H_SCALE) : 0.0f0

    kernel!(
        f_out, f_in, f_post_collision,
        level.rho, vel_out, vel_in,
        level.obstacle, level.sponge, level.wall_dist, level.amr_covered,
        level.neighbor_table,
        level.map_x, level.map_y, level.map_z,
        p_f, p_rho, p_vel, p_ptr,
        p_f_old, p_rho_old, p_vel_old,
        parent_temperature_flow, parent_temperature_old_flow, parent_pi_neq_flow,
        px, py, pz,
        level.tau, parent_tau, c_wale_val, nu_sgs_bg, amr_sgs_scale,
        CS2_PHYSICS, CS4_PHYSICS,
        is_l1 ? Int32(1) : Int32(0),
        GROUND_ANALYSIS ? Int32(1) : Int32(0),
        nx_g, ny_g, nz_g, u_curr,
        Int32(n_blocks), Int32(BLOCK_SIZE),
        cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, mirror_y_gpu, mirror_z_gpu,
        wall_model_active ? Int32(1) : Int32(0),
        Float32(WALL_MODEL_MAX_DISTANCE_CELLS),
        Int32(timestep % 1000000),
        (level.bouzidi_enabled && level.n_boundary_cells > 0) ? Int32(1) : Int32(0),
        inlet_turbulence,
        Float32(temporal_weight),
        use_temporal_interp ? Int32(1) : Int32(0),
        use_macro_temporal_interp_flow,
        use_parent_pi_neq_flow,
        interface_entropic_h_scale_flow,
        sponge_blend_dist ? Int32(1) : Int32(0),
        # Phase 2: new cumulant parameters
        omega_bulk_p,
        omega_3_p,
        omega_4_p,
        adaptive_om4,
        lambda_p,
        limiter_i,
        # Compressibility correction
        comp_corr_i,
        # Phase 4: two-way thermal coupling — temperature feeds back to flow equilibrium
        (DDF_ENABLED && has_thermal(level)) ? level.temperature : level.rho,  # temperature_arr (dummy=rho if no thermal)
        DDF_ENABLED ? Float32(DDF_T_INLET) : 1.0f0,                          # T_inlet
        (DDF_ENABLED && DDF_FEEDBACK_TO_FLOW && LATTICE_TYPE == :d3q39 && has_thermal(level)) ? Int32(1) : Int32(0),  # thermal_coupling flag
        DDF_ENABLED ? Float32(DDF_FEEDBACK_RELAXATION) : 1.0f0,             # feedback_relaxation
        # Phase 4b: Frapolli E_kin output for thermal energy conservation
        (DDF_ENABLED && has_thermal(level)) ? level.kinetic_energy : level.rho,  # kinetic_energy_out (dummy=rho if no thermal)
        (DDF_ENABLED && LATTICE_TYPE == :d3q39) ? Float32(DDF_CV) : 0.0f0,      # Cv_thermal (0.0 = no E_kin output)
        # Phase 5: Pre-computed inlet/outlet equilibrium (D3Q39 shifted lattice)
        f_eq_inlet_gpu,  # 39-element GPU array of inlet equilibrium
        TRANSVERSE_FREESTREAM_BOUNDARY ? Int32(1) : Int32(0),
        Float32(TRANSVERSE_FREESTREAM_BLEND),
        OUTLET_FREESTREAM_BOUNDARY ? Int32(1) : Int32(0),
        Int32(OUTLET_BOUNDARY_MODE),
        Float32(OUTLET_FREESTREAM_BLEND),
        Int32(INLET_DENSITY_MODE),
        # Multi-GPU block offset (0 for single-GPU)
        block_offset,
        # Phase B: variable ν_sgs from Π_neq
        level.pi_neq,
        VARIABLE_NU_SGS ? Int32(1) : Int32(0),
        Float32(VARIABLE_NU_SGS_C_PI),
        Float32(VARIABLE_NU_SGS_FLOOR),
        # Phase B4: adaptive sigma from |Π_neq|
        VARIABLE_SIGMA ? Int32(1) : Int32(0),
        Float32(VARIABLE_SIGMA_MIN),
        Float32(VARIABLE_SIGMA_MAX),
        Float32(VARIABLE_SIGMA_PI_REF),
        # Phase C1: Xu-Sagaut sponge mode
        SPONGE_XU_SAGAUT ? Int32(1) : Int32(0),
        # Tier A-2: Knudsen-adaptive τ (Latt 2020). Applied on top of variable_nu_sgs
        # via max(); when that's off, it is the sole adaptive-τ mechanism.
        KNUDSEN_ADAPTIVE_TAU ? Int32(1) : Int32(0),
        # ── AMR feather-band extra dissipation ──
        # feather_weight is populated at setup on levels with an inactive-block
        # neighbor. FEATHER_DEPTH uses it for optional viscosity; the AMR
        # regularization depth uses it only for mismatch-triggered h cleanup.
        level.feather_weight,
        FEATHER_NU_MAX,
        # Pass185 REVERT: feather gated to refined levels only (level_id > 1),
        # restoring the historical pre-pass183 behavior. The all-levels
        # version caused damping on L1/L2/L3 cells that propagated into
        # visible streaky artifacts in velocity highpass.
        (FEATHER_DEPTH > 0 && FEATHER_NU_MAX > 0.0f0 && level.level_id > 1) ? Int32(1) : Int32(0),
        ((FEATHER_DEPTH > 0 || AMR_REGULARIZATION_DEPTH > 0) && level.level_id > 1) ? Int32(1) : Int32(0),
        # ── Recursive Regularization (RR-LBM, Latt-Chopard 2006 / Coreixas 2017 /
        #    Schukmann 2025) — post-collision Hermite-projection regularization.
        # Gated per-level: applied on level_id >= RR_LBM_MIN_LEVEL when enabled.
        # Only the D3Q39 entropic kernel uses it; other kernels accept-and-ignore.
        (RR_LBM_ENABLED && level.level_id >= RR_LBM_MIN_LEVEL) ? Int32(1) : Int32(0),
        # ── Spectral Vanishing Viscosity (SVV) — Y-Z bi-Laplacian (Tadmor 1989 /
        #    Karamanos-Karniadakis 2000 / Pasquetti 2006).
        # Damps spatial high-wavenumber modes (e.g., (-1)^(y+z) checkerboard)
        # that have nonzero macroscopic moments and escape Hermite projection.
        # Gated per-level: applied on level_id >= SVV_YZ_MIN_LEVEL when enabled.
        # epsilon controls strength: k⁴ scaling means ε=0.002 → 6.4%/step damping
        # at Y-Z Nyquist, 0.14%/step at k=π/4 (well-resolved). Pass 0 to disable.
        (SVV_YZ_ENABLED && level.level_id >= SVV_YZ_MIN_LEVEL) ? SVV_YZ_EPSILON : 0.0f0,
        # ── HRR-hybrid stress reconstruction (Astoul 2020 / Schukmann 2025) ──
        # Blends a fraction (1-σ_HRR) of the projection-based 2nd-order non-eq
        # coefficient with a finite-difference Chapman-Enskog continuum stress.
        # Only the D3Q39 entropic kernel currently implements this; other kernels
        # accept and ignore the parameters via leading-underscore stubs.
        # Pass 261: σ resolved per level — HRR_SIGMA_PER_LEVEL[level_id] when present,
        # otherwise HRR_SIGMA. Lets us add extra stress damping on the finest level
        # only (kills the L3 Nyquist ring without softening L1/L2).
        HRR_HYBRID_ENABLED ? Int32(1) : Int32(0),
        (length(HRR_SIGMA_PER_LEVEL) >= level.level_id) ?
            HRR_SIGMA_PER_LEVEL[level.level_id] : HRR_SIGMA,
        AMR_HALO_FULLCELL_RECOMPOSITION ? Int32(1) : Int32(0),
        Float32(AMR_HALO_FULLCELL_MACRO_ALPHA),
        Float32(AMR_HALO_FULLCELL_POP_ALPHA),
        AMR_PROLONGATION_MONOTONE_VELOCITY ? Int32(1) : Int32(0),
        AMR_HALO_TEMPORAL_MACRO_CLOSURE ? Int32(1) : Int32(0),
        AMR_HALO_EQ_PROJECTION ? Int32(1) : Int32(0),
        AMR_HALO_CONSTRAINED_COMPLETION ? Int32(1) : Int32(0),
        # Pass180: quadratic temporal interpolation at AMR halos
        p_rho_older, p_vel_older, parent_temperature_older,
        use_quadratic_temporal_flow,
        ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, ndrange_blocks > 0 ? ndrange_blocks : n_blocks)
    )

    KernelAbstractions.synchronize(backend)

    if level.bouzidi_enabled && level.n_boundary_cells > 0
        # Note: Bouzidi processes ALL boundary cells even in multi-GPU mode,
        # because boundary cells are indexed by position, not by block partition.
        # The cell_offset=0 default is correct since both GPUs have full arrays.
        apply_bouzidi_correction!(
            f_out, f_post_collision, level.obstacle,
            level.bouzidi_q_map, level.bouzidi_cell_block,
            level.bouzidi_cell_x, level.bouzidi_cell_y, level.bouzidi_cell_z,
            level.n_boundary_cells, level.neighbor_table, BLOCK_SIZE,
            cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, Q_MIN_THRESHOLD, backend;
            ff_fallback_mode = BOUZIDI_FF_FALLBACK_MODE
        )
        KernelAbstractions.synchronize(backend)

        if BOUZIDI_MISSED_LINK_FIX_MODE != Int32(0)
            apply_bouzidi_missed_link_fix!(
                f_out, f_post_collision, level.obstacle,
                level.bouzidi_q_map, level.bouzidi_cell_block,
                level.bouzidi_cell_x, level.bouzidi_cell_y, level.bouzidi_cell_z,
                level.n_boundary_cells, level.neighbor_table, BLOCK_SIZE,
                cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, Q_MIN_THRESHOLD, backend;
                missed_link_fix_mode = BOUZIDI_MISSED_LINK_FIX_MODE,
                missed_link_eq_blend = BOUZIDI_MISSED_LINK_EQ_BLEND,
                missed_link_delta_rel_cap = BOUZIDI_MISSED_LINK_DELTA_REL_CAP,
                missed_link_delta_abs_cap = BOUZIDI_MISSED_LINK_DELTA_ABS_CAP
            )
            KernelAbstractions.synchronize(backend)
        end
    end

    # ── Thermal DDF kernel (Phase 2/4b Frapolli) ──
    if DDF_ENABLED && g_out !== nothing && g_in !== nothing && has_thermal(level)
        # Parent thermal data
        if is_l1
            pg = g_in; pT = level.temperature; pvel_t = level.vel; pke_t = level.kinetic_energy; pptr_t = level.block_pointer
            pg_old = g_in; pT_old = level.temperature; pvel_old_t = level.vel
            pgx, pgy, pgz = Int32(1), Int32(1), Int32(1)
        else
            pg = parent_g; pT = parent_temperature; pvel_t = parent_vel_thermal !== nothing ? parent_vel_thermal : p_vel
            pke_t = parent_kinetic_energy !== nothing ? parent_kinetic_energy : p_rho
            pg_old = parent_g_old; pT_old = parent_temperature_old
            pvel_old_t = parent_vel_old_thermal !== nothing ? parent_vel_old_thermal : p_vel_old
            pptr_t = p_ptr
            pgx, pgy, pgz = px, py, pz
        end

        # Thermal wall BC flag
        wall_bc_adiabatic_i = DDF_WALL_BC == :adiabatic ? Int32(1) : Int32(0)

        # Phase 4b: thermal kernel uses SAME lattice arrays as flow (D3Q39 or D3Q27)
        # No separate D3Q27 thermal arrays needed anymore.
        # Frapolli model parameters
        is_frapolli = (LATTICE_TYPE == :d3q39)
        cs2_thermal = is_frapolli ? Float32(2.0/3.0) : Float32(1.0/3.0)
        use_macro_temporal_interp_thermal =
            (!is_l1 && INTERFACE_MACRO_TEMPORAL_INTERPOLATION &&
             parent_temperature_old !== nothing && parent_vel_old_thermal !== nothing &&
             length(parent_temperature_old) > 1 && length(parent_vel_old_thermal) > 1 &&
             length(p_rho_old) > 1) ? Int32(1) : Int32(0)

        thermal_kernel! = stream_collide_thermal!(backend)
        thermal_kernel!(
            g_out, g_in, g_post_collision_arr !== nothing ? g_post_collision_arr : level.g_post_collision,
            level.temperature, level.rho, vel_out,
            level.obstacle, level.sponge, level.wall_dist,
            level.neighbor_table,
            level.map_x, level.map_y, level.map_z,
            pg, pT, p_rho, pvel_t, pke_t, pptr_t,
            pg_old, pT_old, p_rho_old, pvel_old_t,
            pgx, pgy, pgz,
            level.tau_g,
            parent_tau_g,
            level.tau,
            parent_tau,
            is_l1 ? Int32(1) : Int32(0),
            GROUND_ANALYSIS ? Int32(1) : Int32(0),
            nx_g, ny_g, nz_g, u_curr,
            Float32(DDF_T_INLET),
            Float32(DDF_T_WALL),
            wall_bc_adiabatic_i,
            Int32(n_blocks), Int32(BLOCK_SIZE),
            cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, mirror_y_gpu, mirror_z_gpu,
            (level.bouzidi_enabled && level.n_boundary_cells > 0) ? Int32(1) : Int32(0),
            Float32(temporal_weight),
            use_temporal_interp ? Int32(1) : Int32(0),
            use_macro_temporal_interp_thermal,
            sponge_blend_dist ? Int32(1) : Int32(0),
            # Phase 4b: SGS thermal diffusivity parameters
            c_wale_val,
            nu_sgs_bg,
            amr_sgs_scale,
            Float32(DDF_TURBULENT_PRANDTL),
            # Phase 4b: Frapolli model parameters
            N_DIRS_THERMAL,                                              # n_dirs_thermal
            is_frapolli ? level.kinetic_energy : level.rho,              # kinetic_energy_arr (dummy=rho for D3Q27)
            is_frapolli ? Float32(DDF_CV) : 0.0f0,                      # Cv (0.0 = legacy mode)
            cs2_thermal,                                                  # cs2_thermal
            Float32(LATTICE_SHIFT_X),                                    # shift_x
            Float32(LATTICE_SHIFT_Y),                                    # shift_y
            Float32(LATTICE_SHIFT_Z),                                    # shift_z
            f_eq_inlet_gpu,                                              # numerical D3Q39 freestream equilibrium
            # Multi-GPU block offset (0 for single-GPU)
            block_offset,
            # Phase B4: adaptive sigma_even for thermal kernel (uses same pi_neq field)
            level.pi_neq,
            VARIABLE_SIGMA_THERMAL ? Int32(1) : Int32(0),
            Float32(VARIABLE_SIGMA_TH_MIN),
            Float32(VARIABLE_SIGMA_TH_MAX),
            Float32(VARIABLE_SIGMA_TH_PI_REF),
            # AMR feather-band thermal cleanup mirrors the flow-side frontier
            # damping, but acts on thermal diffusivity and odd heat-flux modes.
            level.feather_weight,
            FEATHER_NU_MAX,
            (FEATHER_DEPTH > 0 && FEATHER_NU_MAX > 0.0f0 && level.level_id > 1) ? Int32(1) : Int32(0),
            ndrange=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, ndrange_blocks > 0 ? ndrange_blocks : n_blocks)
        )
        KernelAbstractions.synchronize(backend)

        # Thermal wall links need the thermal wall condition, not the no-slip
        # momentum interpolation. For adiabatic walls, reflect the outgoing
        # thermal population to enforce zero normal heat flux.
        if level.bouzidi_enabled && level.n_boundary_cells > 0
            if wall_bc_adiabatic_i == Int32(1)
                apply_thermal_adiabatic_bouzidi_correction!(
                    g_out, g_post_collision_arr !== nothing ? g_post_collision_arr : level.g_post_collision,
                    level.bouzidi_q_map, level.bouzidi_cell_block,
                    level.bouzidi_cell_x, level.bouzidi_cell_y, level.bouzidi_cell_z,
                    level.n_boundary_cells, opp_gpu,
                    Q_MIN_THRESHOLD, N_DIRS_THERMAL, backend
                )
            else
                # Pass193: thermal isothermal Bouzidi keeps the legacy fallback
                # (mode=0). The macroscopic-Nyquist injection diagnosed in
                # PASS192_DIAGNOSIS.md is a momentum-side artifact; the
                # thermal-side fallback w_k * Σg would imply a "wall temperature
                # equal to the local fluid bulk temperature" which is not the
                # isothermal wall semantics. Revisit only if pass193 confirms
                # the flow-side fix works and an A/B isolates a thermal-side
                # residual.
                apply_bouzidi_correction!(
                    g_out, g_post_collision_arr !== nothing ? g_post_collision_arr : level.g_post_collision,
                    level.obstacle,
                    level.bouzidi_q_map, level.bouzidi_cell_block,
                    level.bouzidi_cell_x, level.bouzidi_cell_y, level.bouzidi_cell_z,
                    level.n_boundary_cells, level.neighbor_table, BLOCK_SIZE,
                    cx_gpu, cy_gpu, cz_gpu, w_gpu, opp_gpu, Q_MIN_THRESHOLD, backend;
                    ff_fallback_mode = Int32(0)
                )
            end
            KernelAbstractions.synchronize(backend)
        end

        # Thermal population regularization is applied inside stream_collide_thermal!:
        # even modes use the partial-mirror sigma path, and odd heat-flux modes get
        # a small AMR-aware cleanup in refinement-frontier/wall bands. The old full
        # post-kernel g regularizer remains disabled because it overwrote useful
        # thermal non-equilibrium everywhere.
    end
end

"""
Build GPU-resident lattice arrays for D3Q27 (default).
"""
function build_lattice_arrays_gpu_d3q27(backend)
    cx, cy, cz, w = Int32[], Int32[], Int32[], Float32[]

    for dz in -1:1, dy in -1:1, dx in -1:1
        push!(cx, Int32(dx)); push!(cy, Int32(dy)); push!(cz, Int32(dz))
        d2 = dx^2 + dy^2 + dz^2
        push!(w, d2==0 ? 8f0/27f0 : d2==1 ? 2f0/27f0 : d2==2 ? 1f0/54f0 : 1f0/216f0)
    end

    opp, mirror_y, mirror_z = zeros(Int32, 27), zeros(Int32, 27), zeros(Int32, 27)
    for i in 1:27, j in 1:27
        if cx[j]==-cx[i] && cy[j]==-cy[i] && cz[j]==-cz[i]; opp[i] = Int32(j); end
        if cx[j]==cx[i] && cy[j]==-cy[i] && cz[j]==cz[i]; mirror_y[i] = Int32(j); end
        if cx[j]==cx[i] && cy[j]==cy[i] && cz[j]==-cz[i]; mirror_z[i] = Int32(j); end
    end

    return (adapt(backend, cx), adapt(backend, cy), adapt(backend, cz), adapt(backend, w),
            adapt(backend, opp), adapt(backend, mirror_y), adapt(backend, mirror_z))
end

"""
Build GPU-resident lattice arrays for D3Q39 Variant B (Frapolli/Karlin).
Uses the static lattice data from lattice.jl.
Applies Galilean shift from LATTICE_SHIFT_X/Y/Z globals (Phase 3.2).
Weights, OPP, and mirror mappings are index-based and invariant under the shift.
"""
function build_lattice_arrays_gpu_d3q39(backend)
    # Build from the static D3Q39 definition
    cx_s, cy_s, cz_s, w_s, opp_s, my_s = build_d3q39_static()

    n = 39
    # Apply Galilean shift to velocities (weights, OPP, mirror_y are invariant)
    cx  = Vector{Int32}(cx_s) .+ LATTICE_SHIFT_X
    cy  = Vector{Int32}(cy_s) .+ LATTICE_SHIFT_Y
    cz  = Vector{Int32}(cz_s) .+ LATTICE_SHIFT_Z
    w   = Vector{Float32}(w_s)
    opp = Vector{Int32}(opp_s)
    mirror_y = Vector{Int32}(my_s)

    # Build mirror_z mapping on UNSHIFTED velocities (index-based, shift-invariant)
    mirror_z = zeros(Int32, n)
    for i in 1:n, j in 1:n
        if cx_s[j]==cx_s[i] && cy_s[j]==cy_s[i] && cz_s[j]==-cz_s[i]
            mirror_z[i] = Int32(j)
        end
    end

    return (adapt(backend, cx), adapt(backend, cy), adapt(backend, cz), adapt(backend, w),
            adapt(backend, opp), adapt(backend, mirror_y), adapt(backend, mirror_z))
end

"""
Dispatch: build correct GPU lattice arrays based on LATTICE_TYPE.
"""
function build_lattice_arrays_gpu(backend)
    if LATTICE_TYPE == :d3q39
        return build_lattice_arrays_gpu_d3q39(backend)
    else
        return build_lattice_arrays_gpu_d3q27(backend)
    end
end
