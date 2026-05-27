# CLAUDE.md — LUDWIG v1.10 LBM Solver

## Project Overview

LUDWIG is a high-performance 3D Lattice Boltzmann Method (LBM) solver for aerodynamic simulations, written in Julia 1.12.4. It supports D3Q27 (standard) and D3Q39 (multi-speed, supersonic) lattice models with multi-level adaptive mesh refinement, GPU acceleration (CUDA), and Bouzidi Immersed Boundary Method for complex geometries.

**Domain:** Computational Fluid Dynamics (CFD) — aerodynamic force computation (Cd, Cl, Cs), Wall-Modeled LES, turbulence modeling.

## Directory Structure

```
src/                        Main source code
  main.jl                   Entry point — orchestrates full simulation
  dependencies.jl           Module includes and constants
  collision/                LBM collision operators (BGK, cumulant, entropic KBC), D3Q27 lattice, WALE turbulence
  geometry/                 STL mesh loading, Bouzidi IBM, multi-level domain generation
  forces/                   Aerodynamic force/moment computation and export
  io/                       Config parsing (YAML), VTK export, diagnostics
  solver/                   High-level solver control, physics scaling
  PREPOST/                  HTML visualization dashboards
  Project.toml              Julia package manifest
  Manifest.toml             Locked dependency versions
CASES/                      Test case definitions (ball1m, cube1m, Stanford_bunny, Wing_0_deg, Bucker)
  <case>/config.yaml        Per-case configuration
  <case>/<geometry>.stl     Mesh geometry file
  <case>/RESULTS/           Output directory
config.yaml                 Global default configuration
cases_to_run.yaml           Execution queue (which cases to run)
```

## Build & Run

**First-time setup (install packages):**
```bash
julia src/00_First_time_install_packages.jl
```

**Run simulations:**
```bash
julia --project=src src/main.jl
```
This reads `cases_to_run.yaml` for active cases and runs them sequentially. Results go to `CASES/<case>/RESULTS/`.

**GPU:** Auto-detects CUDA. Falls back to CPU if unavailable.

## Key Dependencies

- `CUDA` — GPU acceleration
- `KernelAbstractions` — backend-agnostic GPU kernels
- `StaticArrays` — fixed-size arrays (SVector)
- `WriteVTK` — ParaView VTK export
- `Adapt` — CPU/GPU data transfer
- `YAML` — configuration parsing
- `Atomix` — atomic operations for concurrent kernels

## Architecture & Conventions

- **Block-structured grids:** Fixed 8×8×8 cell blocks. Active blocks stored as coordinates for sparsity.
- **Multi-level recursion:** Hierarchical grid levels (coarse to fine) with `recursive_step!()` / `recursive_step_temporal!()`.
- **Collision operators:** Cumulant D3Q27 with adaptive ω₄ and factored limiter (default), Entropic KBC with mirror decomposition and H-theorem stabilization, Regularized BGK with WALE subgrid model (legacy).
- **Boundary conditions:** Bouzidi IBM with Q-maps, wall model for high-Re flows, sponge viscosity at domain boundaries.
- **Double-buffering:** `f` and `f_temp` arrays to avoid data races during streaming.

### Naming Conventions

- `snake_case` for functions, `UPPERCASE` for global constants
- `!` suffix for in-place/mutating functions (e.g., `perform_timestep_v2!`)
- `_gpu` suffix for GPU-specific operations
- Configuration loaded via `safe_get()` with fallback defaults

### Execution Flow

```
load_case_configuration() → setup_multilevel_domain() [load STL → subdivide → rotate(alpha,beta)] → adapt(backend, grids)
→ loop: execute_timestep_batch!() → diagnostics/VTK export → cleanup
```

## Configuration

YAML-based. Global defaults in `config.yaml`, per-case overrides in `CASES/<case>/config.yaml`.

Key sections: `basic` (STL, mesh resolution, fluid properties, alpha/beta rotation angles), `advanced.numerics` (collision operator, turbulence), `advanced.refinement` (block size, wake zone), `advanced.forces` (aerodynamic computation), `advanced.gpu` (async depth, streams).

### Model Rotation (alpha/beta)

- `basic.alpha` — rotation angle in degrees around the Y axis (angle of attack). Applied first.
- `basic.beta` — rotation angle in degrees around the Z axis (sideslip). Applied after alpha. Automatically forced to 0 when `symmetric_analysis=true`.
- Rotation is applied to the STL mesh (after subdivision) about the mesh centroid before domain generation. The CFD simulation runs on the rotated geometry.
- VTK exports (surface stress, net force VTK) use the rotated mesh coordinates.
- CSV force exports (`net_forces_*.csv`) use the **unrotated** (subdivided-but-not-rotated) mesh centroids in the original STL coordinate system. Force vectors are also inverse-rotated back to the STL frame so that positions and forces are consistent.

### Performance-Optimized Defaults (v1.10)

The solver defaults are tuned for the cumulant collision operator, which provides superior stability and allows removal of legacy conservative measures:

| Parameter | Old Default | New Default | Rationale |
|-----------|------------|------------|-----------|
| `collision_operator` | `regularized_bgk` | `cumulant` | Multi-relaxation stability allows aggressive settings |
| `u_lattice` | `0.05` | `0.08` | Ma ~0.14 (~2% compressibility error), ~37% fewer timesteps |
| `nu_sgs_background` | `0.0005` | `0.0` | Cumulant + adaptive ω₄ + limiter provides intrinsic stability |
| `tau_min` | `0.505` | `0.501` | Tighter margin safe with cumulant's independent moment relaxation |
| `tau_safety_factor` | `1.1` | `1.0` | No multiplicative safety needed |
| `sponge_blend_distributions` | `true` | `false` | Macroscopic blending sufficient; distribution blending is redundant dissipation |
| `ramp_steps` | `4000` | `1500` | Cumulant handles impulsive starts better than BGK |
| `gpu_async_depth` | `3` | `8` | Reduced kernel launch overhead |
| `adaptive_omega_4` | `false` | `true` | Geier 2017 automatic stabilization of 4th-order cumulants |
| `limiter` | `none` | `factored` | Cauchy-Schwarz realizability on 2nd-order cumulants |
| Outlet sponge minimum | `15%` | `8%` | Thinner sponge = more useful domain for physics |

**Key insight:** The legacy BGK operator required background SGS viscosity (`nu_sgs_background`) and thick sponges to prevent instability near τ → 0.5. The cumulant operator achieves stability through independent relaxation of higher-order moments, adaptive ω₄ coupling, and realizability limiters — making these artificial dissipation mechanisms unnecessary.

### Entropic KBC Collision Operator

The solver includes an entropic multi-relaxation-time collision operator based on the KBC model (Karlin, Bösch, Chikatamarla, Phys. Rev. E 90, 2014). Select via `collision_operator: entropic`.

**How it works:** The non-equilibrium part Δf = f - f_eq is decomposed using mirror symmetry into a stress component (s) and a higher-order component (h):
- `s_k = ½(Δf_k + Δf_k̄)` — mirror-symmetric (determines viscosity)
- `h_k = ½(Δf_k − Δf_k̄)` — mirror-antisymmetric (higher-order moments)

The collision step is: `f* = f_eq + (1-2β)·s + (1-2βα)·h`

The stress part (s) relaxes at rate `2β = ω` (standard BGK rate from viscosity), ensuring correct hydrodynamics. The higher-order part (h) relaxes at rate `2βα` where α is determined by the discrete H-theorem: `H(f*) ≤ H(f_pre)` with `H = Σ f_k ln(f_k/w_k)`.

**Advantages over cumulant:**
- Unconditional nonlinear stability via H-theorem (no limiters needed)
- No artificial dissipation mechanisms (no background SGS viscosity, no limiters)
- Better suited for under-resolved turbulence and higher Mach numbers
- Foundation for supersonic extension via D3Q39 multi-speed lattice (see below)

**Trade-offs:**
- ~1.5× compute cost per timestep (α solver overhead)
- Three α solver options to tune cost vs. accuracy:

| Solver | Iterations | GPU-safe | Cost | Use case |
|--------|-----------|----------|------|----------|
| `bisection` | 10 (fixed) | Yes (no divergence) | Medium | Default, production GPU runs |
| `newton` | ~5 (variable) | Moderate | Medium | CPU or when fast convergence needed |
| `approximate` | 0 | Yes | Low | VRAM-constrained, quick prototyping |

**No additional memory:** The entropic operator uses the same `f`, `f_temp`, `f_post_collision` arrays as cumulant/BGK. No extra arrays needed.

**Configuration:**
```yaml
advanced:
  numerics:
    collision_operator: entropic
  entropic:
    alpha_solver: bisection     # bisection | newton | approximate
    alpha_max_iter: 10          # Max iterations (bisection/newton)
    alpha_tolerance: 1.0e-5     # Convergence tolerance (newton only)
```

**Multi-level interpolation:** The entropic operator uses a specialized coarse-to-fine interpolation (`interpolate_entropic_mirror`) that reads both direction k and its opposite k̄ from the parent grid, decomposes f_neq into mirror-symmetric (stress, s) and antisymmetric (higher-order, h) components, then rescales only s by τ_fine/τ_coarse. The h component is discarded because it relaxes at rate 2βα (cell-dependent, unknown at the interface) — incorrect rescaling of h produces checkerboard artifacts. The fine level's H-theorem solver reconstructs h in one collision step.

A VRAM-constrained fallback exists: `interpolate_with_rescaling(..., entropic_mode=Int32(1))` uses equilibrium-only interpolation (scale=0), zeroing both s and h. Slightly more dissipative but requires no extra memory reads.

**Files:**
- `src/collision/kernel_entropic.jl` — KBC stream-collide kernel with mirror decomposition and α solvers
- `src/collision/physics_interpolation.jl` — `interpolate_entropic_mirror()` paired-direction interpolation
- `src/collision/physics_kernels.jl` — `:entropic` dispatch entry
- `src/io/config_loader.jl` — `ENTROPIC_ALPHA_SOLVER`, `ENTROPIC_ALPHA_MAX_ITER`, `ENTROPIC_ALPHA_TOLERANCE`
- `src/collision/timestep.jl` — Solver type encoding via parameter slot

### D3Q39 Multi-Speed Lattice

The solver supports the D3Q39 Variant B lattice (Frapolli, Chikatamarla, Karlin, Phys. Rev. E 2015) for supersonic flows up to Ma ~2.0. Select via `advanced.numerics.lattice: "d3q39"`. **Requires** `collision_operator: entropic`.

**Lattice specification:** 39 velocities in 6 shells with cs² = 2/3:

| Shell | Velocities | Count | Weight |
|-------|-----------|-------|--------|
| 0 | (0,0,0) | 1 | 1/12 |
| 1 | (±1,0,0) perms | 6 | 1/12 |
| 2 | (±1,±1,±1) | 8 | 1/27 |
| 3 | (±2,0,0) perms | 6 | 2/135 |
| 4 | (±2,±2,0) perms | 12 | 1/432 |
| 5 | (±3,0,0) perms | 6 | 1/1620 |

**Numerical equilibrium:** Instead of the polynomial O(u²) or O(u⁴) equilibrium used by D3Q27, the D3Q39 kernel computes the entropic equilibrium via a 13-moment Newton-Raphson solver:

- **Form:** `f_eq_i = ρ · w_i · exp(Σ λ_M · a_M(c_i))` where `a_M` are 13 Hermite basis functions
- **13 constraints:** mass (1), momentum (3), stress tensor (6), energy flux (3)
- **Stack-allocated:** Uses `MVector{13}` / `MMatrix{13,13}` — no heap allocation, GPU-compatible
- **Convergence:** ~3-5 iterations from polynomial initial guess; fallback to polynomial if diverges
- **13×13 solve:** Gaussian elimination with partial pivoting, inline

**Advantages over D3Q27:**
- Higher speed of sound (cs² = 2/3) reduces Ma_lattice for the same physical Mach
- Multi-speed shells resolve higher-order velocity moments without polynomial truncation
- Numerical equilibrium matches Maxwell-Boltzmann to 13 moments (vs 4th-order polynomial)
- Stable supersonic simulations up to Ma ~2.0 without density oscillations
- No compressibility correction or thermal DDF needed — the lattice intrinsically captures compressible physics

**Trade-offs:**
- 1.44× VRAM for flow distributions (39/27), thermal DDF stays D3Q27
- ~1.3× compute per timestep (Newton solver + 39-direction loops)
- Only compatible with entropic operator (cumulant Chimera requires 3×3×3 D3Q27 structure)

**Streaming:** Max |c| = 3 fits within BLOCK_SIZE = 8. The pull-scheme reads source cells up to 3 positions away, but this still maps to at most 1 block hop in the neighbor table (since 3 < 8).

**Compressible mode (Phase 3):** For true supersonic simulations, enable `compressible_mode: true`. This auto-computes `u_lattice = Ma_physical × cs_lattice` so that the lattice Mach number equals the physical Mach number. At Ma=1.5, this gives `u_lattice ≈ 1.225` — the lattice flow is genuinely supersonic with real shock waves. The unshifted D3Q39 with numerical equilibrium is stable up to Ma ≈ 1.6 (Latt, Coreixas et al., Phil Trans R Soc A, 2020).

**Key insight:** Streaming uses discrete lattice velocities `c_i` (max |c|=3), not the flow velocity. Whether `u_lattice=0.2` or `1.22`, streaming reads the same cells. The code supports `u_lattice > 1` without structural changes.

**Configuration:**
```yaml
advanced:
  numerics:
    lattice: "d3q39"              # Default: "d3q27"
    collision_operator: entropic  # REQUIRED for D3Q39
    compressible_mode: true       # Ma_lattice = Ma_physical (supersonic)
    compressibility_correction: false  # Not needed with D3Q39
  entropic:
    alpha_solver: bisection
    alpha_max_iter: 10
basic:
  fluid:
    speed_of_sound: 343.0         # Physical speed of sound [m/s]
```

When `compressible_mode: true`, `u_lattice` is auto-computed and any manual `u_lattice` setting is overridden. Requires D3Q39 + entropic. Max Ma ≈ 1.6 without shifted lattice.

**Shifted lattice (Phase 3.2):** For Ma > 1.6, enable `shifted_lattice.auto: true` to apply a Galilean transform to the D3Q39 velocity set. This shifts all discrete velocities by an integer vector `U = (Ux, 0, 0)` where `Ux = round(u_lattice)`, centering the equilibrium accuracy around the freestream velocity. The key theorem (Frapolli/Chikatamarla/Karlin, PRL 2016) is that **weights, OPP mapping, mirror decomposition, entropy, and alpha solver are ALL unchanged** — only `C_X, C_Y, C_Z` get shifted. Streaming remains exact (integer velocities). With `BLOCK_SIZE=8`, shifts up to `U=4` (max |c'|=7) are supported.

| Shift | Max Ma (approx.) | Max |c'| |
|-------|-----------------|----------|
| U=0 (unshifted) | ~1.6 | 3 |
| U=1 | ~2.5 | 4 |
| U=2 | ~4.0 | 5 |

```yaml
advanced:
  numerics:
    lattice: "d3q39"
    collision_operator: entropic
    compressible_mode: true
    shifted_lattice:
      auto: true              # Auto-compute U_x = round(u_lattice)
      # Manual override (integers):
      # shift_x: 2
      # shift_y: 0
      # shift_z: 0
```

**Files:**
- `src/collision/lattice.jl` — `build_d3q39_static()`, `initialize_lattice!()` with Galilean shift
- `src/collision/physics_utils.jl` — `calculate_equilibrium_numerical_d3q39!()` (13-moment Newton-Raphson)
- `src/collision/kernel_entropic_d3q39.jl` — D3Q39 KBC stream-collide kernel (O(u⁴) polynomial eq)
- `src/collision/physics_interpolation.jl` — `interpolate_entropic_mirror_d3q39()` paired-direction interpolation
- `src/collision/physics_kernels.jl` — Auto-selects D3Q39 kernel when `LATTICE_TYPE == :d3q39`
- `src/collision/timestep.jl` — `build_lattice_arrays_gpu_d3q39()` GPU array builder with shift
- `src/io/config_loader.jl` — `LATTICE_TYPE`, `N_DIRS`, `NUMERICAL_EQUILIBRIUM`, `COMPRESSIBLE_MODE`, `SPEED_OF_SOUND_PHYSICAL`, `LATTICE_SHIFT_X/Y/Z`, `LATTICE_SHIFT_AUTO` globals

### Compressibility Correction

The solver includes an optional compressibility correction (`advanced.numerics.compressibility_correction: true`) that extends the valid Mach number range from ~0.3 to ~0.6–0.9 without any additional memory or distribution functions.

**How it works:** The standard LBM equilibrium is a 2nd-order Taylor expansion of the Maxwell-Boltzmann distribution, truncated at O(u²). On the D3Q27 lattice (27 discrete velocities), the equilibrium can exactly represent up to 4th-order velocity terms in the Hermite expansion. The correction adds these 3rd and 4th-order terms:

- **Standard (O(u²)):** `f_eq = ρ·w·(1 + c·u/cs² + (c·u)²/(2cs⁴) − u²/(2cs²))`
- **Corrected (O(u⁴)):** adds `+ 4.5·(c·u)³ − 4.5·(c·u)·u² + 3.375·(c·u)⁴ − 6.75·(c·u)²·u² + 1.125·u⁴`

The corrected equilibrium is applied consistently to:
- Inlet and outlet boundary conditions
- Sponge zone distribution blending
- Positivity limiter (post-collision enforcement)
- Coarse-to-fine interpolation (f_eq + f_neq decomposition)
- Regularized BGK collision (f_neq computation)

The cumulant relaxation targets (2nd-order: cs²·δ_αβ, 3rd-order: 0, 4th-order cumulants: 0) remain unchanged because central moment equilibria of the Maxwell-Boltzmann distribution are velocity-independent.

**Configuration:** `advanced.numerics.compressibility_correction: true/false` (default: `false`). This is a **master switch** that controls both Phase 1 (O(u⁴) equilibrium) and Phase 2 (thermal DDF). When `false`, no DDF arrays are allocated, saving ~50% VRAM. Leave disabled for low-Mach flows to avoid unnecessary computation and memory usage.

**Files modified (Phase 1):**
- `src/collision/physics_utils.jl` — `calculate_equilibrium_compressible()`, `calculate_equilibrium_auto()` dispatch
- `src/collision/kernel_cumulant.jl` — `compressible_corr::Int32` parameter, updated BCs/sponge/limiter
- `src/collision/kernel_regularized_bgk.jl` — same updates for BGK operator
- `src/collision/physics_interpolation.jl` — corrected equilibrium in coarse→fine rescaling
- `src/collision/timestep.jl` — passes `COMPRESSIBILITY_CORRECTION` flag to kernels
- `src/io/config_loader.jl` — `COMPRESSIBILITY_CORRECTION` global, `DDF_ENABLED` automatically derived

### Double Distribution Function (DDF) — Thermal Field

The DDF is **automatically enabled** when `compressibility_correction: true` (and also when `compressible_mode: true`, which forces the correction on). There is no separate switch — these parameters control both the O(u⁴) equilibrium and the thermal energy transport. When you need higher-order equilibrium terms, you also need the energy equation for proper density-temperature coupling.

The DDF adds a second set of distributions (`g`) that evolve alongside the flow distributions (`f`). **The model used depends on the lattice**, and the kernel picks one at runtime via `is_frapolli = (LATTICE_TYPE == :d3q39)` ([src/collision/timestep.jl:297](src/collision/timestep.jl#L297)):

**Legacy advection-diffusion model (D3Q27 path, `is_frapolli == false`).** The thermal distributions evolve a passive scalar temperature field:
- **Thermal equilibrium:** `g_eq_k = w_k * T * (1 + 3*(c_k · u))`
- **Relaxation:** `tau_g = 0.5 + 3*κ` where `κ = ν/Pr`
- **Recovered PDE:** `dT/dt + u·∇T = κ ∇²T` (advection-diffusion for T)
- T is read back as `T = Σ g`.

Pressure-work `−p·∇·u` and viscous heating do not appear; this model is sufficient for low-Ma transonic but produces measurable Rankine-Hugoniot error across strong shocks.

**Frapolli two-population energy model (D3Q39 path, `is_frapolli == true`, the production configuration of the ONERA M6 case).** The thermal distributions carry the *non-kinetic* portion of total energy, with f and g coupled through the EOS:
- **Thermal equilibrium:** `g_eq_k = (C_v − D·cs²/2) · T · f_eq_k`, where `f_eq_k` is the 13-moment numerical equilibrium from [physics_utils.jl:174](src/collision/physics_utils.jl#L174). For D3Q39, `cs² = 2/3` and the coefficient is `2.5 − 1.0 = 1.5`.
- **Temperature recovery (closure):** `T = (E_kin − ρ|u|² + 2·Σg) / (2·ρ·C_v)`, where `E_kin = Σ f_k·|c_k|²` is computed in the flow kernel and stored in `level.kinetic_energy`.
- **f ↔ g coupling:** the flow kernel passes `T_local` into `solve_13mom_lambdas_d3q39(rho, ux, uy, uz, ..., T_local, ...)` at [kernel_entropic_d3q39.jl:1063](src/collision/kernel_entropic_d3q39.jl#L1063), so the flow equilibrium tracks the local temperature.
- **Recovered PDE:** the full compressible energy equation. Pressure-work `−p·∇·u`, viscous heating `τ_ij ∂_j u_i`, and shock heating emerge automatically from kinetic theory — no explicit source terms are needed. See header docstring of [src/collision/kernel_thermal.jl](src/collision/kernel_thermal.jl) for the moment derivation.

This Frapolli/Karlin two-population path (Frapolli, Chikatamarla, Karlin, Phys. Rev. E 2015–2020) is what makes the solver structurally compressible up to Ma ~2. A separate roadmap in [docs/2026-05-16_compressible_sota_plan.md](docs/2026-05-16_compressible_sota_plan.md) covers the validation work (Sod, Riemann, isentropic vortex), NSCBC outflow, and compressible wall model that close the remaining gaps to SOTA.

The thermal kernel runs immediately after the flow kernel on each level, reusing the computed density, velocity, and kinetic energy. The `g` distributions follow the same ping-pong double-buffering pattern as `f`, and the same multi-level recursive stepping with temporal interpolation.

**Wall boundary conditions:**
- `adiabatic` — Bounce-back of `g` distributions (zero heat flux, default)
- `isothermal` — Anti-bounce-back to impose `T_wall` at solid surfaces

**Memory impact:** ~220 extra bytes/cell (roughly doubles the flow-only ~220 bytes/cell).

**Configuration:** Thermal parameters are only read when `compressibility_correction: true`.
```yaml
advanced:
  numerics:
    compressibility_correction: true   # Master switch for Phase 1 + Phase 2
  thermal:
    prandtl: 0.71        # Air Prandtl number (κ = ν/Pr)
    t_inlet: 1.0         # Inlet temperature (lattice units)
    t_wall: 1.0          # Wall temperature (isothermal BC)
    t_initial: 1.0       # Initial temperature field
    wall_bc: "adiabatic" # "adiabatic" or "isothermal"
```

**Files (Phase 2 + Phase 4b Frapolli):**
- `src/collision/kernel_thermal.jl` — thermal stream-collide kernel; selects legacy BGK vs Frapolli energy form by `is_frapolli`
- `src/collision/physics_utils.jl` — `calculate_thermal_equilibrium()` (legacy form); `compute_target_moments_d3q39(..., T, ...)` and `solve_13mom_lambdas_d3q39(...)` (Frapolli form)
- `src/collision/physics_interpolation.jl` — `interpolate_thermal_with_rescaling()` (legacy); `frapolli_thermal_targets()` and `interpolate_entropic_mirror_d3q39()` (Frapolli)
- `src/geometry/blocks.jl` — extended `BlockLevel` struct with `g`, `g_temp`, `g_old`, `g_post_collision`, `temperature`, `temperature_old`, `temperature_older`, `kinetic_energy`, `tau_g`
- `src/solver/solver_control.jl` — `g` ping-pong and thermal parent data passing
- `src/collision/timestep.jl` — thermal kernel launch after flow kernel; runtime gate `is_frapolli = (LATTICE_TYPE == :d3q39)`
- `src/solver/physics_scaling.jl` — `tau_g` computation from Prandtl number
- `src/io/config_loader.jl` — `DDF_ENABLED` (derived from `COMPRESSIBILITY_CORRECTION || COMPRESSIBLE_MODE`), `DDF_PRANDTL`, `DDF_T_INLET`, `DDF_T_WALL`, `DDF_T_INITIAL`, `DDF_WALL_BC`, `DDF_CV`, `DDF_GAMMA`

### Pass-168 Stability Default

Evidence from pass 168 established that high-Mach D3Q39 cases at modest surface resolution need the local stress-viscosity SGS path rather than a fixed background viscosity. Unless explicitly overridden in the case config, `load_case_configuration` now enables `advanced.numerics.variable_nu_sgs.enabled` automatically when:

- `advanced.numerics.lattice == "d3q39"`
- `Ma_physical >= 0.6`
- `basic.surface_resolution <= 256`

This is a default-selection rule only. An explicit `variable_nu_sgs.enabled: false` in a case file is respected.

### Conservative ρE restriction across AMR (SOTA P1)

Implemented 2026-05-27. Closes the last conservation gap in the AMR fine→coarse coupling. The legacy 2-pass moment correction conserved mass + 3·momentum but **not** kinetic energy across L→L−1 transfer. New `apply_5momentum_correction_d3q39!` in [src/collision/physics_utils.jl](src/collision/physics_utils.jl) extends this to a 5-moment closed-form solution that exploits D3Q39 lattice isotropy:

```
a₀ = Δρ
a_α = 1.5 · Δj_α  for α ∈ {x, y, z}
a₄ = 0.375 · (ΔE_kin − 2·Δρ)
δf[k] = w_k · (a₀ + a_α · c_{k,α} + a₄ · (|c_k|² − 2))
```

No matrix solve required. By construction the correction is moment-orthogonal to the traceless stress, so shear is preserved; the bulk-pressure (trace) component IS coupled to the energy correction (unavoidable — pressure and energy share the trace mode in 3D Hermite).

**Configuration** (requires `restriction_conservative_feq: true` and Frapolli thermal/DDF enabled — the parent kinetic-energy target uses the `kinetic_energy` field tracked alongside Frapolli's g equation):

```yaml
advanced:
  refinement:
    restriction_conservative_feq: true
    restriction_conservative_rhoe: true
```

**Validation pending:** marker-only periodic-box energy-drift test + Spiegel isentropic vortex crossing AMR interface (SOTA roadmap P1 phase 5/6).

**Files:** [src/collision/physics_utils.jl](src/collision/physics_utils.jl) (`apply_5momentum_correction_d3q39!`); [src/collision/amr_coupling.jl](src/collision/amr_coupling.jl) (call site, kernel parameter, launch arg); [src/io/config_loader.jl](src/io/config_loader.jl) (`AMR_RESTRICTION_CONSERVATIVE_RHOE` global + CFG reader).

### Spectral Vanishing Viscosity (SVV) — Y-Z bi-Laplacian (D3Q39)

Implemented 2026-05-27. Damps spatial high-wavenumber modes that have **nonzero macroscopic moments** and therefore escape Hermite projection / RR-LBM. Per Tadmor 1989, Karamanos & Karniadakis 2000 JCP 163, 22, Pasquetti 2006 J. Sci. Comput. 27.

The discrete bi-Laplacian (5-point per axis): `∂⁴f/∂y⁴ ≈ f(y−2) − 4·f(y−1) + 6·f(y) − 4·f(y+1) + f(y+2)`. The k-eigenvalue is `4·(cos(k)−1)²` — k⁴ scaling means **47× selectivity** between Nyquist (k=π) and 4-cell wavelength (k=π/4).

Applied as a post-collision step inline in the entropic kernel. After the SVV update, a 4-moment correction (Lagrava 2012 §3.5 style) is applied to restore **exact local mass and momentum** per cell. Higher moments (stress, heat-flux) retain the SVV damping by design.

X-axis (streamwise) is intentionally NOT touched — only the transverse Y-Z plane is filtered. The X direction is dominated by physical convection at u_lat ≈ 0.685; transverse Nyquist modes are the under-resolved K-H content where the LBM marginal stability lives.

```yaml
advanced:
  numerics:
    svv_yz:
      enabled: true
      epsilon: 0.002      # 6.4 %/step kill at Y-Z Nyquist, 0.14 %/step at k=π/4
      min_level: 4
```

**Files:** [src/collision/kernel_svv_yz_d3q39.jl](src/collision/kernel_svv_yz_d3q39.jl) (`apply_svv_yz_d3q39_inline!` + `get_pop_neighbor_yz` helper); wired into [kernel_entropic_d3q39.jl](src/collision/kernel_entropic_d3q39.jl) post-RR-LBM; stub `_svv_yz_epsilon::Float32` in the three other collision kernels for uniform signature.

### Calibrated velocity high-pass diagnostic

The existing `slice_velocity_highpass_*.png` diagnostic uses `asinh(strength=24)` amplification, which can mislead by making sub-physical-amplitude content (~1e-6 of U_inlet) look prominent. Added 2026-05-27 a calibrated companion **`slice_velocity_highpass_calibrated_*.png`** that uses **linear absolute-amplitude scaling** with a physically-meaningful color ceiling (`max(0.5 % of U_inlet, observed max)`). Both renderings are produced automatically. The calibrated one is the primary "is there a real flow feature here" check; the asinh one is the secondary "where does the lattice have any cell-by-cell variation" diagnostic.

**File:** [src/io/io_slice.jl](src/io/io_slice.jl) (`:velocity_highpass_calibrated` field in the rendering dispatch, added to `:all` export list).

### Recursive Regularization (RR-LBM)

Pure Hermite-projection regularization for D3Q39, added 2026-05-27 in response to the `(-1)^(y+z)` checkerboard eigenmode observed in case wakes that escaped every per-direction stabilizer (variable σ, variable ν_sgs, τ_min, Knudsen-τ, HRR-FD-blend). See [SOTA_ROADMAP.md](SOTA_ROADMAP.md) Active Workstream P5 for execution status.

**How it works.** After the existing entropic collision step, the post-collision populations are projected onto the order-3 Hermite subspace (mass + momentum + 6-component stress + 10-component heat-flux) and reconstructed. The D3Q39 lattice has 39 degrees of freedom; the order-3 Hermite physical subspace has 1 + 3 + 6 + 10 = 20 dimensions. The remaining 19-dimensional complement (which includes the `(-1)^(y+z)` ghost mode and the order-4 R-tensor moments) is discarded by orthogonality. Mass, momentum, stress, and heat-flux are preserved exactly by Hermite-basis orthogonality. Order 4 extension (15-component R-tensor — the full 35-dimensional physical subspace) is in the roadmap as the immediate next item.

**References.** Latt & Chopard 2006, Math. Comput. Simul. 72 (regularized LBM original); Coreixas 2017, PRE 96, 033306 (recursive-regularized); Coreixas & Latt 2019, Comput. Math. Appl. 79 (stability proof); Schukmann & Hass 2025, Fluids 10 (HRR-LBM with WALE for aeroacoustics).

**Configuration.** Off by default. Enable per case:
```yaml
advanced:
  numerics:
    recursive_regularization:
      enabled: true
      min_level: 4   # apply only on levels >= this (default L4 only — finest level)
```

**Files.**
- `src/collision/kernel_regularization_d3q39.jl` — `regularize_d3q39_inline!` performs the order-3 projection
- `src/collision/kernel_entropic_d3q39.jl` — calls the projection after positivity enforcement, before the final write, gated by `rr_lbm_active_i`
- `src/collision/timestep.jl` — per-level gating: `(RR_LBM_ENABLED && level.level_id >= RR_LBM_MIN_LEVEL) ? Int32(1) : Int32(0)`
- `src/io/config_loader.jl` — `RR_LBM_ENABLED`, `RR_LBM_MIN_LEVEL` globals
- `src/collision/kernel_cumulant.jl`, `kernel_entropic.jl`, `kernel_regularized_bgk.jl` — stub `_rr_lbm_active_i::Int32` parameters so all collision kernels share a uniform signature (per the `physics_kernels.jl` design note)

## Output Formats

- `convergence.csv` — convergence metrics
- `forces.csv` — aerodynamic coefficients per timestep
- `*.vtu` — VTK unstructured grid files (ParaView)
- `surface_*.vtu` — surface stress visualization
- `net_forces_*.csv` — triangle-level net forces
