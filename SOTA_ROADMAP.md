# LUDWIG — Roadmap to State-of-the-Art

**Purpose.** Track concrete gaps between the current solver and 2026 SOTA in transonic external aerodynamics LBM. Each item has measurable success criteria and a path to close it. Updated as items move from open → in-progress → done.

**Scope.** Solver internals only (numerics, methods, performance). Validation work (Cp vs experiment, force tables, grid convergence) is tracked separately in the paper-grade roadmap.

---

## Status snapshot

| Aspect | Current | SOTA target | Gap |
|---|---|---|---|
| Collision operators (D3Q27/D3Q39, cumulant/entropic/HRR) | ✅ | ✅ | — |
| AMR machinery (Lagrava, moment-projection restriction) | ✅ | ✅ | — |
| Bouzidi sub-cell IBM with q-maps | ✅ | ✅ | — |
| Compressible DDF (thermal coupling, Phase 2) | ✅ | ✅ | — |
| Multi-mechanism stabilization stack | ✅ | ✅ | — |
| GPU portability (KernelAbstractions) | ✅ | ✅ | — |
| Detailed diagnostics + provenance | ✅ | ✅ | — |
| **AMR coupling residual** | ~1e-5 (Δρ/ρ at boundaries) | ≤1e-8 (machine ε) | **3 orders of magnitude** |
| **Multi-GPU domain decomposition** | Skeleton in `main.jl`, unverified | Production-grade, 4-32 GPUs | **incomplete** |
| **Dynamic SGS coefficient** | Fixed `c_pi: 0.4` hand-tuned | Germano-Lilly procedure | **missing** |
| **WMLES verification** | Code path present, not validated | y⁺ profile <5% error vs DNS | **untested** |
| **Supersonic D3Q39 demonstration** | Code-only | Run + validated at Ma≈1.5–2.0 | **blocked by total-energy item** |
| **Total energy formulation** | Frapolli two-population live on D3Q39 (active path); legacy advection-diffusion path retained for D3Q27 | Conserved ρE with measured RH-conservation drift | **structurally in place — validation pending (see [docs/2026-05-16_compressible_sota_plan.md](docs/2026-05-16_compressible_sota_plan.md))** |
| **Conservative AMR** | Moment-projection (mass+momentum, not ρE) | Strictly conservative ρ, ρu, ρE | **partial** |
| **Higher-order temporal interp at AMR** | Linear (weights 0.0, 0.5) | Quadratic or cubic | **missing** |
| **EOS coupling (g→f via thermodynamic p)** | Linearized `p = ρ·cs²·T` | `p = (γ−1)·(ρE − ½ρ\|u\|²)` two-way | **active workstream P2** |
| **NSCBC outflow (Poinsot-Lele characteristic BC)** | Sponge-based outlet | Characteristic LODI BC | **active workstream P3** |
| **Conservative ρE across AMR** | ~~Mass+momentum only~~ → **5-moment closed-form correction implemented** 2026-05-27 | Validation pending (marker-only + isentropic vortex) | **P1 algorithmic work done; validation = 1 wk** |
| **Recursive Regularization (RR-LBM)** | Order 3 wired (P5) | Order 4 — completes ghost-mode annihilation | **active workstream P5 — order 3 implemented 2026-05-27** |
| **Spectral Vanishing Viscosity (Y-Z bi-Laplacian)** | Implemented 2026-05-27 | Validate vs asinh-artifact hypothesis | **NEW — Tadmor/Karamanos SVV, k⁴ scaling, 4-moment conservation correction** |
| **Calibrated high-pass diagnostic** | asinh(strength=24) amplified noise floor into prominence | Linear absolute-amplitude rendering with physical threshold | **diagnostic added 2026-05-27 (`slice_velocity_highpass_calibrated_*.png`); use this as the primary "is there a real flow feature?" check** |
| **Compressible validation suite** | Zero canonical cases run | Sod, 2D Riemann, Sjögreen-Yee, isentropic vortex | **gating for any Ma > 1 claim** |
| **WMLES validation** | Code path exists, untested | u⁺(y⁺) vs Hoyas-Jiménez 2006 DNS within 5% | **gating** |

---

## Critical path to defensible world-class claim (2026-05-27)

This section organizes everything below into the **minimum sufficient set** to defend "absolute SOTA". The full roadmap (Tier 1/2/3 below) is the master list; this section is the prioritized cut.

### A. Gating — without these, the claim is indefensible

| # | Item | Status | Effort | Reference |
|---|---|---|---|---|
| A1 | Sod / 2D-Riemann / Sjögreen-Yee / isentropic-vortex validation suite | not started | 2-3 wk | [Tier 2 #13 phase e] |
| A2 | **Conservative ρE across AMR** | not started | 2-3 wk | [Active workstream P1] |
| A3 | **Two-way EOS coupling** `p = (γ−1)(ρE − ½ρ\|u\|²)` | not started | 1-2 wk | [Active workstream P2] |
| A4 | **NSCBC outflow** (Poinsot-Lele, LBM-adapted per Heubes 2014) | not started | 2-3 wk | [Active workstream P3] |
| A5 | **RR-LBM order 4** (R-tensor, 15 components) — completes the order-3 work done 2026-05-27 | order 3 wired, order 4 pending | 1 wk | [Active workstream P5 — see below] |
| A6 | **Multi-GPU production** (CUDA-aware MPI or NCCL halo exchange) | skeleton, unverified | 4-6 wk | [Tier 1 #2] |
| A7 | **WMLES verification** vs Hoyas-Jiménez 2006 channel DNS | code exists, untested | 1-2 wk | [Tier 2 #4] |
| A8 | **ONERA M6 Cp vs DPW experiment** (Drag Prediction Workshop reference data) | runs exist, no comparison done | 1 wk | NEW |

**Total: 15-25 weeks focused effort.** Items A2/A3/A4/A5 = the Compressible-SOTA Sprint above + RR-LBM completion.

### B. Differentiators — these push the work *beyond* current SOTA

| # | Item | Why it differentiates |
|---|---|---|
| B1 | **Mortar-element AMR coupling** (Galerkin projection + quintic B-spline + RK4 sub-cycling) | Replaces cubic-Lagrange. Drives AMR seam to FP64 ULP. No LBM solver ships this. ~6 months. [Tier 3 #14] |
| B2 | **Dynamic Germano-Lilly SGS** | OpenLB / Palabos / waLBerla all use fixed Cs. Removes the largest manual tuning knob. ~1-2 wk. [Active workstream P4] |
| B3 | **Float64 halo-fill** (FP64 in AMR coupling, FP32 in bulk distributions) | Drops AMR seam residual from ~1e-6 to ~1e-13 without paying full FP64 VRAM cost. 3-4 wk. [Tier 1 #1.5] |
| B4 | **Galilean-shifted D3Q39 supersonic demo at Ma=2.0** | Shifted lattice implemented but never run on geometry. 1-2 wk after A items land. [Tier 2 #5] |
| B5 | **Stencil-adaptive collision** (cumulant in freestream, entropic+HRR+RR in shear) | Genuinely novel. ~4-6 wk. [Tier 3 #11] |
| B6 | **Compressible wall model** (Larsson 2010 NEQ-WM with density-variable BL) | None of OpenLB / Palabos / waLBerla ships this for LBM. ~2-3 wk. |

B1, B3, B5, B6 are paper-headline-grade contributions. **A defensible "best in the world" paper needs at least 2 of these** — otherwise it's a competent re-implementation, not a SOTA advancement.

### C. Production-engineering — required for *publishable* reproducibility

| # | Item | Required for |
|---|---|---|
| C1 | **HIP / ROCm backend** via `KernelAbstractions.jl` (almost free; needs AMD-hardware testing) | Vendor independence — increasingly required by reviewers |
| C2 | **Containerized build** (Docker / Singularity), public release on GitHub with Apache/MIT license, CI on canonical cases | Reviewers expect reproducibility |
| C3 | **Comprehensive provenance** (git hash + machine + full config in every output) — most exists; needs hardening | Required by all major CFD journals |
| C4 | **Implementation-level perf wins** from 2026-05-27 audit (defer syncs, fuse kernels, cache 13-mom solves, pre-compute csq_arr) | Headline MLUPS / wall-time numbers |
| C5 | **Canonical CI test suite** (≤10 min per case on a small GPU): Sod, TGV, Couette, sphere drag, cylinder vortex shedding | Continuous validation, regression detection |

### D. Optional — paper-by-paper extensions (not required for the *first* SOTA claim)

| # | Item | Notes |
|---|---|---|
| D1 | **Solution-adapted AMR** (re-mesh on \|∇ρ\|, Q-criterion, u'RMS) | Tier 2 #7. ~4-6 wk. |
| D2 | **Aeroelastic / FSI coupling** | Tier 3 #12. ~6-12 wk. Industrial relevance. |
| D3 | **Inamuro / Yu-Mei 2nd-order curved-wall BC** beyond Bouzidi | Tier 3 #9. ~2-3 wk. Better wall-stress recovery on coarse meshes. |
| D4 | **Polyatomic / variable-γ** (Hosseini-Karlin 2023 entropic equilibrium with γ-dependent constraints) | Required for hypersonic / reacting flows. ~2-3 wk. |
| D5 | **Mixed precision** (FP16 distributions + FP32 moments, per Frapolli 2024 / Coreixas 2024 measurements) | ~1.6× speedup. ~3-4 wk. |

### Critical-path estimate

- **Full SOTA paper** (broad — transonic *and* supersonic): A (all 8) + B (≥ 2 of B1/B3/B5/B6) + C1+C2+C3 ≈ **10-12 months focused** at one person FTE.
- **Transonic-only SOTA paper** (narrower scope): drop A1 supersonic test cases, B4 supersonic demo, B6 compressible WM ⇒ **6-7 months focused**.

**Highest-leverage not-yet-started item:** A2 (conservative ρE across AMR) — gates everything Ma > 1.2, small implementation (~2-3 wk), already detailed as Active Workstream P1.

---

## ACTIVE WORKSTREAM — Compressible-SOTA Sprint (2026-05-27)

**Purpose.** The four items below are the focused next-sessions priority, identified by the LUDWIG vs OpenLB/Palabos/literature comparison done 2026-05-27. Together they close the gap from *structurally compressible* to *validated compressible at Ma ≥ 1.2*. P1–P3 form a hard prerequisite chain for credible supersonic results; P4 is independent and can run in parallel.

**Why these four, why now.** The Frapolli two-population thermal structure is wired up (`g_eq = (Cv−D·cs²/2)·T·f_eq` with f↔g via `T_local`), but three load-bearing pieces are still missing that prevent any defensible Ma > 1 claim:
- The AMR moment-projection restriction conserves mass and momentum but **not ρE**, so total energy drifts wherever a shock crosses a refinement boundary.
- The f-equilibrium uses the linearized `p = ρ·cs²·T` and never reads the thermodynamic pressure from g, so the g→f coupling is broken — at Ma=0.84 this is a ~0.7 % pressure error, at Ma=1.5 it exceeds 5 %.
- The outlet is sponge-based, so any acoustic pulse from interior dynamics reflects back and contaminates near-wake statistics.

P4 (dynamic SGS) is grouped here because every comparison solver and recent paper uses Germano-Lilly, and LUDWIG's hand-tuned `c_pi: 0.4` is the largest remaining per-case tuning knob — closing it makes per-level discretization mismatches at AMR interfaces self-correct, which feeds back into P1.

### Priority sequence and ordering

| # | Item | Effort | Supersedes / extends | Dependencies |
|---|---|---|---|---|
| **P1** | Conservative ρE restriction across AMR | 2–3 weeks | Replaces Tier 3 #8 + Tier 2 #13 phase c | — |
| **P2** | Two-way EOS coupling (`p = (γ−1)(ρE − ½ρ\|u\|²)`) | 1–2 weeks | Extracts Tier 2 #13 phase d | — (parallel with P1) |
| **P3** | NSCBC outflow (LBM-adapted Poinsot-Lele) | 2–3 weeks | NEW — detailed below; promotes to Tier 1 on completion | **P2** (needs correct thermodynamic p) |
| **P4** | Dynamic SGS coefficient (Germano-Lilly) | 1–2 weeks | Reaffirms Tier 1 #3 with execution detail | — (parallel with P1, P2) |
| **P5** | Recursive Regularization (RR-LBM) Hermite projection — **order 3 implemented 2026-05-27**, order 4 pending | order 3: done; order 4: 1 week | NEW — added 2026-05-27 in response to Y-Z checkerboard observed in cases 001-006 | — (parallel; independent of P1-P4) |

**Recommended execution.** Land P1 first (it unblocks P2 verification and feeds P4's per-level cleanliness). Run P4 in parallel — different code region. Once P1 + P2 are in, do P3. Total focused effort: ~6–8 weeks. Validation suite (Sod, 2D Riemann, isentropic vortex) overlaps with P1/P2 and is a hard gate before unlocking item 5 (supersonic demonstration).

---

### P1 — Conservative ρE restriction across AMR

**Current state.** The fine→coarse restriction in [src/collision/amr_coupling.jl](src/collision/amr_coupling.jl) (`restrict_child_state_to_parent_kernel!` and the 2-pass `apply_moment_correction_passes_kernel!`) enforces **mass (1) and momentum (3)** conservation when averaging 2×2×2 fine cells into one coarse cell. The energy moment (`ρE = E_kin/2 + Σg` per the Frapolli closure `2ρ·Cv·T = E_kin − ρ|u|² + 2·Σg`) is NOT in this redistribution. Result: `Σ_coarse ρE` drifts from `(1/8)·Σ_fine ρE` by the residual of whichever cheaper scheme g is currently restricted under — equilibrium-only projection in the worst case, plain averaging otherwise.

**Why this is load-bearing for Ma > 1.** Shock heating is ~0.7 % T-rise at Ma=0.84, ~5 % at Ma=1.2, ~12 % at Ma=1.5, ~25 % at Ma=2.0. Every AMR cycle that a shock crosses, the unconserved fraction accumulates. The five M0.5/M1.0/M1.5/M2.0 cases already configured in `OLD_CASES/ONERAM6_M*` will *not* produce physical post-shock conditions until this lands.

**Implementation steps.**

1. **Diagnostic first (1 day).** Add `compute_amr_energy_drift!(parent_level, child_level)` in [src/io/diagnostics.jl](src/io/diagnostics.jl). For each parent block adjacent to a child, compute `Σ_parent_block ρE` and `(1/8)·Σ_child_subblock ρE` and write the difference to `amr_seam_energy_*.csv` analogous to the existing `amr_seam_*` files. Gate behind `diagnostics.amr_energy_drift: true`. Run once on case 001 to establish baseline drift per cycle — this number is the regression-test floor for the rest of P1.

2. **Audit the existing g-restriction path (2 days).** Locate where `g` is restricted fine→coarse. The flow `f` restriction is in `restrict_child_state_to_parent_kernel!`. Look for `restrict_thermal_*`, `restrict_g_*`, or a unified kernel parametrized on population type. Document in this file:
   - Whether `g` is averaged then moment-corrected, equilibrium-projected from coarse T, or something else.
   - Whether the existing `AMR_RESTRICTION_MOMENT_CORRECTION_PASSES: 2` actually iterates on g or only on f.
   - The exact line numbers of the kernel(s) that need extending.

3. **5-moment correction kernel (1 week).** Add `apply_5momentum_correction_d3q39!(g_avg, target_rho, target_jx, target_jy, target_jz, target_rhoE)` in [src/collision/physics_utils.jl](src/collision/physics_utils.jl).
   - Inputs: averaged child g (39 directions) and the five target moments from the 2×2×2 fine block.
   - Method: 5×5 Gram-system solve with the same structure as the existing 4×4 mass+momentum correction (`apply_4momentum_correction_d3q39!`), plus the energy row `[Σ_k |c_k|²·w_k] · δλ = Δ(ρE)`.
   - GPU-compatible: stack-allocated `MMatrix{5,5}` / `MVector{5}`, Gaussian elimination with partial pivoting inline (same pattern as the 13-mom Newton solve in `solve_13mom_lambdas_d3q39`).
   - Apply pre-write so the post-write 2-pass redistribution starts from a 5-moment-exact state.

4. **Wire into restriction (3 days).** Replace the existing 4-moment correction call on the thermal path with the 5-moment variant. Flow `f` restriction stays on the 4-moment path — energy lives in g, not f. Gate behind `restriction_conservative_rhoE: false` initially so it can be A/B tested against the current path.

5. **Verification: marker-only periodic box (2 days).** Set up a 3D periodic case with uniform flow + small density blob, AMR interface in the middle, no obstacle, no shock. Run 10 000 steps with `diagnostics.amr_energy_drift: true`. Target: `‖Σ_coarse ρE − (1/8)Σ_fine ρE‖_∞ ≤ 10 × Float32 ULP × ρE_baseline` per timestep, **stationary** (no growth trend). New case folder: `002_periodic_box_rhoE_drift_SR128`.

6. **Verification: Spiegel isentropic vortex crossing AMR interface (3 days).** Initialize the Spiegel et al. analytical isentropic vortex, AMR interface perpendicular to translation direction. Pass: vortex strength preserved to within 2 % across 50 advection-length crossings. New case folder: `003_isentropic_vortex_AMR_crossing`.

7. **Production integration (2 days).** Enable `restriction_conservative_rhoE: true` by default. Re-run the production case (`004_ONERAM6_M0p8395_AoA3p06_SR224_rhoE_cons`) and confirm no regression in Cd / Cl / Cs vs case 001. Run a new transonic-shock-crossing case (`005_ONERAM6_M1p2_AoA3p06_SR224_rhoE_cons`) to demonstrate the fix on a case where the drift was actually visible.

**Files modified.** [src/collision/amr_coupling.jl](src/collision/amr_coupling.jl), [src/collision/physics_utils.jl](src/collision/physics_utils.jl), [src/io/diagnostics.jl](src/io/diagnostics.jl), [src/io/config_loader.jl](src/io/config_loader.jl) (add `RESTRICTION_CONSERVATIVE_RHOE` global).

**Success criterion.** Marker-only: drift ≤ 10 ULP per step, stationary. Isentropic vortex: ≤ 2 % strength loss across 50 crossings. ONERA M6 Ma=0.84: zero regression in forces or AMR-seam ρ metrics. ONERA M6 Ma=1.2: post-shock T within 3 % of Rankine-Hugoniot.

**References.** Filippova-Hänel 1998 (early conservative AMR-LBM, mass-only); Lagrava 2012 (current baseline, mass + momentum); Hosseini-Karlin 2023 (entropic compressible LBM with moment-exact restriction across all conserved variables).

---

### P2 — Two-way EOS coupling (`p` via `(γ−1)(ρE − ½ρ|u|²)`)

**Current state.** f→g coupling already exists: the flow kernel passes `T_local` into `solve_13mom_lambdas_d3q39(rho, ux, uy, uz, ..., T_local, ...)` at [src/collision/kernel_entropic_d3q39.jl:1063](src/collision/kernel_entropic_d3q39.jl#L1063), and the 13-moment numerical equilibrium is computed with the locally-recovered temperature. But the **reverse coupling** (g → f via thermodynamic pressure) is missing: the f-equilibrium implicitly uses `p = ρ·cs²·T` (the linearized ideal-gas form valid only near T=T_ref), and the slice diagnostic at [src/io/io_slice.jl:1438](src/io/io_slice.jl#L1438) hard-codes the same form for output. The configured `thermal.gamma: 1.4` and `thermal.cv: 2.5` ([CASES/.../config.yaml:158-159](CASES/001_ONERAM6_M0p8395_AoA3p06_SR224/config.yaml#L158-L159)) exist only as labels — neither value is wired into the collision step.

**Why it matters.** The linearized pressure underestimates post-shock p by roughly `(γ−1)·ρu²/(ρcs²)` — at Ma=0.84 this is ~0.7 %, at Ma=1.5 it's >5 %, at Ma=2.0 it's >15 %. The wrong pressure feeds back into the f-equilibrium of the next step, producing a self-consistent but physically wrong steady state with the shock in the wrong position.

**Implementation steps.**

1. **Thread γ and Cv as first-class kernel arguments (1 day).** Currently `DDF_GAMMA` and `DDF_CV` are globals computed in [src/io/config_loader.jl](src/io/config_loader.jl) but not passed to the collision kernels. Add `gamma::Float32, cv::Float32` to the argument list of `physics_kernels_d3q39_kernel!` and the thermal kernel. Confirm Float32 type stability with `@code_warntype`.

2. **Compute thermodynamic p in the flow kernel (2 days).** In the per-cell collision step of [src/collision/kernel_entropic_d3q39.jl](src/collision/kernel_entropic_d3q39.jl), after recovering `T` from the Frapolli closure:
   ```
   p_thermo = (gamma − 1.0f0) * (rho * cv * T_local)
   cs2_eff = p_thermo / rho           # effective sound speed squared
   ```
   This replaces the implicit `cs²·T` (= cs² when T=1) used today. Hand `cs2_eff` (or equivalently `p_thermo`) to the 13-moment Newton solver as the variance of the equilibrium distribution — modify `solve_13mom_lambdas_d3q39` to accept `cs2_eff` instead of (or in addition to) the constant `cs²=2/3`.

3. **Update the moment-target builder (2 days).** `compute_target_moments_d3q39(rho, ux, uy, uz, T, cs2, gamma, cv)` in [src/collision/physics_utils.jl](src/collision/physics_utils.jl) currently builds the 13 target moments from `(ρ, u, T)`. The stress moment target should be `ρ·u_i·u_j + p_thermo·δ_ij`, not `ρ·u_i·u_j + ρ·cs²·T·δ_ij` — same form when γ=1.4 and T=1, but materially different when T departs from 1 (shocks, hot wakes). Replace the literal `cs2*T` with `p_thermo/rho`.

4. **Update boundary conditions that hard-code linearized p (1 day).** Inlet density mode: see config knob `inlet_density_mode: freestream`. If the inlet sets ρ from a target pressure, the inversion needs the corrected EOS. Outlet sponge target similarly. The wall BC (Bouzidi q-map) does not currently reference p, so it's unaffected.

5. **Update output diagnostic (1 hour).** Change [src/io/io_slice.jl:1438](src/io/io_slice.jl#L1438) and the matching VTK export to compute `p = (γ−1)·(ρE − ½ρ|u|²)` using ρE recovered from the closure. ρE = ρ·cv·T + ½ρ|u|² so equivalently `p = (γ−1)·ρ·cv·T` after substitution — but the form derived from g (i.e., `p = (γ−1)·(½·E_kin_recovered + Σg_recovered)`) is the diagnostic the user wants to see; it differs from the closure-substituted form precisely when conservation is failing, which is itself informative.

6. **Verification: 1D shock tube (Sod) (3 days).** Set up a 1D-thin (Y=4 cells, Z=4 cells) Sod tube. Initial L state `(ρ, u, p) = (1.0, 0, 1.0)`, R state `(0.125, 0, 0.1)`. Compare numerical ρ, u, p, T profiles at t = 0.2 against the exact Riemann solution. Pass: ‖error‖₂ ≤ 2 % on all four fields, shock at the correct position. New case folder: `006_sod_shock_tube`.

7. **Verification: isentropic compression (1 day).** Drive the inlet velocity through a slow ramp into transonic. The relation `T·p^((1−γ)/γ) = const` should hold to round-off in the smooth pre-shock region. Pass: deviation ≤ 0.5 %. New case folder: `007_isentropic_compression`.

**Files modified.** [src/collision/kernel_entropic_d3q39.jl](src/collision/kernel_entropic_d3q39.jl), [src/collision/kernel_thermal.jl](src/collision/kernel_thermal.jl), [src/collision/physics_utils.jl](src/collision/physics_utils.jl), [src/collision/timestep.jl](src/collision/timestep.jl) (kernel-argument plumbing), [src/io/io_slice.jl](src/io/io_slice.jl), [src/io/io_vtk.jl](src/io/io_vtk.jl).

**Success criterion.** Sod tube: ρ, u, p, T within 2 % of exact at t = 0.2. Isentropic compression: γ-law deviation ≤ 0.5 %. ONERA M6 Ma=0.84: post-shock pressure shifts by < 1 % vs current (acceptable; the linearized form is only 0.7 % off at this Mach).

**References.** Hosseini-Karlin 2023 (discrete entropic equilibrium with full EOS); Frapolli-Chikatamarla-Karlin 2015–2020 (two-population coupling); Poinsot-Lele 1992 (the pressure form is shared with NSCBC — landing P2 first is what makes P3 well-defined).

---

### P3 — NSCBC outflow (Poinsot-Lele characteristic BC, LBM-adapted)

**Current state.** The outlet uses a sponge zone (`sponge_xu_sagaut: true`, `sponge_thickness: 0.20`, minimum 8 % per CLAUDE.md). Sponges work by adding a relaxation term that drags the solution toward freestream — they damp incoming disturbances but they also reflect acoustic energy back into the domain, contaminate near-wake statistics, and require a thick zone (8–20 % of the domain) that wastes useful cells. Every comparison solver (OpenLB, Palabos, waLBerla) ships sponges; none ship a true characteristic-based outlet for LBM. This is a SOTA gap *across the field*.

**Why it matters specifically for LUDWIG.** Once supersonic cases run (Ma > 1, post-P1+P2), the outflow can become supersonic — at which point NSCBC degenerates correctly to a pure extrapolation (all characteristics outgoing), while a sponge over-corrects and produces spurious reflected waves that look like upstream-running shocks. Without NSCBC there is no defensible Ma > 1 wake / base-pressure measurement.

**Method.** Poinsot-Lele 1992 characteristic decomposition adapted to LBM per Heubes-Bartel-Ehrhardt 2014 ("A characteristic-based boundary condition for the lattice Boltzmann method") and Jin et al. 2015 ("Numerical study of non-reflecting boundary conditions for LBM"). The recipe:

- At each outlet face cell, project the 5 conserved variables `(ρ, ρu_x, ρu_y, ρu_z, ρE)` onto the 5 characteristic amplitudes `L_1..L_5` of the 1D Navier-Stokes system normal to the outlet.
- For an outflow boundary with subsonic outflow, the **incoming** characteristic `L_1 = (u − c)·(∂p/∂x − ρc·∂u/∂x)` is set to a LODI (Locally One-Dimensional Inviscid) target: `L_1 = K·(p − p_target)` with relaxation constant `K = σ·(1 − M²)·c/L` (Rudy-Strikwerda 1980, σ ≈ 0.27).
- All other characteristics `L_2..L_5` are computed from the interior solution (outgoing).
- The 5 conserved variables at the boundary are reconstructed from the updated characteristic amplitudes via the inverse projection.
- The boundary populations are then set to `f_eq(ρ_bc, u_bc) + f_neq(interior_Π)` per the standard LBM Dirichlet-via-equilibrium-plus-stress recipe.

**Implementation steps.**

1. **Outlet face metadata (2 days).** [src/geometry/domain.jl](src/geometry/domain.jl) currently marks outlet cells via the sponge mask. Add an explicit `outlet_face_cells` set in `BlockLevel` (or piggyback on existing sponge metadata) so the NSCBC kernel knows which cells to process and the outward normal direction (assumed +x for the production setup).

2. **Characteristic-projection helpers (1 week).** New file [src/collision/kernel_nscbc.jl](src/collision/kernel_nscbc.jl) with two GPU-friendly stack-allocated functions:
   - `decompose_to_characteristics(rho, ux, uy, uz, p, gamma, normal_dir) -> (L1, L2, L3, L4, L5)` — projects to characteristics.
   - `recompose_from_characteristics(L1, L2, L3, L4, L5, rho, ux, uy, uz, p, gamma) -> (rho_new, u_new, p_new)` — applies the LODI target to the incoming amplitude(s) and reconstructs.

3. **NSCBC kernel (1 week).** `apply_nscbc_outlet_kernel!(level, gamma, p_target, K_relax, normal_dir)`:
   - For each face cell, compute interior `(ρ, u, p)` and project to `L_1..L_5`.
   - For subsonic outflow: replace `L_1` with `K_relax·(p − p_target)`.
   - For supersonic outflow (`u_n > c`): all characteristics outgoing — pure extrapolation, no replacement.
   - Reconstruct `(ρ, u, p)` from updated `L_i`, derive `T = p/((γ−1)·ρ·cv)`.
   - Set populations via the existing `compute_target_moments_d3q39` + `solve_13mom_lambdas_d3q39` path with the boundary macros, then add `f_neq` projected from the interior Π_neq (already computed by the flow kernel).

4. **Config wiring (1 day).** [src/io/config_loader.jl](src/io/config_loader.jl): add
   ```yaml
   advanced:
     boundary:
       outlet_bc: "nscbc"          # "sponge" | "nscbc" | "hybrid"
       outlet_p_target: 1.0        # lattice pressure target
       outlet_K_sigma: 0.27        # Rudy-Strikwerda relaxation
       outlet_sponge_backup: true  # keep thin sponge as safety net
   ```
   The hybrid mode runs NSCBC with a thinner (3 %) sponge as defense in depth.

5. **Verification: acoustic-pulse reflection test (3 days).** 1D-thin domain, place a small Gaussian density bump in the interior, let it advect toward the outlet. Pass: ≤ 1 % of incident acoustic energy reflected (measured by a pressure probe 1 chord upstream of the outlet). Current sponge: ~10–30 % reflected. New case folder: `008_acoustic_pulse_outlet`.

6. **Verification: subsonic and supersonic uniform flow (2 days).** Uniform Ma=0.5 then Ma=1.5 freestream through the outlet, no obstacle. Pass: interior solution stays uniform to ULP for 10 000 steps. New case folder: `009_uniform_flow_outlet_nscbc`.

7. **Production integration (2 days).** Re-run ONERA M6 case (`010_ONERAM6_M0p8395_AoA3p06_SR224_nscbc`) and compare Cd / Cl / Cs vs the sponge baseline (case 001 or case 004). Expect improved time-history smoothness (less low-frequency contamination from reflected acoustics). Then run `011_ONERAM6_M1p5_AoA3p06_SR224_nscbc` — this is the first case where the NSCBC vs sponge difference should be qualitatively visible (no spurious reflected shock).

**Files modified.** New [src/collision/kernel_nscbc.jl](src/collision/kernel_nscbc.jl); [src/geometry/domain.jl](src/geometry/domain.jl) (outlet metadata); [src/collision/timestep.jl](src/collision/timestep.jl) (kernel launch); [src/io/config_loader.jl](src/io/config_loader.jl) (new globals).

**Success criterion.** Acoustic-pulse reflection ≤ 1 %. Uniform-flow stability over 10 000 steps. ONERA M6 Ma=0.84: equivalent forces, smoother time histories. ONERA M6 Ma=1.5: no spurious reflected shock visible in slice diagnostics.

**References.** Poinsot-Lele 1992 (compressible NS NSCBC, original); Rudy-Strikwerda 1980 (LODI relaxation constant); Heubes-Bartel-Ehrhardt 2014 (first LBM-NSCBC); Jin et al. 2015 (NSCBC LBM with extended Mach range); Wissocq et al. 2017 (NSCBC for aeroacoustic LBM).

---

### P4 — Dynamic SGS coefficient (Germano-Lilly)

**Current state.** `variable_nu_sgs.c_pi: 0.4` ([CASES/001_ONERAM6_M0p8395_AoA3p06_SR224/config.yaml:101](CASES/001_ONERAM6_M0p8395_AoA3p06_SR224/config.yaml#L101)) is a hand-tuned constant. The same `c_pi` applies across all AMR levels, which contributes to per-level effective-ν differences that appear as AMR-interface artifacts. Per-case tuning history in the config (pass170 c_pi=0.2, pass172 c_pi=0.4) shows this is a recurring friction point.

**Why now.** Every comparison solver and every recent paper uses a dynamic procedure (Germano-Lilly 1991/92). Closing this removes the largest remaining manual tuning knob, lets per-level Cs auto-adjust at refinement transitions, and feeds into P1's AMR cleanliness because dynamic Cs naturally compensates for the discretization-error term that currently leaks across interfaces.

**Method.** Germano identity: define a test filter at scale `2Δ` (3×3×3 box filter on lattice). Resolved Leonard stress `L_ij = filter(u_i·u_j) − filter(u_i)·filter(u_j)`. Modeled Reynolds stress `M_ij = 2·Δ²·(|S̄|·S̄_ij_test − filter(|S|·S_ij))` where S is strain. Dynamic Smagorinsky coefficient `Cs² = ½·⟨L_ij·M_ij⟩ / ⟨M_ij·M_ij⟩` with local 5³ averaging (Lilly 1992) and clipping to `[0, 0.5²]` for stability.

**Implementation steps.**

1. **Test filter kernel (3 days).** New [src/collision/dynamic_sgs.jl](src/collision/dynamic_sgs.jl) with `apply_test_filter_3x3x3!(field_in, field_out)` — 3×3×3 box filter on a scalar or tensor field. GPU-friendly: each output cell reads 27 neighbors via the existing `get_scalar_neighbor_fluid_amr` helper used by the thermal kernel.

2. **Leonard stress kernel (3 days).** `compute_leonard_stress!(u, L_ij)` — produces the 6 independent components of L_ij at each cell. Re-uses the test filter from step 1.

3. **Modeled stress kernel (2 days).** `compute_modeled_stress!(u, M_ij)` — needs the strain rate `S_ij = ½(∂u_i/∂x_j + ∂u_j/∂x_i)`. LUDWIG already has `compute_velocity_gradients_amr_fluid` ([src/collision/kernel_thermal.jl:503-508](src/collision/kernel_thermal.jl#L503-L508)) for the WALE path — re-use it.

4. **Dynamic Cs kernel (2 days).** `compute_dynamic_cs!(L_ij, M_ij, cs_field)` — local 5³ averaging of `L:M / M:M`, clip to `[0, 0.25]`. Output is a per-cell `Cs²` field replacing the scalar `c_pi`.

5. **Wire into existing variable_nu_sgs path (2 days).** [src/collision/kernel_entropic_d3q39.jl](src/collision/kernel_entropic_d3q39.jl) currently reads the scalar `c_pi` for the `|Π_neq|`-based ν_sgs floor. Replace with a per-cell `Cs²` read. The existing `mach_floor_boost`, `floor: 0.0005`, and Knudsen-τ layering all still apply via `max(...)`.

6. **Verification: freestream auto-zeros (1 day).** Run case 001 with dynamic SGS. Pass: `Cs²` average in freestream (any cell ≥ 5 chords from the wing) ≤ 0.001. Currently fixed `c_pi=0.4` applies everywhere, adding spurious freestream dissipation.

7. **Verification: wake and BL recover ~0.04–0.10 (1 day).** Same run. Pass: `Cs²` average in the near-wake (1 chord behind TE, within ±0.3 chord lateral) recovers a physically expected range. Match against the Smagorinsky-with-Germano-procedure values in Lilly 1992 and Schukmann 2025.

8. **Verification: ONERA M6 no regression (2 days).** Force coefficients Cd / Cl / Cs should not regress vs the fixed-c_pi baseline (case 001 forces). Run `012_ONERAM6_M0p8395_AoA3p06_SR224_dynamic_sgs`.

9. **AMR-interface cleanliness bonus check (1 day).** Re-run the AMR-seam diagnostics on case 012 and compare to case 001. Hypothesis: dynamic Cs reduces per-level effective-ν mismatch and the seam residual drops.

**Files modified.** New [src/collision/dynamic_sgs.jl](src/collision/dynamic_sgs.jl); [src/collision/kernel_entropic_d3q39.jl](src/collision/kernel_entropic_d3q39.jl) (replace scalar c_pi); [src/collision/timestep.jl](src/collision/timestep.jl) (call dynamic-Cs kernel before flow kernel); [src/io/config_loader.jl](src/io/config_loader.jl) (`dynamic_sgs.enabled: false` default, plus `averaging_radius`, `clip_max`).

**Success criterion.** Freestream `Cs²` auto-zeros (≤ 0.001). Wake `Cs²` recovers physical 0.04–0.10. ONERA M6 forces within ± 2 % of fixed-c_pi baseline. Removes per-case `c_pi` tuning knob entirely.

**References.** Germano 1991 (dynamic procedure); Lilly 1992 (variant with averaging); Meneveau-Lund-Cabot 1996 (Lagrangian averaging if 5³ local averaging is too noisy — fallback option); Schukmann-Hass 2025 (dynamic Cs in HRR-LBM, demonstrates the procedure is compatible with the recursive-regularized stack LUDWIG already uses).

---

### P1 — Conservative ρE restriction across AMR — IMPLEMENTED 2026-05-27

**Status: algorithmic work done; validation pending.** 

**What landed today.** New function `apply_5momentum_correction_d3q39!` in [src/collision/physics_utils.jl](src/collision/physics_utils.jl) implements a **closed-form** 5-moment correction (mass + 3·momentum + kinetic energy) exploiting D3Q39 lattice isotropy:
- `a₀ = Δρ`
- `a_α = 1.5 · Δj_α` for α = x, y, z
- `a₄ = 0.375 · (ΔE_kin − 2·Δρ)`

Per-population correction: `δf[k] = w_k · (a₀ + a_α·c_kα + a₄·(|c_k|²−2))`. No matrix solve required.

**Wired into** [src/collision/amr_coupling.jl](src/collision/amr_coupling.jl) `restrict_child_state_to_parent_kernel!` as a branch alongside the existing 4-moment correction, gated by config flag `restriction_conservative_rhoe: true` (requires `restriction_conservative_feq: true` and Frapolli thermal). Activated in case 009.

**Pending validation (1 week).**
1. Marker-only periodic-box energy-drift test — measure `‖Σ_coarse ρE − (1/8)Σ_fine ρE‖_∞` per timestep on uniform-flow + AMR-interface. Target: ≤ 10 × Float32 ULP, stationary.
2. Spiegel isentropic vortex crossing AMR interface — vortex strength preserved to within 2 % across 50 advection lengths.

After these pass, P1 graduates from "implemented" to "demonstrated" and the SOTA A2 gate closes.

---

### P5 — Recursive Regularization (RR-LBM) Hermite projection

**Current state.** Order-3 implementation landed 2026-05-27 in [src/collision/kernel_regularization_d3q39.jl](src/collision/kernel_regularization_d3q39.jl). Wired into [src/collision/kernel_entropic_d3q39.jl](src/collision/kernel_entropic_d3q39.jl) as a post-collision step gated by `rr_lbm_active_i`. Config knobs `RR_LBM_ENABLED` and `RR_LBM_MIN_LEVEL` in [src/io/config_loader.jl](src/io/config_loader.jl). Stub `_rr_lbm_active_i::Int32` parameters added to the three other collision kernels (cumulant, D3Q27 entropic, regularized BGK) for uniform-signature compatibility. **Case 007** (`007_ONERAM6_M0p8395_AoA3p06_SR224_RRLBM_L4`) is the first validation run.

**Why this matters.** The D3Q39 lattice has 39 degrees of freedom and exactly supports Hermite moments through order 4 in 3D (35 physical dimensions: 1 + 3 + 6 + 10 + 15). The remaining 4-dimensional ghost subspace contains the non-hydrodynamic eigenmodes — including the `(-1)^(y+z)` checkerboard that escaped every per-direction stabilizer (variable σ, variable ν_sgs, τ_min, Knudsen-τ, HRR-FD-blend) in cases 001-006. By construction, projecting populations onto the order-3 Hermite subspace and reconstructing **annihilates the relevant ghost modes via orthogonality**. Mass, momentum, stress, and heat-flux are preserved exactly.

**References.** Latt & Chopard 2006, Math. Comput. Simul. 72 (regularized LBM original); Coreixas 2017, PRE 96, 033306 (recursive-regularized); Coreixas & Latt 2019, Comput. Math. Appl. 79 (stability proof of Hermite-based LBM); Schukmann & Hass 2025, Fluids 10 (HRR-LBM with WALE).

**Remaining work.**

1. **Order 4 extension (1 week)** — Add 15-component R-tensor (`R_xxxx`, `R_xxxy`, …, `R_xyzz`) following the same template as orders 2 and 3 in `regularize_d3q39_inline!`. Order 4 is the final order representable by D3Q39 and completes the projection onto the full 35-dimensional physical subspace.

2. **Verification of conservation (case 007 + analytic)** — Confirm via diagnostic that:
   - Σ_k f_k (mass) is bit-identical pre- and post-regularization
   - Σ_k c_k f_k (momentum) is bit-identical pre- and post-regularization
   - Σ_k H^(2)_αβ(c_k) (f_k − f_eq_k) (stress) is bit-identical pre- and post-regularization

3. **Sweep optimal application frequency** — Default is every step. Test every-2nd-step and every-3rd-step to find the minimum cost that still kills the ghost mode (sub-stepping the regularization saves ~15 % per skipped step).

4. **Per-level enable** — `RR_LBM_MIN_LEVEL` defaults to 4 (finest only). Test extending to L3 if checkerboard persists in L3 wake region after case 007.

**Validation gate.** Case 007 `slice_velocity_highpass_000200_YZ.png` shows no visible cell-by-cell checkerboard; L4 mean_all in `amr_highpass_history.csv` at step 200 drops by ≥ 50 % vs case 001 baseline (target: from 1.98e-5 to ≤ 1e-5).

**Files modified 2026-05-27.**
- [src/collision/kernel_regularization_d3q39.jl](src/collision/kernel_regularization_d3q39.jl) — NEW
- [src/collision/kernel_entropic_d3q39.jl](src/collision/kernel_entropic_d3q39.jl) — added `rr_lbm_active_i` param + call site
- [src/collision/physics_kernels.jl](src/collision/physics_kernels.jl) — include order
- [src/collision/timestep.jl](src/collision/timestep.jl) — per-level gating expression
- [src/io/config_loader.jl](src/io/config_loader.jl) — `RR_LBM_ENABLED`, `RR_LBM_MIN_LEVEL` globals + CFG reader
- [src/collision/kernel_cumulant.jl](src/collision/kernel_cumulant.jl), [src/collision/kernel_entropic.jl](src/collision/kernel_entropic.jl), [src/collision/kernel_regularized_bgk.jl](src/collision/kernel_regularized_bgk.jl) — stub `_rr_lbm_active_i` for uniform signatures

---

### Aggregated success criteria — Compressible-SOTA Sprint exit gates

Workstream is **done** when *all* of the following hold:

1. **P1 done:** `amr_seam_energy_*.csv` shows drift ≤ 10 ULP per timestep, stationary, on freestream marker test. Isentropic vortex preserved to 2 % across AMR boundary.
2. **P2 done:** Sod shock tube within 2 % of exact on ρ, u, p, T. Isentropic compression preserves γ-law to 0.5 %.
3. **P3 done:** Acoustic-pulse outlet reflection ≤ 1 %. Uniform-flow stability over 10k steps at Ma=0.5 and Ma=1.5.
4. **P4 done:** Dynamic Cs auto-zeros in freestream, recovers ~0.04–0.10 in wake. ONERA M6 forces within 2 % of fixed-c_pi baseline.
5. **Aggregate validation suite passes:** Sod, Lax, 2D Riemann (Schulz-Rinne config 3 and 12), Sjogreen-Yee oscillation test, isentropic vortex on uniform grid — each within 2 % of analytical/DNS.
6. **End-to-end demonstration:** ONERA M6 at Ma=1.2 produces a clean attached shock with Rankine-Hugoniot post-shock conditions within 3 % and no AMR-aligned reflection artifacts.
7. **P5 done:** Order-4 RR-LBM extends [src/collision/kernel_regularization_d3q39.jl](src/collision/kernel_regularization_d3q39.jl). Case 007+ wake shows zero visible Y-Z checkerboard. L4 mean_all velocity-highpass at step 200 drops ≥ 50 % vs case 001. Conservation diagnostic confirms mass, momentum, stress preserved to round-off.

After this sprint, LUDWIG can defensibly claim "validated compressible LBM at Ma ≤ 1.5" — the algorithmic SOTA target. Items 5 (full supersonic D3Q39 demonstration at Ma=2.0), 2 (multi-GPU), and the Tier 3 mortar-AMR work then follow as separate workstreams.

---

## Tier 1 — Required to claim SOTA in transonic aero

### 1. Free-stream preservation across AMR boundaries

**Status:** Items a-e implemented and tested (passes 174-267). Algorithmic gap closed.
Residual is now the Float32 ULP floor — closing further is a precision-format problem,
not an algorithm problem. Promoted: see new Tier 1 item 1.5 (Float64 halo-fill).

**Current state (pass 267, marker-only Ma=0.20, σ_L3=0.97).**
- Δρ at AMR owner boundaries: **~1.4e-6 lattice units** = ~12× Float32 ULP for ρ≈1
  (ULP ≈ 1.19e-7). Stationary noise — x_owner at steps {100, 200, 400} = {1.36, 1.31,
  1.42} ×10⁻⁶ with no trend.
- Reference: Frapolli & Karlin's reported 1e-8 was almost certainly Float64
  (sub-Float32-ULP target). The achievable Float32 target is ~1e-7 (1 ULP) for
  a single AMR cycle, ~1e-6 (10 ULP) after a few cycles of round-off accumulation.

**Target (revised).** Δρ at AMR boundaries ≤ 10× Float32 ULP ≈ **1e-6**, post-ramp.
Lower values require Float64 halo-fill (see Tier 1 #1.5).

**Path — completed.**
- a. ✅ `interface_entropic_h_scale: 0.0 → 0.5` (pass 174d/e).
- b. ✅ Disable monotone clamp in cubic prolongation (pass 174e).
- c. ✅ Targeted feather band at AMR interface (pass 174f).
- d. ✅ **Quadratic temporal interpolation at AMR halo** — already implemented
  (pass 180/182 work in `interpolate_entropic_mirror_d3q39`), gated by
  `INTERFACE_MACRO_TEMPORAL_INTERPOLATION: true`. Tested in pass 267: x_owner went
  1.41e-6 → 1.42e-6 (bit-level neutral; the linear-vs-quadratic difference is
  sub-ULP for this case).
- e. ✅ **Conservative-feq restriction** — `apply_4momentum_correction_d3q39!` in
  [src/collision/physics_utils.jl](src/collision/physics_utils.jl), gated by
  `AMR_RESTRICTION_CONSERVATIVE_FEQ: true`. Exact 4×4 Gram correction to feq
  mass+momentum after Newton solver, applied PRE-write so the post-write 2-pass
  redistribution has nothing to fix in freestream. Tested in pass 266/267:
  x_owner went 1.41e-6 → 1.40e-6 (bit-level neutral; algebraically equivalent
  to the existing 2-pass redistribution at this precision).
- f. ⏳ **Free-stream long-run test (10,000 steps)** — not run. The 1200-step
  results show x_owner is stationary; a 10000-step run would only confirm.
  Defer until Float64 halo-fill (item 1.5) is in.

**Why items d and e didn't move the seam.** Both fixes operate within Float32
arithmetic. At ULP-scale residuals, the 13-moment Newton solver's tolerance
(~1e-5) is already smaller than the post-write 2-pass redistribution's effective
floor (~12 ULP = 1.4e-6). The algorithm is already correct; the residual is
genuine Float32 round-off accumulated over ~10-15 ops per population per AMR cycle.

**Effort estimate (revised).** Algorithm work is done. Closing further is the
~3-4 week Float64 halo-fill item (see 1.5).

---

### 1.5. Float64 halo-fill (precision-format gap closure) — PROMOTED FROM TIER 3 #10

**Status:** open. Promoted from Tier 3 mixed-precision item after pass 267
demonstrated the AMR seam residual is now Float32-ULP bound, not algorithm-bound.

**Current state.** All AMR-related arithmetic (Newton solver, τ-rescaling,
stress projection, 4-mom correction, redistribution) runs in Float32. Each cycle
accumulates ~10-15 ULP of round-off, producing the observed ~12× ULP floor.

**Target.** Drop AMR seam residual from ~1.4e-6 (12× FP32 ULP) to ~1e-13
(few× FP64 ULP) for the marker-only freestream test, while keeping bulk
distributions in FP32 (no VRAM cost).

**Path to close.**
- a. ⏳ Convert `interpolate_entropic_mirror_d3q39` (prolongation) to compute in
  Float64 internally — load Float32 parent populations, promote, do all arithmetic
  in Float64, demote final populations back to Float32 before write. Per-call
  cost grows ~2-3× but the call is only on halo cells (~6% of total cells).
- b. ⏳ Same treatment for `restrict_child_state_to_parent_kernel!` — promote
  internal arithmetic to Float64. Lambda solver, mass correction, stress
  projection, 4-mom correction, redistribution all in Float64.
- c. ⏳ Verify on the marker-only test: target x_owner ≤ 1e-10.

**Success criterion.** `amr_seam_*_summary_raw.csv` x_owner ≤ 1e-10 on
marker-only Ma=0.20 case at step 1200, all axes.

**Effort estimate.** 3-4 weeks. The kernel structure is already parametric in
the float type via `Float32(...)` conversions; the change is replacing those
with `Float64(...)` inside the halo-fill kernels only and verifying GPU
type stability.

**Why this matters.** Brings LUDWIG's AMR coupling to the same precision class
Frapolli & Karlin (and Palabos / waLBerla in full-FP64 mode) operate at, without
paying the ~2× cost of full-FP64 distributions. This is the *actual* fix for the
"3-OOM gap" claim — the algorithmic items (d, e above) were correct refinements
but didn't move the needle because they all ran in FP32 too.

---

### 2. Multi-GPU domain decomposition

**Status:** open. Skeleton exists.

**Current state.**
- `main.jl` references `mgpu` and `execute_timestep_batch_multigpu!` — code path exists but no documented test run.
- Single-GPU at SR=384 currently hits 7.2 GB / 8 GB VRAM. SR≥512 OOMs.
- All slice/VTK exports assume single-GPU global state.

**Target.** Production multi-GPU runs at SR=512+ on 4-8 GPUs, with:
- Bit-identical results (modulo non-associative reductions) regardless of GPU count.
- Halo exchange overlapped with interior collision (no synchronous wait).
- Scaling efficiency ≥ 70% at 4 GPUs.

**Path to close.**
- a. ⏳ Audit and test the existing `execute_timestep_batch_multigpu!` path. Identify what's incomplete.
- b. ⏳ Cross-GPU halo exchange via CUDA-aware MPI or NCCL. Async streams for overlap with `gpu_async_depth: 8`.
- c. ⏳ AMR coupling across GPU partition boundaries — restriction/prolongation when parent and child live on different GPUs.
- d. ⏳ Multi-GPU VTK / slice export (currently single-GPU collection on host, will OOM on host RAM at scale).
- e. ⏳ Strong-scaling benchmark at fixed problem size; weak-scaling at fixed cells/GPU.

**Success criterion.** A 4-GPU run of ONERA M6 at SR=512 completes 1000 steps in ≤ 1.5× the wall time of a 1-GPU SR=384 run.

**Effort estimate.** 4-6 weeks. Heaviest item on this list.

---

### 3. Dynamic SGS coefficient (Germano-Lilly)

> **→ Active workstream P4** above carries the execution-ready plan. This block remains as historical context.

**Status:** open — being executed as P4.

**Current state.**
- `variable_nu_sgs.c_pi: 0.4` is a hand-tuned constant ([config.yaml:93](CASES/ONERAM6_M0_8395/config.yaml#L93)).
- Per-case tuning history: pass170 c_pi=0.2, pass172 c_pi=0.4. No principled selection.
- Same `c_pi` across all AMR levels — likely contributes to per-level effective ν differences that show up as AMR-interface artifacts.

**Target.** Self-calibrating SGS coefficient computed each timestep from a test-filter resolved/sub-grid energy ratio, per Germano (1991) and Lilly (1992).

**Path to close.**
- a. ⏳ Implement test-filter at scale 2·Δ (box filter, simple stencil).
- b. ⏳ Compute resolved stress tensor T_ij from filtered velocities and the modeled Reynolds stress τ_ij from local |Π_neq|.
- c. ⏳ Compute `c_pi_dynamic = ⟨L_ij M_ij⟩ / ⟨M_ij M_ij⟩` per Germano identity.
- d. ⏳ Local averaging or Lagrangian averaging to stabilize (clip to physical range).
- e. ⏳ A/B compare against current fixed-c_pi on a known case.

**Success criterion.** Dynamic c_pi recovers ≈0.2-0.5 in wake/BL regions and ≈0 in freestream automatically. Removes the per-case tuning knob without destabilizing the ONERA M6 transonic run.

**Effort estimate.** 1-2 weeks.

**Bonus.** Likely resolves part of the per-level interior mismatch in Tier 1 item 1 because dynamic c_pi naturally compensates for per-level discretization differences.

---

## Tier 2 — Important for SOTA breadth

### 4. WMLES validation at high Re_τ

**Status:** open.

**Current state.** `wall_model.type: equilibrium` with `y_plus_target: 100` ([config.yaml:163](CASES/ONERAM6_M0_8395/config.yaml#L163)). No measurement of recovered u⁺ profile vs DNS reference.

**Target.** u⁺(y⁺) curves at Re_τ = 2000, 5000, 10000 within 5% of Hoyas & Jiménez 2006 DNS data on flat plate / channel flow.

**Path to close.**
- a. ⏳ Add a "wall profile probe" diagnostic that samples u(y) along wall normals at specified surface locations.
- b. ⏳ Build a channel flow test case (canonical setup, periodic streamwise).
- c. ⏳ Compute u⁺ = u/u_τ at multiple Re_τ, plot vs DNS.
- d. ⏳ If profiles deviate >5%, escalate wall model to non-equilibrium (Larsson 2010 NEQ-WM or pressure-gradient sensitive).

**Effort estimate.** 1-2 weeks for diagnostic + channel case + initial validation. NEQ wall model upgrade is another 2-3 weeks if needed.

---

### 5. Demonstrated supersonic D3Q39

**Status:** open. **Hard-blocked by item 13 (total energy formulation).**

**Current state.** D3Q39 with Galilean-shifted lattice is implemented and configured for Ma≤2.5 use ([CLAUDE.md](CLAUDE.md), "D3Q39 Multi-Speed Lattice" section). No actual supersonic case has been run. The thermal field currently uses DDF-T (a temperature transport equation, not a conserved-energy equation). At Ma > ~1.2 the missing total-energy conservation produces measurable Rankine-Hugoniot error across shocks — you cannot defensibly claim "supersonic LBM" without it. See item 13.

**Target.** Run a wedge / cone / bow-shock case at Ma=1.5 and Ma=2.0, recovering oblique shock angles and post-shock conditions per Rankine-Hugoniot within 3%.

**Path to close.**
- a. ⏳ **Implement total energy formulation first (item 13).** Hard prerequisite.
- b. ⏳ Set up a 2D-like (thin in Y) wedge case at Ma=1.5 with explicit shifted lattice.
- c. ⏳ Verify shock angle vs analytical (Rankine-Hugoniot).
- d. ⏳ Push to Ma=2.0 with shift=2.
- e. ⏳ Run ONERA M6 at Ma=1.2 (low supersonic) to demonstrate the shifted lattice in the production geometry pipeline.

**Effort estimate.** 1-2 weeks *after* item 13 lands (which is itself 8-12 weeks). Total from today: ~10-14 weeks.

---

### 6. Asynchronous halo exchange

**Status:** open.

**Current state.** `gpu_async_depth: 8` and `use_streams: true` already help with kernel launch overlap, but halo update is still synchronous within a level's timestep.

**Target.** Interior collision and halo prolongation/restriction overlap on separate streams. Mimic Latt et al. 2021 asynchronous LBM scheme.

**Path to close.**
- a. ⏳ Split each level's `perform_timestep_v2!` into interior-only and boundary-only kernels.
- b. ⏳ Run interior kernel and halo update on separate CUDA streams.
- c. ⏳ Synchronize before restriction.

**Effort estimate.** 2-3 weeks; depends on multi-GPU work since they share infrastructure.

---

### 7. Dynamic / solution-adapted AMR

**Status:** open.

**Current state.** AMR layout is set once at startup from geometry + wake box. Static throughout the run.

**Target.** Re-refine periodically based on solution features:
- |∇ρ| (shock tracking)
- Q-criterion (vortex tracking)
- u' RMS (turbulence intensity)

**Path to close.**
- a. ⏳ Build a refinement-criterion evaluator that maps the current solution to a per-block refinement flag.
- b. ⏳ Add a periodic "re-mesh" stage that adds/removes blocks (with smooth state transfer).
- c. ⏳ Ensure stability under topology changes.

**Effort estimate.** 4-6 weeks. Significant refactor.

---

### 13. Total energy formulation (compressible LBM)

> **→ Active workstream consolidates this item:** phase c (conservative AMR ρE) is P1, phase d (two-way EOS coupling) is P2. The Phase 5 validation suite is in the Compressible-SOTA Sprint exit gates. Phases a, b, e remain tracked here.

**Status:** structurally landed for D3Q39, validation pending. Detailed plan in [docs/2026-05-16_compressible_sota_plan.md](docs/2026-05-16_compressible_sota_plan.md). Pass 190 (diagnostic) in flight.

**Corrected current state (2026-05-16).** Earlier entries here described the thermal DDF as a passive advection-diffusion scalar. That description is **out of date with respect to the source**. The actual production thermal kernel ([src/collision/kernel_thermal.jl](src/collision/kernel_thermal.jl)) selects between two forms via `is_frapolli = (LATTICE_TYPE == :d3q39)`:

- **D3Q27 legacy path:** `g_eq_k = w_k · T · (1 + 3·(c·u))`, temperature transport (this is what the older roadmap text described).
- **D3Q39 production path (live on ONERA M6):** Frapolli two-population energy model `g_eq = (Cv − D·cs²/2) · T · f_eq` with `T` recovered from `2ρ·Cv·T = E_kin − ρ|u|² + 2·Σg`. The 13-moment numerical equilibrium accepts `T_local` as a parameter (see `solve_13mom_lambdas_d3q39(..., T_local, ...)` at [kernel_entropic_d3q39.jl:1063](src/collision/kernel_entropic_d3q39.jl#L1063)) so f↔g EOS coupling is already two-way.

So the production stack is *structurally* a Frapolli/Karlin compressible LBM with EOS-coupled f and g, not a passive scalar. **What is missing is verification that the conservation works** (drift diagnostic, Sod/Riemann/isentropic-vortex validation, NSCBC outflow, compressible wall model, optional shock sensor). Those are the six follow-up passes in [docs/2026-05-16_compressible_sota_plan.md](docs/2026-05-16_compressible_sota_plan.md).

**Target.** Replace the T-transport g with a ρE-transport g, where `ρE = ρ·cv·T + (1/2)ρ|u|²` is the total energy density and the coupled f-g system conserves ρ, ρu, and ρE to round-off in a periodic domain (no obstacle, no sponge). Recover T from `T = (ρE − (1/2)ρ|u|²) / (ρ·cv)` at output / EOS time.

**Path to close.**

- a. ⏳ **Phase 1 — Variable change in g.** (~2-3 weeks)
  - Replace `T` field with `ρe` (internal energy density) as the conserved variable g moments return.
  - New equilibrium per Karlin/Frapolli: `g_eq_k = w_k · (ρe + ρu·c_k − (1/2)ρ|u|²)` (plus higher-order terms for D3Q27 thermal lattice).
  - Update boundary conditions: adiabatic → bounce-back on g (unchanged in form, different in meaning); isothermal → enforce fixed T_wall via `ρe_wall = ρ·cv·T_wall` (compute from local ρ).
  - Files: [kernel_thermal.jl](src/collision/kernel_thermal.jl), [physics_utils.jl](src/collision/physics_utils.jl), [physics_interpolation.jl](src/collision/physics_interpolation.jl) (thermal interpolation), [blocks.jl](src/geometry/blocks.jl) (rename `temperature` → `energy_density`), [solver_control.jl](src/solver/solver_control.jl) (parent state passing).

- b. ⏳ **Phase 2 — Energy source terms.** (~1-2 weeks)
  - Add pressure-work contribution `−p·∇·u` per cell. Compute `∇·u` from cell-local velocity gradients (use the same stencil infrastructure that vorticity uses on the fly). `p` from item d below.
  - Add viscous heating `Φ = 2μ S:S − (2/3)μ(∇·u)²`. Reuse the already-computed Π_neq (stress tensor) — viscous heating is `Φ = τ_ij Π_neq_ij / τ`.
  - Both terms accumulate into ρe in the collision step.
  - Files: [kernel_thermal.jl](src/collision/kernel_thermal.jl).

- c. ⏳ **Phase 3 — Conservative AMR coupling for ρE.** (~2-3 weeks)
  - Extend the moment-projection restriction in [amr_coupling.jl:504-541](src/collision/amr_coupling.jl#L504-L541) to enforce ∫ρE dV across the 2×2×2 fine-block average to round-off. Currently mass and momentum redistribution exist but not energy.
  - Lagrava τ_ratio prolongation needs the thermal-equation-specific factor `(τ_e_fine − 0.5) / (τ_e_coarse − 0.5)` where τ_e relates to thermal conductivity (separate from the flow τ_ratio used for stress).
  - New `amr_seam_energy_*.csv` diagnostic analogous to the existing density seam diagnostic.
  - Hard requirement before item 5 supersonic validation: shock heating must propagate cleanly across AMR interfaces.

- d. ⏳ **Phase 4 — Equation-of-state coupling f ↔ g.** (~1 week)
  - Replace `p = ρ·cs²·T` (current linearized form, [src/io/io_slice.jl:1438](src/io/io_slice.jl#L1438)) with `p = (γ−1) · (ρE − (1/2)ρ|u|²)`.
  - Pass updated `p` to the f-equilibrium via the compressibility correction terms in [kernel_entropic_d3q39.jl](src/collision/kernel_entropic_d3q39.jl) and [kernel_cumulant.jl](src/collision/kernel_cumulant.jl).
  - Currently coupling is one-way (f→g via u, no g→f via p). Make it two-way through pressure.
  - Add `gamma` and `cv` as first-class config parameters (already present in `thermal.gamma=1.4`, `thermal.cv=2.5` in [config.yaml:141-142](CASES/ONERAM6_M0_8395/config.yaml#L141) but only used for documentation; wire them into the actual collision).

- e. ⏳ **Phase 5 — Validation suite.** (~2-3 weeks)
  - **Sod shock tube** (1D analytical Riemann solution). Verify ρ, u, p, T profiles within 2% of exact.
  - **2D Riemann problems** (Schulz-Rinne configurations 3, 12, 17) — shock-shock, shock-contact interactions.
  - **Compressible isentropic vortex** (Spiegel et al. analytical) — tests no-spurious-entropy generation.
  - **Sjogreen-Yee oscillation test** — strong-shock entropy preservation.
  - **Energy conservation drift** test in a periodic box: ∫ρE dV should stay constant to round-off over 100k steps.
  - These four together gate item 5 (supersonic D3Q39 demonstration).

**Success criterion.** All Phase 5 tests pass within 2% of analytical / DNS reference, AND the freestream test in item 1 (Tier 1) for ρ extends to ‖ΔρE‖_∞ ≤ Float32 ULP over 10,000 steps.

**Effort estimate.** 8-12 weeks of focused work. Single largest item on this roadmap.

**Why this is Tier 2 not Tier 1.** For the current transonic ONERA M6 paper scope (Ma=0.84), the existing DDF-T + O(u⁴) compressibility correction is adequate (shock heating is ~0.7% T-rise, well within DDF accuracy). The total-energy formulation only becomes paper-blocking when claiming supersonic capability. Don't do this for the transonic paper. Do it as a *prerequisite* of the next paper that claims supersonic / hypersonic / variable-γ LBM.

**Dependencies and interactions.**
- Unblocks: item 5 (supersonic D3Q39 demonstration).
- Likely improves: item 1 (AMR coupling residual) because it adds a conservation invariant that the current per-level evolution doesn't maintain — discrepancies in ρE drift would be measurable and lead to better-tuned coupling parameters.
- Should be planned alongside: dynamic SGS (item 3), since the SGS heat-flux closure also enters the energy equation.

---

## Tier 3 — Advanced / paper-by-paper

### 8. Strictly conservative energy across AMR

> **→ Superseded by active workstream P1** above (promoted from Tier 3 to active priority on 2026-05-27).

**Status:** open — being executed as P1.

**Current state.** Mass/momentum redistribution exists in restriction ([amr_coupling.jl:504-541](src/collision/amr_coupling.jl#L504-L541)). Energy is not explicitly conserved across the prolongation/restriction round trip.

**Target.** ∫ρe_total dV preserved to round-off across AMR boundaries on a periodic test case.

**Effort estimate.** 1-2 weeks.

---

### 9. Higher-order curved-wall BC (beyond Bouzidi)

**Status:** open.

**Current state.** Bouzidi q-map IBM is first-order in the wall-normal direction.

**Target.** Inamuro-style or Yu / Mei second-order curved-wall BC, with Bouzidi-q backbone.

**Effort estimate.** 2-3 weeks.

---

### 10. Mixed precision (FP16 SoA for f, FP32 for moments)

**Status:** open.

**Current state.** All distributions in FP32, q-map in FP16.

**Target.** Move `f` to FP16 with FP32 accumulator for moments. ~1.6× speedup expected per Frapolli 2024 / Coreixas 2024 measurements.

**Effort estimate.** 3-4 weeks (heavy refactor of all kernels).

---

### 11. Stencil-precision-adaptive collision

**Status:** open. Research-level.

**Current state.** Same collision operator everywhere.

**Target.** Switch operator complexity based on local |Π_neq|: cumulant in freestream (cheap), entropic + HRR in wake/BL (accurate). Coreixas 2024 paper concept.

**Effort estimate.** 4-6 weeks. Research scope.

---

### 12. Aeroelastic / FSI coupling

**Status:** open. Out of current scope.

**Target.** Coupling with structural solver for wing flutter, gust response. Would extend the "transonic aero" claim to industrial-class problems.

**Effort estimate.** 6-12 weeks (large scope).

---

### 14. Gold-standard mortar-element AMR coupling

**Status:** open. **Aspirational target — the published SOTA for AMR-LBM coupling.**

**Current state.** AMR coupling uses pointwise cubic Lagrange prolongation (C⁰ at parent cell boundaries), linear temporal interpolation (C⁰ in time), 2-pass moment redistribution restriction (mass + momentum, not strictly conservative for energy or higher moments), positivity scaler that breaks direction symmetry. The Tier A items (Catmull-Rom Hermite, quadratic time, h_scale→1.0) raise this to C¹ in both space and time but stop short of the gold standard.

**Target.** **Conservative high-order Galerkin projection coupling with mortar-element interface treatment.** Four pillars:

1. **Cell-averaged Galerkin (mortar) prolongation, not pointwise interpolation.**
  - Replace point-value interpolation with L²-orthogonal projection of the parent solution onto the fine basis.
  - Conservative by construction — projection commutes with cell-volume integration.
  - Mortar element method (Patera 1984, Maday-Anagnostou 1989): define an intermediate mortar polynomial space at the L↔L+1 face, project both sides onto it via L², transfer.
  - For p-th order accuracy: use degree-p quintic B-splines or spectral mortars.

2. **Strict moment-conservation up to the discretization order.**
  - For D3Q39: all 13 moments (mass + 3 momentum + 6 stress tensor + 3 energy flux) preserved exactly through 2×2×2 fine→coarse averaging.
  - Replace the 2-pass redistribution at [amr_coupling.jl:504-541](src/collision/amr_coupling.jl#L504-L541) with a 13×13 linear solve per coarse cell that finds population values matching all 13 averaged child moments exactly.
  - Strictly conservative; no redistribution iterations needed.

3. **Cubic (or higher) Hermite temporal interpolation with derivative continuity.**
  - Current: linear blend (C⁰ in time).
  - Gold: 4th-order Hermite matching value, first derivative, second derivative at each sub-cycle boundary (C² in time).
  - Cleanest formulation: Runge-Kutta-consistent sub-cycling where the parent advances by dt_c via RK4 and the fine cell uses RK4-consistent intermediate states (Kee/Spec/Frapolli 2021).

4. **Discrete entropy and free-stream preservation as invariants.**
  - H-theorem preservation: discrete entropy `Σ f_k log(f_k/w_k)` non-increasing across AMR interfaces.
  - Free-stream preservation: uniform inlet → ρ stays uniform to FP64 round-off across all AMR boundaries, indefinitely.
  - Entropy-stable coupling: prolongation/restriction operators cannot increase H.

**Path to close.**

- a. ⏳ **Tier A items as stepping stones** (Catmull-Rom Hermite spatial + quadratic temporal + h_scale→1.0). Already in progress / planned.
- b. ⏳ **Prolongation rewrite:** quintic B-spline cell-averaged projection, replace per-direction positivity scaler with uniform-theta preservation, remove monotone clamp entirely. (~4-6 weeks)
- c. ⏳ **Restriction rewrite:** 13×13 moment-matching linear solve per coarse cell. (~3-4 weeks)
- d. ⏳ **Temporal coupling rewrite:** 6-stage RK4-consistent sub-cycling with cubic Hermite temporal interpolation. Adds `parent_history` of depth 4. (~6-8 weeks)
- e. ⏳ **Free-stream preservation test** as continuous integration check (uniform inlet, 100k steps, ‖ρ - ρ_ref‖∞ to FP64 ULP).
- f. ⏳ **Entropy stability verification** across AMR transitions.
- g. ⏳ **Manufactured-solution convergence test** verifying p+1 order convergence with quintic interpolation.
- h. ⏳ **Moment-conservation drift test** in a periodic box.

**Success criterion.** Free-stream test passes to FP64 round-off. All 13 moments conserved to round-off through prolongation/restriction round trip. Discrete entropy non-increasing across AMR transitions. Visible AMR-rectangle artifacts in any slice diagnostic completely absent.

**Effort estimate.** 15-20 weeks of focused work (~4-5 months) plus the prerequisite of total-energy formulation (item 13, 8-12 weeks) for the energy moments. **Total: ~6-7 months from scratch.**

**Reference papers (the actual SOTA for AMR-LBM coupling).**
- Patera 1984 — original mortar element method (compressible CFD)
- Filippova & Hänel 1998 — early conservative AMR for LBM via cell-averaged interpolation
- Lagrava et al. 2012 — the baseline (what LUDWIG currently has, *not* the gold standard)
- Schornbaum & Rüde 2018 — massively parallel block-structured LBM AMR (waLBerla framework)
- Frapolli, Chikatamarla, Karlin 2021 — entropic LBM with conservative AMR for compressible flow
- Latt, Coreixas et al. 2021 — asynchronous halo + high-order AMR coupling
- Hosseini, Atif, Karlin 2023 — high-order LBM with WENO/Hermite at AMR interfaces
- Coreixas 2024 thesis — comprehensive treatment of entropic-LBM with mortar-style coupling

**Why this is Tier 3, not Tier 1.** The Tier A items (a above) get 95% of the practical benefit at ~3-4 weeks. The remaining 5% — driving residuals from ~1e-7 (post-Tier-A) to round-off — is the unique selling point of a *follow-on* paper that claims best-in-class AMR coupling. For the current transonic paper, this is over-engineering. For a future "gold-standard AMR-LBM" paper, this is the headline contribution.

**Sequencing.** Should be done *after* item 13 (total energy) so that energy moments are conservatively transferred from day one. Items b, c, d can be done in parallel by different efforts but share the same verification suite (items e-h).

---

## Tier 1 priority order (recommended execution)

For the *transonic* aero paper (current focus):

1. **Tier 1 / item 1** (AMR residual) — in progress, weeks away from target.
2. **Tier 1 / item 3** (dynamic SGS) — likely accelerates item 1 by removing per-level c_pi mismatch.
3. **Tier 1 / item 2** (multi-GPU) — extends problem-size envelope; required before any SR=512+ paper-grade run.
4. **Tier 2 / item 4** (WMLES validation) — defendable wall-model claim.

After this sequence the solver is genuinely SOTA-claimable for *transonic* external aerodynamics LBM and ready for paper-grade demonstration runs.

For the *supersonic* / compressible LBM paper (follow-on):

5. **Tier 2 / item 13** (total energy formulation) — 8-12 weeks. Hard prerequisite for item 5.
6. **Tier 2 / item 5** (supersonic D3Q39 demonstration) — Sod, 2D Riemann, isentropic vortex, then ONERA M6 at Ma=1.2 and Ma=1.5.

This second sequence is a separate paper; not on the critical path for the transonic submission.

---

## Current iteration

- **pass174 series:** chasing Tier 1 / item 1.
- pass174a — pass174c: SR ramp 224 → 320 → 384, tight margins, sigma_max=0.999.
- pass174d: interface_entropic_h_scale 0.0 → 0.3 (helped partially).
- pass174e: h_scale 0.3 → 0.5, monotone clamp off on velocity (further reduction).
- pass174f: feather band depth=3, ν_max=5e-4 (in flight; targets ρ-gradient halos around AMR rectangles).

See [TODO.md](TODO.md) and the `RESULTS_pass174*/` directories for active state.

---

## Already SOTA — keep but don't sell as novel

- D3Q39 entropic with HRR hybrid (Coreixas/Jacob/Sagaut + Schukmann)
- Lagrava AMR with moment-projection restriction
- Bouzidi q-map sub-cell IBM with float16 storage
- Compressible DDF (Phase 2 thermal field, Frapolli/Karlin recipe)
- Multi-mechanism stabilization (variable_σ + variable_ν_sgs + knudsen-τ + WALE)
- GPU portability via KernelAbstractions
- D3Q39 with Galilean-shifted lattice for high-Ma (Frapolli/Karlin PRL 2016)
- Detailed AMR-seam, slice, and provenance diagnostics
