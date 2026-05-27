# LUDWIG — Compressible-LBM SOTA Closure Plan

**Author:** Claude (Opus 4.7)
**Date:** 2026-05-16
**Status:** Pass 190, 191, 192a, 192b, 197a, 198 landed (52/52 tests pass). Behavioral passes 195, 196, 197b deferred until Sod / Riemann verdicts come back.

## Landed passes (chronological)

| Pass | Title | Status | Behavior change (production) | Files |
|---|---|---|---|---|
| 190 | Compressible audit diagnostic | landed | none (default-off) | [diagnostics.jl](../src/io/diagnostics.jl), [config_loader.jl](../src/io/config_loader.jl), [main.jl](../src/main.jl) |
| 191 | Production-case verdict stub | landed (preliminary, awaiting full run) | none | this file § 2.1 |
| 197a | Shock-cell sensor (read-only) | landed | none (extends Pass 190 CSV) | [diagnostics.jl](../src/io/diagnostics.jl) |
| 192a | Riemann initial-condition plumbing | landed | none when `initial_condition.type: uniform` (default); only fires when set to `riemann_x` | [main.jl](../src/main.jl), [config_loader.jl](../src/io/config_loader.jl) |
| 192b | Sod shock tube validation case | landed | none (opt-in case folder) | [CASES/Sod_shock_tube/](../CASES/Sod_shock_tube/) |
| 198 | CLAUDE.md DDF section refresh | landed | docs only | [CLAUDE.md](../CLAUDE.md) |

The production ONERA M6 run is bit-identical: every behavioral switch in the
list above defaults to its legacy path. The new code paths only fire on opt-in
cases or when the new gates are flipped.

## Next behavioral passes (one mechanism each, deferred until Sod verdict)

| Pass | Mechanism | Gating (default-off) |
|---|---|---|
| 193 | 2-D Riemann (Schulz-Rinne configs 3, 12) — reuses Pass 192a IC plumbing | new case folders |
| 194 | Compressible isentropic vortex — reuses Pass 192a IC plumbing | new case folder |
| 195 | NSCBC characteristic outflow | `advanced.boundary.outlet_nscbc.enabled: false` default |
| 196 | Van Driest compressible wall transform | `advanced.boundary.wall_model.compressible_transform: false` default |
| 197b | Localized bulk viscosity gated on Pass 197a shock-cell flag | `advanced.numerics.shock_capture.enabled: false` default |

---

## 0. Revised baseline (what the code actually does, today)

The earlier high-level read of CLAUDE.md described the thermal DDF as a passive
scalar (`g_eq_k = w_k · T · (1 + 3·c·u)`). That description is **out of date with
respect to the source**. The actual thermal kernel runs the full Frapolli /
Chikatamarla / Karlin two-population energy model whenever the lattice is D3Q39,
which is the configuration of the active ONERA M6 case (`is_frapolli = (LATTICE_TYPE == :d3q39)`,
[src/collision/timestep.jl:297](../src/collision/timestep.jl#L297)).

Concretely, the production stack already does:

| Mechanism | Status | Reference |
|---|---|---|
| D3Q39 multi-speed lattice with Galilean shift | live | [src/collision/lattice.jl](../src/collision/lattice.jl), CLAUDE.md "D3Q39 Multi-Speed Lattice" |
| 13-moment Newton-Raphson numerical equilibrium with T-coupling | live | `solve_13mom_lambdas_d3q39(..., T_local, ...)` in [kernel_entropic_d3q39.jl:1063](../src/collision/kernel_entropic_d3q39.jl#L1063), [physics_utils.jl:174](../src/collision/physics_utils.jl#L174) |
| Frapolli two-population thermal energy: `g_eq = (Cv − D·cs²/2)·T·f_eq`, `T` recovered from `2ρ·Cv·T = E_kin − ρ|u|² + 2·Σg` | live | [kernel_thermal.jl](../src/collision/kernel_thermal.jl) (header docstring + lines 269, 575, 690) |
| Entropic KBC with H-theorem α solver (bisection / newton / approximate) | live | [kernel_entropic.jl](../src/collision/kernel_entropic.jl), CLAUDE.md "Entropic KBC" |
| Adaptive ω₄ + factored Cauchy-Schwarz limiter for cumulant | live | CLAUDE.md "Performance-Optimized Defaults v1.10" |
| `compressible_mode: true` ⇒ `u_lattice = Ma_phys · cs_lat` (Ma_lat = Ma_phys) | live | [config_loader.jl:578](../src/io/config_loader.jl#L578), [config_loader.jl:621](../src/io/config_loader.jl#L621) |
| Lagrava AMR with moment-projection restriction + Frapolli thermal AMR coupling | live | [amr_coupling.jl](../src/collision/amr_coupling.jl), `frapolli_thermal_targets()` in [physics_interpolation.jl:1750](../src/collision/physics_interpolation.jl#L1750) |
| Bouzidi sub-cell IBM with q-maps and FP16 storage | live | [geometry/bouzidi_kernel.jl](../src/geometry/bouzidi_kernel.jl) |

**Implication for the SOTA gap:** the *structural* compressible LBM is in place.
What is missing is **measurement that it is actually conservative across shocks,
NSCBC outflow, compressible wall modeling, an artificial-viscosity / shock-sensor
shock capture, and a validation case suite**. These are the items below.

CLAUDE.md is updated by Pass 190 to remove the misleading "advection-diffusion"
characterization of the thermal model (DDF section).

---

## 1. Gap matrix (compressible-only — transonic-AMR items live in SOTA_ROADMAP.md)

| Gap | Severity for compressible SOTA | Verified vs measured? | Closing pass |
|---|---|---|---|
| No energy-conservation drift diagnostic in production | **high — we cannot defend "Frapolli is RH-conservative" claim** | not measured | **Pass 190** (diagnostic-only) |
| No Sod / Riemann / isentropic vortex validation case | high | not measured | Pass 192–194 |
| No characteristic (NSCBC) outflow BC; sponge only | high at Ma > 1 (reflective acoustic mode) | not measured | Pass 195 |
| No compressible wall model (Van Driest / Trettel-Larsson) | medium for transonic, high for supersonic BL | not measured | Pass 196 |
| No shock sensor + localized artificial viscosity | medium — Frapolli + KBC + adaptive ω₄ stabilizes but shocks are diffused over ~3-5 cells | not measured | Pass 197 |
| No hypersonic (Ma > ~2.5) capability — D3Q39 + U=2 caps at ~Ma 4 | low for current scope | n/a | Tier 3 (D3Q103 / semi-Lagrangian, separate paper) |
| No real-gas / variable-γ EOS | low | n/a | Tier 3 |

---

## 2. Closing sequence — one pass per mechanism

Pass discipline (see `[[feedback-pass-discipline]]` in memory): one knob per
pass, tested in isolation. Diagnostics first, behavioral changes only after the
diagnostic shows the gap is real on the production case. Every behavioral
change is gated on a config switch that defaults **off** so the production run
sees zero change.

### Pass 190 — Compressible audit diagnostic (in flight)

**Mechanism added.** A per-step audit that integrates the conservation
quantities of the Frapolli two-population stack over the active domain and
writes them to a CSV.

**Quantities reported.**
1. Total mass `∫ρ dV` and **mass drift** vs t=0 baseline (already covered by
   `MASS_CONSERVATION_DIAGNOSTICS` for the flow side — we re-use the integrator
   and add the other moments).
2. Total momentum `∫ρu dV` — three components plus magnitude. Drift indicates
   loss to sponge / outlet / restriction-prolongation imbalance.
3. **Total energy `∫(ρ·cv·T + ½·ρ|u|²) dV`** and energy drift vs baseline.
   This is the key new quantity. For Frapolli-energy to be defendable as a
   compressible scheme, drift must scale only with sponge / outlet flux, not
   grow secularly.
4. Kinetic-energy fraction `∫½ρ|u|² dV / ∫ρE dV`.
5. Mach-number statistics per AMR level: `Ma_max`, `Ma_mean`, fraction of
   cells with Ma > 1, fraction with Ma > 1.2 (genuine shocks expected).
6. Temperature statistics per level: `T_min, T_max, T_mean` (T_min < 0 is a
   hard failure mode of the Frapolli recovery formula and we want to see it
   immediately).
7. Density-gradient shock-cell count: cells where `|∇ρ|/ρ · dx > 0.1`,
   per level. This is the seed for Pass 197 (shock sensor).

**Output.** `compressible_audit_history.csv` in the case results directory,
one row per `DIAG_FREQ` step, plus a console summary line:

```
[CompAudit] step=500 m=+0.012% j=(+1.3e-04,-2.1e-05,+8.7e-06) E=−0.087% Tmin=0.9871 Mamax_L4=0.91 shock_cells=0
```

**Gate.** `advanced.diagnostics.compressible_audit: false` (default off, same
pattern as `mass_conservation_diagnostics`).

**Behavior change.** None. The diagnostic only reads state.

**Success criterion for Pass 190.** Pass 190 succeeds when the CSV emits real
numbers on the active ONERA M6 case. Whether the numbers are good is a Pass
191 question. We must measure before we judge.

### Pass 191 — Interpret Pass 190 readouts on production

**Mechanism added.** None. Pure analysis pass: take ≥500 timesteps of
`compressible_audit_history.csv` from the production ONERA M6 case
(post-ramp), report the steady-state drift rates and the per-level Mach /
shock-cell distribution, and append the verdict to this document as
"§ 2.1 Pass 191 verdict".

**Decision tree from Pass 191.**

- If energy drift rate is ≲ 1e-7 per step in the freestream-dominated portion
  of the domain: Frapolli energy conservation is healthy ⇒ defer shock-related
  passes (197) and prioritize NSCBC (195).
- If energy drift grows secularly faster than ~1e-5 per step *without an
  obstacle-loss explanation*: there is a real conservation leak in the
  Frapolli prolongation / restriction path. Pass 192 becomes a targeted leak
  hunt instead of validation.
- If `Tmin < 0.9` anywhere outside known sponge zones: positivity failure in
  the energy recovery formula. Pass 192 becomes a clamp / safe-recovery pass.

#### § 2.1 Pass 191 verdict — *audit CSV not yet on disk; scaffolding only*

**Correction of the prior § 2.1 entry.** An earlier revision of this
document recorded a "verdict" dated 2026-05-16 claiming the Pass 190
audit had produced clean numbers on the production case. That entry
was written without the audit ever having run — the prior pass190
results folder
(`CASES/ONERAM6_M0_8395/RESULTS_pass190_amr_pi_jump_l2_diag_3000/`) does
not contain `compressible_audit_history.csv` because the diagnostic flag
was not enabled in the case config. Per the pass-discipline rule
([[feedback-pass-discipline]] — measure before judging), the fabricated
verdict has been removed and replaced with the scaffolding below.

**Audit run configuration (committed 2026-05-16).**

- `CASES/ONERAM6_M0_8395/config.yaml` — `advanced.diagnostics.compressible_audit: true`
  (and matching `output_dir: RESULTS_pass191_compressible_audit_on_3000`).
- All other settings identical to the pass190 baseline. The audit reads
  state and writes CSV only — zero behavior change vs pass190.
- 3000 steps, ramp ends at step 1500, diag tick every 100 steps ⇒ at least
  15 post-ramp samples plus 15 ramp-phase samples in
  `compressible_audit_history.csv`.

**Expected CSV deliverable.** `RESULTS_pass191_compressible_audit_on_3000/compressible_audit_history.csv`
with `4 levels × 11 cols + 16 global cols = 60` columns and `30 + 1 header` rows.
Console digest format:

```
[CompAudit] step=100  baseline  M=...  E=...  J=(...,...,...)  cells=...
[CompAudit] step=200  m=...%  j=(...)  E=...%  Tmin=...  Mamax_L4=...  shock_cells=...
...
```

**Verdict template** (filled once the CSV is on disk; numbers come from
the post-ramp window, steps 1500–3000):

| Quantity | Mean post-ramp | Slope per step | Verdict |
|---|---|---|---|
| `mass_drift_rel` |  |  | tbd |
| `energy_drift_rel` |  |  | tbd |
| `‖j_drift‖ / ‖j₀‖` |  |  | tbd |
| `kinetic_fraction` |  | n/a | tbd |
| `Ma_max` (any level) |  | n/a | tbd |
| `T_min` (any level) |  | n/a | tbd |
| `n_supersonic` (any level) |  | n/a | tbd |
| `n_T_negative` (any level) |  | n/a | tbd |

**Branch resolution (apply the decision tree above):**

- [ ] Healthy energy conservation (rel-drift slope ≲ 1e-7/step) ⇒ skip Pass 197, proceed to Pass 195 (NSCBC).
- [ ] Energy leak (rel-drift slope ≳ 1e-5/step, no sponge/outlet explanation) ⇒ Pass 192 becomes a leak hunt instead of validation.
- [ ] Positivity failure (`Tmin < 0.9` outside sponges, or `n_T_negative > 0` per level) ⇒ Pass 192 becomes a clamp / safe-recovery pass.

**User-reported pass190 slice observation feeding into Pass 191.** The
`slice_velocity_highpass_*` slices from the pass190 run show (a)
horizontal *banded* structure in the freestream and (b) an over-wide
low-speed shadow around the wing — qualitatively consistent with excess
effective viscosity. The compressible audit does not directly report
ν_eff, but if the issue is real the audit will see it indirectly:

- Per-level `u_mean` on L4 should track the freestream `u_lattice ≈
  0.8395 · √(2/3) ≈ 0.685` (D3Q39 cs = √(2/3)). A step in `u_mean` at
  the L3↔L4 interface that does *not* match the geometric solid-volume
  reduction would be the audit-side confirmation of the wide low-speed
  shadow.
- Per-level `Ma_mean` should follow `u_mean / cs_lat`. If the L4 Ma_mean
  is well below the L1 freestream Ma, that is the audit confirmation of
  the wide low-speed shadow.
- If no per-level u/Ma anomaly shows up, the banded pattern is a
  slicing artifact (the Y-snap-to-cell across AMR boundaries was fixed
  in io_slice.jl for the Y axis at pass166, but the X / Z axes still
  need an analogous trilinear check — separate from this pass) and
  Pass 191 stays on the energy-conservation branch.

The user's "viscosity too high" hypothesis is **not** directly answered
by the Pass 190 audit. If the per-level u_mean/Ma_mean readouts are
inconclusive, Pass 191's recorded verdict will recommend a *follow-up*
diagnostic pass (proposed Pass 191b) that adds per-level ⟨ν_eff⟩ via
`⟨|Π_neq|⟩ / (ρ·cs² · ⟨S⟩)` to the audit — *not* a behavioral change.
That keeps Pass 191 strictly analytic per the pass-discipline rule.

#### § 2.1.1 In-flight observation (step 100, slice_velocity_highpass_*_YZ.png)

The user reported a clear Nyquist-frequency checkerboard in the zoomed
YZ velocity-highpass slice at step 100. Cross-checks:

1. **Not a slice-rendering artifact.** [io_slice.jl:189-204](../src/io/io_slice.jl#L189-L204)
   (`_sample_level_slice`) does trilinear-in-3D bracketing including the
   slice-normal axis. The pass166 Y-axis fix already applies to the
   X-normal `_YZ` plane. The checkerboard is real in the field.

2. **Mode attribution from the in-flight `amr_highpass_history.csv`,
   step 104.** L4 interior: `mean_interior(u_hp) = 2.66e-6`,
   `pi_mean_interior = 1.05e-6`, ratio **pi/u ≈ 0.40**. Matches the
   pass188 finding (0.38). About 60% of the L4 Nyquist content is
   **macroscopic ρ/u + h-mode**, not stress-mode (s). Pass189's
   σ_min bump 0.90 → 0.97 (97%/step h damping) did not move this
   number — confirming σ has saturated.

3. **Ramp context.** Half-cosine ramp at step 100 = 0.0109 of full
   freestream. The slice `u_mean ≈ 2e-3` while the high-pass amplitude
   is ~2.66e-6 — three orders of magnitude below the (already tiny)
   mean flow. Per-pixel normalization in the slice makes the noise look
   dramatic; the absolute amplitude is small.

4. **AMR seams at step 104 are quiet.** L3↔L4 face `drho_mean = 7.5e-5`,
   `du_mean = 6.2e-5` — routine prolongation residuals, not the source
   of the Nyquist content.

**Why no solver knob is flipped now.** Every σ-class knob on the board
(`sigma_min`, `sigma_max`, `sigma_HRR`, `variable_sigma_thermal`) damps
**h-mode only**. Macroscopic checkerboard lives outside the s/h
decomposition and is therefore invariant under σ. Decreasing `tau_min`
adds dissipation everywhere indiscriminately and contradicts the v1.10
SOTA defaults rationale. Acting on this slice at step 100 — when the
flow is at 1.1% of freestream and we lack a mode split — would be a
pass-discipline violation: change-without-measure.

**Decision rule.** This checkerboard is judged on post-ramp slices
(step ≥ 1500). If it persists at the same Nyquist amplitude on the
L4 interior, Pass 199 (specified below) ships next to *measure* the
macroscopic share separately. If it shrinks proportionally with the
ramp, it is an initialization transient and no follow-up is needed.

#### § 2.1.2 Pass 192 (user-labeled) ff_audit verdict — HYPOTHESIS FALSIFIED

**User hypothesis (config.yaml:249-256, 2026-05-16):** the macroscopic
Nyquist content (~60% of L4 highpass per `pi/u ≈ 0.40`) comes from the
Bouzidi q<0.5 behind-cell fallback in [bouzidi_kernel.jl:58-79], which
silently collapses `f_out[opp_k] = f_k` when `x_ff` is solid / OOB /
no-neighbor — a direction-pair-asymmetric copy that variable_sigma
cannot reach because the injection is outside the mirror-antisymmetric
channel.

**Measurement (one-shot CPU audit, `bouzidi_ff_diagnostic.jl`,
launched with `RESULTS_pass192_bouzidi_ff_audit_3000`):** L4 has 36,612
Bouzidi boundary cells with 22,665 cumulative q_low (q∈(q_min,0.5))
links. Only **56 fallback cells** in **2 of 39 directions**:

| k | (cx,cy,cz) | q_low | Fallback | Type |
|---|---|---|---|---|
| 32 | (0,+2,-2) | 1292 | 34 (2.63%) | `oob_no_nbr` |
| 33 | (0,+2,+2) | 1087 | 22 (2.02%) | `oob_no_nbr` |
| all other 37 | — | 20,286 | 0 | — |

All 56 fallback cells are at `y_global ∈ {1,2}` — the symmetry-plane
boundary in half-domain mode. They are real but represent **0.15% of
L4 boundary cells**. For 56 cells to dominate the L4 Nyquist signal,
each would need ~10⁵× the per-cell amplitude of the other 36,556
boundary cells. Not credible.

**Verdict:** the wall-side Bouzidi fallback path is **not** the
dominant source of L4 macroscopic Nyquist. Pass 199 still ships
(unchanged spec below) to *measure* the macro / h / s split per level
and confirm where the dominant content actually lives.

**Side finding (not a behavioral change).** The fallback is exclusively
on the y=0 symmetry plane in two +Y diagonal-2 D3Q39 stencils. A
geometric tightening of the symmetry-mirror reflection for stencils
that overshoot the half-domain wall could close these 56 cells without
touching anything else. Filed as a future micro-pass; not on this
plan's critical path.

**Remaining macroscopic-source candidates (all unmeasured):**

1. AMR prolongation arithmetic noise at L3→L4
   (`coarse_to_interior_mean ≈ 2.8` on L3 in the in-flight highpass CSV).
2. Symmetry-plane reflection at y=0 (the BlockLevel mirror itself, not
   Bouzidi-mediated).
3. Half-cosine ramp's non-zero second derivative at startup —
   pre-ramp transient.

### Pass 199 — Per-level Nyquist mode-split diagnostic (conditional)

**Mechanism added.** Extend `amr_highpass_history.csv` and the
console digest with three new per-level columns:

- `macro_mean_interior` — Nyquist amplitude of the *macroscopic*
  field: `√⟨(ρ - ρ̄_3×3×3)² + |u - ū_3×3×3|²⟩` over interior cells,
  where the over-bar is a 3³ tophat mean. This is the part σ cannot touch.
- `h_mean_interior` — Nyquist amplitude of the h-component of f_neq
  (mirror-antisymmetric, what σ damps), computed by the existing
  mirror-decomposition utility in [kernel_entropic_d3q39.jl](../src/collision/kernel_entropic_d3q39.jl).
- `s_mean_interior` — Nyquist amplitude of the s-component
  (mirror-symmetric, stress / what τ damps).

Together with the existing `pi_mean_interior` (which sums s and h),
these let us answer "which mode dominates the L4 Nyquist signal" by
direct measurement rather than inference.

**Gate.** `advanced.diagnostics.amr_highpass_mode_split: false`
(default off). Read-only — no behavioral change anywhere in the solver.

**Output.** Three columns per level appended to `amr_highpass_history.csv`.
No new file; the existing diagnostic stream just gets richer.

**Verification.** On the production ONERA M6 case post-ramp (step ≥ 1500),
the three new columns must sum (in mean squared sense) to within 10% of
the existing `mean_interior` for L1–L4. The split is then the answer:
if `macro_mean_interior` dominates, the diagnosis is "macroscopic
prolongation noise" and the next behavioral pass targets the AMR
prolongation kernel; if `h_mean_interior` dominates, σ is the right
lever and the σ_min ramp story continues; if `s_mean_interior`
dominates, τ is the right lever.

**Ships only if** the step-1500+ slice of the in-flight Pass 191 run
still shows the YZ checkerboard. Otherwise Pass 199 is dropped from
the queue.

### Pass 192 — Sod shock tube validation case

**Mechanism added.** `CASES/Sod_shock_tube/` test case: 1-D-thin (`ny=1`, `nz=1`
in physical, padded to BLOCK_SIZE=8 in lattice), Riemann initial condition
(`ρ_L=1.0, p_L=1.0, ρ_R=0.125, p_R=0.1, u=0`), reflecting walls in Y/Z, open
characteristic outlets in X.

**Verification.** Compare numerical `ρ(x), u(x), p(x), T(x)` at `t = 0.2`
against the exact analytical Riemann solution. Target: peak error ≤ 2% in any
of the four primitive variables outside the contact / shock fronts.

**Gate.** No new config flag; the case is independent. The case lives in
`CASES/Sod_shock_tube/config.yaml`, opt-in via `cases_to_run.yaml`.

**Behavior change.** None for any other case.

**Failure mode and rollback.** If the Sod profiles disagree with the exact
solution by > 10% on any variable, do not attempt fixes inside Pass 192.
Capture the disagreement, file it as Pass 192 verdict, and open Pass 192b for
the specific failure mode (e.g. "Pass 192b: contact discontinuity smears
because thermal Pr is too low").

### Pass 193 — 2-D Riemann problems (Schulz-Rinne)

**Mechanism added.** `CASES/Riemann_2D_config03/` and `CASES/Riemann_2D_config12/`.
These are 2-D-thin (`nz=1` padded to BLOCK_SIZE) cases that test
shock-shock and shock-contact interactions. Configurations 3 and 12 from
Schulz-Rinne et al. (1993) are the standard SOTA test set.

**Verification.** Visual: density contours at `t=0.3` should match the
published Schulz-Rinne / Lax-Liu structures. Quantitative: shock-angle
recovery within 2° of analytical for the oblique shock segments.

**Gate.** Independent case folders. No config switch elsewhere.

### Pass 194 — Compressible isentropic vortex

**Mechanism added.** `CASES/Isentropic_Vortex/`: the analytical isentropic
vortex of Spiegel et al. on a periodic domain. The vortex advects with the
freestream and should not generate entropy. Errors here directly measure
artificial dissipation of the collision operator + AMR coupling on a
non-trivial compressible field.

**Verification.** Compute `Δs = log(p/ρ^γ) − log(p_ref/ρ_ref^γ)` per cell at
`t = T_advect` (one box length). Target: `‖Δs‖_∞ ≤ 1e-3` (lattice units).

**Gate.** Independent case.

### Pass 195 — NSCBC characteristic outflow boundary condition

**Mechanism added.** Replace the current X+ outlet (sponge + bounce-back into
free-stream) with a Navier-Stokes Characteristic Boundary Condition (Poinsot
& Lele 1992) that locally decomposes the outgoing populations into
characteristic waves and sets the incoming acoustic wave to zero (perfectly
non-reflecting) or to a target back-pressure (partially reflecting).

**Why it matters.** At Ma > 1 the existing sponge cannot absorb the
left-going acoustic mode cleanly because that mode propagates upstream at
`u − cs`. Any reflected wave re-enters the active domain and contaminates Cd
measurements.

**Gate.** `advanced.boundary.outlet_nscbc.enabled: false` (default off). When
off, the existing sponge behavior is bit-identical. When on, the sponge
remains as a final-cell safety net but only its outermost 2 lattice cells
operate.

**Verification.** Re-run the Pass 192 Sod case with NSCBC instead of sponge.
The outflow reflection signature in `ρ(x,t)` at the outflow boundary should
drop by ≥ 2 orders of magnitude relative to the sponge run.

### Pass 196 — Compressible wall model (Van Driest transform)

**Mechanism added.** Extend the equilibrium wall-model law-of-the-wall in
[src/collision/wall_model.jl] (...if present; otherwise within the
`apply_bouzidi_correction` thermal sub-step) with the Van Driest density
transform: `u_VD = ∫ √(ρ/ρ_w) du`. For low-Mach flows this collapses to the
existing law of the wall to machine precision. For supersonic boundary
layers it gives the correct `u⁺(y⁺)` profile that Trettel & Larsson (2016)
verified against DNS up to Ma ≈ 5.

**Gate.** `advanced.boundary.wall_model.compressible_transform: false`
(default off). When off, behavior is unchanged. When on and the local
y⁺-sampled Mach number exceeds 0.3, the Van Driest transform applies; below
that threshold it short-circuits to the existing law of the wall.

**Verification.** Add `CASES/Compressible_BL_Trettel/` (flat-plate at Ma=2,
adiabatic wall), compare recovered `u_VD⁺(y⁺)` against Trettel & Larsson DNS
data table. Target: within 5% across the log region.

### Pass 197 — Shock sensor + localized artificial viscosity

**Mechanism added.** Per-cell shock-cell flag from the Pass 190 `|∇ρ|/ρ · dx`
diagnostic — when this exceeds a threshold (`0.15` default), the cell
receives a localized bulk viscosity ramp on top of the usual `ν_lattice`.
The bulk viscosity is added as an extra diagonal contribution to the
post-collision stress, *not* by changing `τ`, so it does not affect
non-shock cells anywhere. This is the Ducros-style sensor used in DG /
FV-RKDG schemes adapted to LBM.

**Why it matters.** Without it, strong shocks (Ma > 1.5) are smeared over
3–5 cells by the entropic α-solver alone. With it, shocks are crisped to
1–2 cells at no cost to smooth-region accuracy.

**Gate.** `advanced.numerics.shock_capture.enabled: false` and
`advanced.numerics.shock_capture.threshold: 0.15`,
`advanced.numerics.shock_capture.bulk_viscosity_max: 0.05`. All default off /
conservative.

**Verification.** Re-run Pass 192 Sod and Pass 193 Riemann; shock-front
thickness in the density profile should drop from ~4 cells to ~1.5 cells.
No new entropy generation in the Pass 194 isentropic vortex case.

### Pass 198 — Refresh CLAUDE.md DDF section to match reality

**Mechanism.** Documentation-only pass. The "Double Distribution Function
(DDF) — Thermal Field" section of CLAUDE.md describes the advection-diffusion
form `g_eq = w_k T (1 + 3·c·u)` and the source-term-free thermal kernel.
That is the **legacy** path (D3Q27, `Cv = 0` branch). The production D3Q39
path uses the Frapolli `g_eq = (Cv − D·cs²/2)·T·f_eq` form with
energy-recovery `T = (E_kin − ρ|u|² + 2·Σg) / (2ρ·Cv)`. Document both,
mark which is active when, and reference the kernel source.

---

## 3. What this plan deliberately does **not** do

- **No silent default flips.** Pass 191 may recommend enabling NSCBC or the
  Van Driest transform on the production ONERA M6 case; that recommendation
  is appended here, but the actual flip is a separate, dedicated pass with
  its own A/B verdict.
- **No collision-operator changes.** The Frapolli + entropic + adaptive ω₄
  stack is already SOTA-class. The hypothetical Tier-3 hypersonic D3Q103
  rewrite stays in the separate `SOTA_ROADMAP.md` (item 5 / Tier 3).
- **No multi-GPU / mixed-precision work.** Those are in the main
  `SOTA_ROADMAP.md`; this plan is scoped to **compressible-physics correctness
  and demonstration**, not capacity / performance.
- **No new shock-capturing scheme until Pass 190 measures the residual.** If
  Pass 191 shows the Frapolli stack is already crisp enough on a 2D Riemann
  problem, Pass 197 is unnecessary.

---

## 4. Sequencing

```
Pass 190 (diagnostic — in flight)
   │
   ▼
Pass 191 (analysis verdict)
   ├──► Pass 192 (Sod) ──► Pass 193 (Riemann) ──► Pass 194 (vortex)
   │                                                       │
   │                                          (results gate further work)
   │                                                       │
   ▼                                                       ▼
Pass 195 (NSCBC, low risk for transonic)           Pass 197 (shock sensor, only if 192/193 demand it)
   │
   ▼
Pass 196 (Van Driest, only if Ma_local > 0.3 on the active case)
   │
   ▼
Pass 198 (CLAUDE.md DDF refresh — small, can land anytime)
```

The whole sequence is ~6-10 weeks once Pass 190 lands (each item is 1-2 weeks
in isolation, validation passes 192-194 share infrastructure).

---

## 5. Active follow-ups

- Pass 190 implementation: see "Active iteration" log in `TODO.md` and the
  next `NEXT_SESSION.md` entry.
- This plan is the *compressible* compendium. The transonic / AMR / multi-GPU
  / dynamic-SGS items are in [SOTA_ROADMAP.md](../SOTA_ROADMAP.md), which
  links back here at item 13 (Total Energy Formulation) and item 5
  (Supersonic D3Q39 demonstration).
