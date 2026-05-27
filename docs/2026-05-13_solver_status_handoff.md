# Solver Status Handoff - 2026-05-13

This report captures the current state of the LUDWIG AMR solver work, the evidence behind the latest changes, the active run, and practical next steps for a future session.

## Executive Status

The solver is still in active stabilization. The dominant problem is not a simple visualization artifact: several passes showed visible AMR-box imprinting, top-bottom asymmetry in YZ slices, and nonphysical alternating red/blue vorticity near the ONERA M6 wing and wake. Raw interface jump diagnostics improved substantially in pass162, but the flow slices still showed a short-wavelength mode around wall-adjacent and near-wake regions.

The latest code change prepared pass163. It targets a concrete source found in the code audit: wall-adjacent velocity-gradient closures and Bouzidi wall interpolation could read solid-cell state as if it were valid fluid support. This can seed alternating vorticity and high-pass artifacts even when coarse/fine AMR face jumps look numerically small.

## Active Run

Pass163 is currently running unless it has completed since this report was written.

- Case: `CASES/ONERAM6_M0_8395`
- Output directory: `CASES/ONERAM6_M0_8395/RESULTS_stab_pass163_fluid_wall_grad_bouzidi_guard_6000_vram90_sr352`
- Config: `CASES/ONERAM6_M0_8395/config.yaml`
- Stdout log: `CASES/ONERAM6_M0_8395/run_pass163_6000_sr352_stdout.log`
- Stderr log: `CASES/ONERAM6_M0_8395/run_pass163_6000_sr352_stderr.log`
- PID at launch: `28164`
- Launch time: 2026-05-13 11:19:29 local time
- Resolution setting: SR352
- Time steps: 6000
- Slice cadence: every 100 steps
- Ramp steps: 1500
- Domain size at launch: about 5.05 million cells
- GPU state at first check: 99 percent utilization, about 6261 MB of 8188 MB in use

Monitor commands:

```powershell
Get-Process -Id 28164 -ErrorAction SilentlyContinue
Get-Content CASES\ONERAM6_M0_8395\run_pass163_6000_sr352_stdout.log -Tail 80
Get-Content CASES\ONERAM6_M0_8395\run_pass163_6000_sr352_stderr.log -Tail 80
nvidia-smi
```

If the first step-100 slices already show a severe regression, stop only the active Julia PID after confirming it is still the pass163 process:

```powershell
Stop-Process -Id 28164
```

Two older Julia processes were observed earlier with no GPU memory use. They were left alone because they may belong to unrelated or idle work. Do not kill them without checking.

## Latest Evidence

The immediate trigger was the detail crop from:

`CASES/ONERAM6_M0_8395/RESULTS_stab_pass162_xface_pressure_neutral_6000_vram90_sr352/slice_vorticity_000100_YZ.png`

The crop showed nonphysical alternating-sign vorticity around the wing trailing region and wake. The companion velocity high-pass YZ slice also showed short-wavelength alternating content, so the problem was not only a vorticity postprocessing issue.

Useful pass162 numeric diagnostics:

- L1/L2 mean abs density jump: `1.23e-05`
- L1/L2 mean abs velocity jump: `3.11e-05`
- L2/L3 mean abs density jump: `6.89e-06`
- L2/L3 mean abs velocity jump: `7.53e-06`
- L3/L4 mean abs density jump: `3.86e-06`
- L3/L4 mean abs velocity jump: `5.21e-06`
- YZ seam owner/plain x: `5.120e-06 / 9.953e-08`
- YZ seam owner/plain y: `3.123e-06 / 1.330e-07`

Interpretation: direct AMR face jumps had improved, but owner-composited slices and wall-adjacent flow still carried coherent interface and alternating-mode artifacts.

## Latest Code Changes

The pass163 patch makes velocity-gradient closures fluid-aware and guards wall interpolation against invalid solid support.

Changed files:

- `src/collision/physics_utils.jl`
- `src/collision/kernel_entropic_d3q39.jl`
- `src/collision/kernel_thermal.jl`
- `src/collision/kernel_entropic.jl`
- `src/collision/kernel_cumulant.jl`
- `src/collision/kernel_regularized_bgk.jl`
- `src/geometry/bouzidi_kernel.jl`
- `src/collision/timestep.jl`
- `CASES/ONERAM6_M0_8395/config.yaml`
- `TODO.md`

Specific changes:

- Added fluid-aware neighbor velocity sampling in `physics_utils.jl`.
- Added `compute_velocity_gradients_fluid(...)` for single-level kernels.
- Added `compute_velocity_gradients_amr_fluid(...)` for AMR-aware gradient closures.
- Updated D3Q39 flow HRR/WALE closure to use obstacle-aware AMR gradients.
- Updated thermal SGS closure to use obstacle-aware AMR gradients.
- Updated older entropic, cumulant, and regularized BGK kernels to use obstacle-aware local gradients.
- Updated Bouzidi correction so the `q < 0.5` behind-sample is used only when that support cell is fluid. If support is solid or missing, the correction falls back to local fluid state instead of importing solid-cell distributions.
- Updated timestep calls to pass the obstacle mask into Bouzidi correction.
- Advanced the ONERA M6 output directory to pass163.

Verification after code changes:

```powershell
julia --project=src test\runtests.jl
```

Result: 52 tests passed. A repeated `fatal: not a git repository` message is expected in this workspace because provenance code queries git metadata from a non-git tree.

## Why Pass163 Matters

Earlier work focused heavily on AMR face transfer symmetry, pressure/rho neutrality, directional damping, and macro closure across x faces. That improved some measured jumps but did not remove the visible artifact family. The remaining alternating vorticity near the wing is consistent with invalid wall-adjacent stencil support:

- A derivative closure samples neighbor velocity.
- Near a Bouzidi wall, the neighbor can be a solid or masked cell.
- The solid cell can contain stale, default, or otherwise nonphysical distributions.
- The closure converts that into gradients, SGS terms, HRR moments, or thermal forcing.
- Vorticity then amplifies it into alternating red/blue bands.

Pass163 directly removes that invalid stencil path. If pass163 improves the near-wing alternating mode but leaves distant rectangular interfaces, the next target should be pure AMR transfer/compositing. If pass163 does not improve the near-wing alternating mode, inspect Bouzidi link classification, geometry aliasing at the stair-stepped trailing edge, and vorticity derivative stencils.

## First Assessment For The Next Session

Let pass163 reach at least step 100, then inspect:

- `slice_vorticity_000100_YZ.png`
- `slice_velocity_highpass_000100_YZ.png`
- `slice_schlieren_000100_YZ.png`
- `slice_velocity_000100_YZ.png`
- `slice_temperature_000100_YZ.png`
- `slice_amr_rho_jump_000100_YZ.png`
- `slice_velocity_highpass_000100.png`
- `slice_vorticity_000100.png`

Compare primarily against pass162 and pass155:

- `RESULTS_stab_pass162_xface_pressure_neutral_6000_vram90_sr352`
- `RESULTS_stab_pass155_flow_424_tensor_wall_clamp_100_sr256`

Key questions:

- Did the red/blue alternating vorticity near the wing and wake weaken?
- Did the upper/lower YZ AMR-boundary brightness become more symmetric?
- Did pass163 introduce new density, temperature, or velocity jumps at AMR boundaries?
- Are artifacts tied to actual cell ownership boundaries or to rendered slice compositing?

## Current Solver Map

Important entry and orchestration files:

- `src/main.jl`: main case driver and CUDA initialization.
- `src/Project.toml`: Julia environment.
- `src/dependencies.jl`: package and module wiring.
- `CASES/ONERAM6_M0_8395/config.yaml`: current ONERA M6 run configuration.

Collision and physics:

- `src/collision/timestep.jl`: timestep orchestration, collision calls, Bouzidi application, AMR synchronization order.
- `src/collision/kernel_entropic_d3q39.jl`: main high-order D3Q39 flow kernel currently relevant to ONERA M6.
- `src/collision/kernel_thermal.jl`: thermal collision and SGS closure.
- `src/collision/physics_utils.jl`: shared helpers, velocity gradients, AMR gradient sampling, SGS math.
- `src/collision/kernel_entropic.jl`, `src/collision/kernel_cumulant.jl`, `src/collision/kernel_regularized_bgk.jl`: older or alternate collision paths.

Geometry and walls:

- `src/geometry/bouzidi_kernel.jl`: Bouzidi wall interpolation and correction.
- `src/geometry/`: geometry setup and obstacle handling.

AMR:

- Search with `rg -n "AMR|halo|restrict|prolong|sync|interface|owner" src`.
- Most recent symptoms point at the interaction between AMR transfer, owner-local rendering, and wall-adjacent closure stencils.

Diagnostics and postprocessing:

- Slice outputs live under `CASES/ONERAM6_M0_8395/RESULTS_*`.
- `PREPOST/amr_viewer.html`: browser-based viewer for AMR output.
- `tools/convergence_study.jl`: convergence helper.
- `tools/strouhal_analysis.jl`: wake frequency helper.
- `tools/generate_cylinder_stl.jl`: geometry helper.

Useful search commands:

```powershell
rg -n "compute_velocity_gradients|Bouzidi|apply_bouzidi|obstacle" src
rg -n "rho_jump|velocity_highpass|schlieren|vorticity|YZ" src tools CASES\ONERAM6_M0_8395
rg -n "restrict|prolong|halo|ghost|interface|owner|coarse|fine" src
```

## Important Output Folders

Recent folders that matter:

- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass163_fluid_wall_grad_bouzidi_guard_6000_vram90_sr352`
  - Active pass testing fluid-aware closure gradients and guarded Bouzidi behind-sampling.
- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass162_xface_pressure_neutral_6000_vram90_sr352`
  - Best recent numeric AMR jump reduction, but showed nonphysical alternating vorticity in YZ near wing.
- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass161_xface_stronger_macro_6000_vram90_sr352`
  - Longer SR352 run with obvious artifacts by step 800.
- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass156_xface_macro_closure_100_sr256`
  - Density jump YZ diagnostic target.
- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass155_flow_424_tensor_wall_clamp_100_sr256`
  - Very asymmetric velocity high-pass and worsening vorticity.
- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass153_singleface_rho_alpha70_directional_100_sr256`
  - Velocity and temperature slices made AMR interfaces visibly obvious.
- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass149_transverse_oblique_shell_100_sr256`
  - Earlier vorticity and schlieren artifacts, useful regression reference.
- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass143_transverse_shell_sync_100_sr256`
  - Clear top-bottom YZ schlieren asymmetry.
- `CASES/ONERAM6_M0_8395/RESULTS_stab_pass141_xface_pure_yz_no_wall_sponge_100_sr256`
  - Velocity and density jumps in YZ were discussed as suspect.

## Recommended Next Diagnostics

1. Add a native numerical parity diagnostic for top/bottom and left/right AMR interfaces.
   - Do not rely only on images.
   - For every AMR box, compute mirrored statistics for normal velocity, tangential velocity, density, temperature, and pressure-equivalent variables.
   - Report mean, max, rms, signed mean, and odd/even asymmetry.

2. Add Bouzidi link-support diagnostics near the ONERA surface.
   - Count `q < 0.5` links using behind samples.
   - Count `q < 0.5` links falling back because behind support is solid or out of range.
   - Report counts per direction and per YZ half above/below the midplane.
   - This will reveal whether wall treatment itself is asymmetric.

3. Add a local trailing-edge dump.
   - For a small YZ or XZ window around the wing trailing edge, dump obstacle mask, owner level, q value, velocity, density, and selected populations.
   - Alternating vorticity can be diagnosed much faster from a small numeric table than from full images.

4. Audit vorticity derivative stencils.
   - Ensure vorticity calculation does not cross obstacle cells, AMR ownership gaps, or level transitions without controlled one-sided or masked support.
   - If velocity high-pass improves but vorticity remains striped, this becomes the first suspect.

5. Audit owner-local slice compositing separately from solver state.
   - Generate the same YZ slice using pure owner-local data and a continuous same-level probe where possible.
   - If only owner rendering shows seams, fix postprocessing/compositing. If raw state probes show seams, fix solver coupling.

## Candidate Fixes Depending On Pass163

If pass163 reduces alternating vorticity near the wall:

- Keep the fluid-aware gradient path.
- Add diagnostics to prove no closure reads solid support.
- Tighten wall-adjacent SGS/HRR activation: reduce or disable high-order closure in the first one or two fluid cells next to Bouzidi walls if needed.

If pass163 does not reduce near-wall alternating vorticity:

- Inspect Bouzidi geometry aliasing and link classification at the trailing edge.
- Add a symmetric wall-link report by lattice direction.
- Consider local smoothing or reconstruction of q/normal only if diagnostics show grid-staircase discontinuity.

If pass163 fixes near-wall vorticity but rectangular AMR seams remain:

- Revisit AMR coupling and ownership.
- Verify that top and bottom interfaces use identical formulas with only the normal direction sign changed.
- Verify that left and right interfaces are equivalent.
- Check for off-by-one coarse/fine index mapping, especially around inclusive/exclusive bounds.
- Check ghost/halo update ordering relative to collision, streaming, wall correction, restriction, prolongation, thermal update, and diagnostics.

If temperature keeps showing strong box imprinting:

- Inspect thermal AMR transfer independently from flow transfer.
- Ensure thermal and flow ownership maps are identical or intentionally different.
- Verify no thermal fallback or boundary sponge has direction-biased indexing.

## Expected Clean-Run Criteria

A satisfactory near-term run should show:

- No bright continuous AMR rectangles in ordinary velocity slices.
- No strong top-bottom difference in YZ schlieren across equivalent AMR boundaries.
- No red/blue checker or alternating vorticity bands near the wing unless physically tied to resolved shear.
- Density jumps across AMR faces small enough not to be visually dominant.
- Temperature slices without large box-imprinted bias at early time.
- Similar artifact intensity on mirrored top/bottom and left/right interfaces when geometry and flow symmetry allow.

## Practical Notes For Future Work

- Use `rg` for search.
- Use `apply_patch` for manual edits.
- Avoid broad refactors while this artifact family is still being isolated.
- Keep pass names descriptive and update `config.yaml` output directories before launching.
- Preserve old result folders; they are the regression history.
- The workspace is not a git repository, so provenance git warnings are expected.
- Before launching a long run, run `julia --project=src test\runtests.jl`.
- When launching a long run, store stdout/stderr logs under `CASES/ONERAM6_M0_8395`.

## Discoverability

Start the next session with:

- `NEXT_SESSION.md`
- `docs/README.md`
- `docs/2026-05-13_solver_status_handoff.md`
- `CASES/ONERAM6_M0_8395/NEXT_SESSION.md`
- `TODO.md`

