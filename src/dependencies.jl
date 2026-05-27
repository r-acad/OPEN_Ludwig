using LinearAlgebra
using Printf
using WriteVTK
using Dates
using StaticArrays
using KernelAbstractions
using CUDA
using Adapt
using Base.Threads
using YAML
using Atomix
using Plots

include("io/config_loader.jl")
include("solver/physics_scaling.jl")

println("[Init] Modules loaded")

include("collision/lattice.jl")

include("geometry/geometry.jl")       # Geometry module (STL loading, mesh structs)
using .Geometry

include("geometry/blocks.jl")         # BlockLevel, SolverMesh, BLOCK_SIZE
include("geometry/bouzidi_common.jl") # BouzidiDataSparse, helpers
include("geometry/bouzidi_math.jl")   # Ray-triangle intersection
include("geometry/bouzidi_setup.jl")  # Q-map computation
include("geometry/bouzidi_kernel.jl") # Bouzidi boundary-condition kernel
include("geometry/bouzidi_diagnostic.jl") # CPU one-shot wall-link symmetry report
include("geometry/bouzidi_ff_diagnostic.jl") # Pass 192: per-cell q<0.5 f_ff fallback audit
include("geometry/bouzidi_missed_link_diagnostic.jl") # Pass 193: skipped q-link solid-upstream audit
include("geometry/intersection_utils.jl") # Shared triangle/AABB helpers
include("geometry/domain_topology.jl")# Active blocks, halo, neighbor tables
include("geometry/amr_interface_registry.jl") # CPU AMR face/edge/corner topology registry
include("geometry/amr_decomposed_transfer.jl") # Diagnostic decomposed AMR transfer buffers
include("geometry/amr_staged_transfer.jl") # Diagnostic Palabos-style staged AMR transfer buffers
include("geometry/amr_recomposition_preview.jl") # Diagnostic staged AMR recomposition preview
include("geometry/amr_live_preview_compare.jl") # Diagnostic live-vs-staged AMR population comparison
include("geometry/domain_generation.jl") # Voxelization, flood fill, sponge, wall distances
include("geometry/domain.jl")         # Multi-level domain orchestration

const KAPPA        = 0.41f0
# Speed of sound squared — set at startup based on LATTICE_TYPE
# D3Q27: cs² = 1/3, D3Q39: cs² = 2/3
global CS2_PHYSICS::Float32  = 1.0f0 / 3.0f0
global CS4_PHYSICS::Float32  = CS2_PHYSICS * CS2_PHYSICS

include("collision/physics_utils.jl")          # Equilibrium, gradient helpers, noise
include("collision/physics_interpolation.jl")  # Coarse→fine rescaling interpolation
include("collision/amr_coupling.jl")           # Fine→parent restriction after subcycling
include("collision/physics_kernels.jl")        # Stream-collide WALE kernel
include("collision/kernel_pi_neq.jl")           # Diagnostic Π_neq stress tensor
include("collision/kernel_thermal_filter.jl")    # Post-recovery T laplacian filter (AMR banding fix)
include("collision/timestep.jl")               # perform_timestep_v2!, build_lattice_arrays_gpu

include("io/diagnostics.jl")
include("io/diagnostics_vram.jl")
include("io/diagnostics_thermal_interface.jl")

include("forces/structs.jl")         # ForceData
include("forces/surface.jl")         # Surface stress mapping & integration
include("forces/io.jl")              # Force CSV / VTK output

include("io/io_vtk.jl")
include("io/io_slice.jl")
include("io/amr_viz.jl")
include("io/analysis_summary.jl")
include("io/provenance.jl")  # Solver version, git hash, host, GPU, full config dump

include("solver/multi_gpu.jl")
include("solver/solver_control.jl")
