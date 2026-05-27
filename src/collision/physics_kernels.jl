# ==============================================================================
# COLLISION OPERATOR REGISTRY
# ==============================================================================
# This file includes all available collision operator kernels and provides
# the dispatch function used by the timestep driver.
#
# To add a new collision operator:
#   1. Create a new file: kernel_<name>.jl  (copy an existing one as template)
#   2. Define a kernel function: stream_collide_<name>!(...)
#      with the SAME signature as the existing kernels
#   3. Include the file below
#   4. Add a dispatch entry in `get_collision_kernel`
#   5. Add the operator symbol to VALID_COLLISION_OPERATORS in config_loader.jl
# ==============================================================================

using KernelAbstractions

# --- Include all operator kernels ---
include("kernel_regularized_bgk.jl")
include("kernel_cumulant.jl")
include("kernel_entropic.jl")
include("kernel_regularization_d3q39.jl")   # RR-LBM Hermite projection (Latt-Chopard 2006, Coreixas 2017)
include("kernel_svv_yz_d3q39.jl")            # SVV Y-Z bi-Laplacian (Tadmor 1989, Karamanos 2000)
include("kernel_entropic_d3q39.jl")
include("kernel_equilibrium_d3q39.jl")
include("kernel_thermal.jl")

# --- Kernel dispatch ---
"""
    get_collision_kernel(operator::Symbol, backend)

Return the compiled kernel function for the given collision operator.
All kernels share an identical call signature so the timestep driver
can use them interchangeably.

Supported operators:
  - :regularized_bgk  — Regularized BGK with WALE LES (D3Q27 only)
  - :cumulant          — Cumulant collision (D3Q27 only)
  - :entropic          — KBC entropic multi-relaxation (D3Q27)
  - :entropic (D3Q39)  — KBC with numerical equilibrium (auto-selected when LATTICE_TYPE == :d3q39)
"""
function get_collision_kernel(operator::Symbol, backend)
    if operator == :regularized_bgk
        if LATTICE_TYPE == :d3q39
            error("[Collision] Regularized BGK is not compatible with D3Q39 lattice. " *
                  "D3Q39 requires collision_operator: entropic")
        end
        return stream_collide_regularized_bgk!(backend)
    elseif operator == :cumulant
        if LATTICE_TYPE == :d3q39
            error("[Collision] Cumulant operator is not compatible with D3Q39 lattice. " *
                  "The Chimera transform requires 3×3×3 (D3Q27) structure. " *
                  "D3Q39 requires collision_operator: entropic")
        end
        return stream_collide_cumulant!(backend)
    elseif operator == :entropic
        if LATTICE_TYPE == :d3q39
            return stream_collide_entropic_d3q39!(backend)
        else
            return stream_collide_entropic!(backend)
        end
    else
        error("[Collision] Unknown operator: :$operator. " *
              "Valid options: :regularized_bgk, :cumulant, :entropic")
    end
end