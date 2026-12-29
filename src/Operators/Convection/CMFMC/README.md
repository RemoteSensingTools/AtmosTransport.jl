# CMFMC

GEOS CMFMC and DTRAIN convection: direct interface transport and the
conservative matrix form that derives rates for the TM5 solve.

## Depends on

Architectures, Grids, State, MetDrivers and parent Convection storage/interfaces. TM5 supplies its matrix solve and column ledger.

## Used by

The Convection facade, Models, StepPlans, Adjoints, the CUDA extension (workgroup
size) and focused convection tests.

## Shared helpers owned here

Public operator and workspace names are re-exported through Convection.
The following numerical and validation helpers are shared with the reverse
dispatch or the sibling family; the forward implementation owns their arithmetic.

# shared: _CMFMC_CS_WORKGROUP_CUDA, _cmfmc_cloud_base, _cmfmc_cs_panel_column_single_adjoint_kernel!, _cmfmc_cs_workgroupsize, _cmfmc_dtrain_array, _cmfmc_matrix_synthetic_forcing, _cmfmc_tiny, _get_or_compute_n_sub!, _refresh_cmfmc_matrix_rates!, _require_edge_cloud_base

## Forward<->adjoint mirrors

`adjoint_kernels.jl` transposes the forward column in `cmfmc_kernels.jl`. The reverse
keeps the forward tiny-mass guards, cloud-base scan and Kahan sums, and GEOS-Chem's
cloud-base order (the cloud-base layer takes the sub-cloud exchange through its bottom
edge after the updraft has entrained it; manual: "The RAS column update").
`test/core/test_cmfmc_ras_cloud_base.jl` checks the forward against a literal port of
GEOS-Chem's routine and the reverse against the forward's column matrix. LL/RG
columns stay separate from CS because clamp and archived cloud-base support
differ. Those differences require a stated-delta follow-up.

## File map

- `CMFMC.jl`: module imports and exports.
- `workspace.jl`: CMFMCWorkspace, CFL cache and Adapt.
- `CMFMCConvection.jl`: direct operator, validation and topology dispatch.
- `cmfmc_kernels.jl`: CFL scans and direct LL/RG/CS transport.
- `CMFMCMatrixConvection.jl`: rate cache and delegation to TM5.
- `cmfmc_matrix_kernels.jl`: shared rate-derivation body and topology wrappers.
- `adjoint_kernels.jl`: transpose of the direct CS column.

Architectures owns host_array staging and fill_zero! for empty rate storage.
Their copy and per-array fill policies are unchanged.
