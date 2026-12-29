# [Architecture tour](@id Architecture-tour)

This page explains the shape of AtmosTransport before the detailed pages
introduce grids, state, operators, and binary fields. It is written for model
users first; source-code pointers are collected at the end.

## Two programs, one contract

AtmosTransport deliberately separates expensive meteorology preparation from
the repeated transport calculation:

```mermaid
flowchart TB
    subgraph offline[Offline preprocessing]
        RAW[ERA5 GRIB or GEOS NetCDF]
        READ[Typed meteorology reader]
        TRANSFORM[Vertical and horizontal transforms]
        BALANCE[Dry-air conversion and mass balance]
        VERIFY[Replay and positivity gates]
        RAW --> READ --> TRANSFORM --> BALANCE --> VERIFY
    end

    VERIFY --> BINARY[Version-4 transport binary]

    subgraph runtime[Runtime]
        CONFIG[Run TOML]
        DRIVER[TransportBinaryDriver]
        GRID[AtmosGrid]
        STATE[Tracer and air-mass state]
        OPERATORS[Advection + optional physics]
        MODEL[TransportModel]
        SIM[DrivenSimulation]
        OUTPUT[NetCDF or ATMSNAP]
        CONFIG --> OPERATORS
        CONFIG --> STATE
        BINARY --> DRIVER
        DRIVER --> GRID
        DRIVER --> STATE
        GRID --> MODEL
        STATE --> MODEL
        OPERATORS --> MODEL
        MODEL --> SIM
        DRIVER --> SIM
        SIM --> OUTPUT
    end
```

The **transport binary** is the boundary between those programs. It is not a
generic data dump: its header declares topology, vertical coordinate, time
windows, mass basis, flux semantics, optional physics payloads, and the exact
substep schedule. The current reader accepts versions 4 and 5; version 5 adds
only the flux-construction identity to the header.

This split keeps runtime I/O predictable and makes preprocessing assumptions
auditable. The cost is that a real-data run cannot start from raw wind files;
they must first be turned into a verified binary.

## The five runtime objects

| Object | Plain-language role | Usually created by |
|---|---|---|
| `TransportBinaryDriver` | Memory-maps forcing and loads one meteorological window at a time. | `run_driven_simulation` |
| `AtmosGrid` | Combines horizontal topology, hybrid-pressure levels, architecture, and planet constants. | Reconstructed from the binary header |
| `CellState` or `CubedSphereState` | Stores air mass and conservative `mixing ratio × carrier-air-mass` tracer fields. | Initial-condition builder |
| `TransportModel` | Bundles state, grid, face fluxes, operators, and reusable workspaces. | Runtime physics recipe |
| `DrivenSimulation` | Connects model and driver, refreshes forcing, and advances windows/substeps. | High-level runner |

For normal runs, you configure these objects indirectly through TOML and call:

```bash
julia --project=. scripts/run_transport.jl my_run.toml
```

For custom experiments, the same construction is available through
`run_driven_simulation(cfg)` or the lower-level public API.

## Configuration becomes types

A TOML file is intentionally untyped text:

```toml
[advection]
scheme = "slopes"

[diffusion]
kind = "none"
```

At the runtime boundary, AtmosTransport validates those strings and constructs
typed specifications and operators such as `SlopesScheme()` and
`NoDiffusion()`. Unsupported combinations fail before stepping—for example,
requesting TM5 convection against a binary without the four TM5 convection
fields.

Inside the model loop, Julia's multiple dispatch chooses methods from the
concrete operator, grid, state, numeric type, and architecture. The result is
one user-facing workflow without a chain of topology strings or backend
conditionals in every kernel.

## Execution backends

`[architecture] backend` accepts `"cpu"`, `"cuda"`, `"rocm"`, `"metal"`, or
`"auto"`. GPU runtimes are optional package extensions. ROCm uses AMDGPU.jl
and supports Float32 and Float64; Metal requires Float32. ROCm hardware
validation on MI300X/MI355X is pending. See the [ROCm runbook](../development/rocm.md)
for installation, opt-in smoke checks, and profiling. Auto detection tries
Metal → CUDA → ROCm on macOS, and CUDA → ROCm on Linux and other hosts,
stopping at the first functional runtime.

On the CPU, KernelAbstractions compiles the kernels with PoCL and runs them on
Julia's threads (`julia --threads=N`). PoCL keeps the compiled kernels in
`~/.cache/pocl`; set `POCL_CACHE_DIR` before starting Julia to put them
elsewhere. Arithmetic in such a kernel (`+`, `-`, `*`, `/`, `sqrt`, `fma`,
`min`, `max` and the literal powers `x^-2` to `x^3`) gives the same bits as the
same expression in Julia host code, and the compensated sums stay error-free.
Two things differ. `muladd` always rounds once in a kernel on a CPU with FMA
instructions, while Julia host code rounds once or twice, depending on the
surrounding expression; the model's kernels use `fma` where one rounding is
meant. And `exp`, `log`, `cbrt`, the trigonometric functions and all other
powers, with integer exponents too, come from PoCL's math library. They can
differ from Julia's by a few units in the last place, and the difference can
depend on the workgroup size, which depends on the number of threads when the
backend chooses it.

The production kernels that need such functions (the GEOS-Chem non-local and
TM5 `Calc_Kzz` diffusivities and the surface pressure of the spectral
preprocessor) are therefore run on the CPU as threaded loops over the same
column code (`launch_or_loop!`), so CPU model results do not depend on PoCL's
math library. The pointwise cubed-sphere synthesis that tests and a benchmark
use for comparison (`cs_exact_point_kernel!`) is an ordinary kernel and calls
PoCL's `sincos`.

## Cubed-sphere kernels

The default is `[architecture] cs_kernels = "direct"`. Set it to `"packed"`
to group work within a sweep. Both choices retain the same time steps, panel
seams and midpoint between the two vertical sweeps.

| Operation | When packed | Work shared |
|---|---|---|
| FV3 vertical profile | Even tracer count | Two tracers share the elimination coefficients for the air column. Each retains its own reconstruction and limiter. |
| Monotone PPM in Y | Panel width divisible by three, halo width at least three | Three rows share four face fluxes. |
| Halo exchange | CUDA FP32 through C90 | Air, tracers and rotated corners share a launch. |
| Profile emissions | Above C90 | Skip leading zero shares in the compensated update after checking the entire column. |

Other cases use the ordinary calculation. When using Julia directly, select
the policy on the task that advances the simulation.

```julia
using AtmosTransport
using AtmosTransport.Architectures: with_cs_kernels, PackedCSKernels

with_cs_kernels(PackedCSKernels()) do
    run!(sim)
end
```

The scope also works around a footprint calculation. It restores the previous
choice on exit. An explicit TOML choice takes precedence. To change step
counts separately, see [sweep-based preprocessing](../preprocessing/overview.md#Optional-sweep-based-step-selection).
Use the same meteorology files for forward and adjoint calculations.

CUDA Graphs are an independent experiment, disabled by default. To try
replay on one CUDA stream with fixed buffers, wrap the run in
`AtmosTransport.Operators.Advection.with_sweep_replay(f, CUDA.CUDABackend(); enabled = true)`.
The result contains `value` and `stats`. Each half of an eligible interior
step warms up before capture. Boundary steps, profiling and adjoint recording
use ordinary launches. Check the hit count before interpreting a timing.

## Kernels written once, fused by dispatch

Work that runs independently at every index of a block can be written as a
*point operation*: a small struct (`<: AbstractPointOp` in `Architectures`)
with an `index_space` and an `apply_point!` body for one index. The same body
runs as one GPU kernel or as a loop on the CPU (an operation with much work per
index, such as the cubed-sphere surface-flux column walk, declares
`host_parallel` and runs as the kernel on the CPU backend's threads instead).
Operations compose by type:

- `Fused(ops...)` combines independent operations (disjoint writes, no
  cross reads; for example the 24 panel edges of a cubed-sphere halo
  exchange). How it runs depends on the backend (below);
- `Sequence(ops...)` launches dependent operations in order with one
  synchronization (the corner fill, which reads the filled edges).

How a backend launches a `Fused` set is its `fusion_policy`: one kernel with a
trailing slot index by default (fastest on CUDA, where these kernels are bound
by launch latency), or one launch per operation on that operation's
`bound_context` (Metal, where that is faster; the halo operations bind their
panel arrays there).

Fusing changes only how work is launched; every index performs the same
arithmetic, so results do not change. The cubed-sphere halo exchange is built
this way. With the default policy (CUDA) that is one launch for all 24 panel
edges, a second for the corners when a sweep direction asks for them, and one
synchronization; on Metal, 24 edge and 6 corner launches with bound arrays and
one synchronization. Before, a 3-D field took 24 edge launches and 6 corner
launches (one per panel, filling its four corners), and a packed tracer field
6 edge launches (one per panel) and 6 corner launches, with a synchronization
after the edges and after the corners. Measured on an NVIDIA L40S for a C90
field with 72 levels in Float32 (edges, corners and synchronization), one
exchange takes about 25 µs instead of 120 µs. Inside the packed cubed-sphere
palindrome (`strang_split_cs_mt!`) the exchanges are only queued
(`sync = false`): the palindrome synchronizes once, at its end.

Every device launch of a point operation runs over the flat linear index of
its index space and recovers the index tuple with 32-bit integer divisions
(64-bit from 2³¹ indices on). A launch over the index tuple itself puts each
workgroup along the first dimension only, so short first dimensions leave most
lanes idle: 96 of 256 for a C90 field, 3 of 256 for a halo corner fill of
width 3. On an M5 Pro the flat launch cut the GPU time of a C90 window unpack from
4.7 to 1.0 ms.

Sets of same-sized device-to-device copies go through `copy_arrays!`: on
every device backend (CUDA, ROCm, Metal), one queued `LinearCopy` launch over
the longest array instead of one `copyto!` per array, when all arrays live on
one backend (the host, and batches that mix backends, keep plain `copyto!`s).
The cubed-sphere forcing refresh copies its 18 flux panels this way at a
window's first step (at every step when the fluxes are interpolated within
the window). On CUDA and ROCm this saves launches; on Metal it also removes a
wait for the queue around every `copyto!`, which cost about 2.5 ms per step on
an M5 Pro with Metal.jl 1.10 (not measured again with later versions).

## One transport window

At a high level, each meteorological window follows this sequence:

1. The driver loads air mass, face mass fluxes, timing, and optional physics
   fields.
2. The model applies the configured number of transport substeps.
3. Advection follows its symmetric directional palindrome; diffusion and
   surface fluxes run through StepPlan’s typed midpoint hook; convection and chemistry
   run at their configured cadence.
4. Requested output times are captured without changing model state.
5. The next forcing window is loaded and checked against the same binary and
   model contracts.

During cubed-sphere startup, each tracer's initial dry VMR is converted directly
into its slot in the packed model state. This avoids retaining a second complete
set of tracer-mass arrays. Signed values and zero initial halos are preserved.
The current cubed-sphere runner requires dry-basis transport binaries.

Across input files, the runner retains the model's state and numerical
workspaces. A new `DrivenSimulation` refreshes forcing, diffusion layer
thickness, and convection caches for the next file. It carries the accumulated
simulation clock forward, so time-varying emissions continue at the correct
time. GPU prefetch is drained before the runner closes an input driver. When
the next file has the same window layout, the new simulation refills the
previous one's window buffers instead of allocating new ones.

On a GPU, a cubed-sphere transport binary whose on-disk element type is the
run's is loaded window by window with concurrent reads of the payload and
unpacking kernels on the device. With discrete device memory (CUDA, ROCm) the
reads fill page-locked host memory, uploaded section by section through a
section-sized device buffer (`MetDrivers.RawWindowStaging`). With unified
memory (Metal, `Architectures.host_memory_model`) the reads fill a
shared-storage device buffer that the unpack kernels read in place
(`MetDrivers.MappedWindowStaging`), without a copy.
Either way the device window equals the upload of a window loaded on the
host. Other binaries are converted on the host into a page-locked staging
window.

On Linux and macOS the number of concurrent reads per window depends on the
file system of the binary, which the reader identifies once when it opens the
file (Linux `statfs` magic number, macOS `statfs` type name). Four concurrent
reads copy a page-cache-warm C90 window (156 MB) about three to four times
faster than one read, but on NFS they defeat sequential readahead: client-cold
windows of files nobody had read recently came at 0.72-0.82 GB/s forward with
one read against 0.40-0.49 GB/s with four (0.46 against 0.36-0.41 GB/s in
reverse window order). So on NFS each window read first asks the page cache
how much of the window is resident (`mincore` on the reader's memory map,
1024 sampled pages, about 40 µs): four reads when at least 90 % is, one
otherwise. Local file systems, and file systems that cannot be identified,
always use four reads. Linux (5.x) shows a file's page cache through
`mincore` only to its owner, to root, or to a process that may write the file
(others are told every page is resident), so other readers of an NFS binary
always use one read. The bytes read do not depend on the split.

The detailed operator ordering is documented in [Operators](@ref Operator-concepts). The mass
invariant is derived in [Mass conservation](@ref).

## Where the source lives

The source tree mirrors the concepts above:

```text
src/
├── Grids/           horizontal meshes and hybrid-pressure coordinates
├── State/           air mass, conservative tracer storage, forcing fields, and accessors
├── Operators/       advection, diffusion, convection, surface flux, chemistry
├── MetDrivers/      version-4/5 binary reader, driver, and window carriers
├── Models/          runtime composition; stable Models and child-module paths
│   ├── Core/        model, fixed-step simulation, callbacks, step!/run! generics
│   ├── Physics/     runtime specs, recipes and metadata
│   ├── InitialConditions/  InitialConditionIO: IC and surface-flux loading
│   └── Runner/      driven stepping, forcing refresh, adjoint capture and orchestration
├── Diagnostics/     core run budgets, snapshot series and mass drift
├── SectionTimer.jl  foundation timing and optional NVTX instrumentation
├── Preprocessing/   source readers, transforms, balancing, verification, writers
├── Output/          snapshot capture and NetCDF/ATMSNAP persistence
├── Observations/    observation interfaces, loaded after Output and before Adjoints
│   ├── Retrievals/  retrieval columns and averaging kernels
│   ├── Sources/     sources, requests, schedules and readers
│   └── Sampling/    location, placement, gathers, sampler and observation NetCDF
├── Regridding/      conservative offline remapping
├── GriddedIO/       conventions of gridded input files (coordinates, time axes, flux units, flux-file schemas)
├── Adjoints/        reverse operators and objective seeding
├── Tape/            checkpoint schedules and tape storage
├── Footprint/       forward-record/reverse-loop footprint workflows
├── Inversion/       observations, covariance, cost functions, and optimizers
└── Extras/          non-core, no tests, each folder intended as a separate package
    ├── Downloads/      DataDownloads: data-source protocols and acquisition
    ├── Visualization/  snapshot views and optional Makie integration (ext/ stays)
    └── Analysis/       bands, decompositions, skill statistics and reference archives
```

The top-level `src/AtmosTransport.jl` defines the package and curated exports.
Most major directories own a module; `Footprint/` and `Inversion/` are
assembled by `Adjoints`. Module-level READMEs provide implementation maps for
the core runtime directories.

Modules are included in dependency order, and a module may use only the
modules included before it:

```text
ConfigChecks → Architectures → SectionTimer → LogLevels → AtomicFiles
→ Quantities → Parameters → Grids → State → Output → Observations → MetDrivers → Operators
→ Tape → Adjoints → Regridding → GriddedIO → Preprocessing → Models → Diagnostics
→ Extras/Visualization → Extras/Analysis → Extras/Downloads
```

`Diagnostics` keeps the run mass-budget checks and their snapshot-reader and
global-total helpers in core. `Analysis` re-exports these names, so diagnostic
scripts keep using `AtmosTransport.Analysis`. Visualization, Analysis
post-processing and DataDownloads live under `src/Extras/`; their module names
and plotting exports stay the same. They have no tests and each folder is
intended to become its own package. Core must never import Extras; Extras use
public core names and helpers declared shared in the owning README. Julia's
optional Makie extension remains in `ext/`.

Three single-file modules need only standard libraries and earlier foundation modules:
`ConfigChecks.jl` checks TOML tables, `LogLevels.jl` applies the
`[logging] level`, and `AtomicFiles.jl` publishes a file only when it is
complete (a sibling staging file, renamed onto the target on success); the
transport-binary writers and the spectral and regridder caches write through
it.

`GriddedIO` is the single owner of the conventions of native gridded input
files: coordinate discovery by name, fill policy, lat-lon orientation, source
lat-lon meshes, CF time decoding, the surface-flux unit grammar, staging of
compressed inputs, and the `cs_native` and lat-lon flux-file schemas (reader
and writer). It sits below both of its consumers, so the runtime
initial-condition and surface-flux loaders in `Models` and the preprocessing
code read and write these files through the same functions. See
[GriddedIO](@ref GriddedIO-API) for the API.

## Contributor structure checks

The test-only JuliaSyntax checker at `scripts/checks/check_structure.jl`
parses the include tree and extensions without loading the package. The
allowed internal module and folder edges live in `src/LAYERS.toml`, along
with a one-directional folder order and reasoned exceptions for existing
reverse edges. Core modules cannot depend on Visualization, Analysis,
DataDownloads, the Makie extension, or future Extras modules. Existing duplicate
helpers, exact body clones, cross-module private uses, and detached docstrings
are snapshotted in `test/structure/`. New violations fail, and allowances only
shrink relative to a validated base ref; a missing base fails. Each folder has a
65,000-token size budget (immediate Julia source bytes / 3.5), with exact
shrink-only size allowances for today's oversized folders. README contract
headings are reported only in this first rollout.

The snapshots are keyed by module, folder and file names. A change that moves,
renames or splits a unit declares each budget transfer as a reviewed row in
`test/structure/migrations.toml`; the
[structure ratchet page](../development/structure.md) gives the rules. After
the merge the rows are inert, and the next edit of that file deletes them.

Read the [generated code map](../development/code_map.md) and the folder
README before editing. The map lists each folder's files, size, dependencies,
users, public-name count, and forward/adjoint mirrors. The structure gate
checks that it matches the source; regenerate it with
`julia --startup-file=no --project=test scripts/checks/check_structure.jl --write-code-map`.

Run `CUDA_VISIBLE_DEVICES= scripts/dev/quick_gate.sh origin/main` to check
structure alongside required keywords, whitespace, and the selected CPU
tests. `test/structure/README.md` describes the snapshots and static-analysis
limits. Numerical behavior is unchanged by these checks.

## Public workflow versus extension points

The stable path for a model user is deliberately small:

```text
preprocess_transport_binary.jl -> version-4 binaries
run_transport.jl               -> configured forward run
inspect_transport_binary.jl    -> forcing diagnostics
```

The lower-level types are public because research workflows often need custom
state initialization, operator experiments, or adjoint objectives. New code
should extend the owning abstraction—such as an `AbstractConvection` method or
an `AbstractMetReader`—instead of adding a parallel runner.

## Continue through the user guide

1. [Grids](@ref) explains the three horizontal topologies and what the binary
   infers for you.
2. [State & basis](@ref) explains why tracers use conservative mass-like
   storage while users configure and read dry mixing ratios.
3. [Operators](@ref Operator-concepts) describes the selectable physics and their ordering.
4. [Binary format](@ref Binary-format) documents the preprocessing/runtime
   contract in detail.
