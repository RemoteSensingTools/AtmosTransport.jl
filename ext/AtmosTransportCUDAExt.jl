"""
CUDA extension for AtmosTransport.

Loaded automatically when `using CUDA` is called alongside AtmosTransport.
Provides CUDA array adaptation, launch policies, and tape storage support.
"""
module AtmosTransportCUDAExt

import AtmosTransport
import CUDA
import AtmosTransport.Tape:
    _free_tape_array!,
    _pin_host_chunk,
    _tape_synchronize,
    _unpin_host_chunk
using AtmosTransport.Architectures: GPU
using CUDA: CuArray, CUDABackend

# A scalar workgroup size extends to (size, 1, 1). On C90 this leaves
# 166 of a 256-thread row inactive. A 32×2 tile keeps adjacent i cells in
# one warp and covers panel rows with much less padding. Measured on V100.
AtmosTransport.Operators.Advection._cs_packed_sweep_workgroupsize(
    ::CUDABackend, ::AtmosTransport.Operators.Advection.PPMScheme,
    ::Type{Float32}) = (32, 2)

# Float64 packed sweeps benefit from the same contiguous 32-cell rows,
# with one warp per workgroup on the measured V100 workload.
AtmosTransport.Operators.Advection._cs_packed_sweep_workgroupsize(
    ::CUDABackend, ::AtmosTransport.Operators.Advection.PPMScheme,
    ::Type{Float64}) = 32

# The joint launch reduced halo time at C30 and C90 on the L40S. C360
# benefited from separate air and tracer fills.
AtmosTransport.Operators.Advection.packed_halo_workgroup(
    ::CUDABackend, ::Type{Float32}, Nc) = Nc <= 90 ? (64, 2, 1) : nothing

# Two tracer pairs read the same air column on the L40S. Keep both
# pairs within the same panel and retain the original 128-thread block.
AtmosTransport.Operators.Advection.fv3_pair_workgroupsize(
    ::CUDABackend, ::Type{Float32}, slots) = iseven(slots) ? (32, 2, 2) : (32, 4, 1)

# Share one factorization per diffusion column, then distribute independent
# tracer solves across warps. The tracer tile pairs two tracers while keeping
# all 32 i cells of each warp contiguous. No extra workspace is required.
AtmosTransport.Operators.Diffusion._cs_dkg_mass_workgroupsize(
    ::CUDABackend, ::Type) = (32, 2)
AtmosTransport.Operators.Diffusion._cs_dkg_tracer_workgroupsize(
    ::CUDABackend, ::Type) = (32, 1, 2)

# Whole rows of 32 columns. With KernelAbstractions 0.10 the 16x16 tile takes
# 1.36 times as long as with 0.9 on the L40S (Float32, C90 L72), this one 0.92
# times. In Float64 the tile makes no difference.
AtmosTransport.Operators.Convection.CMFMC._cmfmc_cs_workgroupsize(::CUDABackend) =
    AtmosTransport.Operators.Convection.CMFMC._CMFMC_CS_WORKGROUP_CUDA

# Static shared storage for a six-tracer Float64 batch is
# 8*(L^2 + 9L + 2) + 4*(L + 2) bytes. L=73 uses 48,204 bytes;
# L=74 exceeds the 48 KiB budget. Keep Float32's portable 85-level gate.
AtmosTransport.Operators.Convection.TM5._tm5_collab_max_depth(
    ::Type{Float64}, ::CUDABackend) = AtmosTransport.Operators.Convection.TM5._TM5_COLLAB_MAX_DEPTH_FLOAT64_CUDA

AtmosTransport.Architectures._array_adapter_for(::CuArray) = CuArray

function AtmosTransport.Architectures._reclaim_backend_pool!(::CuArray)
    CUDA.synchronize()
    CUDA.reclaim()
    return nothing
end

# Pinned host staging of device windows (`pin_host_memory!`): `CUDA.pin`
# registers each host array in place with the driver.
AtmosTransport.Architectures._pin_host_memory!(storage, ::CuArray) =
    AtmosTransport.Architectures.foreach_host_array(a -> isempty(a) || CUDA.pin(a), storage)

# Cached but unused pool memory counts as available. Trimming the pool here
# would force the following allocations to repopulate it; CUDA's allocator
# reclaims by itself when an allocation does not fit. The pool counters are
# `missing` when pooling is disabled.
function AtmosTransport.Tape._device_tape_memory(::CUDABackend, _a)
    cached = coalesce(CUDA.cached_memory(), 0) - coalesce(CUDA.used_memory(), 0)
    return CUDA.free_memory() + max(cached, 0), CUDA.total_memory()
end

# Adjoint tape hooks (`src/Tape/`). Tape memory is released explicitly when a
# reverse-pass call returns (device slabs, read caches, checkpoints, Lin–Rood
# records), so the CUDA pool gets it back now rather than at a later GC.
_free_tape_array!(a::CuArray) = CUDA.unsafe_free!(a)

# Device↔host tape copies are synchronous: staging and every read wait for
# the device (host pools: `PinnedHostCSTapeStorage`, `MmapCSTapeStorage`).
_tape_synchronize(::CuArray) = CUDA.synchronize()

# A pinned-host tape arena registers each chunk with the driver once, when it
# allocates it (`CUDA.register`), and unregisters it before freeing it:
# a staged state is then one device→host copy into page-locked memory, with
# no per-state allocation or registration. The registration belongs to the
# context that was current when the chunk was allocated.
struct _CUDAHostRegistration
    context::CUDA.CuContext
    memory::CUDA.HostMemory
end

_pin_host_chunk(::CuArray, ptr::Ptr, nbytes::Integer) =
    _CUDAHostRegistration(CUDA.context(), CUDA.register(CUDA.HostMemory, ptr, nbytes))

# A destroyed context has already dropped its registrations.
function _unpin_host_chunk(registration::_CUDAHostRegistration)
    CUDA.CUDACore.isvalid(registration.context) || return nothing
    CUDA.context!(registration.context) do
        CUDA.unregister(registration.memory)
    end
    return nothing
end

AtmosTransport.Tape._is_reservation_failure(err::CUDA.OutOfGPUMemoryError) = true

# TM5 spectral synthesis: core owns portable KA/GEMM/FFT and quadrature;
# CUDA owns device selection and the strict precision policy.
function AtmosTransport.Preprocessing.Common.validate_gpu_spectral_backend(::Val{:cuda})
    CUDA.functional() || throw(ArgumentError("GPU spectral synthesis requires a functional CUDA backend"))
    return nothing
end
AtmosTransport.Preprocessing.Spectral.spectral_gpu_adapter(::Val{:cuda}) = CuArray
function AtmosTransport.Preprocessing.Spectral.spectral_gpu_precision(::Val{:cuda})
    cap = CUDA.capability(CUDA.device())
    return cap in (v"6.0",v"7.0",v"8.0",v"9.0",v"10.0") ? Float64 : Float32
end
AtmosTransport.Preprocessing.Spectral.spectral_gpu_math_guard(::CUDABackend) =
    AtmosTransport.Preprocessing.Spectral.spectral_gpu_math_guard(Val(:cuda))
function AtmosTransport.Preprocessing.Spectral.spectral_gpu_math_guard(::Val{:cuda})
    CUDA.functional() || throw(ArgumentError("GPU spectral synthesis requires a functional CUDA backend"))
    CUDA.math_mode() == CUDA.FAST_MATH && throw(ArgumentError("TF32/FAST_MATH is forbidden for spectral synthesis"))
    return nothing
end

# KA launches, CUBLAS handles and CUFFT plans all use CUDA.stream() for the
# current task. Stream ordering covers pack -> GEMM -> scatter -> FFT without
# a host wait for each order. synthesize_rings retains its completion wait.
AtmosTransport.Preprocessing.Spectral.synthesis_stream_barrier(::CUDABackend) = nothing

function AtmosTransport.Preprocessing.Spectral.with_spectral_math(f, ::CUDABackend)
    AtmosTransport.Preprocessing.Spectral.spectral_gpu_math_guard(Val(:cuda))
    previous = CUDA.math_mode()
    try
        CUDA.math_mode!(CUDA.PEDANTIC_MATH)
        return f()
    finally
        CUDA.math_mode!(previous)
    end
end

# Two independent slots, one per side of the transport midpoint. Each key
# keeps its device arrays alive until the last use has completed.
const Adv = AtmosTransport.Operators.Advection
const _SWEEP_SESSION = gensym(:sweep_session)

mutable struct SweepSlot
    key::Any
    graph::Union{Nothing,CUDA.CuGraph}
    exec::Union{Nothing,CUDA.CuGraphExec}
end

function _release!(slot::SweepSlot)
    if slot.exec !== nothing
        finalize(slot.exec)
        slot.exec = nothing
    end
    if slot.graph !== nothing
        finalize(slot.graph)
        slot.graph = nothing
    end
    slot.key = nothing
    return nothing
end

function Adv.with_sweep_replay(f::F, ::CUDABackend; enabled = false) where F
    stats = Dict{Symbol,Int}()
    enabled || return (; value = task_local_storage(f, _SWEEP_SESSION, nothing), stats)
    if !CUDA.functional() || CUDA.is_capturing()
        stats[:unavailable] = 1
        return (; value = task_local_storage(f, _SWEEP_SESSION, nothing), stats)
    end
    slots = (SweepSlot(nothing, nothing, nothing), SweepSlot(nothing, nothing, nothing))
    session = (; slots, stats, owner = current_task(), ctx = CUDA.context(), stream = CUDA.stream())
    try
        value = task_local_storage(f, _SWEEP_SESSION, session)
        return (; value, stats)
    finally
        CUDA.context!(session.ctx) do
            CUDA.synchronize(session.stream)
            foreach(_release!, slots)
        end
    end
end

_bump!(s, k, n = 1) = (s.stats[k] = get(s.stats, k, 0) + n)

function _ordinary_reason(s, mid, b)
    b.recorder isa AtmosTransport.Operators.NoStepRecorder || return :recording
    reason = Adv.sweep_block_status(mid)
    reason in (nothing, :prefetch) || return reason
    b.scheme isa Adv.PPMScheme{Adv.MonotoneLimiter,<:Adv.FV3ScalarProfile} || return :scheme
    b.n_pal == 1 || return :subcycling
    s.owner === current_task() && s.ctx === CUDA.context() &&
        s.stream === CUDA.stream() || return :ownership
    CUDA.is_capturing() && return :outer_capture
    return reason
end

# Content changes are picked up in stream order. Include the address and
# dimensions as well as the array itself to detect changes to its storage.
_binding(a::CuArray) = (a, pointer(a), size(a))
function _sweep_key(s, mid, b)
    arrays = (b.panels_rm_4d..., b.panels_m..., b.panels_rm_4d_buf..., b.panels_m_buf...,
              b.panels_am..., b.panels_bm..., b.panels_cm..., b.workspace.seam_flux,
              b.workspace.column_scratch)
    all(a -> a isa CuArray && CUDA.is_device(a) && CUDA.context(a) === s.ctx, arrays) || return nothing
    return (map(_binding, arrays), b.mesh.Nc, b.mesh.Hp, b.mesh.connectivity,
            b.scheme, b.n_pal, b.fs_sub, mid.dt, mid.tracer_names, Adv.packed_cs_kernels())
end

function Adv.execute_sweep_block!(f::F, ::CUDABackend, mid, b) where F
    s = get(task_local_storage(), _SWEEP_SESSION, nothing)
    s === nothing && return f(b)
    reason = _ordinary_reason(s, mid, b)
    if reason !== nothing && reason !== :prefetch
        _bump!(s, reason)
        return f(b)
    end
    key = _sweep_key(s, mid, b)
    if key === nothing
        _bump!(s, :storage)
        return f(b)
    end
    slot = f === Adv._forward_sweeps! ? s.slots[1] : s.slots[2]
    if slot.key !== key
        if slot.key !== nothing
            CUDA.synchronize(s.stream)
            _release!(slot)
            _bump!(s, :invalidations)
        end
        _bump!(s, :warmups)
        f(b)
        slot.key = key
        return nothing
    end
    if slot.exec === nothing
        # The prefetch task may synchronize the stream that last used the
        # staging buffers. Keep running directly until that task finishes.
        if reason === :prefetch
            _bump!(s, :prefetch)
            return f(b)
        end
        start = time_ns()
        # The capture records on a stream of its own; replays run on `s.stream`.
        slot.graph = CUDA.capture(() -> f(b))
        slot.exec = CUDA.instantiate(slot.graph)
        _bump!(s, :setup_ns, Int(time_ns() - start))
        _bump!(s, :captures)
    else
        _bump!(s, :hits)
    end
    # Capture queues no work. The first launch, like every replay, runs once.
    # Propagate any error rather than repeating a partially submitted update.
    CUDA.launch(slot.exec, s.stream)
    return nothing
end

end # module AtmosTransportCUDAExt
