# SPDX-License-Identifier: Apache-2.0
# SM89 Extreme-Optimized FusedForward32 (V64 & V32) with:
# - Pure SM89 hardware named barriers (bar.arrive / bar.sync)
# - In-place BF16/FP32 state_pool + state_indices (zero final_state allocation!)
# - Zero-overhead cached TVM-FFI dispatch + preallocated workspace buffers
import torch
import cutlass
import cutlass.cute as cute
from .compile_cache import (
    KeyedCompileMixin,
    cached_compile,
)
from .primitives import _acc, _coords, _gemm, _store, _sync, _arrive, _transpose, _l2norm_32x128_smem
from .preprocess import async_load32, write_tile, wrap


class FusedForward32Pool(KeyedCompileMixin):
    """Unified V32 / V64 SM89 512-thread Producer+3-Consumer GDN Prefill with
    in-place state_pool + state_indices (BF16 or FP32 state)."""

    def __init__(
        self,
        dtype,
        hk,
        heads,
        bdv,
        index_dtype,
        state_dtype,
        has_state,
        use_state_indices,
        state_idx_dtype,
        state_v_first,
        inplace_update,
        g_dtype,
        b_dtype,
        do_l2norm=False,
    ):
        self.dtype = dtype
        self.hk = hk
        self.heads = heads
        self.bdv = bdv
        self.v_stride = bdv + 8
        self.v_blocks = 128 // bdv
        self.index_dtype = index_dtype
        self.state_dtype = state_dtype
        self.has_state = has_state
        self.use_state_indices = use_state_indices
        self.state_idx_dtype = state_idx_dtype
        self.state_v_first = state_v_first
        self.inplace_update = inplace_update
        self.g_dtype = g_dtype
        self.b_dtype = b_dtype
        self.do_l2norm = bool(do_l2norm)
        self._vec_l2 = 3
        self.manual_cache_key("_vec_l2", 
            "dtype", "hk", "heads", "bdv", "index_dtype", "state_dtype",
            "has_state", "use_state_indices", "state_idx_dtype",
            "state_v_first", "inplace_update", "g_dtype", "b_dtype", "do_l2norm",
        )

    @cute.jit
    def __call__(
        self,
        q, k, v, a, g, b,
        segments, state_pool, state_indices, output,
        scale, state_stride0: int, nseg: int, stream,
    ):
        dtype = self.dtype
        bdv = self.bdv
        vs = self.v_stride

        @cute.struct
        class Storage:
            q: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * 136], 128]
            k: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * 136], 128]
            v: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * vs], 128]
            a: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * 40], 128]
            g: cute.struct.MemRange[cutlass.Float32, 2 * 32]
            b: cute.struct.MemRange[cutlass.Float32, 2 * 32]
            h: cute.struct.Align[cute.struct.MemRange[dtype, bdv * 136], 128]
            vd: cute.struct.Align[cute.struct.MemRange[dtype, 32 * vs], 128]
            vn: cute.struct.Align[cute.struct.MemRange[dtype, 32 * vs], 128]
            exp: cute.struct.MemRange[cutlass.Float32, 32]
            rev: cute.struct.MemRange[cutlass.Float32, 32]
            p: cute.struct.Align[cute.struct.MemRange[dtype, 32 * 40], 128]

        self.storage = Storage
        self.kernel(
            q, k, v, a, g, b, segments, state_pool, state_indices, output,
            scale, state_stride0,
        ).launch(
            grid=(self.v_blocks, self.heads, nseg), block=(512, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q, k, v, a, g, b,
        segments, state_pool, state_indices, output,
        scale: cutlass.Float32, state_stride0: cutlass.Int64,
    ):
        vb, head, seq = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 128
        bdv = self.bdv
        vs = self.v_stride

        start = cutlass.Int32(segments[seq * 4])
        end = cutlass.Int32(segments[seq * 4 + 1])
        raw = cutlass.Int32(segments[seq * 4 + 2])
        last = cutlass.Int32(segments[seq * 4 + 3])
        count = (end - start + 31) // 32
        kh = head * self.hk // self.heads

        sm = cutlass.utils.SmemAllocator().allocate(self.storage)
        sq = sm.q.get_tensor(cute.make_layout((32, 128, 2), stride=(136, 1, 32 * 136)))
        sk = sm.k.get_tensor(cute.make_layout((32, 128, 2), stride=(136, 1, 32 * 136)))
        sv = sm.v.get_tensor(cute.make_layout((32, bdv, 2), stride=(vs, 1, 32 * vs)))
        sa = sm.a.get_tensor(cute.make_layout((32, 32, 2), stride=(40, 1, 32 * 40)))
        sg = sm.g.get_tensor(cute.make_layout((32, 2), stride=(1, 32)))
        sb = sm.b.get_tensor(cute.make_layout((32, 2), stride=(1, 32)))
        sh = sm.h.get_tensor(cute.make_layout((bdv, 128), stride=(136, 1)))
        sd = sm.vd.get_tensor(cute.make_layout((32, bdv), stride=(vs, 1)))
        sn = sm.vn.get_tensor(cute.make_layout((32, bdv), stride=(vs, 1)))
        sp = sm.p.get_tensor(cute.make_layout((32, 32), stride=(40, 1)))
        ge = sm.exp.get_tensor(cute.make_layout(32))
        gr = sm.rev.get_tensor(cute.make_layout(32))
        cute.arch.sync_threads()

        if tid >= 384:
            for chunk in range(count):
                buf = chunk % 2
                if chunk >= 2:
                    _sync(barrier_id=3 + buf, number_of_threads=512)
                token = start + chunk * 32
                if token + 32 <= end:
                    async_load32(
                        q, sq[None, None, buf],
                        (token * self.hk + kh) * 128, self.hk * 128, 128, lane,
                    )
                    async_load32(
                        k, sk[None, None, buf],
                        (token * self.hk + kh) * 128, self.hk * 128, 128, lane,
                    )
                    async_load32(
                        v, sv[None, None, buf],
                        (token * self.heads + head) * 128 + vb * bdv, self.heads * 128, bdv, lane,
                    )
                    async_load32(
                        a, sa[None, None, buf],
                        (token * self.heads + head) * 32, self.heads * 32, 32, lane,
                    )
                else:
                    for row in cutlass.range_constexpr(32):
                        qv, kv = self.dtype(0.0), self.dtype(0.0)
                        if token + row < end:
                            qv = q[((token + row) * self.hk + kh) * 128 + lane]
                            kv = k[((token + row) * self.hk + kh) * 128 + lane]
                        sq[row, lane, buf] = qv
                        sk[row, lane, buf] = kv
                    for j in cutlass.range_constexpr((32 * bdv) // 128):
                        idx = lane + j * 128
                        row, col = idx // bdv, idx % bdv
                        val = self.dtype(0.0)
                        if token + row < end:
                            val = v[((token + row) * self.heads + head) * 128 + vb * bdv + col]
                        sv[row, col, buf] = val
                    for j in cutlass.range_constexpr(8):
                        idx = lane + j * 128
                        row, col = idx // 32, idx % 32
                        val = self.dtype(0.0)
                        if token + row < end:
                            val = a[((token + row) * self.heads + head) * 32 + col]
                        sa[row, col, buf] = val
                cute.arch.cp_async_commit_group()
                if lane < 32:
                    pos = min(token + lane, end - 1)
                    sg[lane, buf] = cutlass.Float32(g[pos * self.heads + head])
                    val = cutlass.Float32(0.0)
                    if token + lane < end:
                        val = cutlass.Float32(b[(token + lane) * self.heads + head])
                    sb[lane, buf] = val
                cute.arch.cp_async_wait_group(0)
                if cutlass.const_expr(self.do_l2norm):
                    _sync(barrier_id=14, number_of_threads=128)
                    _l2norm_32x128_smem(sq[None, None, buf], lane)
                    _l2norm_32x128_smem(sk[None, None, buf], lane)
                    _sync(barrier_id=14, number_of_threads=128)
                _arrive(barrier_id=1 + buf, number_of_threads=512)
        elif tid < 128:
            state = _acc(self.dtype, bdv, 128)
            xy = _coords(self.dtype, bdv, 128)
            slot = cutlass.Int64(raw)
            if cutlass.const_expr(self.use_state_indices):
                slot = cutlass.Int64(state_indices[raw])
            if cutlass.const_expr(self.has_state):
                if slot >= 0:
                    base_s = slot * state_stride0 + cutlass.Int64(head) * 16384
                    for i in cutlass.range_constexpr(cute.size(state)):
                        row, col = xy[i]
                        if cutlass.const_expr(self.state_v_first):
                            idx = base_s + (vb * bdv + row) * 128 + col
                        else:
                            idx = base_s + col * 128 + vb * bdv + row
                        state[i] = cutlass.Float32(state_pool[idx])
            for chunk in range(count):
                buf = chunk % 2
                _sync(barrier_id=1 + buf, number_of_threads=512)
                _sync(barrier_id=5, number_of_threads=384)
                _store(state, sh, bdv, 128)
                _arrive(barrier_id=7, number_of_threads=384)
                _sync(barrier_id=6, number_of_threads=256)
                decay = ge[31]
                for i in cutlass.range_constexpr(cute.size(state)):
                    state[i] *= decay
                _sync(barrier_id=10, number_of_threads=384)
                _gemm(_transpose(sn), _transpose(sk[None, None, buf]), state, bdv, 128, 32, True)
                _arrive(barrier_id=3 + buf, number_of_threads=512)
            if cutlass.const_expr(self.inplace_update):
                if last and slot >= 0:
                    base_s = slot * state_stride0 + cutlass.Int64(head) * 16384
                    if cutlass.const_expr(self.state_v_first):
                        write_tile(state, state_pool, base_s + vb * bdv * 128, bdv, 128, 128, self.dtype)
                    else:
                        for i in cutlass.range_constexpr(cute.size(state)):
                            row, col = xy[i]
                            state_pool[base_s + col * 128 + vb * bdv + row] = state_pool.element_type(state[i])
        elif tid < 256:
            xy = _coords(self.dtype, 32, bdv)
            for chunk in range(count):
                buf = chunk % 2
                _sync(barrier_id=1 + buf, number_of_threads=512)
                _sync(barrier_id=5, number_of_threads=384)
                if lane < 32:
                    ge[lane] = cute.math.exp2(sg[lane, buf] * cutlass.Float32(1.442695), fastmath=True)
                    val = cutlass.Float32(0.0)
                    if start + chunk * 32 + lane < end:
                        val = cute.math.exp2((sg[31, buf] - sg[lane, buf]) * cutlass.Float32(1.442695), fastmath=True)
                    gr[lane] = val
                _arrive(barrier_id=7, number_of_threads=384)
                _sync(barrier_id=6, number_of_threads=256)
                residual = _acc(self.dtype, 32, bdv)
                _gemm(sk[None, None, buf], sh, residual, 32, bdv, 128, True)
                for i in cutlass.range_constexpr(cute.size(residual)):
                    row, col = xy[i]
                    residual[i] = cutlass.Float32(sv[row, col, buf]) - ge[row] * residual[i]
                _store(residual, sv[None, None, buf], 32, bdv)
                _sync(barrier_id=15, number_of_threads=128)
                _sync(barrier_id=8, number_of_threads=256)
                delta = _acc(self.dtype, 32, bdv)
                _gemm(sa[None, None, buf], _transpose(sv[None, None, buf]), delta, 32, bdv, 32, True)
                _store(delta, sd, 32, bdv)
                _arrive(barrier_id=9, number_of_threads=256)
                for i in cutlass.range_constexpr(cute.size(delta)):
                    row, col = xy[i]
                    val = cutlass.Float32(0.0)
                    if start + chunk * 32 + row < end:
                        val = delta[i] * gr[row]
                    delta[i] = val
                _store(delta, sn, 32, bdv)
                _sync(barrier_id=10, number_of_threads=384)
                _arrive(barrier_id=3 + buf, number_of_threads=512)
        else:
            pxy = _coords(self.dtype, 32, 32)
            oxy = _coords(self.dtype, 32, bdv)
            for chunk in range(count):
                buf = chunk % 2
                _sync(barrier_id=1 + buf, number_of_threads=512)
                _sync(barrier_id=5, number_of_threads=384)
                p = _acc(self.dtype, 32, 32)
                ag = _acc(self.dtype, 32, 32)
                _gemm(sq[None, None, buf], sk[None, None, buf], p, 32, 32, 128, True)
                for i in cutlass.range_constexpr(cute.size(p)):
                    row, col = pxy[i]
                    gate = cutlass.Float32(0.0)
                    if row >= col:
                        gate = cute.math.exp2((sg[row, buf] - sg[col, buf]) * cutlass.Float32(1.442695), fastmath=True)
                    ag[i] = cutlass.Float32(sa[row, col, buf]) * gate * sb[col, buf]
                    p[i] *= scale * gate
                _store(ag, sa[None, None, buf], 32, 32)
                _store(p, sp, 32, 32)
                _sync(barrier_id=7, number_of_threads=384)
                out = _acc(self.dtype, 32, bdv)
                _gemm(sq[None, None, buf], sh, out, 32, bdv, 128, True)
                _arrive(barrier_id=8, number_of_threads=256)
                for i in cutlass.range_constexpr(cute.size(out)):
                    row, col = oxy[i]
                    out[i] *= scale * ge[row]
                _sync(barrier_id=9, number_of_threads=256)
                _gemm(sp, _transpose(sd), out, 32, bdv, 32, True)
                _sync(barrier_id=10, number_of_threads=384)
                token = start + chunk * 32
                if token + 32 <= end:
                    write_tile(
                        out, output,
                        (token * self.heads + head) * 128 + vb * bdv,
                        32, bdv, self.heads * 128, self.dtype,
                    )
                else:
                    for i in cutlass.range_constexpr(cute.size(out)):
                        row, col = oxy[i]
                        position = token + row
                        if position < end:
                            output[(position * self.heads + head) * 128 + vb * bdv + col] = self.dtype(out[i])
                _arrive(barrier_id=3 + buf, number_of_threads=512)


_FWD_CACHE = {}

def _wrap_compile(a):
    return cute.runtime.from_dlpack(
        a.reshape(-1), assumed_align=16, enable_tvm_ffi=True
    ).mark_layout_dynamic()

def fused_forward_pool(
    q, k, v, a, g, b, segments, state_pool, state_indices=None, output=None,
    *, bdv=64, scale=None, state_v_first=True, inplace_update=True, do_l2norm=False,
):
    import cuda.bindings.driver as driver
    dtype = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[k.dtype]
    if output is None:
        output = torch.empty_like(v)
    has_state = state_pool is not None
    if not has_state:
        state_pool = torch.empty((1,), device=k.device, dtype=torch.bfloat16)
        state_stride0 = 0
    else:
        state_stride0 = state_pool.stride(0)
    use_idx = state_indices is not None
    if not use_idx:
        state_indices = torch.empty((1,), device=k.device, dtype=torch.int32)
    key = (
        dtype, k.shape[1], v.shape[1], bdv, segments.dtype, state_pool.dtype,
        has_state, use_idx, state_indices.dtype, state_v_first, inplace_update,
        g.dtype, b.dtype, bool(do_l2norm),
    )
    sc = float(scale if scale is not None else 128**-0.5)
    nseg = int(segments.shape[0])
    s_stride = int(state_stride0)
    stream = driver.CUstream(torch.cuda.current_stream(k.device).cuda_stream)
    fn = _FWD_CACHE.get(key)
    if fn is None:
        kern = FusedForward32Pool(*key)
        c_args = (
            _wrap_compile(q), _wrap_compile(k), _wrap_compile(v),
            _wrap_compile(a), _wrap_compile(g), _wrap_compile(b),
            _wrap_compile(segments), _wrap_compile(state_pool),
            _wrap_compile(state_indices), _wrap_compile(output),
            cutlass.Float32(sc), s_stride, nseg, stream,
        )
        fn = cached_compile(
            kern, *c_args,
            compile_options=(cute.EnableTVMFFI(True), cute.GPUArch("sm_89")),
        )
        _FWD_CACHE[key] = fn
    # Direct TVM-FFI call on raw flat torch.Tensors (ZERO from_dlpack overhead!)
    fn(
        q.reshape(-1), k.reshape(-1), v.reshape(-1),
        a.reshape(-1), g.reshape(-1), b.reshape(-1),
        segments.reshape(-1), state_pool.reshape(-1),
        state_indices.reshape(-1), output.reshape(-1),
        sc, s_stride, nseg, stream,
    )
    return output
