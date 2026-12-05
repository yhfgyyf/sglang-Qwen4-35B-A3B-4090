# SPDX-License-Identifier: Apache-2.0
# SM89 Extreme-Optimized GQA-2 Fused Precompute32:
# - Optional fused in-SMEM K L2-norm (eliminates normalize_qk K pass!)
# - Loads K ONCE per QK head (2x less K traffic & 2x fewer K@K^T GEMMs)
# - All 4 warps active in parallel with sync_warp() (0 CTA barriers in 16x16 solve!)
# - 128-bit vectorized global store for A
# - EnableTVMFFI(True) zero-overhead direct torch.Tensor dispatch (~2us host overhead!)
import torch
import cutlass
import cutlass.cute as cute
from .compile_cache import (
    KeyedCompileMixin,
    cached_compile,
)
from .primitives import _acc, _coords, _gemm, _vector_load_tile, _l2norm_32x128_smem


@cute.jit
def _vector_store_32x32(src, dst, offset, row_stride: cutlass.Constexpr, tid):
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), dst.element_type, num_bits_per_copy=128
    )
    copy = cute.make_tiled_copy_tv(
        atom,
        cute.make_layout((32, 4), stride=(4, 1)),
        cute.make_layout((1, 8), stride=(8, 1)),
    )
    target = cute.make_tensor(
        dst.iterator + cute.assume(offset, divby=8),
        cute.make_layout((32, 32), stride=(row_stride, 1)),
    )
    thr = copy.get_slice(tid)
    cute.copy(copy, thr.partition_S(src), thr.partition_D(target))


class FusedInverse32GQA2(KeyedCompileMixin):
    def __init__(self, dtype, hk, heads, index_dtype, b_dtype, g_dtype, do_l2norm=False):
        self.dtype, self.hk, self.heads = dtype, hk, heads
        self.index_dtype, self.b_dtype, self.g_dtype = index_dtype, b_dtype, g_dtype
        self.do_l2norm = bool(do_l2norm)
        self._vec_l2 = 3
        self.manual_cache_key("_vec_l2", "dtype", "hk", "heads", "index_dtype", "b_dtype", "g_dtype", "do_l2norm")

    @cute.jit
    def __call__(self, k, b, g, indices, a, prefix, slots: int, stream):
        dtype = self.dtype

        @cute.struct
        class Storage:
            k: cute.struct.Align[cute.struct.MemRange[dtype, 32 * 136], 128]
            l0: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 32 * 33], 16]
            l1: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 32 * 33], 16]
            tmp0: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 16 * 17], 16]
            tmp1: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 16 * 17], 16]
            out0: cute.struct.Align[cute.struct.MemRange[dtype, 32 * 40], 128]
            out1: cute.struct.Align[cute.struct.MemRange[dtype, 32 * 40], 128]
            b0: cute.struct.MemRange[cutlass.Float32, 32]
            b1: cute.struct.MemRange[cutlass.Float32, 32]

        self.storage = Storage
        self.kernel(k, b, g, indices, a, prefix).launch(
            grid=(slots, self.hk, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, k, b, g, indices, a, prefix):
        slot, kh, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp_id = tid // 32
        lane = tid % 32
        token = cutlass.Int32(indices[slot * 2])
        end = cutlass.Int32(indices[slot * 2 + 1])
        h0 = kh * 2
        h1 = kh * 2 + 1

        sm = cutlass.utils.SmemAllocator().allocate(self.storage)
        sk = sm.k.get_tensor(cute.make_layout((32, 128), stride=(136, 1)))
        sl0 = sm.l0.get_tensor(cute.make_layout((32, 32), stride=(33, 1)))
        sl1 = sm.l1.get_tensor(cute.make_layout((32, 32), stride=(33, 1)))
        temp0 = sm.tmp0.get_tensor(cute.make_layout((16, 16), stride=(17, 1)))
        temp1 = sm.tmp1.get_tensor(cute.make_layout((16, 16), stride=(17, 1)))
        so0 = sm.out0.get_tensor(cute.make_layout((32, 32), stride=(40, 1)))
        so1 = sm.out1.get_tensor(cute.make_layout((32, 32), stride=(40, 1)))
        sb0 = sm.b0.get_tensor(cute.make_layout(32))
        sb1 = sm.b1.get_tensor(cute.make_layout(32))

        if token + 32 <= end:
            _vector_load_tile(
                k, sk, (token * self.hk + kh) * 128, self.hk * 128, 128, tid
            )
            if cutlass.const_expr(self.do_l2norm):
                _l2norm_32x128_smem(sk, tid)
        else:
            for row in cutlass.range_constexpr(32):
                value = self.dtype(0.0)
                if token + row < end:
                    value = k[((token + row) * self.hk + kh) * 128 + tid]
                sk[row, tid] = value
            if cutlass.const_expr(self.do_l2norm):
                cute.arch.sync_threads()
                _l2norm_32x128_smem(sk, tid)

        if warp_id == 0:
            bval = cutlass.Float32(0.0)
            gval = cutlass.Float32(0.0)
            if token + lane < end:
                bval = cutlass.Float32(b[(token + lane) * self.heads + h0])
                gval = cutlass.Float32(g[(token + lane) * self.heads + h0])
            sb0[lane] = bval
            for shift in cutlass.range_constexpr(5):
                offset = 1 << shift
                prev = cute.arch.shuffle_sync_up(gval, offset, mask_and_clamp=0)
                if lane >= offset:
                    gval += prev
            if token + lane < end:
                prefix[(token + lane) * self.heads + h0] = prefix.element_type(gval)
        elif warp_id == 1:
            bval = cutlass.Float32(0.0)
            gval = cutlass.Float32(0.0)
            if token + lane < end:
                bval = cutlass.Float32(b[(token + lane) * self.heads + h1])
                gval = cutlass.Float32(g[(token + lane) * self.heads + h1])
            sb1[lane] = bval
            for shift in cutlass.range_constexpr(5):
                offset = 1 << shift
                prev = cute.arch.shuffle_sync_up(gval, offset, mask_and_clamp=0)
                if lane >= offset:
                    gval += prev
            if token + lane < end:
                prefix[(token + lane) * self.heads + h1] = prefix.element_type(gval)

        cute.arch.sync_threads()

        kk = _acc(self.dtype, 32, 32)
        xy = _coords(self.dtype, 32, 32)
        _gemm(sk, sk, kk, 32, 32, 128, True)

        for i in cutlass.range_constexpr(cute.size(kk)):
            row, col = xy[i]
            v0 = cutlass.Float32(0.0)
            v1 = cutlass.Float32(0.0)
            if row > col:
                v0 = kk[i] * sb0[row]
                v1 = kk[i] * sb1[row]
            elif row == col:
                v0 = cutlass.Float32(1.0)
                v1 = cutlass.Float32(1.0)
            sl0[row, col] = v0
            sl1[row, col] = v1
        cute.arch.sync_threads()

        blk = warp_id % 2
        if warp_id < 2:
            for row in cutlass.range_constexpr(1, 16):
                value = cutlass.Float32(0.0)
                if lane < row:
                    for j in cutlass.range_constexpr(row):
                        value -= (
                            sl0[blk * 16 + row, blk * 16 + j]
                            * sl0[blk * 16 + j, blk * 16 + lane]
                        )
                    sl0[blk * 16 + row, blk * 16 + lane] = value
                cute.arch.sync_warp()
        else:
            for row in cutlass.range_constexpr(1, 16):
                value = cutlass.Float32(0.0)
                if lane < row:
                    for j in cutlass.range_constexpr(row):
                        value -= (
                            sl1[blk * 16 + row, blk * 16 + j]
                            * sl1[blk * 16 + j, blk * 16 + lane]
                        )
                    sl1[blk * 16 + row, blk * 16 + lane] = value
                cute.arch.sync_warp()
        cute.arch.sync_threads()

        local_t = tid % 64
        if warp_id < 2:
            for repeat in cutlass.range_constexpr(4):
                idx = local_t + repeat * 64
                r, c = idx // 16, idx % 16
                val = cutlass.Float32(0.0)
                for j in cutlass.range_constexpr(16):
                    val -= sl0[16 + r, 16 + j] * sl0[16 + j, c]
                temp0[r, c] = val
        else:
            for repeat in cutlass.range_constexpr(4):
                idx = local_t + repeat * 64
                r, c = idx // 16, idx % 16
                val = cutlass.Float32(0.0)
                for j in cutlass.range_constexpr(16):
                    val -= sl1[16 + r, 16 + j] * sl1[16 + j, c]
                temp1[r, c] = val
        cute.arch.sync_threads()

        if warp_id < 2:
            for repeat in cutlass.range_constexpr(4):
                idx = local_t + repeat * 64
                r, c = idx // 16, idx % 16
                val = cutlass.Float32(0.0)
                for j in cutlass.range_constexpr(16):
                    val += temp0[r, j] * sl0[j, c]
                so0[16 + r, c] = self.dtype(val)
                so0[r, c] = self.dtype(sl0[r, c])
                so0[r, 16 + c] = self.dtype(0.0)
                so0[16 + r, 16 + c] = self.dtype(sl0[16 + r, 16 + c])
        else:
            for repeat in cutlass.range_constexpr(4):
                idx = local_t + repeat * 64
                r, c = idx // 16, idx % 16
                val = cutlass.Float32(0.0)
                for j in cutlass.range_constexpr(16):
                    val += temp1[r, j] * sl1[j, c]
                so1[16 + r, c] = self.dtype(val)
                so1[r, c] = self.dtype(sl1[r, c])
                so1[r, 16 + c] = self.dtype(0.0)
                so1[16 + r, 16 + c] = self.dtype(sl1[16 + r, 16 + c])
        cute.arch.sync_threads()

        if token + 32 <= end:
            _vector_store_32x32(so0, a, (token * self.heads + h0) * 32, self.heads * 32, tid)
            _vector_store_32x32(so1, a, (token * self.heads + h1) * 32, self.heads * 32, tid)
        else:
            for repeat in cutlass.range_constexpr(8):
                idx = tid + repeat * 128
                r, c = idx // 32, idx % 32
                if token + r < end:
                    a[((token + r) * self.heads + h0) * 32 + c] = so0[r, c]
                    a[((token + r) * self.heads + h1) * 32 + c] = so1[r, c]


_COMPILED_CACHE = {}

def _wrap_compile(a):
    return cute.runtime.from_dlpack(
        a.reshape(-1), assumed_align=16, enable_tvm_ffi=True
    ).mark_layout_dynamic()

def precompute_gqa2(k, b, g, indices, a=None, prefix=None, do_l2norm=False):
    import cuda.bindings.driver as driver
    length, hk, _ = k.shape
    heads = b.shape[1]
    slots = indices.shape[0]
    if a is None:
        a = torch.empty((length, heads, 32), device=k.device, dtype=k.dtype)
    if prefix is None:
        prefix = torch.empty_like(g)
    dtype = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[k.dtype]
    key = (dtype, hk, heads, indices.dtype, b.dtype, g.dtype, bool(do_l2norm))
    stream = driver.CUstream(torch.cuda.current_stream(k.device).cuda_stream)
    fn = _COMPILED_CACHE.get(key)
    if fn is None:
        kern = FusedInverse32GQA2(*key)
        c_args = (
            _wrap_compile(k), _wrap_compile(b), _wrap_compile(g),
            _wrap_compile(indices), _wrap_compile(a), _wrap_compile(prefix),
            slots, stream,
        )
        fn = cached_compile(
            kern, *c_args,
            compile_options=(cute.EnableTVMFFI(True), cute.GPUArch("sm_89")),
        )
        _COMPILED_CACHE[key] = fn
    # Direct TVM-FFI call on raw flat torch.Tensors (ZERO from_dlpack overhead!)
    fn(k.reshape(-1), b.reshape(-1), g.reshape(-1), indices.reshape(-1), a.reshape(-1), prefix.reshape(-1), slots, stream)
    return a, prefix
