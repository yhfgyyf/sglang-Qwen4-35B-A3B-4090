# SPDX-License-Identifier: Apache-2.0
# SM89 1-Pass 128-bit Vectorized Q & K L2-Norm with EnableTVMFFI(True) & preallocated outputs
import torch
import cutlass
import cutlass.cute as cute
from .compile_cache import (
    KeyedCompileMixin,
    cached_compile,
)


class QKL2Norm128(KeyedCompileMixin):
    """16 threads/row (8 elems/thread = 128-bit), 8 rows/CTA (128 threads), grid=(ceil(rows/8), 2)."""
    def __init__(self, dtype):
        self.dtype = dtype
        self.manual_cache_key("dtype")

    @cute.jit
    def __call__(self, q_in, k_in, q_out, k_out, total_rows: int, stream):
        grid_x = (total_rows + 7) // 8
        self.kernel(q_in, k_in, q_out, k_out, total_rows).launch(
            grid=(grid_x, 2, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, q_in, k_in, q_out, k_out, total_rows: cutlass.Int32):
        bx, is_k, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        row = bx * 8 + (tid // 16)
        sub = tid % 16
        if row < total_rows:
            base = cutlass.Int64(row) * 128 + sub * 8
            r_f32 = cute.make_rmem_tensor(8, cutlass.Float32)
            sq = cutlass.Float32(0.0)
            if is_k == 0:
                for j in cutlass.range_constexpr(8):
                    v = cutlass.Float32(q_in[base + j])
                    r_f32[j] = v
                    sq += v * v
            else:
                for j in cutlass.range_constexpr(8):
                    v = cutlass.Float32(k_in[base + j])
                    r_f32[j] = v
                    sq += v * v
            sq += cute.arch.shuffle_sync_bfly(sq, 8)
            sq += cute.arch.shuffle_sync_bfly(sq, 4)
            sq += cute.arch.shuffle_sync_bfly(sq, 2)
            sq += cute.arch.shuffle_sync_bfly(sq, 1)
            inv = cute.math.rsqrt(sq + cutlass.Float32(1e-6), fastmath=True)
            if is_k == 0:
                for j in cutlass.range_constexpr(8):
                    q_out[base + j] = self.dtype(r_f32[j] * inv)
            else:
                for j in cutlass.range_constexpr(8):
                    k_out[base + j] = self.dtype(r_f32[j] * inv)


_NORM_CACHE = {}

def _wrap_compile(a):
    return cute.runtime.from_dlpack(
        a.reshape(-1), assumed_align=16, enable_tvm_ffi=True
    ).mark_layout_dynamic()

def qk_l2norm_sm89(q, k, q_out=None, k_out=None):
    import cuda.bindings.driver as driver
    if q_out is None:
        q_out = torch.empty_like(q)
    if k_out is None:
        k_out = torch.empty_like(k)
    dtype = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[q.dtype]
    total_rows = q.numel() // 128
    stream = driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    fn = _NORM_CACHE.get(dtype)
    if fn is None:
        kern = QKL2Norm128(dtype)
        fn = cached_compile(
            kern,
            _wrap_compile(q), _wrap_compile(k), _wrap_compile(q_out), _wrap_compile(k_out),
            total_rows, stream,
            compile_options=(cute.EnableTVMFFI(True), cute.GPUArch("sm_89")),
        )
        _NORM_CACHE[dtype] = fn
    fn(q.reshape(-1), k.reshape(-1), q_out.reshape(-1), k_out.reshape(-1), total_rows, stream)
    return q_out, k_out
