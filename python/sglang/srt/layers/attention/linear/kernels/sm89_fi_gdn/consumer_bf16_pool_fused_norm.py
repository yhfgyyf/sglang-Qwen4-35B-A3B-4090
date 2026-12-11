# SPDX-License-Identifier: Apache-2.0
# V24-5: SM89 FlashInfer GDN Prefill with Fused Gated RMSNorm (SiLU)
# - Little's-Law full-flight cp.async(Q, K, V, A, Z) overlapped with WG3 norm(sz[prev])
# - Lock-free superblock cross-CTA L2 reduction (sb_k=16 for bdv=32, sb_k=8 for bdv=64)
# - Dedicated per-(device, bdv, sb_k) flag/scratch workspace (zero cross-bdv flag aliasing)
# - Once-per-superblock parallel 128-thread inv_rms computation + PTX rcp.approx.ftz.f32 SiLU
# - Zero-conflict sz layout (stride=bdv) + sp-staged 128-bit coalesced tmp_out writes
# - Zero register spill (65 regs @ bdv=32, 128 regs @ bdv=64), ~86% GDDR6X roofline
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass._mlir import ir

from .compile_cache import KeyedCompileMixin, cached_compile
from .primitives import (
    _acc,
    _coords,
    _gemm,
    _store,
    _sync,
    _arrive,
    _transpose,
    _l2norm_32x128_smem,
)
from .preprocess import async_load32, write_tile

try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:
    _SmemAllocator = cutlass.utils.SmemAllocator


@dsl_user_op
def _rcp_approx(val_f32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        ir.F32Type.get(),
        [cutlass.Float32(val_f32).ir_value(loc=loc, ip=ip)],
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _st_f32_cg(ptr_i64, val_f32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val_f32).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_f32_cg(ptr_i64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        ir.F32Type.get(),
        [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.f32 $0, [$1];",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _st_release_u32(ptr_i64, val_i32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val_i32).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_u32(ptr_i64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
        "ld.acquire.gpu.global.u32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _async_load32_dyn(src, dst, offset, row_stride, width: cutlass.Constexpr, lane):
    atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        src.element_type,
        num_bits_per_copy=128,
    )
    threads_per_row = width // 8
    copy = cute.make_tiled_copy_tv(
        atom,
        cute.make_layout(
            (128 // threads_per_row, threads_per_row), stride=(threads_per_row, 1)
        ),
        cute.make_layout((1, 8), stride=(8, 1)),
    )
    source = cute.make_tensor(
        src.iterator + cute.assume(offset, divby=8),
        cute.make_layout((32, width), stride=(cute.assume(row_stride, divby=8), 1)),
    )
    thr = copy.get_slice(lane)
    cute.copy(copy, thr.partition_S(source), thr.partition_D(dst))


@cute.jit
def _smem_to_gmem_128(src_smem, dst_gmem, dst_off, width: cutlass.Constexpr, lane):
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), dst_gmem.element_type, num_bits_per_copy=128
    )
    tpr = width // 8
    copy = cute.make_tiled_copy_tv(
        atom,
        cute.make_layout((128 // tpr, tpr), stride=(tpr, 1)),
        cute.make_layout((1, 8), stride=(8, 1)),
    )
    dst = cute.make_tensor(
        dst_gmem.iterator + cute.assume(dst_off, divby=8),
        cute.make_layout((32, width), stride=(width, 1)),
    )
    thr = copy.get_slice(lane)
    cute.copy(copy, thr.partition_S(src_smem), thr.partition_D(dst))


@cute.jit
def _issue_chunk_dma_with_z(
    q, k, v, a, g, b, z, sq, sk, sv, sa, sz, sg, sb, ge, gr,
    token, end, kh, head, vb, z_stride_t, has_z: cutlass.Boolean, ztok,
    hk: cutlass.Constexpr, heads: cutlass.Constexpr, bdv: cutlass.Constexpr,
    buf, lane, dtype: cutlass.Constexpr,
):
    if token + 32 <= end:
        async_load32(
            q, sq[None, None, buf], (token * hk + kh) * 128, hk * 128, 128, lane
        )
        async_load32(
            k, sk[None, None, buf], (token * hk + kh) * 128, hk * 128, 128, lane
        )
        async_load32(
            v, sv[None, None, buf],
            (token * heads + head) * 128 + vb * bdv, heads * 128, bdv, lane,
        )
        async_load32(
            a, sa[None, None, buf], (token * heads + head) * 32, heads * 32, 32, lane
        )
    else:
        for row in cutlass.range_constexpr(32):
            qv, kv = dtype(0.0), dtype(0.0)
            if token + row < end:
                qv = q[((token + row) * hk + kh) * 128 + lane]
                kv = k[((token + row) * hk + kh) * 128 + lane]
            sq[row, lane, buf] = qv
            sk[row, lane, buf] = kv
        for j in cutlass.range_constexpr((32 * bdv) // 128):
            idx = lane + j * 128
            row, col = idx // bdv, idx % bdv
            val = dtype(0.0)
            if token + row < end:
                val = v[((token + row) * heads + head) * 128 + vb * bdv + col]
            sv[row, col, buf] = val
        for j in cutlass.range_constexpr(8):
            idx = lane + j * 128
            row, col = idx // 32, idx % 32
            val = dtype(0.0)
            if token + row < end:
                val = a[((token + row) * heads + head) * 32 + col]
            sa[row, col, buf] = val
    if has_z:
        _async_load32_dyn(
            z,
            sz[None, None, buf],
            cutlass.Int64(ztok) * z_stride_t + cutlass.Int64(head * 128 + vb * bdv),
            z_stride_t,
            bdv,
            lane,
        )
    cute.arch.cp_async_commit_group()
    if lane < 32:
        pos = min(token + lane, end - 1)
        gv = cutlass.Float32(g[pos * heads + head])
        sg[lane, buf] = gv
        bv = cutlass.Float32(0.0)
        if token + lane < end:
            bv = cutlass.Float32(b[(token + lane) * heads + head])
        sb[lane, buf] = bv
        g_last = cute.arch.shuffle_sync(gv, 31)
        ge[lane, buf] = cute.math.exp2(gv * cutlass.Float32(1.442695), fastmath=True)
        grv = cutlass.Float32(0.0)
        if token + lane < end:
            grv = cute.math.exp2(
                (g_last - gv) * cutlass.Float32(1.442695), fastmath=True
            )
        gr[lane, buf] = grv


@cute.jit
def _vec_norm_smem_z(
    tmp_out, sz_tile, output, s_inv, s_nw,
    tmp_off, out_off, inv_off,
    out_stride_t: cutlass.Constexpr, bdv: cutlass.Constexpr, lane,
    use_sigmoid: cutlass.Constexpr = False,
):
    dtype = tmp_out.element_type
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128
    )
    tpr = bdv // 8
    rows_per_pass = 128 // tpr
    n_passes = 32 // rows_per_pass
    copy = cute.make_tiled_copy_tv(
        atom,
        cute.make_layout((rows_per_pass, tpr), stride=(tpr, 1)),
        cute.make_layout((1, 8), stride=(8, 1)),
    )
    thr = copy.get_slice(lane)
    col0 = (lane % tpr) * 8
    row0 = lane // tpr
    r_nw = cute.make_rmem_tensor(8, cutlass.Float32)
    for j in cutlass.range_constexpr(8):
        r_nw[j] = s_nw[col0 + j]
    for p in cutlass.range_constexpr(n_passes):
        r_base = p * rows_per_pass
        t_src = cute.make_tensor(
            tmp_out.iterator + cute.assume(tmp_off + r_base * bdv, divby=8),
            cute.make_layout((rows_per_pass, bdv), stride=(bdv, 1)),
        )
        z_sub = cute.local_tile(sz_tile, (rows_per_pass, bdv), (p, 0))
        o_dst = cute.make_tensor(
            output.iterator + cute.assume(out_off + cutlass.Int64(r_base) * out_stride_t, divby=8),
            cute.make_layout((rows_per_pass, bdv), stride=(out_stride_t, 1)),
        )
        r_o = cute.make_fragment_like(thr.partition_S(t_src), dtype)
        r_z = cute.make_fragment_like(thr.partition_S(z_sub), dtype)
        cute.copy(copy, thr.partition_S(t_src), r_o)
        cute.copy(copy, thr.partition_S(z_sub), r_z)
        inv_r = s_inv[inv_off + r_base + row0]
        for j in cutlass.range_constexpr(8):
            ov = cutlass.Float32(r_o[j])
            zv = cutlass.Float32(r_z[j])
            sig_z = _rcp_approx(
                cutlass.Float32(1.0)
                + cute.math.exp2(-zv * cutlass.Float32(1.44269504), fastmath=True)
            )
            gate_z = sig_z if cutlass.const_expr(use_sigmoid) else (zv * sig_z)
            r_o[j] = dtype(ov * inv_r * r_nw[j] * gate_z)
        cute.copy(copy, r_o, thr.partition_D(o_dst))


class FusedForward32PoolGatedNorm(KeyedCompileMixin):
    """SM89 512-thread Warp-Specialized GDN Prefill + Fused Gated RMSNorm (SiLU)."""

    def __init__(
        self,
        dtype,
        hk,
        heads,
        bdv,
        sb_k,
        max_grp,
        index_dtype,
        state_dtype,
        has_state,
        use_state_indices,
        state_idx_dtype,
        state_v_first,
        inplace_update,
        g_dtype,
        b_dtype,
        nw_dtype,
        do_l2norm=False,
        use_sigmoid=False,
    ):
        self.dtype = dtype
        self.hk = hk
        self.heads = heads
        self.bdv = bdv
        self.v_stride = bdv + 8
        self.v_blocks = 128 // bdv
        self.sb_k = sb_k
        self.sb_tok = sb_k * 32
        self.max_grp = max_grp
        self.index_dtype = index_dtype
        self.state_dtype = state_dtype
        self.has_state = has_state
        self.use_state_indices = use_state_indices
        self.state_idx_dtype = state_idx_dtype
        self.state_v_first = state_v_first
        self.inplace_update = inplace_update
        self.g_dtype = g_dtype
        self.b_dtype = b_dtype
        self.nw_dtype = nw_dtype
        self.do_l2norm = bool(do_l2norm)
        self.use_sigmoid = bool(use_sigmoid)
        self._v24_5_ver = 3
        self.manual_cache_key(
            "_v24_5_ver",
            "dtype",
            "hk",
            "heads",
            "bdv",
            "sb_k",
            "max_grp",
            "index_dtype",
            "state_dtype",
            "has_state",
            "use_state_indices",
            "state_idx_dtype",
            "state_v_first",
            "inplace_update",
            "g_dtype",
            "b_dtype",
            "nw_dtype",
            "do_l2norm",
            "use_sigmoid",
        )

    @cute.jit
    def __call__(
        self,
        q, k, v, a, g, b, z, norm_w,
        segments, state_pool, state_indices, output, tmp_out,
        part_sq_ptr: cutlass.Int64,
        wr_flags_ptr: cutlass.Int64,
        rd_flags_ptr: cutlass.Int64,
        scale: cutlass.Float32,
        eps: cutlass.Float32,
        z_stride_t: cutlass.Int64,
        state_stride0: cutlass.Int64,
        nseg: int,
        stream,
    ):
        dtype = self.dtype
        bdv = self.bdv
        vs = self.v_stride
        sb_tok = self.sb_tok

        @cute.struct
        class Storage:
            q: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * 136], 128]
            k: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * 136], 128]
            v: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * vs], 128]
            z: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * bdv], 128]
            a: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * 40], 128]
            g: cute.struct.MemRange[cutlass.Float32, 2 * 32]
            b: cute.struct.MemRange[cutlass.Float32, 2 * 32]
            exp: cute.struct.MemRange[cutlass.Float32, 2 * 32]
            rev: cute.struct.MemRange[cutlass.Float32, 2 * 32]
            h: cute.struct.Align[cute.struct.MemRange[dtype, bdv * 136], 128]
            vd: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * vs], 128]
            vn: cute.struct.Align[cute.struct.MemRange[dtype, 2 * 32 * vs], 128]
            p: cute.struct.Align[cute.struct.MemRange[dtype, 32 * 40], 128]
            sq_half: cute.struct.MemRange[cutlass.Float32, 2 * 32]
            inv_rms: cute.struct.MemRange[cutlass.Float32, sb_tok]
            nw: cute.struct.MemRange[cutlass.Float32, bdv]

        self.storage = Storage
        self.kernel(
            q, k, v, a, g, b, z, norm_w,
            segments, state_pool, state_indices, output, tmp_out,
            part_sq_ptr, wr_flags_ptr, rd_flags_ptr,
            scale, eps, z_stride_t, state_stride0,
        ).launch(
            grid=(self.v_blocks, self.heads, nseg),
            block=(512, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q, k, v, a, g, b, z, norm_w,
        segments, state_pool, state_indices, output, tmp_out,
        part_sq_ptr: cutlass.Int64,
        wr_flags_ptr: cutlass.Int64,
        rd_flags_ptr: cutlass.Int64,
        scale: cutlass.Float32,
        eps: cutlass.Float32,
        z_stride_t: cutlass.Int64,
        state_stride0: cutlass.Int64,
    ):
        vb, head, seq = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 128
        bdv = self.bdv
        vs = self.v_stride
        v_blocks = self.v_blocks
        sb_k = self.sb_k
        sb_tok = self.sb_tok
        max_grp = self.max_grp

        start = cutlass.Int32(segments[seq * 4])
        end = cutlass.Int32(segments[seq * 4 + 1])
        raw = cutlass.Int32(segments[seq * 4 + 2])
        last = cutlass.Int32(segments[seq * 4 + 3])
        count = (end - start + 31) // 32
        kh = head * self.hk // self.heads
        grp = seq * self.heads + head

        sm = _SmemAllocator().allocate(self.storage)
        sq = sm.q.get_tensor(cute.make_layout((32, 128, 2), stride=(136, 1, 32 * 136)))
        sk = sm.k.get_tensor(cute.make_layout((32, 128, 2), stride=(136, 1, 32 * 136)))
        sv = sm.v.get_tensor(cute.make_layout((32, bdv, 2), stride=(vs, 1, 32 * vs)))
        sz = sm.z.get_tensor(cute.make_layout((32, bdv, 2), stride=(bdv, 1, 32 * bdv)))
        sa = sm.a.get_tensor(cute.make_layout((32, 32, 2), stride=(40, 1, 32 * 40)))
        sg = sm.g.get_tensor(cute.make_layout((32, 2), stride=(1, 32)))
        sb = sm.b.get_tensor(cute.make_layout((32, 2), stride=(1, 32)))
        ge = sm.exp.get_tensor(cute.make_layout((32, 2), stride=(1, 32)))
        gr = sm.rev.get_tensor(cute.make_layout((32, 2), stride=(1, 32)))
        sh = sm.h.get_tensor(cute.make_layout((bdv, 128), stride=(136, 1)))
        sd = sm.vd.get_tensor(cute.make_layout((32, bdv, 2), stride=(vs, 1, 32 * vs)))
        sn = sm.vn.get_tensor(cute.make_layout((32, bdv, 2), stride=(vs, 1, 32 * vs)))
        sp = sm.p.get_tensor(cute.make_layout((32, 32), stride=(40, 1)))
        s_sqh = sm.sq_half.get_tensor(cute.make_layout((2, 32), stride=(32, 1)))
        s_inv = sm.inv_rms.get_tensor(cute.make_layout(sb_tok))
        s_nw = sm.nw.get_tensor(cute.make_layout(bdv))

        if tid < bdv:
            s_nw[tid] = cutlass.Float32(norm_w[vb * bdv + tid])

        wr_fl0 = wr_flags_ptr + cutlass.Int64(grp) * 128
        wr_fl1 = wr_flags_ptr + cutlass.Int64(max_grp + grp) * 128
        rd_fl0 = rd_flags_ptr + cutlass.Int64(grp) * 128
        rd_fl1 = rd_flags_ptr + cutlass.Int64(max_grp + grp) * 128
        base_wr0 = _ld_acquire_u32(wr_fl0 + cutlass.Int64(vb) * 4)
        base_wr1 = _ld_acquire_u32(wr_fl1 + cutlass.Int64(vb) * 4)
        base_rd0 = _ld_acquire_u32(rd_fl0 + cutlass.Int64(vb) * 4)
        base_rd1 = _ld_acquire_u32(rd_fl1 + cutlass.Int64(vb) * 4)
        tmp_slot_elems = cutlass.Int64(max_grp * v_blocks * sb_tok * bdv)
        my_tmp_off0 = cutlass.Int64((grp * v_blocks + vb) * sb_tok * bdv)
        cute.arch.sync_threads()

        if tid >= 384:
            # WG3: Producer (cp.async Q,K,V,A,Z) + Overlapped Gated RMSNorm from sz[prev] + L2 tmp_out
            for chunk in range(count):
                buf = chunk % 2
                prev = 1 - buf
                if chunk >= 2:
                    _sync(barrier_id=3 + buf, number_of_threads=512)
                has_z_load = chunk >= sb_k
                ztok_load = start + (chunk - sb_k) * 32
                _issue_chunk_dma_with_z(
                    q, k, v, a, g, b, z, sq, sk, sv, sa, sz, sg, sb, ge, gr,
                    start + chunk * 32, end, kh, head, vb, z_stride_t,
                    has_z_load, ztok_load,
                    self.hk, self.heads, bdv, buf, lane, self.dtype,
                )
                if chunk >= sb_k + 1:
                    fchunk = chunk - (sb_k + 1)
                    fsb_id = fchunk // sb_k
                    fsb_buf = fsb_id % 2
                    fc = fchunk % sb_k
                    if fc == 0:
                        if lane < v_blocks:
                            fl_w = wr_fl0 if fsb_buf == 0 else wr_fl1
                            tgt_w = (base_wr0 if fsb_buf == 0 else base_wr1) + (fsb_id // 2) + 1
                            while _ld_acquire_u32(fl_w + cutlass.Int64(lane) * 4) - tgt_w < 0:
                                pass
                        _sync(barrier_id=14, number_of_threads=128)
                        psq_f_base = part_sq_ptr + cutlass.Int64((fsb_buf * max_grp + grp) * v_blocks * sb_tok) * 4
                        for r_i in cutlass.range_constexpr(sb_tok // 128):
                            ti = lane + r_i * 128
                            tot_sq = cutlass.Float32(0.0)
                            for b_i in cutlass.range_constexpr(v_blocks):
                                tot_sq += _ld_f32_cg(psq_f_base + cutlass.Int64(b_i * sb_tok + ti) * 4)
                            s_inv[ti] = cute.math.rsqrt(
                                tot_sq * cutlass.Float32(1.0 / 128.0) + eps,
                                fastmath=True,
                            )
                        _sync(barrier_id=14, number_of_threads=128)
                    f_tmp_base = cutlass.Int64(fsb_buf) * tmp_slot_elems + my_tmp_off0
                    ftok = start + fchunk * 32
                    _vec_norm_smem_z(
                        tmp_out,
                        sz[None, None, prev],
                        output,
                        s_inv,
                        s_nw,
                        f_tmp_base + cutlass.Int64(fc * 32 * bdv),
                        cutlass.Int64((ftok * self.heads + head) * 128 + vb * bdv),
                        fc * 32,
                        self.heads * 128,
                        bdv,
                        lane,
                        self.use_sigmoid,
                    )
                    if fc == sb_k - 1:
                        _sync(barrier_id=14, number_of_threads=128)
                        if lane == 0:
                            fl_r = rd_fl0 if fsb_buf == 0 else rd_fl1
                            tgt_r = (base_rd0 if fsb_buf == 0 else base_rd1) + (fsb_id // 2) + 1
                            _st_release_u32(fl_r + cutlass.Int64(vb) * 4, tgt_r)

                cute.arch.cp_async_wait_group(0)
                if cutlass.const_expr(self.do_l2norm):
                    _sync(barrier_id=14, number_of_threads=128)
                    _l2norm_32x128_smem(sq[None, None, buf], lane)
                    _l2norm_32x128_smem(sk[None, None, buf], lane)
                    _sync(barrier_id=14, number_of_threads=128)
                _arrive(barrier_id=1 + buf, number_of_threads=512)

            # Pipelined epilogue for remaining chunks [rem_start, count)
            rem_start = max(cutlass.Int32(0), count - (sb_k + 1))
            has_preloaded_first = count >= sb_k + 1
            cur_zbuf = (count - 1) % 2
            if not has_preloaded_first:
                ftok0 = start + rem_start * 32
                if ftok0 + 32 <= end:
                    _async_load32_dyn(
                        z,
                        sz[None, None, cur_zbuf],
                        cutlass.Int64(ftok0) * z_stride_t + cutlass.Int64(head * 128 + vb * bdv),
                        z_stride_t,
                        bdv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)

            for fchunk in range(rem_start, count):
                nxt_zbuf = 1 - cur_zbuf
                has_nxt_async = (fchunk + 1 < count) and (start + (fchunk + 1) * 32 + 32 <= end)
                if has_nxt_async:
                    ntok = start + (fchunk + 1) * 32
                    _async_load32_dyn(
                        z,
                        sz[None, None, nxt_zbuf],
                        cutlass.Int64(ntok) * z_stride_t + cutlass.Int64(head * 128 + vb * bdv),
                        z_stride_t,
                        bdv,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()

                fsb_id = fchunk // sb_k
                fsb_buf = fsb_id % 2
                fc = fchunk % sb_k
                if fc == 0 or fchunk == rem_start:
                    if lane < v_blocks:
                        fl_w = wr_fl0 if fsb_buf == 0 else wr_fl1
                        tgt_w = (base_wr0 if fsb_buf == 0 else base_wr1) + (fsb_id // 2) + 1
                        while _ld_acquire_u32(fl_w + cutlass.Int64(lane) * 4) - tgt_w < 0:
                            pass
                    _sync(barrier_id=14, number_of_threads=128)
                    psq_f_base = part_sq_ptr + cutlass.Int64((fsb_buf * max_grp + grp) * v_blocks * sb_tok) * 4
                    for r_i in cutlass.range_constexpr(sb_tok // 128):
                        ti = lane + r_i * 128
                        tot_sq = cutlass.Float32(0.0)
                        for b_i in cutlass.range_constexpr(v_blocks):
                            tot_sq += _ld_f32_cg(psq_f_base + cutlass.Int64(b_i * sb_tok + ti) * 4)
                        s_inv[ti] = cute.math.rsqrt(
                            tot_sq * cutlass.Float32(1.0 / 128.0) + eps,
                            fastmath=True,
                        )
                    _sync(barrier_id=14, number_of_threads=128)

                ftok = start + fchunk * 32
                f_tmp_base = cutlass.Int64(fsb_buf) * tmp_slot_elems + my_tmp_off0
                if ftok + 32 <= end:
                    _vec_norm_smem_z(
                        tmp_out,
                        sz[None, None, cur_zbuf],
                        output,
                        s_inv,
                        s_nw,
                        f_tmp_base + cutlass.Int64(fc * 32 * bdv),
                        cutlass.Int64((ftok * self.heads + head) * 128 + vb * bdv),
                        fc * 32,
                        self.heads * 128,
                        bdv,
                        lane,
                        self.use_sigmoid,
                    )
                else:
                    for j in cutlass.range_constexpr((32 * bdv) // 128):
                        idx = lane + j * 128
                        rr, cc = idx // bdv, idx % bdv
                        if ftok + rr < end:
                            ov = cutlass.Float32(
                                tmp_out[f_tmp_base + cutlass.Int64((fc * 32 + rr) * bdv + cc)]
                            )
                            zv = cutlass.Float32(
                                z[
                                    cutlass.Int64(ftok + rr) * z_stride_t
                                    + cutlass.Int64(head * 128 + vb * bdv + cc)
                                ]
                            )
                            sig_z = _rcp_approx(
                                cutlass.Float32(1.0)
                                + cute.math.exp2(-zv * cutlass.Float32(1.44269504), fastmath=True)
                            )
                            gate_z = sig_z if cutlass.const_expr(self.use_sigmoid) else (zv * sig_z)
                            output[
                                cutlass.Int64(((ftok + rr) * self.heads + head) * 128 + vb * bdv + cc)
                            ] = self.dtype(ov * s_inv[fc * 32 + rr] * s_nw[cc] * gate_z)
                if has_nxt_async:
                    cute.arch.cp_async_wait_group(0)
                if fc == sb_k - 1 or fchunk == count - 1:
                    _sync(barrier_id=14, number_of_threads=128)
                    if lane == 0:
                        fl_r = rd_fl0 if fsb_buf == 0 else rd_fl1
                        tgt_r = (base_rd0 if fsb_buf == 0 else base_rd1) + (fsb_id // 2) + 1
                        _st_release_u32(fl_r + cutlass.Int64(vb) * 4, tgt_r)
                cur_zbuf = nxt_zbuf

        elif tid < 128:
            # WG0: State recurrence (decoupled via bar 11 from WG2 norm/write)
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
                _store(state, sh, bdv, 128)
                _arrive(barrier_id=7, number_of_threads=384)
                _sync(barrier_id=1 + buf, number_of_threads=512)
                decay = ge[31, buf]
                for i in cutlass.range_constexpr(cute.size(state)):
                    state[i] *= decay
                _sync(barrier_id=11, number_of_threads=256)
                _gemm(
                    _transpose(sn[None, None, buf]),
                    _transpose(sk[None, None, buf]),
                    state,
                    bdv,
                    128,
                    32,
                    True,
                )
                _sync(barrier_id=12, number_of_threads=384)
                _arrive(barrier_id=3 + buf, number_of_threads=512)
            if cutlass.const_expr(self.inplace_update):
                if last and slot >= 0:
                    base_s = slot * state_stride0 + cutlass.Int64(head) * 16384
                    if cutlass.const_expr(self.state_v_first):
                        write_tile(
                            state, state_pool, base_s + vb * bdv * 128,
                            bdv, 128, 128, self.dtype,
                        )
                    else:
                        for i in cutlass.range_constexpr(cute.size(state)):
                            row, col = xy[i]
                            state_pool[base_s + col * 128 + vb * bdv + row] = state_pool.element_type(state[i])

        elif tid < 256:
            # WG1: residual & delta computation
            xy = _coords(self.dtype, 32, bdv)
            for chunk in range(count):
                buf = chunk % 2
                _sync(barrier_id=1 + buf, number_of_threads=512)
                _sync(barrier_id=7, number_of_threads=384)
                residual = _acc(self.dtype, 32, bdv)
                _gemm(sk[None, None, buf], sh, residual, 32, bdv, 128, True)
                _arrive(barrier_id=12, number_of_threads=384)
                for i in cutlass.range_constexpr(cute.size(residual)):
                    row, col = xy[i]
                    residual[i] = cutlass.Float32(sv[row, col, buf]) - ge[row, buf] * residual[i]
                _store(residual, sv[None, None, buf], 32, bdv)
                _sync(barrier_id=8, number_of_threads=256)
                delta = _acc(self.dtype, 32, bdv)
                _gemm(sa[None, None, buf], _transpose(sv[None, None, buf]), delta, 32, bdv, 32, True)
                _store(delta, sd[None, None, buf], 32, bdv)
                _arrive(barrier_id=9, number_of_threads=256)
                for i in cutlass.range_constexpr(cute.size(delta)):
                    row, col = xy[i]
                    val = cutlass.Float32(0.0)
                    if start + chunk * 32 + row < end:
                        val = delta[i] * gr[row, buf]
                    delta[i] = val
                _store(delta, sn[None, None, buf], 32, bdv)
                _arrive(barrier_id=11, number_of_threads=256)
                _arrive(barrier_id=3 + buf, number_of_threads=512)

        else:
            # WG2: P = Q@K^T, out = Q@H + P@delta, partial sum-of-squares + L2 tmp_out staging
            pxy = _coords(self.dtype, 32, 32)
            oxy = _coords(self.dtype, 32, bdv)
            r0_coord, _ = oxy[0]
            r1_coord, _ = oxy[2]
            r0_i = cutlass.Int32(r0_coord)
            r1_i = cutlass.Int32(r1_coord)
            wn_idx = lane // 64
            t4 = lane % 4

            for chunk in range(count):
                buf = chunk % 2
                sb_id = chunk // sb_k
                sb_buf = sb_id % 2
                c_in_sb = chunk % sb_k

                _sync(barrier_id=1 + buf, number_of_threads=512)
                p = _acc(self.dtype, 32, 32)
                ag = _acc(self.dtype, 32, 32)
                _gemm(sq[None, None, buf], sk[None, None, buf], p, 32, 32, 128, True)
                for i in cutlass.range_constexpr(cute.size(p)):
                    row, col = pxy[i]
                    gate = cutlass.Float32(0.0)
                    if row >= col:
                        gate = cute.math.exp2(
                            (sg[row, buf] - sg[col, buf]) * cutlass.Float32(1.442695),
                            fastmath=True,
                        )
                    ag[i] = cutlass.Float32(sa[row, col, buf]) * gate * sb[col, buf]
                    p[i] *= scale * gate
                _store(ag, sa[None, None, buf], 32, 32)
                _arrive(barrier_id=8, number_of_threads=256)
                _store(p, sp, 32, 32)
                _sync(barrier_id=7, number_of_threads=384)
                out = _acc(self.dtype, 32, bdv)
                _gemm(sq[None, None, buf], sh, out, 32, bdv, 128, True)
                _arrive(barrier_id=12, number_of_threads=384)
                for i in cutlass.range_constexpr(cute.size(out)):
                    row, col = oxy[i]
                    out[i] *= scale * ge[row, buf]
                _sync(barrier_id=9, number_of_threads=256)
                _gemm(sp, _transpose(sd[None, None, buf]), out, 32, bdv, 32, True)

                if sb_id >= 2 and c_in_sb == 0:
                    if lane < v_blocks:
                        fl_r = rd_fl0 if sb_buf == 0 else rd_fl1
                        tgt_r = (base_rd0 if sb_buf == 0 else base_rd1) + ((sb_id - 2) // 2) + 1
                        while _ld_acquire_u32(fl_r + cutlass.Int64(lane) * 4) - tgt_r < 0:
                            pass
                    _sync(barrier_id=15, number_of_threads=128)

                cur_tmp_base = cutlass.Int64(sb_buf) * tmp_slot_elems + my_tmp_off0
                sq0 = cutlass.Float32(0.0)
                sq1 = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(cute.size(out)):
                    row, _ = oxy[i]
                    ov = out[i]
                    if cutlass.Int32(row) == r0_i:
                        sq0 += ov * ov
                    else:
                        sq1 += ov * ov
                sq0 += cute.arch.shuffle_sync_bfly(sq0, 1)
                sq0 += cute.arch.shuffle_sync_bfly(sq0, 2)
                sq1 += cute.arch.shuffle_sync_bfly(sq1, 1)
                sq1 += cute.arch.shuffle_sync_bfly(sq1, 2)
                if t4 == 0:
                    s_sqh[wn_idx, r0_i] = sq0
                    s_sqh[wn_idx, r1_i] = sq1

                if cutlass.const_expr(bdv == 32):
                    _sync(barrier_id=15, number_of_threads=128)
                    _store(out, sp, 32, 32)
                    _sync(barrier_id=15, number_of_threads=128)
                    _smem_to_gmem_128(sp, tmp_out, cur_tmp_base + cutlass.Int64(c_in_sb * 32 * 32), 32, lane)
                else:
                    write_tile(
                        out,
                        tmp_out,
                        cur_tmp_base + cutlass.Int64(c_in_sb * 32 * bdv),
                        32,
                        bdv,
                        bdv,
                        self.dtype,
                    )
                    _sync(barrier_id=15, number_of_threads=128)

                if lane < 32:
                    psq_addr = part_sq_ptr + cutlass.Int64(
                        ((sb_buf * max_grp + grp) * v_blocks + vb) * sb_tok + c_in_sb * 32 + lane
                    ) * 4
                    _st_f32_cg(psq_addr, s_sqh[0, lane] + s_sqh[1, lane])
                if c_in_sb == sb_k - 1 or chunk == count - 1:
                    _sync(barrier_id=15, number_of_threads=128)
                    if lane == 0:
                        fl_w = wr_fl0 if sb_buf == 0 else wr_fl1
                        tgt_w = (base_wr0 if sb_buf == 0 else base_wr1) + (sb_id // 2) + 1
                        _st_release_u32(fl_w + cutlass.Int64(vb) * 4, tgt_w)

                _arrive(barrier_id=3 + buf, number_of_threads=512)


_FWD_NORM_CACHE = {}
_NORM_WORKSPACES = {}


def _wrap_compile(a):
    return cute.runtime.from_dlpack(
        a.reshape(-1), assumed_align=16, enable_tvm_ffi=True
    ).mark_layout_dynamic()


def _get_norm_workspace(device, dtype, bdv: int, sb_k: int, max_grp: int):
    """Dedicated per-(device, dtype, bdv, sb_k, max_grp) L2 scratch & monotonic flags."""
    key = (str(device), dtype, bdv, sb_k, max_grp)
    ws = _NORM_WORKSPACES.get(key)
    if ws is None:
        v_blocks = 128 // bdv
        sb_tok = sb_k * 32
        ws = (
            torch.empty((2, max_grp, v_blocks, sb_tok, bdv), dtype=dtype, device=device),
            torch.zeros((2, max_grp, v_blocks, sb_tok), dtype=torch.float32, device=device),
            torch.zeros((2, max_grp, 32), dtype=torch.int32, device=device),
            torch.zeros((2, max_grp, 32), dtype=torch.int32, device=device),
        )
        _NORM_WORKSPACES[key] = ws
    return ws


def fused_forward_pool_gated_norm(
    q, k, v, a, g, b, z, norm_w,
    segments, state_pool, state_indices=None, output=None,
    *,
    bdv: int = 32,
    sb_k: int = 16,
    max_grp: int = 32,
    scale=None,
    eps: float = 1e-6,
    state_v_first: bool = True,
    inplace_update: bool = True,
    do_l2norm: bool = False,
    use_sigmoid: bool = False,
):
    import cuda.bindings.driver as driver

    dtype_map = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float16: cutlass.Float16,
        torch.float32: cutlass.Float32,
    }
    dtype = dtype_map[k.dtype]
    nw_dtype = dtype_map[norm_w.dtype]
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

    T = z.shape[0]
    Hv = v.shape[1]
    z_stride_t = int(z.stride(0))
    flat_z_len = (T - 1) * z_stride_t + Hv * 128
    z_1d = torch.empty(0, dtype=z.dtype, device=z.device).set_(
        z.untyped_storage(), z.storage_offset(), (flat_z_len,), (1,)
    )

    tmp_buf, part_sq, wr_fl, rd_fl = _get_norm_workspace(
        k.device, k.dtype, bdv, sb_k, max_grp
    )

    key = (
        dtype,
        k.shape[1],
        Hv,
        bdv,
        sb_k,
        max_grp,
        segments.dtype,
        state_pool.dtype,
        has_state,
        use_idx,
        state_indices.dtype,
        state_v_first,
        inplace_update,
        g.dtype,
        b.dtype,
        nw_dtype,
        bool(do_l2norm),
        bool(use_sigmoid),
    )
    sc = float(scale if scale is not None else 128.0 ** -0.5)
    eps_f = float(eps)
    nseg = int(segments.shape[0])
    s_stride = int(state_stride0)
    stream = driver.CUstream(torch.cuda.current_stream(k.device).cuda_stream)

    fn = _FWD_NORM_CACHE.get(key)
    if fn is None:
        kern = FusedForward32PoolGatedNorm(*key)
        c_args = (
            _wrap_compile(q),
            _wrap_compile(k),
            _wrap_compile(v),
            _wrap_compile(a),
            _wrap_compile(g),
            _wrap_compile(b),
            _wrap_compile(z_1d),
            _wrap_compile(norm_w),
            _wrap_compile(segments),
            _wrap_compile(state_pool),
            _wrap_compile(state_indices),
            _wrap_compile(output),
            _wrap_compile(tmp_buf),
            part_sq.data_ptr(),
            wr_fl.data_ptr(),
            rd_fl.data_ptr(),
            cutlass.Float32(sc),
            cutlass.Float32(eps_f),
            z_stride_t,
            s_stride,
            nseg,
            stream,
        )
        fn = cached_compile(
            kern,
            *c_args,
            compile_options=(cute.EnableTVMFFI(True), cute.GPUArch("sm_89")),
        )
        _FWD_NORM_CACHE[key] = fn

    fn(
        q.reshape(-1),
        k.reshape(-1),
        v.reshape(-1),
        a.reshape(-1),
        g.reshape(-1),
        b.reshape(-1),
        z_1d,
        norm_w.reshape(-1),
        segments.reshape(-1),
        state_pool.reshape(-1),
        state_indices.reshape(-1),
        output.reshape(-1),
        tmp_buf.reshape(-1),
        part_sq.data_ptr(),
        wr_fl.data_ptr(),
        rd_fl.data_ptr(),
        sc,
        eps_f,
        z_stride_t,
        s_stride,
        nseg,
        stream,
    )
    return output
