# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inline-PTX tcgen05 helpers for the block-scaled NVFP4 UMMA (M = 128,
K-major operands, E4M3 block scales of 16 elements) on raw smem and TMEM
addresses."""

import functools

import cuda.bindings.driver as cuda
import cutlass.memory
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import ptx

SW_NONE = 0
SW_64B = 4
# TMEM columns of an SM (sm_100, sm_103); the GEMM kernels allocate them all.
TMEM_COLS = 512
# rows and bytes of a `sw64_tiles_` tile
TILE_ROWS = 128
TILE_BYTES = TILE_ROWS * 64


@functools.cache
def smem_capacity() -> int:
    """Shared memory one CTA can use on the current device's arch."""
    major, minor = torch.cuda.get_device_capability()
    return cutlass.memory.get_smem_capacity_in_bytes(f"sm_{major}{minor}")


def desc_bits(lbo: int, sbo: int, layout: int) -> int:
    """UMMA shared-memory matrix descriptor (sm100 version 1) without the start
    address, as a signed 64-bit constant."""
    v = ((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46) | (layout << 61)
    return v - (1 << 64) if v >= 1 << 63 else v


def instr_desc_nvf4(n: int) -> int:
    """kind::mxf4nvf4 block16: E2M1 A and B, UE4M3 scales, M = 128."""
    return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | (8 << 24)


def instr_desc_bf16(n: int) -> int:
    """kind::f16: BF16 A and B, F32 accumulator, M = 128."""
    return (1 << 4) | (1 << 7) | (1 << 10) | ((n >> 3) << 17) | (8 << 24)


@dsl_user_op
def ld_acc(taddr, n: int, *, loc=None, ip=None):
    """Warp: `n` f32 columns of its 32 TMEM lanes (as i32 bits)."""
    regs = ", ".join(f"${i}" for i in range(n))
    res = ptx._asm(
        llvm.StructType.get_literal([T.i32()] * n),
        [ptx._i32(taddr, loc, ip)],
        f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{regs}}}, [${n}];"
        " tcgen05.wait::ld.sync.aligned;",
        ",".join(["=r"] * n + ["r", "~{memory}"]),
        loc,
        ip,
    )
    return ptx._unpack(res, n, loc, ip)


@dsl_user_op
def tma_3d(dst, tmap, x, y, z, mbar, *, loc=None, ip=None):
    args = [ptx._i32(dst, loc, ip), ptx._i64(tmap, loc, ip)]
    args += [ptx._i32(v, loc, ip) for v in (x, y, z, mbar)]
    ptx._asm(
        None,
        args,
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [$0], [$1, {$2, $3, $4}], [$5];",
        "r,l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def tma_4d(dst, tmap, x, y, z, w, mbar, *, loc=None, ip=None):
    args = [ptx._i32(dst, loc, ip), ptx._i64(tmap, loc, ip)]
    args += [ptx._i32(v, loc, ip) for v in (x, y, z, w, mbar)]
    ptx._asm(
        None,
        args,
        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [$0], [$1, {$2, $3, $4, $5}], [$6];",
        "r,l,r,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def acquire_tensor_map(tmap, *, loc=None, ip=None):
    """Makes the host-written TMA descriptor at global `tmap` visible to the
    tensormap proxy; once per CTA before the thread's first use."""
    ptx._asm(
        None,
        [ptx._i64(tmap, loc, ip)],
        "fence.proxy.tensormap::generic.acquire.sys [$0], 128;",
        "l,~{memory}",
        loc,
        ip,
    )


def sw64_tiles_(w: torch.Tensor, inverse: bool = False) -> None:
    """Rearranges the K-major rows of `w` (`[experts, rows, K bytes]`) in
    place into tiles of 128 rows x 64 B, each the UMMA SW64 K-major smem
    image of its rows (row `r`'s 16 B units XOR-ed with `(r >> 1) & 3`), the
    K tiles of a 128-row block consecutive: a bulk copy of consecutive tiles
    lands as the UMMA reads them. Experts stay whole (EPLB moves them).
    `inverse` restores the rows."""
    w = w.view(torch.uint8)
    n, kb = w.shape[1:]
    rows = (-1, n // TILE_ROWS, TILE_ROWS, kb // 64, 4, 16)
    tiles = (-1, n // TILE_ROWS, kb // 64, TILE_ROWS, 4, 16)
    r = torch.arange(TILE_ROWS, device=w.device)[:, None]
    unit = torch.arange(4, device=w.device) ^ ((r >> 1) & 3)
    for part in w.split(32):
        if inverse:
            t = part.view(tiles)[:, :, :, r, unit].transpose(2, 3)
        else:
            t = part.view(rows).transpose(2, 3)[:, :, :, r, unit]
        part.copy_(t.reshape(part.shape))


def sw64_tensor_map(w, rows_box: int, chunks_box: int, halves: int = 1):
    """Host copy of a TMA descriptor of the K-major rows of `w` (`[...,
    rows, K bytes]`): boxes of `chunks_box` 64 B K chunks x `rows_box` rows,
    stored chunk-major with the 64 B swizzle (the UMMA SW64 K-major layout,
    8-row atoms 512 B apart). `halves` = 2: 4D, a box takes `rows_box` rows
    of each half of the rows (gate, then up), the halves adjacent per
    chunk."""
    kb = w.shape[-1]
    rows = w.numel() // kb // halves
    dims = [64, rows] + [halves] * (halves > 1) + [kb // 64]
    strides = [kb] + [rows * kb] * (halves > 1) + [64]
    box = [64, rows_box] + [halves] * (halves > 1) + [chunks_box]
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        len(dims),
        w.data_ptr(),
        [cuda.cuuint64_t(d) for d in dims],
        [cuda.cuuint64_t(s) for s in strides],
        [cuda.cuuint32_t(b) for b in box],
        [cuda.cuuint32_t(1)] * len(dims),
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    words = [int(x) for x in tmap.opaque]
    return torch.tensor(
        [x - (1 << 64) if x >= 1 << 63 else x for x in words], dtype=torch.int64
    )
