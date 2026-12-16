# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device helpers shared by the Qwen4 MoE megakernel's kernels: cross-rank
signals and waits, indexing of routing slots and source slabs, warp scans."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from . import ptx

NO_EXPERT = -1


@cute.jit
def signal_peers_once(ctr, G, pb, flag_off, rank, value=None, writers=None):
    """The last CTA to arrive bumps every peer's flag for this rank once
    (stores `value` into it if given). With `writers`, only CTAs below it
    wrote and arrive (one alone without arrivals).

    Call after a CTA barrier that follows the CTA's (completed) remote writes.
    On one GPU (one peer: the rank itself) at GPU scope.
    """
    tidx, _, _ = cute.arch.thread_idx()
    scope = "gpu" if len(pb) == 1 else "sys"
    if tidx == 0:
        n = G
        arrive = Int32(1)
        if cutlass.const_expr(writers is not None):
            n = writers
            arrive = Int32(cute.arch.block_idx()[0] < writers)
        last = Int32(0)
        if arrive != 0:
            if n == 1:
                last = Int32(1)
            else:
                old = cute.arch.atomic_add(ptx.gptr(ctr), 1, sem="acq_rel", scope="gpu")
                if old + 1 == n:
                    ptx.st_b32(ctr, 0)
                    last = Int32(1)
        if last != 0:
            # One release fence, then independent relaxed signals: chained
            # red.release ops would each wait for the previous one's ack.
            if cutlass.const_expr(len(pb) == 1):
                cute.arch.fence_acq_rel_gpu()
            else:
                cute.arch.fence_acq_rel_sys()
            for d in cutlass.range_constexpr(len(pb)):
                flag = pb[d] + flag_off + rank * 4
                if cutlass.const_expr(value is None):
                    cute.arch.red(
                        ptx.gptr(flag),
                        1,
                        op="add",
                        dtype="u32",
                        sem="relaxed",
                        scope=scope,
                    )
                else:
                    cute.arch.store(
                        ptx.gptr(flag), Int32(value), sem="relaxed", scope=scope
                    )


@cute.jit
def _ld(addr, sem: str, scope: str):
    return cute.arch.load(ptx.gptr(addr), Int32, sem=sem, scope=scope)


@cute.jit
def wait_flag(flag, target, cnt=None, scope: str = "sys"):
    """Spin until the int32 at `flag` (or, if given, the one at `cnt`)
    reaches `target`, then acquire it."""
    if cutlass.const_expr(cnt is None):
        while _ld(flag, "relaxed", scope) - target < 0:
            pass
        _ld(flag, "acquire", scope)
    else:
        pend = Int32(1)
        while pend != 0:
            pend = Int32(_ld(flag, "relaxed", scope) - target < 0) * Int32(
                _ld(cnt, "relaxed", scope) - target < 0
            )
        _ld(flag, "acquire", scope)
        _ld(cnt, "acquire", scope)


@cute.jit
def wait_flags(flags, target, num_ranks: int, counts=None):
    """Thread q < num_ranks waits for source q, then the CTA syncs; with
    `counts`, source q has arrived once its flag or its counter reaches
    `target` (sources that send everything before signalling bump the
    counter). On one GPU at GPU scope."""
    tidx, _, _ = cute.arch.thread_idx()
    scope = "gpu" if num_ranks == 1 else "sys"
    if tidx < num_ranks:
        if cutlass.const_expr(counts is None):
            wait_flag(flags + tidx * 4, target, scope=scope)
        else:
            wait_flag(flags + tidx * 4, target, counts + tidx * 4, scope)
    cute.arch.barrier()


@cute.jit
def local_of(expert_id, lo_e, local_experts: int):
    """Local GEMM expert index of a routing slot, or -1."""
    res = Int32(-1)
    le = expert_id - lo_e
    if expert_id >= 0:
        if le >= 0:
            if le < local_experts:
                res = le
    return res


@cute.jit
def pick(vals, q):
    """`vals[q]` for a dynamic index `q` into a short list."""
    res = vals[0] * Int32(q == 0)
    for k in cutlass.range_constexpr(1, len(vals)):
        res = res + vals[k] * Int32(q == k)
    return res


@cute.jit
def warp_incl_scan(lane, v):
    """Inclusive prefix sum of `v` over the lanes of a warp."""
    incl = v
    for d in cutlass.range_constexpr(5):
        up = cute.arch.shuffle_sync_up(incl, 1 << d)
        if lane >= (1 << d):
            incl = incl + up
    return incl


@cute.jit
def src_of(i, es):
    """Split a flat index over the source slabs (starts `es` of sources
    1, 2, ...) into (src, rem)."""
    s = Int32(0)
    base = Int32(0)
    for q in cutlass.range_constexpr(len(es)):
        if i >= es[q]:
            s = Int32(q + 1)
            base = es[q]
    return s, i - base
