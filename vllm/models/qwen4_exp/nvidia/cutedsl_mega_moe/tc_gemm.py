# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FC1 + FC2 of a rank's received tokens in one launch on the tensor cores.

For small received batches: one persistent CTA per SM streams the weights of
the experts DispatchSort's tile tables name (or of the tables it builds from
the received routing) through a smem ring of 128 rows x 640 K stages;
swapped-operand block-scaled UMMAs take the 128 weight rows as M and up to
`nb` tokens of one expert as N (rounded up to 8). Every stage
carries its job's B operand: an FC1 stage the K slice of the job's received
NVFP4 rows (copied from the receive slabs through `perm`), an FC2 stage the
FC1 intermediates of the job's tokens. Each tile of the tables is split into
virtual experts of at most `nb` tokens (the same list in every CTA).

Jobs (an FC1 job: 128 rows of w13 over K, 4 stages; an FC2 job: two 128-row
blocks of w2 with one B operand) are claimed from a global counter, all FC1
jobs first. An FC1 job writes its tokens' NVFP4 intermediates (by `perm`
position), then releases a tagged flag; an FC2 job's staging acquires the 10
flags of its virtual expert. FC2 reduces the router-weighted bf16 rows into
`acc` (kept zero by Combine). After the Lamport dispatch the received routing,
rows and router weights are read from the landing rows, every word polled
until it landed.

On one GPU the bf16 shared expert can join: virtual experts of up to `nb`
of the rank's tokens, bf16 UMMAs on the same stage layout. Its FC1 jobs come
first and run before the exchange (they read only the token rows) and write
bf16 intermediates; its FC2 jobs, between the routed FC1 and FC2 jobs, reduce
the gate-weighted rows into the output.

Warps: 0-3 epilogues (TMEM lane quarters), 4 issues the UMMAs, 5 and 6 stage
the B operands of alternate stages, 7 claims the jobs and issues the weight
copies.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint16
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.cute_utils import cvt, recast_val
from vllm.utils.math_utils import round_up

from . import ptx, umma
from .comm import pick, wait_flag, warp_incl_scan
from .layout import (
    DISPATCH_SENTINEL,
    HIDDEN,
    INTER,
    RECV_M_SET,
    SF_BYTES,
    SLOTS,
    TILE_M,
    X_BYTES,
    EpGeometry,
    LocalLayout,
    SymmLayout,
)

ROWS = 128
KC = 640
CHUNKS = KC // 64
A_BYTES = ROWS * KC // 2
SF_ATOM = 512
SFA_BYTES = CHUNKS * SF_ATOM
B_OFF = A_BYTES + SFA_BYTES
STAGE_TX = A_BYTES + SFA_BYTES
FC1_N = 2 * INTER
FC1_JOBS = FC1_N // ROWS
FC1_STAGES = HIDDEN // KC
# 128-row w2 blocks per FC2 job (with one B operand)
FP = 2
FC2_JOBS = HIDDEN // ROWS // FP
# The bf16 shared expert (one GPU): a stage holds 160 K (320 B rows, as the
# NVFP4 stages' 640 K) and no scales. An FC1 job: 64 gate and 64 up rows; an
# FC2 job: one 128-row block of w2.
SKC = KC // 4
FC1S_STAGES = HIDDEN // SKC
FC2S_STAGES = INTER // SKC
FC2S_JOBS = HIDDEN // ROWS
NACC = 4
WARPS = 8
THREADS = WARPS * 32
EPI_WARPS = 4
MMA_WARP = 4
STG_WARP = 5
PROD_WARP = WARPS - 1
SF_COLS = 2 * 4 * CHUNKS
I_ROW = INTER // 2
IS_ROW = INTER // 16
# one stage's K slice of a token: NVFP4 bytes, scale bytes (FC1 and FC2)
SLICE = KC // 2
SLICE_SF = KC // 16
# per virtual expert: one per FC1 job
JOB_FLAGS = FC1_JOBS
# tokens per virtual expert (the UMMA N, at most 32)
NB = 32
# list positions in `vinfo` have 17 bits
POS_LIMIT = 1 << 17
# flag words: the last call's tag at 0, the call's first job number, FC2 jobs
# that read their intermediates, the claim counter (128 B apart)
_F_BASE = 16
_F_USED = 32
_F_CLAIM = 80
FLAG_WORDS = 128
QUEUE = 32
# a job number past every call's jobs
_PAST = 1 << 30
# misc words: TMEM address, the call's tag, virtual experts, the CTA's first
# claimed job number, jobs in the queue, the call's first job number, then
# the staged FC2 stage per ring slot
_M_TMEM = 0
_M_TAG = 1
_M_NV = 2
_M_FIRST = 3
_M_QLEN = 4
_M_CBASE = 5
_M_STAGED = 6

_EPI_BAR = 2


def max_vexperts(geo: EpGeometry, max_recv: int, nb: int, own_hint: int = 0) -> int:
    """Virtual experts of up to `max_recv` received rows, or with `own_hint`
    of the own tables of up to that many tokens per source."""
    if own_hint:
        return geo.local_experts + (geo.num_ranks * own_hint * SLOTS + nb - 1) // nb
    return geo.max_num_tiles(max_recv) + (max_recv * SLOTS + nb - 1) // nb


def shared_flag_words(tokens: int) -> int:
    """The shared expert's FC1 job flags for up to `tokens` tokens."""
    return ((tokens + NB - 1) // NB) * JOB_FLAGS


def job_flag_words(geo: EpGeometry, max_recv: int, own_hint: int) -> int:
    """Job flags of the TcGemms of up to `max_recv` received rows and of own
    tables of up to `own_hint` tokens per source."""
    return JOB_FLAGS * max(
        max_vexperts(geo, max_recv, NB), max_vexperts(geo, max_recv, NB, own_hint)
    )


def max_tokens(geo: EpGeometry) -> int:
    """The most tokens per rank whose received rows' list positions fit
    `POS_LIMIT` (DispatchSort's tables)."""
    t = 0
    while geo.max_num_tiles(geo.num_ranks * (t + 1)) * TILE_M < POS_LIMIT:
        t += 1
    return t


class _Layout:
    """Smem byte offsets for up to `max_recv` received rows, `nb` tokens
    per virtual expert; with `own_hint` the tables are built from the
    received routing of up to that many tokens per source. The weight ring
    has as many stages (`nstages`) as fit in smem and their scales in
    TMEM."""

    def __init__(self, geo: EpGeometry, max_recv: int, nb: int, own_hint: int):
        assert nb % 8 == 0 and nb <= 32
        self.local_experts = geo.local_experts
        self.max_tiles = geo.max_num_tiles(max_recv)
        self.tpt = (self.max_tiles + THREADS - 1) // THREADS
        self.pairs = 0
        # own tables: local experts per thread
        self.epp = (geo.local_experts + THREADS - 1) // THREADS
        if own_hint:
            self.rows = geo.num_ranks * own_hint
            self.pairs = self.rows * SLOTS
            self.mw = (self.rows + 31) // 32
            self.npt = (self.pairs + THREADS - 1) // THREADS
            assert self.pairs < 1 << 16
        else:
            assert self.max_tiles * TILE_M < POS_LIMIT and geo.local_experts <= 512
        self.nvmax = max_vexperts(geo, max_recv, nb, own_hint)
        self.sfb_off = B_OFF + nb * SLICE
        # scale atoms of the B operand 16 * nb B apart: their rows nb.. (not
        # read by the UMMA) alias the next K chunk's
        self.sfb_pitch = 16 * nb
        self.stage = round_up(
            self.sfb_off + (CHUNKS - 1) * self.sfb_pitch + SF_ATOM, 1024
        )
        # FC1: gate exchange; FC2: per-warp bf16 transpose; two, by job parity
        self.gsz = max(64 * nb * 4, nb * ROWS * 2)
        self.own_hint = own_hint
        self.acc_col = 0
        # scales of ring slot `i` at `sfa_col + i * SF_COLS` (SFA, then
        # SFB): a slot's copies must not wait for the previous stage's UMMAs
        self.sfa_col = NACC * nb
        cap = umma.smem_capacity()
        n = 2
        while (
            self.sfa_col + (n + 1) * SF_COLS <= umma.TMEM_COLS
            and self._place(n + 1) <= cap
        ):
            n += 1
        self.nstages = n
        assert self._place(n) <= cap, self.smem
        # one CTA per SM: a CTA can claim a job while it waits for all of TMEM
        assert 2 * self.smem > cap
        # own tables: the experts' row masks live in the ring while the
        # tables are built
        self.mask = 0
        if own_hint:
            assert geo.local_experts * self.mw * 4 <= n * self.stage

    def _place(self, nstages: int) -> int:
        """The offsets past a ring of `nstages` stages; returns the smem
        size."""
        self.gbuf = nstages * self.stage
        self.alpha = self.gbuf + 2 * self.gsz
        # per virtual expert: expert | first list position << 9 | tokens << 26
        self.vinfo = self.alpha + 2 * self.local_experts * 4
        self.wsum = self.vinfo + self.nvmax * 4
        # own tables: list position of each expert's first pair, then the
        # pairs (row * SLOTS + slot, rows enumerated as source * own_hint +
        # token) by expert, then row
        self.pbase = self.wsum + WARPS * 4
        self.list = self.pbase + (self.local_experts * 4 if self.own_hint else 0)
        self.queue = round_up(self.list + self.pairs * 2, 16)
        self.bar = round_up(self.queue + QUEUE * 4, 8)
        self.nbar = 2 * nstages + 2 * NACC
        self.misc = self.bar + self.nbar * 8
        self.misc_words = _M_STAGED + nstages
        self.smem = self.misc + self.misc_words * 4
        return self.smem


def _stage_ptx(nb: int, sfb_off: int, sfb_pitch: int, bf16: bool = False) -> str:
    """One stage's tcgen05 issue as a single block run by the whole warp, one
    elected thread issuing: 10 SFA and 10 SFB scale copies, 10 UMMAs, the
    commits (the same thread must commit what it issued). Operands: stage smem
    address, accumulator, SFA and SFB TMEM addresses, first-UMMA accumulate
    flag, instruction descriptor, slot-free mbarrier, accumulator-full
    mbarrier (committed if nonzero). Descriptors are offsets from one base:
    smem addresses stay below 2^18. CuTe's `cute.gemm` / `cute.copy` would
    elect a thread per instruction. `bf16`: 10 K-16 bf16 UMMAs on the same
    32 B K steps, no scales."""
    cpb = umma.desc_bits(0, 128, umma.SW_NONE)
    ab = umma.desc_bits(16, 512, umma.SW_64B)
    bb = umma.desc_bits(16 * nb, 128, umma.SW_NONE)
    t = [
        "{ .reg .pred e, p, q, r; .reg .b32 l, ta, tb; .reg .b64 ds, da, db;",
        "elect.sync l|e, 0xffffffff; setp.ne.b32 p, $4, 0; setp.eq.b32 q, $4, $4;",
        "setp.ne.and.b32 r, $7, 0, e; cvt.u64.u32 ds, $0; shr.u64 ds, ds, 4;",
    ]
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    for c in range(0 if bf16 else CHUNKS):
        t.append(
            f"add.s64 da, ds, {cpb + (A_BYTES + c * SF_ATOM) // 16};"
            f" add.u32 ta, $2, {4 * c}; @e {cp} [ta], da;"
            f" add.s64 db, ds, {cpb + (sfb_off + c * sfb_pitch) // 16};"
            f" add.u32 tb, $3, {4 * c}; @e {cp} [tb], db;"
        )
    mma = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
    if bf16:
        mma = "tcgen05.mma.cta_group::1.kind::f16"
    for kk in range(CHUNKS):
        scales = "" if bf16 else " [ta], [tb],"
        t.append(
            f"add.s64 da, ds, {ab + ((kk // 2) * 8192 + (kk % 2) * 32) // 16};"
            f" add.s64 db, ds, {bb + (B_OFF + kk * 32 * nb) // 16};"
            f" add.u32 ta, $2, {4 * kk}; add.u32 tb, $3, {4 * kk};"
            f" @e {mma} [$1], da, db, $5,{scales} {'p' if kk == 0 else 'q'};"
        )
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    t.append(f"@e {commit} [$6]; @r {commit} [$7]; }}")
    return " ".join(t)


@dsl_user_op
def _issue_stage(
    st, acc, sfa, sfb, acc0, idesc, bar, accbar, *, text: str, loc=None, ip=None
):
    ptx._asm(
        None,
        [ptx._i32(v, loc, ip) for v in (st, acc, sfa, sfb, acc0, idesc, bar, accbar)],
        text,
        "r,r,r,r,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _e2m1x2(lo, hi, *, loc=None, ip=None):
    """Two floats -> one E2M1x2 byte (lo in the low nibble)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptx._f32(lo, loc, ip), ptx._f32(hi, loc, ip)],
            "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u32.u8 $0, b; }",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_before(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _fence_after(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


def _smem(addr, n, dtype=Int32, align=4):
    """The `n` values at smem byte address `addr`."""
    return cute.make_tensor(ptx.sptr(addr, dtype, align), cute.make_layout(n))


def _gmem(addr, shape, dtype=Int32, align=4):
    return cute.make_tensor(ptx.gptr(addr, dtype, align), cute.make_layout(shape))


def _ldg(addr, dtype=Int32, **kw):
    return cute.arch.load(ptx.gptr(addr, dtype), dtype, **kw)


def _atom_inc(addr):
    """Relaxed gpu-scope fetch-and-increment of the global word at `addr`."""
    return cute.arch.atomic_add(ptx.gptr(addr), Int32(1), sem="relaxed", scope="gpu")


def _landed(addr, n=1, stride=4, vec=1, mask=None):
    """Words of the Lamport dispatch's landing rows (`ptx.ld_landed`)."""
    return ptx.ld_landed(addr, mask, n, stride, vec, DISPATCH_SENTINEL)


class TcGemm:
    """FC1 + FC2 of up to `max_recv` received rows in one launch."""

    def __init__(
        self,
        num_ctas: int,
        cap: int,
        geo: EpGeometry,
        max_recv: int,
        own_hint: int = 0,
        evict_first: bool = True,
        lamport: bool = False,
        shared: bool = False,
    ):
        """`own_hint` > 0: the tables come from the received routing of up
        to that many tokens per source instead of DispatchSort's tile tables
        (which may then be empty), and the kernel is launched at
        DispatchSort's start: it waits for the exchange flags itself instead
        of for DispatchSort; `evict_first`: the weight copies are L2
        evict-first; `lamport` (with `own_hint`): the rows came by the Lamport
        dispatch, `own_hint` slots per source: every word is read from the
        landing rows, polled until it landed, instead of after the
        exchange; `shared` (one GPU): also the bf16 shared expert of the
        rank's tokens (up to `max_recv`), its FC1 jobs before the exchange or
        DispatchSort (they need neither) and its FC2 jobs, weighted by
        DispatchSort's gates, between the routed FC1 and FC2 jobs."""
        self.G = num_ctas
        self.cap = cap
        self.geo = geo
        self.nb = NB
        self.own_hint = own_hint
        self.early = own_hint > 0
        self.evict_first = evict_first
        self.lamport = lamport
        self.shared = shared
        # one GPU: the tables poll the routing DispatchSort writes first; the
        # routed FC1 staging and the FC2 epilogues wait for the exchange
        # (rows, gates, zeroed output rows)
        self.early_routing = self.early and geo.num_ranks == 1 and not lamport
        assert not lamport or own_hint
        assert not shared or (geo.num_ranks == 1 and not lamport)
        self.sl = SymmLayout(cap, geo)
        self.ll = LocalLayout(cap, geo)
        self.L = _Layout(geo, max_recv, NB, own_hint)
        assert self.L.max_tiles <= self.ll.max_tiles and own_hint <= cap
        self.text = _stage_ptx(NB, self.L.sfb_off, self.L.sfb_pitch)
        self.text_bf16 = _stage_ptx(NB, self.L.sfb_off, self.L.sfb_pitch, True)

    @cute.jit
    def __call__(
        self,
        local: Int64,
        rank: Int32,
        lws: Int64,
        w13: Int64,
        w13_sf: Int64,
        w2: Int64,
        w2_sf: Int64,
        alpha1: Int64,
        alpha2: Int64,
        gs2_ptr: Int64,
        acc: Int64,
        rq: Int64,
        rs: Int64,
        wfl: Int64,
        flags: Int64,
        hs: Int64,
        m: Int32,
        tmap13s: Int64,
        tmap2s: Int64,
        inter_s: Int64,
        sg: Int64,
        sfl: Int64,
        stream: cuda.CUstream,
    ):
        """With `shared`: the rank's `m` bf16 token rows `hs`, the shared
        expert's w13 / w2 TMA descriptors, its bf16 intermediates (`m` x
        INTER), the tokens' gates and its job flags (`shared_flag_words`);
        unused otherwise."""
        self.kernel(
            local,
            rank,
            lws,
            w13,
            w13_sf,
            w2,
            w2_sf,
            alpha1,
            alpha2,
            gs2_ptr,
            acc,
            rq,
            rs,
            wfl,
            flags,
            hs,
            m,
            tmap13s,
            tmap2s,
            inter_s,
            sg,
            sfl,
        ).launch(
            grid=[self.G, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.L.smem,
            stream=stream,
            use_pdl=True,
        )

    def _misc(self, base):
        return _smem(base + self.L.misc, self.L.misc_words)

    @cute.jit
    def _claim(self, flags):
        """Lane 0: the next global job number (one claim per CTA past the
        call's last job); other lanes 0."""
        v = Int32(0)
        if cute.arch.lane_idx() == 0:
            v = _atom_inc(flags + _F_CLAIM * 4)
        return v

    @cute.jit
    def _job(self, base, k):
        """This CTA's `k`-th job (posted by the producer warp): FC1 jobs
        `c < 10 nu` are `(c // 10, c % 10)`, then FC2 jobs, all by
        virtual expert; from `20 nu` on: no more jobs."""
        qlen = self._misc(base).iterator + _M_QLEN
        while cute.arch.load(qlen, Int32, sem="acquire", scope="cta") <= k:
            pass
        return _smem(base + self.L.queue, QUEUE)[k % QUEUE]

    @cute.jit
    def _bar(self, base, i):
        return ptx.sptr(base + self.L.bar + i * 8, Int64, 8)

    @cute.jit
    def _info(self, base, v):
        """(local expert, first perm position, tokens) of virtual expert
        `v`."""
        x = _smem(base + self.L.vinfo, self.L.nvmax)[v]
        return x & 511, (x >> 9) & (POS_LIMIT - 1), (x >> 26) & 63

    @cute.jit
    def _sinfo(self, j, m):
        """(first token, tokens) of the shared expert's virtual expert `j` of
        the `m` tokens."""
        return j * self.nb, cutlass.min(m - j * self.nb, self.nb)

    @staticmethod
    def _ranges(nu, nsv):
        """First job numbers of the routed FC1, shared FC2 and routed FC2 jobs
        of `nu` routed and `nsv` shared virtual experts (the shared FC1 jobs
        come first)."""
        na = nsv * FC1_JOBS
        n1 = na + nu * FC1_JOBS
        return na, n1, n1 + nsv * FC2S_JOBS

    @cute.jit
    def _pair(self, lws, base, pos):
        """(received row, expanded index row * SLOTS + slot) of list position
        `pos`; with the Lamport dispatch the second is the landing rows' pair
        index instead."""
        res = (Int32(0), Int32(0))
        if cutlass.const_expr(self.lamport):
            p = Int32(_smem(base + self.L.list, self.L.pairs, Uint16, 2)[pos])
            r = p // SLOTS
            q = r // self.own_hint
            res = (q * self.cap + r - q * self.own_hint, p)
        elif cutlass.const_expr(self.own_hint):
            p = Int32(_smem(base + self.L.list, self.L.pairs, Uint16, 2)[pos])
            r = p // SLOTS
            q = r // self.own_hint
            row = q * self.cap + r - q * self.own_hint
            res = (row, row * SLOTS + p - r * SLOTS)
        else:
            ex = _ldg(lws + self.ll.perm + Int64(pos) * 4)
            res = (ex // SLOTS, ex)
        return res

    @cute.kernel
    def kernel(
        self,
        local: Int64,
        rank: Int32,
        lws: Int64,
        w13: Int64,
        w13_sf: Int64,
        w2: Int64,
        w2_sf: Int64,
        alpha1: Int64,
        alpha2: Int64,
        gs2_ptr: Int64,
        acc: Int64,
        rq: Int64,
        rs: Int64,
        wfl: Int64,
        flags: Int64,
        hs: Int64,
        m: Int32,
        tmap13s: Int64,
        tmap2s: Int64,
        inter_s: Int64,
        sg: Int64,
        sfl: Int64,
    ):
        L = self.L
        sh = (hs, m, tmap13s, tmap2s, inter_s, sg, sfl)
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        misc = self._misc(base)

        ns = L.nstages
        if tidx == 0:
            for i in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(self._bar(base, i), 2)
                cute.arch.mbarrier_init(self._bar(base, ns + i), 1)
            for a in cutlass.range_constexpr(NACC):
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + a), 1)
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + NACC + a), EPI_WARPS)
            for i in cutlass.range_constexpr(ns):
                misc[_M_STAGED + i] = Int32(0)
            misc[_M_QLEN] = Int32(0)
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(umma.TMEM_COLS, misc.iterator + _M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        alphas = []
        for k in cutlass.range_constexpr(
            (2 * self.geo.local_experts + THREADS - 1) // THREADS
        ):
            i = cutlass.min(tidx + THREADS * k, 2 * self.geo.local_experts - 1)
            src = alpha1 + Int64(i) * 4
            if i >= self.geo.local_experts:
                src = alpha2 + Int64(i - self.geo.local_experts) * 4
            alphas.append(_ldg(src, Float32))
        # the previous call's TcGemm set them; claim before the exchange lands
        if tidx == 0:
            misc[_M_TAG] = _ldg(flags, sem="relaxed", scope="sys") + 1
            misc[_M_CBASE] = _ldg(flags + _F_BASE * 4, sem="relaxed", scope="sys")
        if warp == PROD_WARP:  # noqa: SIM102
            if cute.arch.lane_idx() == 0:
                misc[_M_FIRST] = _atom_inc(flags + _F_CLAIM * 4)
                if cutlass.const_expr(self.shared):
                    umma.acquire_tensor_map(tmap13s)
                    umma.acquire_tensor_map(tmap2s)
        par = Int32(0)
        if cutlass.const_expr(self.own_hint):
            # the previous Combine set the epoch; read before the exchange lands
            par = _ldg(lws + self.ll.epoch, Int64, sem="relaxed", scope="sys") & 1
        # each role's queue position, stage, accumulator use; the next claim
        k = Int32(0)
        s = Int32(0)
        ka = Int32(0)
        nxt = Int32(0)
        nsv = 0
        if cutlass.const_expr(self.shared):
            # The shared expert's FC1 jobs, before the exchange: it needs
            # neither the routing nor DispatchSort's output rows.
            nsv = (m + self.nb - 1) // self.nb
            na = nsv * FC1_JOBS
            _fence_before()
            cute.arch.barrier()
            _fence_after()
            if warp < EPI_WARPS:
                k, s, ka = self._epilogue(
                    local,
                    local,
                    lws,
                    gs2_ptr,
                    acc,
                    rq,
                    rs,
                    wfl,
                    base,
                    Int32(0),
                    nsv,
                    na,
                    sh,
                    k,
                    s,
                    ka,
                )
            if warp == MMA_WARP:
                k, s, ka = self._mma(base, Int32(0), nsv, na, m, k, s, ka)
            if warp == STG_WARP or warp == STG_WARP + 1:
                k, s = self._stage(
                    local,
                    local,
                    lws,
                    rq,
                    rs,
                    wfl,
                    flags,
                    base,
                    Int32(0),
                    nsv,
                    na,
                    sh,
                    k,
                    s,
                )
            if warp == PROD_WARP:
                nxt = misc[_M_FIRST]
                k, s, nxt = self._produce(
                    w13,
                    w13_sf,
                    w2,
                    w2_sf,
                    flags,
                    base,
                    Int32(0),
                    nsv,
                    na,
                    sh,
                    k,
                    s,
                    nxt,
                    True,
                )
            _fence_before()
            cute.arch.barrier()
            _fence_after()
        if cutlass.const_expr(self.own_hint):
            # in the ring: after the shared FC1 jobs
            mask = _smem(base + L.mask, self.geo.local_experts * L.mw)
            i = tidx
            while i < self.geo.local_experts * L.mw:
                mask[i] = Int32(0)
                i += THREADS
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        if cutlass.const_expr(self.early):
            if cutlass.const_expr(not (self.lamport or self.early_routing)):
                self._wait_exchange(local, lws)
        else:
            cute.arch.griddepcontrol_wait()
        land = local
        if cutlass.const_expr(self.lamport):
            land = local + Int64(par) * self.sl.lset

        alpha = _smem(base + L.alpha, 2 * self.geo.local_experts, Float32)
        for k in cutlass.range_constexpr(len(alphas)):
            i = tidx + THREADS * k
            if i < 2 * self.geo.local_experts:
                alpha[i] = alphas[k]
        if cutlass.const_expr(self.own_hint):
            self._tables_own(local, land, par, rank, m, base)
        else:
            self._tables(lws, base)
        nu = misc[_M_NV]
        total = nu * (FC1_JOBS + FC2_JOBS) + nsv * (FC1_JOBS + FC2S_JOBS)
        if warp < EPI_WARPS:
            self._epilogue(
                local,
                land,
                lws,
                gs2_ptr,
                acc,
                rq,
                rs,
                wfl,
                base,
                nu,
                nsv,
                total,
                sh,
                k,
                s,
                ka,
            )
        if warp == MMA_WARP:
            self._mma(base, nu, nsv, total, m, k, s, ka)
        if warp == STG_WARP or warp == STG_WARP + 1:
            self._stage(
                local,
                land,
                lws,
                rq,
                rs,
                wfl,
                flags,
                base,
                nu,
                nsv,
                total,
                sh,
                k,
                s,
            )
        if warp == PROD_WARP:
            if cutlass.const_expr(not self.shared):
                nxt = misc[_M_FIRST]
            self._produce(
                w13,
                w13_sf,
                w2,
                w2_sf,
                flags,
                base,
                nu,
                nsv,
                total,
                sh,
                k,
                s,
                nxt,
                False,
            )
        _fence_before()
        cute.arch.barrier()
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(
                cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + _M_TMEM),
                umma.TMEM_COLS,
            )
        if cutlass.const_expr(self.geo.num_ranks == 1):  # noqa: SIM102
            # One GPU: no Combine follows; the last CTA advances the epoch.
            # No fences: the next kernels read it after their grid dependency
            # wait.
            if tidx == 0:  # noqa: SIM102
                if _atom_inc(lws + self.ll.done) == self.G - 1:
                    ptx.st_b32(lws + self.ll.done, 0)
                    ep = _ldg(lws + self.ll.epoch, Int64, sem="relaxed", scope="gpu")
                    ptx.st_b64(lws + self.ll.epoch, ep + 1)
        if cutlass.const_expr(self.early):
            # complete only after DispatchSort, as Combine's wait assumes
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def _wait_exchange(self, local, lws):
        """Thread q < num_ranks waits for source q's rows and routing
        (as DispatchSort does), then the CTA syncs."""
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < self.geo.num_ranks:
            target = _ldg(lws + self.ll.epoch, Int64, sem="relaxed", scope="sys") + 1
            wait_flag(
                local + self.sl.disp_cnt + tidx * 8,
                target,
                scope="gpu" if self.geo.num_ranks == 1 else "sys",
            )
        cute.arch.barrier()

    @cute.jit
    def _wait_rows(self, local, lws):
        """`early_routing`, every thread of the calling warps: until the
        exchange (the rows, gates and zeroed output rows are in place)."""
        target = _ldg(lws + self.ll.epoch, Int64, sem="relaxed", scope="gpu") + 1
        wait_flag(local + self.sl.disp_cnt, target, scope="gpu")

    @cute.jit
    def _tables(self, lws, base):
        """All threads: the virtual experts (`vinfo`, their count in
        `misc`): each tile of DispatchSort's tables in chunks of up to `nb`
        tokens, in tile order."""
        L, ll = self.L, self.ll
        nb = self.nb
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        misc = self._misc(base)
        wsum = _smem(base + L.wsum, WARPS)
        vinfo = _smem(base + L.vinfo, L.nvmax)
        nt = _ldg(lws + ll.ntiles)
        exps = []
        lims = []
        for k in cutlass.range_constexpr(L.tpt):
            t = cutlass.min(tidx * L.tpt + k, L.max_tiles - 1)
            exps.append(_ldg(lws + ll.tile_expert + t * 4))
            lims.append(_ldg(lws + ll.tile_limit + t * 4))
        cnts = []
        own = Int32(0)
        for k in cutlass.range_constexpr(L.tpt):
            t = tidx * L.tpt + k
            c = cutlass.min(lims[k] - t * TILE_M, TILE_M)
            if t >= nt:
                c = Int32(0)
            cnts.append(c)
            own = own + (c + nb - 1) // nb
        x = warp_incl_scan(lane, own)
        if lane == 31:
            wsum[warp] = x
        cute.arch.barrier()
        pre = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            ws = wsum[w]
            if w < warp:
                pre = pre + ws
            tot = tot + ws
        vb = x - own + pre
        for k in cutlass.range_constexpr(L.tpt):
            t = tidx * L.tpt + k
            c = cnts[k]
            j = Int32(0)
            while nb * j < c:
                vinfo[vb + j] = (
                    exps[k]
                    | ((t * TILE_M + nb * j) << 9)
                    | (cutlass.min(c - nb * j, nb) << 26)
                )
                j += 1
            vb = vb + j
        if tidx == 0:
            misc[_M_NV] = tot
        cute.arch.barrier()

    @cute.jit
    def _tables_own(self, local, land, par, rank, m, base):
        """All threads: like `_tables`, but from the received routing (rows
        `source * own_hint + token`): a row mask per local expert, then
        chunks of up to `nb` of each expert's pairs by row, the experts in
        order, and the pair list (`list`). The Lamport dispatch sends every
        row (-1 ids past a source's tokens) into the landing set `land`; with
        `early_routing` the `m` tokens' ids are polled until they landed."""
        L, sl = self.L, self.sl
        nb = self.nb
        hm = self.own_hint
        mw = L.mw
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        misc = self._misc(base)
        mask = _smem(base + L.mask, self.geo.local_experts * mw)
        wsum = _smem(base + L.wsum, WARPS)
        vinfo = _smem(base + L.vinfo, L.nvmax)
        pbase = _smem(base + L.pbase, self.geo.local_experts)
        plist = _smem(base + L.list, L.pairs, Uint16, 2)
        lo_e = rank * self.geo.local_experts
        ms = []
        ids = []
        if cutlass.const_expr(self.lamport):
            on = Int32(0)
            for k in cutlass.range_constexpr(L.npt):
                on = on | (Int32(tidx + THREADS * k < L.pairs) << k)
            ids = _landed(land + sl.lids + tidx * 4, L.npt, THREADS * 4, 1, on)
        elif cutlass.const_expr(self.early_routing):
            ms = [m]
            on = Int32(0)
            for k in cutlass.range_constexpr(L.npt):
                on = on | (Int32(tidx + THREADS * k < m * SLOTS) << k)
            lids = local + sl.ids + Int64(par) * sl.ids_set
            ids = _landed(lids + tidx * 4, L.npt, THREADS * 4, 1, on)
        else:
            rm = local + sl.recv_m + par * RECV_M_SET
            ms = [
                _ldg(rm + q * 4, sem="relaxed", scope="sys")
                for q in range(self.geo.num_ranks)
            ]
            lids = local + sl.ids + Int64(par) * sl.ids_set
            for k in cutlass.range_constexpr(L.npt):
                p = cutlass.min(tidx + THREADS * k, L.pairs - 1)
                r = p // SLOTS
                q = r // hm
                row = Int64(q * self.cap + r - q * hm)
                ids.append(_ldg(lids + (row * SLOTS + p - r * SLOTS) * 4))
        les = []
        for k in cutlass.range_constexpr(L.npt):
            p = tidx + THREADS * k
            r = cutlass.min(p, L.pairs - 1) // SLOTS
            q = r // hm
            le = ids[k] - lo_e
            ok = Int32(p < L.pairs)
            if cutlass.const_expr(not self.lamport):
                ok = ok * Int32(r - q * hm < pick(ms, q))
            ok = ok * Int32(le >= 0) * Int32(le < self.geo.local_experts)
            le = le * ok - (1 - ok)
            les.append(le)
            if ok != 0:
                cute.arch.red(
                    mask.iterator + (le * mw + r // 32),
                    Int32(1) << (r % 32),
                    op="or",
                    dtype="b32",
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.barrier()
        # experts tidx * epp .. tidx * epp + epp - 1 of this thread
        epp = L.epp
        cs = []
        nvs = []
        own = Int32(0)
        for q in cutlass.range_constexpr(epp):
            e = tidx * epp + q
            c = Int32(0)
            if e < self.geo.local_experts:
                for w in cutlass.range_constexpr(mw):
                    c = c + cute.arch.popc(mask[e * mw + w])
            nv = (c + nb - 1) // nb
            cs.append(c)
            nvs.append(nv)
            own = own + ((c << 16) | nv)
        x = warp_incl_scan(lane, own)
        if lane == 31:
            wsum[warp] = x
        cute.arch.barrier()
        pre = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            ws = wsum[w]
            if w < warp:
                pre = pre + ws
            tot = tot + ws
        ex = x - own + pre
        pb = ex >> 16
        vb = ex & 0xFFFF
        for q in cutlass.range_constexpr(epp):
            e = tidx * epp + q
            if e < self.geo.local_experts:
                pbase[e] = pb
                j = Int32(0)
                while j < nvs[q]:
                    vinfo[vb + j] = (
                        e
                        | ((pb + nb * j) << 9)
                        | (cutlass.min(cs[q] - nb * j, nb) << 26)
                    )
                    j += 1
            pb = pb + cs[q]
            vb = vb + nvs[q]
        if tidx == 0:
            misc[_M_NV] = tot & 0xFFFF
        cute.arch.barrier()
        for k in cutlass.range_constexpr(L.npt):
            p = tidx + THREADS * k
            le = cutlass.max(les[k], 0)
            r = cutlass.min(p, L.pairs - 1) // SLOTS
            pos = pbase[le]
            for w in cutlass.range_constexpr(mw):
                bits = mask[le * mw + w]
                if r // 32 == w:
                    bits = bits & ((1 << (r % 32)) - 1)
                if r // 32 < w:
                    bits = Int32(0)
                pos = pos + cute.arch.popc(bits)
            if les[k] >= 0:
                plist[pos] = Uint16(p)
        # the weight copies overwrite the masks
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()

    @cute.jit
    def _issue(self, s, src, sfsrc, base, row0=0, z=0, halves: bool = False):
        """Producer warp: weights of stage `s` into ring slot `s % nstages`:
        the five `umma.sw64_tiles_` tiles at `src` (128 rows x 640 K), then
        the stage's 10 scale atoms from `sfsrc`; bf16 (`sfsrc` None): 128
        rows from `row0` and 64 B K chunks `z..` of the TMA descriptor `src`,
        no scales, `halves`: 64 rows from `row0` of each half (4D)."""
        lane = cute.arch.lane_idx()
        ns = self.L.nstages
        slot = s % ns
        if s >= ns:
            self._wait(self._bar(base, ns + slot), ((s // ns) + 1) & 1)
        if lane == 0:
            full = self._bar(base, slot)
            dst = base + slot * self.L.stage
            fb = full.toint()
            if cutlass.const_expr(sfsrc is None):
                cute.arch.mbarrier_arrive_and_expect_tx(full, A_BYTES)
                if cutlass.const_expr(halves):
                    umma.tma_4d(dst, src, Int32(0), row0, Int32(0), z, fb)
                else:
                    umma.tma_3d(dst, src, Int32(0), row0, z, fb)
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(full, STAGE_TX)
                ef = self.evict_first
                ptx.bulk_g2s(dst, src, A_BYTES, fb, ef)
                ptx.bulk_g2s(dst + A_BYTES, sfsrc, SFA_BYTES, fb, ef)
        cute.arch.sync_warp()

    @cute.jit
    def _produce(
        self,
        w13,
        w13_sf,
        w2,
        w2_sf,
        flags,
        base,
        nu,
        nsv,
        end,
        sh,
        k,
        s,
        nxt,
        before_exchange: bool,
    ):
        """Producer warp: claims the jobs, posts them to the CTA's queue and
        issues their weight stages; the next job is claimed once the current
        one's stages are issued, so CTAs that start late (on SMs DispatchSort
        still held) find jobs. Once out of jobs the CTA triggers the next
        kernel's launch (Combine's; on one GPU the next layer's): every CTA
        has started by then, so it cannot take their SMs. Without jobs the
        CTA's claim advances the call's first job number instead. A CTA that
        read the next call's first job number (it
        started after the last FC2 job advanced it) sees a negative job: its
        claim was past the end. Jobs from `end` on end the loop, posted but
        not claimed past: `before_exchange` (the shared FC1 jobs) leaves the
        first later job for the next loop. Returns the queue position, stage
        and claim to continue from."""
        misc = self._misc(base)
        queue = _smem(base + self.L.queue, QUEUE)
        cbase = misc[_M_CBASE]
        na, n1, n2 = self._ranges(nu, nsv)
        if cutlass.const_expr(not before_exchange):  # noqa: SIM102
            if end == 0:  # noqa: SIM102
                if cute.arch.lane_idx() == 0:
                    _atom_inc(flags + _F_BASE * 4)
        done = Int32(0)
        while done == Int32(0):
            c = cute.arch.shuffle_sync(nxt, 0) - cbase
            if c < 0:
                c = Int32(_PAST)
            if cute.arch.lane_idx() == 0:
                queue[k % QUEUE] = c
                cute.arch.store(
                    misc.iterator + _M_QLEN, k + 1, sem="release", scope="cta"
                )
            if c >= end:
                done = Int32(1)
                if cutlass.const_expr(not before_exchange):
                    cute.arch.griddepcontrol_launch_dependents()
            else:
                if c < na:
                    if cutlass.const_expr(self.shared):
                        for q in cutlass.range_constexpr(FC1S_STAGES):
                            self._issue(
                                s,
                                sh[2],
                                None,
                                base,
                                (c % FC1_JOBS) * (ROWS // 2),
                                Int32(q * (KC // 128)),
                                True,
                            )
                            s += 1
                elif c < n1:
                    e, _, _ = self._info(base, (c - na) // FC1_JOBS)
                    row0 = e * FC1_N + ((c - na) % FC1_JOBS) * ROWS
                    for q in cutlass.range_constexpr(FC1_STAGES):
                        self._issue(
                            s,
                            w13 + Int64(row0) * (HIDDEN // 2) + q * A_BYTES,
                            w13_sf + Int64(row0) * (HIDDEN // 16) + q * SFA_BYTES,
                            base,
                        )
                        s += 1
                elif c < n2:
                    if cutlass.const_expr(self.shared):
                        row0 = ((c - n1) % FC2S_JOBS) * ROWS
                        for q in cutlass.range_constexpr(FC2S_STAGES):
                            self._issue(
                                s, sh[3], None, base, row0, Int32(q * (KC // 128))
                            )
                            s += 1
                else:
                    g = c - n2
                    e, _, _ = self._info(base, g // FC2_JOBS)
                    for h in cutlass.range_constexpr(FP):
                        row0 = e * HIDDEN + ((g % FC2_JOBS) * FP + h) * ROWS
                        self._issue(
                            s,
                            w2 + Int64(row0) * (INTER // 2),
                            w2_sf + Int64(row0) * (INTER // 16),
                            base,
                        )
                        s += 1
                nxt = self._claim(flags)
                k += 1
        return k, s, nxt

    @cute.jit
    def _wait(self, bar, parity):
        while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
            pass

    @cute.jit
    def _mma_stage(self, s, a, acc0, last, idesc, taddr, base, bf16: bool = False):
        """MMA warp: the 10 UMMAs of stage `s` into accumulator `a` (`acc0`:
        the first one accumulates too), then frees the slot and, for the
        job's `last` stage, signals the accumulator."""
        ns = self.L.nstages
        slot = s % ns
        self._wait(self._bar(base, slot), (s // ns) & 1)
        _fence_after()
        sfa = taddr + self.L.sfa_col + slot * SF_COLS
        _issue_stage(
            base + slot * self.L.stage,
            taddr + self.L.acc_col + a * self.nb,
            sfa,
            sfa + 4 * CHUNKS,
            acc0,
            idesc,
            self._bar(base, ns + slot).toint(),
            self._bar(base, 2 * ns + a).toint() * last,
            text=self.text_bf16 if bf16 else self.text,
        )

    @cute.jit
    def _mma_acc(self, base, ka):
        """MMA warp: accumulator of use `ka`, once its previous use is read."""
        a = ka % NACC
        if ka >= NACC:
            self._wait(
                self._bar(base, 2 * self.L.nstages + NACC + a), ((ka // NACC) + 1) & 1
            )
        return a

    @cute.jit
    def _mma_job(self, s, ka, nstages, idesc, taddr, base, bf16: bool = False):
        """MMA warp: stages `s .. s + nstages - 1` into accumulator use
        `ka`."""
        a = self._mma_acc(base, ka)
        q = Int32(0)
        while q < nstages:
            self._mma_stage(
                s + q,
                a,
                Int32(q > 0),
                Int32(q == nstages - 1),
                idesc,
                taddr,
                base,
                bf16,
            )
            q += 1

    @cute.jit
    def _mma(self, base, nu, nsv, end, m, k, s, ka):
        """MMA warp: an FC1 job accumulates its 4 stages into one accumulator
        (`NACC` of them, `nb` columns each), an FC2 job each stage into
        its own, a shared FC1 or FC2 job its 4 stages into one; N is the
        virtual expert's token count rounded up to 8 (16 for bf16). Returns
        the queue position, stage and accumulator use to continue from."""
        taddr = self._misc(base)[_M_TMEM]
        idesc0 = Int32(umma.instr_desc_nvf4(8) & ~(63 << 17))
        idesc0s = Int32(umma.instr_desc_bf16(16) & ~(63 << 17))
        na, n1, n2 = self._ranges(nu, nsv)
        done = Int32(0)
        while done == Int32(0):
            c = self._job(base, k)
            if c >= end:
                done = Int32(1)
            else:
                if c < na:
                    if cutlass.const_expr(self.shared):
                        _, cnt = self._sinfo(c // FC1_JOBS, m)
                        idesc = idesc0s | (((cnt + 15) >> 4) << 18)
                        self._mma_job(s, ka, FC1S_STAGES, idesc, taddr, base, True)
                        s += FC1S_STAGES
                        ka += 1
                elif c < n1:
                    _, _, cnt = self._info(base, (c - na) // FC1_JOBS)
                    idesc = idesc0 | (((cnt + 7) >> 3) << 17)
                    self._mma_job(s, ka, FC1_STAGES, idesc, taddr, base)
                    s += FC1_STAGES
                    ka += 1
                elif c < n2:
                    if cutlass.const_expr(self.shared):
                        _, cnt = self._sinfo((c - n1) // FC2S_JOBS, m)
                        idesc = idesc0s | (((cnt + 15) >> 4) << 18)
                        self._mma_job(s, ka, FC2S_STAGES, idesc, taddr, base, True)
                        s += FC2S_STAGES
                        ka += 1
                else:
                    _, _, cnt = self._info(base, (c - n2) // FC2_JOBS)
                    idesc = idesc0 | (((cnt + 7) >> 3) << 17)
                    for _h in cutlass.range_constexpr(FP):
                        a = self._mma_acc(base, ka)
                        self._mma_stage(s, a, Int32(0), Int32(1), idesc, taddr, base)
                        s += 1
                        ka += 1
                k += 1
        return k, s, ka

    @cute.jit
    def _publish(self, s, base, fc2: bool):
        """Staging warp: stage `s`'s B operand is in place."""
        slot = s % self.L.nstages
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            if cutlass.const_expr(fc2):
                cute.arch.store(
                    self._misc(base).iterator + (_M_STAGED + slot),
                    s + 1,
                    sem="release",
                    scope="cta",
                )
            cute.arch.mbarrier_arrive(self._bar(base, slot))

    @cute.jit
    def _stage(
        self, local, land, lws, rq, rs, wfl, flags, base, nu, nsv, end, sh, k, s
    ):
        """Staging warp `k`: B operands of stages `k, k + 2, ...`: the FC1
        stages' K slices of the job's received rows, the FC2 stages' FC1
        intermediates (once the job's FC1 flags carry this call's tag); the
        shared FC1 stages' K slices of the token rows, the shared FC2 stages'
        bf16 intermediates. Returns the queue position and stage to continue
        from."""
        sl = self.sl
        xs = local + sl.x
        sfs = local + sl.sf
        if cutlass.const_expr(self.lamport):
            xs = land + sl.lx
            sfs = land + sl.lsf
        warp = cute.arch.thread_idx()[0] // 32
        lane = cute.arch.lane_idx()
        kw = warp - STG_WARP
        tag = self._misc(base)[_M_TAG]
        na, n1, n2 = self._ranges(nu, nsv)
        # FC2 jobs, which read FC1 job flags
        readers = nu * FC2_JOBS + nsv * FC2S_JOBS
        # `early_routing`: whether this warp waited for the rows
        rows_in = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            c = self._job(base, k)
            if c >= end:
                done = Int32(1)
            else:
                if c < na:
                    if cutlass.const_expr(self.shared):
                        start, cnt = self._sinfo(c // FC1_JOBS, sh[1])
                        row = Int64(start + cutlass.min(lane, cnt - 1))
                        src = sh[0] + row * (2 * HIDDEN)
                        q = kw
                        while q < FC1S_STAGES:
                            b = self._load_b(src + q * SLICE)
                            self._put_b(b, s + q, lane, cnt, base, False)
                            q += 2
                        s += FC1S_STAGES
                elif c < n1:
                    if cutlass.const_expr(self.early_routing):  # noqa: SIM102
                        if rows_in == 0:
                            self._wait_rows(local, lws)
                            rows_in = Int32(1)
                    _, start, cnt = self._info(base, (c - na) // FC1_JOBS)
                    row, ex = self._pair(lws, base, start + cutlass.min(lane, cnt - 1))
                    if cutlass.const_expr(self.lamport):
                        row = ex // SLOTS
                    row = Int64(row)
                    q = kw
                    while q < FC1_STAGES:
                        b = self._load_b(
                            xs + row * X_BYTES + q * SLICE,
                            sfs + row * SF_BYTES + q * SLICE_SF,
                            self.lamport,
                        )
                        self._put_b(b, s + q, lane, cnt, base, False)
                        q += 2
                    s += FC1_STAGES
                elif c < n2:
                    if cutlass.const_expr(self.shared):
                        if k % 2 == kw:
                            self._stage_fc2s(
                                c - n1, s, flags, tag, base, readers, end, sh
                            )
                        s += FC2S_STAGES
                else:
                    if (s // FP) % 2 == kw:
                        self._stage_fc2(
                            c - n2, s, rq, rs, wfl, flags, tag, base, readers, end
                        )
                    s += FP
                k += 1
        return k, s

    @cute.jit
    def _put_b(self, b, s, c, cnt, base, fc2: bool):
        """Staging warp: B operand `b` (`_load_b`) into stage `s` once its
        slot is free, then publish it."""
        ns = self.L.nstages
        if s >= ns:
            self._wait(self._bar(base, ns + s % ns), ((s // ns) + 1) & 1)
        self._store_b(b, c, cnt, base + (s % ns) * self.L.stage)
        self._publish(s, base, fc2)

    @cute.jit
    def _load_b(self, src, ssrc=None, landed: bool = False):
        """This lane's token's K slice (320 B at `src`) and its scales (40 B
        at `ssrc`, none for bf16); `landed`: from Lamport landing rows,
        polled."""
        d = cute.make_rmem_tensor((4, SLICE // 16), Int32)
        if cutlass.const_expr(landed):
            v = _landed(src, SLICE // 16, 16, 4)
            for j in cutlass.range_constexpr(SLICE // 16):
                for i in cutlass.range_constexpr(4):
                    d[i, j] = v[4 * j + i]
        else:
            cute.autovec_copy(_gmem(src, (4, SLICE // 16), align=16), d)
        if cutlass.const_expr(ssrc is None):
            return d, None
        sf = cute.make_rmem_tensor(SLICE_SF // 4, Int32)
        if cutlass.const_expr(landed):
            v = _landed(ssrc, SLICE_SF // 8, 8, 2)
            for i in cutlass.range_constexpr(SLICE_SF // 4):
                sf[i] = v[i]
        else:
            cute.autovec_copy(_gmem(ssrc, SLICE_SF // 4, align=8), sf)
        return d, sf

    @cute.jit
    def _store_b(self, b, c, cnt, st):
        """Column `c` (if below `cnt`) of stage `st`'s B operand and its
        scale rows from `_load_b`: 16 B K columns `nb` columns apart, the
        scale rows `sfb_pitch` apart."""
        d, sf = b
        if c < cnt:
            dst = cute.make_tensor(
                ptx.sptr(st + B_OFF + c * 16, align=16),
                cute.make_layout((4, SLICE // 16), stride=(1, 4 * self.nb)),
            )
            cute.autovec_copy(d, dst)
            if cutlass.const_expr(sf is not None):
                sfd = cute.make_tensor(
                    ptx.sptr(st + self.L.sfb_off + c * 16),
                    cute.make_layout(SLICE_SF // 4, stride=self.L.sfb_pitch // 4),
                )
                cute.autovec_copy(sf, sfd)

    @cute.jit
    def _wait_tag(self, fl, tag):
        """Staging warp: until the job flags at `fl` (one per lane) carry the
        call's tag."""
        ok = Int32(0)
        while ok == Int32(0):
            got = cute.arch.load(fl, Int32, sem="acquire", scope="gpu")
            ok = Int32(cute.arch.vote_all_sync(got == tag))
        cute.arch.sync_warp()

    @cute.jit
    def _stage_fc2s(self, g, s, flags, tag, base, readers, total, sh):
        """Staging warp: the shared FC2 job `g`'s bf16 intermediates into its
        stages `s ..`."""
        lane = cute.arch.lane_idx()
        j = g // FC2S_JOBS
        start, cnt = self._sinfo(j, sh[1])
        self._wait_tag(ptx.gptr(sh[6] + (j * JOB_FLAGS + lane % JOB_FLAGS) * 4), tag)
        row = Int64(start + cutlass.min(lane, cnt - 1))
        for q in cutlass.range_constexpr(FC2S_STAGES):
            b = self._load_b(sh[4] + row * (2 * INTER) + q * SLICE)
            self._put_b(b, s + q, lane, cnt, base, True)
        self._read_done(flags, tag, base, readers, total)

    @cute.jit
    def _stage_fc2(self, g, s, rq, rs, wfl, flags, tag, base, readers, total):
        """Staging warp: FC2 job `g`'s intermediates into stages `s ..`
        (one per 128-row w2 block of the job, the same B operand)."""
        lane = cute.arch.lane_idx()
        ns = self.L.nstages
        v = g // FC2_JOBS
        _, start, cnt = self._info(base, v)
        self._wait_tag(ptx.gptr(wfl + (v * JOB_FLAGS + lane % JOB_FLAGS) * 4), tag)
        pos = start + cutlass.min(lane, cnt - 1)
        b = self._load_b(rq + Int64(pos) * I_ROW, rs + Int64(pos) * IS_ROW)
        for h in cutlass.range_constexpr(FP):
            sh = s + h
            if sh >= ns:
                self._wait(self._bar(base, ns + sh % ns), ((sh // ns) + 1) & 1)
        for h in cutlass.range_constexpr(FP):
            self._store_b(b, lane, cnt, base + ((s + h) % ns) * self.L.stage)
        for h in cutlass.range_constexpr(FP):
            self._publish(s + h, base, True)
        self._read_done(flags, tag, base, readers, total)

    @cute.jit
    def _read_done(self, flags, tag, base, readers, total):
        """Staging warp: this FC2 job read its FC1 job flags; the call's last
        of `readers` advances the tag and the job numbers past `total` (every
        CTA claims once past the last job)."""
        if cute.arch.lane_idx() == 0:  # noqa: SIM102
            if _atom_inc(flags + _F_USED * 4) + 1 == readers:
                cute.arch.store(ptx.gptr(flags + _F_USED * 4), Int32(0))
                cute.arch.store(
                    ptx.gptr(flags + _F_BASE * 4),
                    self._misc(base)[_M_CBASE] + total + self.G,
                )
                cute.arch.store(ptx.gptr(flags), tag)

    @cute.jit
    def _epilogue(
        self,
        local,
        land,
        lws,
        gs2_ptr,
        acc,
        rq,
        rs,
        wfl,
        base,
        nu,
        nsv,
        end,
        sh,
        k,
        s,
        ka,
    ):
        """Epilogue warps: FC1 jobs' SwiGLU intermediates (NVFP4; bf16 for the
        shared expert), then their job flag; FC2 jobs' weighted rows into
        `acc` (the shared expert's by the tokens' gates). Returns the queue
        position, stage and accumulator use to continue from."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        misc = self._misc(base)
        alpha = _smem(base + L.alpha, 2 * self.geo.local_experts, Float32)
        gs2 = _ldg(gs2_ptr, Float32)
        tag = misc[_M_TAG]
        tl = misc[_M_TMEM] + ((warp * 32) << 16) + L.acc_col
        na, n1, n2 = self._ranges(nu, nsv)
        # `early_routing`: whether this warp waited for the gates and the
        # zeroed output rows
        rows_in = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            c = self._job(base, k)
            gbuf = base + L.gbuf + (k % 2) * L.gsz
            if c >= end:
                done = Int32(1)
            else:
                if cutlass.const_expr(self.early_routing):  # noqa: SIM102
                    if c >= n1:  # noqa: SIM102
                        if rows_in == 0:
                            self._wait_rows(local, lws)
                            rows_in = Int32(1)
                if c < na:
                    if cutlass.const_expr(self.shared):
                        j = c // FC1_JOBS
                        jb = c % FC1_JOBS
                        start, cnt = self._sinfo(j, sh[1])
                        ta = self._acc_wait(base, tl, ka)
                        self._fc1_job(ta, cnt, gbuf, start, jb, None, None, sh[4])
                        self._acc_free(base, ka)
                        self._job_done(sh[6] + (j * JOB_FLAGS + jb) * 4, tag)
                        s += FC1S_STAGES
                        ka += 1
                elif c < n1:
                    v = (c - na) // FC1_JOBS
                    jb = (c - na) % FC1_JOBS
                    e, start, cnt = self._info(base, v)
                    ta = self._acc_wait(base, tl, ka)
                    self._fc1_job(ta, cnt, gbuf, start, jb, alpha[e], gs2, (rq, rs))
                    self._acc_free(base, ka)
                    self._job_done(wfl + (v * JOB_FLAGS + jb) * 4, tag)
                    s += FC1_STAGES
                    ka += 1
                elif c < n2:
                    if cutlass.const_expr(self.shared):
                        g = c - n1
                        start, cnt = self._sinfo(g // FC2S_JOBS, sh[1])
                        n = start + cutlass.min(lane, cnt - 1)
                        twl = _ldg(sh[5] + Int64(n) * 4, Float32)
                        cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=128)
                        ta = self._acc_wait(base, tl, ka)
                        self._wait_staged(base, s + FC2S_STAGES - 1)
                        self._fc2_out(
                            ta,
                            ka,
                            cnt,
                            g % FC2S_JOBS,
                            Float32(1.0),
                            n,
                            twl,
                            gbuf + warp * (self.nb * 64),
                            acc,
                            base,
                        )
                        s += FC2S_STAGES
                        ka += 1
                else:
                    g = c - n2
                    e, start, cnt = self._info(base, g // FC2_JOBS)
                    al = alpha[self.geo.local_experts + e]
                    n, p = self._pair(lws, base, start + cutlass.min(lane, cnt - 1))
                    if cutlass.const_expr(self.lamport):
                        twl = recast_val(
                            _landed(land + self.sl.lw + Int64(p) * 4)[0], Float32
                        )
                    else:
                        twl = _ldg(local + self.sl.w + Int64(p) * 4, Float32)
                    cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=128)
                    for h in cutlass.range_constexpr(FP):
                        ta = self._acc_wait(base, tl, ka)
                        self._wait_staged(base, s)
                        self._fc2_out(
                            ta,
                            ka,
                            cnt,
                            (g % FC2_JOBS) * FP + h,
                            al,
                            n,
                            twl,
                            gbuf + warp * (self.nb * 64),
                            acc,
                            base,
                        )
                        s += 1
                        ka += 1
                k += 1
        return k, s, ka

    @cute.jit
    def _wait_staged(self, base, s):
        """Epilogue warps: until stage `s`'s FC2 B operand is staged."""
        staged = self._misc(base).iterator + (_M_STAGED + s % self.L.nstages)
        while cute.arch.load(staged, Int32, sem="acquire", scope="cta") < s + 1:
            pass

    @cute.jit
    def _job_done(self, flag, tag):
        """Epilogue warps: the FC1 job's intermediates are out; release its
        job flag."""
        cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=128)
        if cute.arch.thread_idx()[0] == 0:
            cute.arch.store(ptx.gptr(flag), tag, sem="release", scope="gpu")

    @cute.jit
    def _fc1_job(self, ta, cnt, gbuf, start, jb, a1, gs2, out):
        """Epilogue warps: an FC1 job's SwiGLU intermediates from accumulator
        `ta`: NVFP4 into `out` = (rq, rs), or bf16 into `out` (the shared
        expert: unscaled, gate rows first)."""
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        # token groups of 4: warps 0-1 (rows 0-63) take the even ones, warps
        # 2-3 (rows 64-127) the odd ones; slot c of gbuf holds the half of
        # token c the other pair needs
        gb = _smem(gbuf, self.L.gsz // 4)
        odd = warp // 2
        g = 1 - odd
        while 4 * g < cnt:
            x = umma.ld_acc(ta + 4 * g, 4)
            for i in cutlass.range_constexpr(4):
                gb[(4 * g + i) * 64 + tidx % 64] = x[i]
            g += 2
        cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=128)
        g = odd
        while 4 * g < cnt:
            x = umma.ld_acc(ta + 4 * g, 4)
            if cutlass.const_expr(a1 is None):
                hv = self._swiglu(x, g, gbuf, Float32(1.0), True)
                self._fc1_out_bf16(hv, g, start, cnt, jb, out)
            else:
                hv = self._swiglu(x, g, gbuf, a1, False)
                self._fc1_out(hv, g, start, cnt, jb, gs2, out[0], out[1])
            g += 2

    @cute.jit
    def _acc_wait(self, base, tl, ka):
        """Epilogue warps: TMEM address of accumulator use `ka` once it is
        full."""
        a = ka % NACC
        self._wait(self._bar(base, 2 * self.L.nstages + a), (ka // NACC) & 1)
        _fence_after()
        return tl + a * self.nb

    @cute.jit
    def _acc_free(self, base, ka):
        """Epilogue warps: accumulator use `ka` is read."""
        _fence_before()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(
                self._bar(base, 2 * self.L.nstages + NACC + ka % NACC)
            )

    @cute.jit
    def _swiglu(self, v, g, gbuf, a1, gate_first: bool):
        """Epilogue warps: SwiGLU of intermediate `tidx % 64` of token group
        `g`'s 4 tokens (`v`: own rows, gbuf: the other half; rows 0-63 are up,
        or gate with `gate_first`). The group's 4 tokens run without branches
        so their shuffle and MUFU chains overlap."""
        tidx, _, _ = cute.arch.thread_idx()
        odd = tidx // 64
        if cutlass.const_expr(gate_first):
            odd = 1 - odd
        f = tidx % 64
        other = _smem(gbuf, self.L.gsz // 4, Float32)
        hv = []
        for i in cutlass.range_constexpr(4):
            own = recast_val(v[i], Float32) * a1
            oth = other[(4 * g + i) * 64 + f] * a1
            up = own
            gate = oth
            if odd != 0:
                up = oth
                gate = own
            e = cute.math.exp2(
                gate * Float32(-1.4426950408889634), approx=True, ftz=True
            )
            sig = cute.arch.rcp_approx(Float32(1.0) + e)
            hv.append(gate * sig * up)
        return hv

    @cute.jit
    def _fc1_out_bf16(self, hv, g, start, cnt, jb, out):
        """Epilogue warps: intermediates `64 jb + tidx % 64` of token group
        `g` (`_swiglu`) as bf16 into the tokens' rows of `out`."""
        tidx, _, _ = cute.arch.thread_idx()
        f = tidx % 64
        for i in cutlass.range_constexpr(4):
            hn = cute.arch.shuffle_sync_down(hv[i], 1)
            if tidx % 2 == 0 and 4 * g + i < cnt:
                cute.arch.store(
                    ptx.gptr(
                        out + (Int64(start + 4 * g + i) * INTER + jb * 64 + f) * 2
                    ),
                    Int32(cvt.fp32x2_to_bf16x2(hv[i], hn)),
                )

    @cute.jit
    def _fc1_out(self, hv, g, start, cnt, jb, gs2, rq, rs):
        """Epilogue warps: intermediates `64 jb + tidx % 64` of token group
        `g` (`_swiglu`), NVFP4 into the intermediates of the tokens' perm
        positions."""
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        f = tidx % 64
        amaxs = [cute.math.absf(h) for h in hv]
        for o in cutlass.range_constexpr(4):
            amaxs = [
                cutlass.max(x, cute.arch.shuffle_sync_bfly(x, 1 << o)) for x in amaxs
            ]
        for i in cutlass.range_constexpr(4):
            sfb = ptx.f32_to_e4m3(amaxs[i] * Float32(1.0 / 6.0) * gs2)
            sff = ptx.e4m3_to_f32(sfb)
            qs = cutlass.min(
                cute.arch.rcp_approx(sff) * gs2, Float32(3.40282346638528859812e38)
            )
            hq = hv[i] * qs
            hn = cute.arch.shuffle_sync_down(hq, 1)
            byte = _e2m1x2(hq, hn)
            word = byte | (cute.arch.shuffle_sync_down(byte, 2) << 8)
            word = word | (cute.arch.shuffle_sync_down(byte, 4) << 16)
            word = word | (cute.arch.shuffle_sync_down(byte, 6) << 24)
            word8 = cute.arch.shuffle_sync_down(word, 8)
            if lane % 16 == 0 and 4 * g + i < cnt:
                pos = start + 4 * g + i
                q = cute.make_rmem_tensor(2, Int32)
                q[0] = word
                q[1] = word8
                cute.autovec_copy(
                    q,
                    _gmem(
                        rq + Int64(pos) * I_ROW + jb * 32 + (f // 16) * 8, 2, align=8
                    ),
                )
                cute.arch.store(
                    ptx.gptr(rs + Int64(pos) * IS_ROW + jb * 4 + f // 16, Uint8, 1),
                    Uint8(sfb),
                )

    @cute.jit
    def _fc2_out(self, ta, ka, cnt, jo, a2, n, twl, buf, acc, base):
        """Router-weighted bf16 of the job's tokens' output columns
        `128 jo + tidx` (accumulator `ta`, freed once read) through this
        warp's `buf` (token-major, 64 B per token), reduced into `acc`
        16 B at a time; lane `c` holds token `c`'s received row `n` and
        router weight `twl`."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.thread_idx()[0] // 32
        bw = _smem(buf, self.nb * 16)
        g = Int32(0)
        while 8 * g < cnt:
            v = umma.ld_acc(ta + 8 * g, 8)
            vals = []
            for i in cutlass.range_constexpr(8):
                wc = cute.arch.shuffle_sync(twl, 8 * g + i)
                vals.append(recast_val(v[i], Float32) * (a2 * wc))
            vns = [cute.arch.shuffle_sync_down(x, 1) for x in vals]
            if lane % 2 == 0:
                for i in cutlass.range_constexpr(8):
                    bw[(8 * g + i) * 16 + lane // 2] = Int32(
                        cvt.fp32x2_to_bf16x2(vals[i], vns[i])
                    )
            g += 1
        cute.arch.sync_warp()
        self._acc_free(base, ka)
        v4 = ir.VectorType.get([4], Int32.mlir_type)
        r = Int32(0)
        while 32 * r < 4 * cnt:
            it = lane + 32 * r
            nc = cute.arch.shuffle_sync(n, it // 4)
            if it < 4 * cnt:
                x = cute.arch.load(ptx.sptr(buf + it * 16, align=16), v4)
                cute.arch.red(
                    ptx.gptr(
                        acc
                        + (Int64(nc) * HIDDEN + jo * ROWS + warp * 32 + (it % 4) * 8)
                        * 2,
                        align=16,
                    ),
                    x,
                    op="add",
                    dtype="bf16x2",
                    sem="relaxed",
                    scope="gpu",
                )
            r += 1
        cute.arch.sync_warp()


class SharedExpert:
    """A bf16 shared expert for `TcGemm`: its weight parameters w13 [2 INTER,
    HIDDEN] (gate rows, then up rows), w2 [HIDDEN, INTER] and gate [1, HIDDEN],
    and the TMA descriptors of w13 and w2 in a fixed device buffer, encoded
    again when the parameters' storage moved (`set_`: the weight cache's
    deposit)."""

    def __init__(self, w13: torch.Tensor, w2: torch.Tensor, gate: torch.Tensor):
        self.w13, self.w2, self.gate = w13, w2, gate
        self.maps = torch.empty(2, 16, dtype=torch.int64, device=w13.device)
        self._encoded: tuple[int, int] | None = None

    def addresses(self) -> tuple[int, int, int]:
        """The device addresses of the w13 and w2 descriptors and of the gate's
        weights; encoding them (a host-to-device copy) cannot be captured."""
        ptrs = (self.w13.data_ptr(), self.w2.data_ptr())
        if ptrs != self._encoded:
            w13, w2 = self.w13.view(torch.uint8), self.w2.view(torch.uint8)
            maps = (
                umma.sw64_tensor_map(w13, ROWS // 2, KC // 128, halves=2),
                umma.sw64_tensor_map(w2, ROWS, KC // 128),
            )
            self.maps.copy_(torch.stack(maps))
            self._encoded = ptrs
        base = self.maps.data_ptr()
        return base, base + 128, self.gate.data_ptr()
