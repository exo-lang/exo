"""Tests for exo.platforms.generic_avx.

AI-generated prototype; not human reviewed.

Every test that generates C compiles it (ungated; compile failure fails the test).
Only execution is gated on CPU flags.
"""

from __future__ import annotations

import numpy as np
import pytest

from exo import proc, compile_procs_to_strings, DRAM
from exo.core.instr_class import InstrTemplateError
from exo.core.memory import MemGenError
from exo.frontend.pyparser import ParseError
from exo.platforms.generic_avx import *
from exo.scalars import bf16, f16, f32, f64, i8, ui8, ui16, i32
from exo.stdlib.scheduling import *

AVX_FLAGS = "-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512bf16 -mavx512vnni"


def requires_avx512(fn):
    for isa in ("avx512f", "avx512bw", "avx512dq", "avx512vl"):
        fn = pytest.mark.isa(isa)(fn)
    return fn


def requires_avx512_bf16(fn):
    return pytest.mark.isa("avx512_bf16")(requires_avx512(fn))


def requires_avx512_vnni(fn):
    return pytest.mark.isa("avx512_vnni")(requires_avx512(fn))


np_dtypes = {
    f32: np.float32,
    f64: np.float64,
    i32: np.int32,
    ui16: np.uint16,
    i8: np.int8,
    ui8: np.uint8,
}

widths = (128, 256, 512)


def lanes(T, W):
    return W // T.bits


def compile_golden(compiler, golden, procs):
    """Check generated C against the golden, then check it compiles"""
    cc, hh = compile_procs_to_strings(procs, "test.h")
    assert f"{hh}{cc}" == golden
    compiler.compile(procs, compile_only=True, CMAKE_C_FLAGS=AVX_FLAGS)


def random_array(rng, T, n, nonzero=False):
    dtype = np_dtypes[T]
    if T in (f32, f64):
        x = rng.uniform(-4.0, 4.0, n).astype(dtype)
        if nonzero:
            x = np.where(np.abs(x) < 0.25, dtype(1.0), x)
        return x
    info = np.iinfo(dtype)
    return rng.integers(info.min, info.max, n, endpoint=True, dtype=dtype)


# --------------------------------------------------------------------------- #
# Elementwise arithmetic: load -> op -> store
# --------------------------------------------------------------------------- #


binop_instrs = {
    "add": (avx_add, np.add, (f32, f64, i32, ui16, i8, ui8)),
    "sub": (avx_sub, np.subtract, (f32, f64, i32, ui16, i8, ui8)),
    "mul": (avx_mul, np.multiply, (f32, f64, i32, ui16)),
    "div": (avx_div, np.divide, (f32, f64)),
}


def make_binop_proc(op, T, W):
    """C[n] = A[n] op B[n], n a multiple of the lane count"""
    L = lanes(T, W)
    Reg = AVXReg(W)
    instr = binop_instrs[op][0]

    @proc
    def binop(n: size, A: T[n], B: T[n], C: T[n]):
        assert n % L == 0
        for io in seq(0, n / L):
            x: T[L] @ Reg
            y: T[L] @ Reg
            # [2, L] exercises indexing the non-packed dimension.
            z: T[2, L] @ Reg
            avx_loadu(x[:], A[L * io : L * io + L], N=L, dst=T, src=T)
            avx_loadu(y[:], B[L * io : L * io + L], N=L, dst=T, src=T)
            instr(z[1, :], x[:], y[:], N=L, dst=T, x=T, y=T)
            avx_storeu(C[L * io : L * io + L], z[1, :], N=L, dst=T, src=T)

    return rename(binop, f"{op}_{T}_{W}")


def binop_procs(T, W):
    return [
        make_binop_proc(op, T, W)
        for op, (_, _, types) in binop_instrs.items()
        if T in types
    ]


binop_golden_cases = [(T, 512) for T in np_dtypes] + [(f32, 128), (f32, 256)]


@pytest.mark.parametrize(
    "T,W", binop_golden_cases, ids=[f"{T}-{W}" for T, W in binop_golden_cases]
)
def test_binop_golden(compiler, golden, T, W):
    compile_golden(compiler, golden, binop_procs(T, W))


binop_run_cases = [(T, W) for T in np_dtypes for W in widths]


@requires_avx512
@pytest.mark.parametrize(
    "T,W", binop_run_cases, ids=[f"{T}-{W}" for T, W in binop_run_cases]
)
def test_binop_run(compiler, T, W):
    procs = binop_procs(T, W)
    lib = compiler.compile(procs, CMAKE_C_FLAGS=AVX_FLAGS)
    rng = np.random.default_rng(W + T.bits)
    n = 3 * lanes(T, W)
    for p in procs:
        op = p.name().split("_")[0]
        np_op = binop_instrs[op][1]
        A = random_array(rng, T, n)
        B = random_array(rng, T, n, nonzero=(op == "div"))
        C = np.zeros(n, dtype=np_dtypes[T])
        getattr(lib, p.name())(None, n, A, B, C)
        with np.errstate(over="ignore"):
            expected = np_op(A, B).astype(np_dtypes[T])
        if T in (f32, f64):
            np.testing.assert_allclose(C, expected, rtol=1e-6)
        else:
            np.testing.assert_array_equal(C, expected)


# --------------------------------------------------------------------------- #
# setzero, broadcast, fmadd (saxpy-like)
# --------------------------------------------------------------------------- #


def make_fill_procs(T, W):
    """Z = 0, S = s (all lanes)"""
    L = lanes(T, W)
    Reg = AVXReg(W)

    @proc
    def fill(Z: T[L], S: T[L], s: T):
        z: T[L] @ Reg
        b: T[L] @ Reg
        avx_setzero(z[:], N=L, dst=T)
        avx_storeu(Z[:], z[:], N=L, dst=T, src=T)
        avx_broadcast(b[:], s, N=L, dst=T, src=T)
        avx_storeu(S[:], b[:], N=L, dst=T, src=T)

    return rename(fill, f"fill_{T}_{W}")


def test_fill_golden(compiler, golden):
    compile_golden(compiler, golden, [make_fill_procs(T, 512) for T in np_dtypes])


@requires_avx512
@pytest.mark.parametrize("W", widths)
def test_fill_run(compiler, W):
    procs = [make_fill_procs(T, W) for T in np_dtypes]
    lib = compiler.compile(procs, CMAKE_C_FLAGS=AVX_FLAGS)
    for T in np_dtypes:
        dtype = np_dtypes[T]
        L = lanes(T, W)
        Z = np.ones(L, dtype=dtype)
        S = np.zeros(L, dtype=dtype)
        s = np.array([np.iinfo(dtype).max if T not in (f32, f64) else -1.5], dtype)
        getattr(lib, f"fill_{T}_{W}")(None, Z, S, s)
        np.testing.assert_array_equal(Z, np.zeros(L, dtype=dtype))
        np.testing.assert_array_equal(S, np.full(L, s[0], dtype=dtype))


def make_saxpy(T, W):
    """Y[n] += a * X[n]"""
    L = lanes(T, W)
    Reg = AVXReg(W)

    @proc
    def saxpy(n: size, a: T, X: T[n], Y: T[n]):
        assert n % L == 0
        av: T[L] @ Reg
        avx_broadcast(av[:], a, N=L, dst=T, src=T)
        for io in seq(0, n / L):
            xv: T[L] @ Reg
            yv: T[L] @ Reg
            avx_loadu(xv[:], X[L * io : L * io + L], N=L, dst=T, src=T)
            avx_loadu(yv[:], Y[L * io : L * io + L], N=L, dst=T, src=T)
            avx_fmadd(yv[:], av[:], xv[:], N=L, dst=T, x=T, y=T)
            avx_storeu(Y[L * io : L * io + L], yv[:], N=L, dst=T, src=T)

    return rename(saxpy, f"saxpy_{T}_{W}")


def test_saxpy_golden(compiler, golden):
    compile_golden(compiler, golden, [make_saxpy(f32, 512), make_saxpy(f64, 512)])


@requires_avx512
@pytest.mark.parametrize("T", [f32, f64])
def test_saxpy_run(compiler, T):
    p = make_saxpy(T, 512)
    lib = compiler.compile(p, CMAKE_C_FLAGS=AVX_FLAGS)
    rng = np.random.default_rng(1)
    n = 4 * lanes(T, 512)
    a = np.array([1.25], dtype=np_dtypes[T])
    X = random_array(rng, T, n)
    Y = random_array(rng, T, n)
    expected = Y + a[0] * X
    lib(None, n, a, X, Y)
    np.testing.assert_allclose(Y, expected, rtol=1e-6)


# --------------------------------------------------------------------------- #
# Mixed precision: bf16 and VNNI
# --------------------------------------------------------------------------- #


def f32_to_bf16_bits(x):
    """Round to nearest even (no NaN handling); returns uint16 bits"""
    bits = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounding = ((bits >> 16) & 1) + 0x7FFF
    return ((bits + rounding) >> 16).astype(np.uint16)


def bf16_bits_to_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def make_bf16_procs(W):
    """W is the f32 register width; bf16 registers are W/2 bits for cvt"""
    L = lanes(f32, W)
    F32Reg = AVXReg(W)
    HalfReg = AVXReg(W // 2)

    @proc
    def bf16_to_f32(Src: bf16[L], Dst: f32[L]):
        s: bf16[L] @ HalfReg
        d: f32[L] @ F32Reg
        avx_loadu(s[:], Src[:], N=L, dst=bf16, src=bf16)
        avx_cvt_bf16_to_f32(d[:], s[:], N=L, dst=f32, src=bf16)
        avx_storeu(Dst[:], d[:], N=L, dst=f32, src=f32)

    @proc
    def f32_to_bf16(Src: f32[L], Dst: bf16[L]):
        s: f32[L] @ F32Reg
        d: bf16[L] @ HalfReg
        avx_loadu(s[:], Src[:], N=L, dst=f32, src=f32)
        avx_cvt_f32_to_bf16(d[:], s[:], N=L, dst=bf16, src=f32)
        avx_storeu(Dst[:], d[:], N=L, dst=bf16, src=bf16)

    @proc
    def dot2(Acc: f32[L], A: bf16[2 * L], B: bf16[2 * L]):
        acc: f32[L] @ F32Reg
        a: bf16[2 * L] @ F32Reg
        b: bf16[2 * L] @ F32Reg
        avx_loadu(acc[:], Acc[:], N=L, dst=f32, src=f32)
        avx_loadu(a[:], A[:], N=2 * L, dst=bf16, src=bf16)
        avx_loadu(b[:], B[:], N=2 * L, dst=bf16, src=bf16)
        avx_dot2_bf16(acc[:], a[:], b[:], N=L, acc=f32, a=bf16, b=bf16)
        avx_storeu(Acc[:], acc[:], N=L, dst=f32, src=f32)

    return [
        rename(bf16_to_f32, f"bf16_to_f32_{W}"),
        rename(f32_to_bf16, f"f32_to_bf16_{W}"),
        rename(dot2, f"dot2_bf16_{W}"),
    ]


def test_bf16_golden(compiler, golden):
    compile_golden(compiler, golden, make_bf16_procs(512))


@requires_avx512
@pytest.mark.parametrize("W", [256, 512])
def test_bf16_to_f32_run(compiler, W):
    # Zero-extend-and-shift needs only AVX512F/BW; runs without AVX512-BF16.
    lib = compiler.compile(make_bf16_procs(W), CMAKE_C_FLAGS=AVX_FLAGS)
    L = lanes(f32, W)
    rng = np.random.default_rng(2)
    Src = f32_to_bf16_bits(rng.uniform(-100, 100, L))
    Dst = np.zeros(L, dtype=np.float32)
    getattr(lib, f"bf16_to_f32_{W}")(None, Src, Dst)
    np.testing.assert_array_equal(Dst, bf16_bits_to_f32(Src))


@requires_avx512_bf16
@pytest.mark.parametrize("W", [256, 512])
def test_f32_to_bf16_run(compiler, W):
    lib = compiler.compile(make_bf16_procs(W), CMAKE_C_FLAGS=AVX_FLAGS)
    L = lanes(f32, W)
    rng = np.random.default_rng(3)
    Src = rng.uniform(-100, 100, L).astype(np.float32)
    Dst = np.zeros(L, dtype=np.uint16)
    getattr(lib, f"f32_to_bf16_{W}")(None, Src, Dst)
    np.testing.assert_array_equal(Dst, f32_to_bf16_bits(Src))


@requires_avx512_bf16
@pytest.mark.parametrize("W", [256, 512])
def test_dot2_bf16_run(compiler, W):
    lib = compiler.compile(make_bf16_procs(W), CMAKE_C_FLAGS=AVX_FLAGS)
    L = lanes(f32, W)
    rng = np.random.default_rng(4)
    # Small half-integers: exactly representable, and sums are exact,
    # so the result doesn't depend on the order of accumulation.
    a = rng.integers(-16, 16, 2 * L) / 2.0
    b = rng.integers(-16, 16, 2 * L) / 2.0
    Acc = (rng.integers(-64, 64, L) / 4.0).astype(np.float32)
    A, B = f32_to_bf16_bits(a), f32_to_bf16_bits(b)
    expected = Acc + (a * b).reshape(L, 2).sum(axis=1).astype(np.float32)
    getattr(lib, f"dot2_bf16_{W}")(None, Acc, A, B)
    np.testing.assert_array_equal(Acc, expected)


def make_dot4(W):
    L = lanes(i32, W)
    Reg = AVXReg(W)

    @proc
    def dot4(Acc: i32[L], A: ui8[4 * L], B: i8[4 * L]):
        acc: i32[L] @ Reg
        a: ui8[4 * L] @ Reg
        b: i8[4 * L] @ Reg
        avx_loadu(acc[:], Acc[:], N=L, dst=i32, src=i32)
        avx_loadu(a[:], A[:], N=4 * L, dst=ui8, src=ui8)
        avx_loadu(b[:], B[:], N=4 * L, dst=i8, src=i8)
        avx_dot4_u8i8(acc[:], a[:], b[:], N=L, acc=i32, a=ui8, b=i8)
        avx_storeu(Acc[:], acc[:], N=L, dst=i32, src=i32)

    return rename(dot4, f"dot4_u8i8_{W}")


def test_dot4_golden(compiler, golden):
    compile_golden(compiler, golden, [make_dot4(512)])


@requires_avx512_vnni
@pytest.mark.parametrize("W", widths)
def test_dot4_run(compiler, W):
    lib = compiler.compile(make_dot4(W), CMAKE_C_FLAGS=AVX_FLAGS)
    L = lanes(i32, W)
    rng = np.random.default_rng(5)
    # Full ranges: ui8 > 127 and negative i8 catch swapped signedness;
    # accumulators near the i32 limits check the accumulate wraps.
    A = rng.integers(0, 255, 4 * L, endpoint=True, dtype=np.uint8)
    B = rng.integers(-128, 127, 4 * L, endpoint=True, dtype=np.int8)
    A[:4], B[:4] = 255, -128
    A[4:8], B[4:8] = 255, 127
    Acc = rng.integers(-(2**31), 2**31 - 1, L, endpoint=True, dtype=np.int32)
    Acc[0], Acc[1] = -(2**31), 2**31 - 1
    dots = (A.astype(np.int64) * B.astype(np.int64)).reshape(L, 4).sum(axis=1)
    wrapped = (Acc.astype(np.int64) + dots + 2**31) % 2**32 - 2**31
    lib(None, Acc, A, B)
    np.testing.assert_array_equal(Acc, wrapped.astype(np.int32))


# --------------------------------------------------------------------------- #
# replace(): deduce N and precisions by unification
# --------------------------------------------------------------------------- #


def make_scalar_add(T, W):
    L = lanes(T, W)
    Reg = AVXReg(W)

    @proc
    def scalar_add(A: T[L], B: T[L], C: T[L]):
        a: T[L] @ Reg
        b: T[L] @ Reg
        c: T[L] @ Reg
        for i in seq(0, L):
            a[i] = A[i]
        for i in seq(0, L):
            b[i] = B[i]
        for i in seq(0, L):
            c[i] = a[i] + b[i]
        for i in seq(0, L):
            C[i] = c[i]

    return rename(scalar_add, f"scalar_add_{T}_{W}")


def replace_scalar_add(p):
    loops = p.find_loop("i", many=True)
    p = replace(p, loops[0], avx_loadu)
    p = replace(p, loops[1], avx_loadu)
    p = replace(p, loops[2], avx_add)
    p = replace(p, loops[3], avx_storeu)
    return p


replace_cases = [(f32, 512), (i8, 128), (f64, 256)]


@pytest.mark.parametrize(
    "T,W", replace_cases, ids=[f"{T}-{W}" for T, W in replace_cases]
)
def test_replace_golden(compiler, golden, T, W):
    p = replace_scalar_add(make_scalar_add(T, W))
    cc, hh = compile_procs_to_strings([p], "test.h")
    assert f"{p}\n{hh}{cc}" == golden
    compiler.compile(p, compile_only=True, CMAKE_C_FLAGS=AVX_FLAGS)


@requires_avx512
@pytest.mark.parametrize(
    "T,W", replace_cases, ids=[f"{T}-{W}" for T, W in replace_cases]
)
def test_replace_run(compiler, T, W):
    p = replace_scalar_add(make_scalar_add(T, W))
    lib = compiler.compile(p, CMAKE_C_FLAGS=AVX_FLAGS)
    rng = np.random.default_rng(6)
    L = lanes(T, W)
    A, B = random_array(rng, T, L), random_array(rng, T, L)
    C = np.zeros(L, dtype=np_dtypes[T])
    lib(None, A, B, C)
    with np.errstate(over="ignore"):
        np.testing.assert_array_equal(C, (A + B).astype(np_dtypes[T]))


def test_replace_wrong_direction():
    # The load loop unifies with avx_storeu's behavior too (it's just a copy);
    # the instantiated instr's memories catch the mistake.
    p = make_scalar_add(f32, 512)
    p = replace(p, p.find_loop("i"), avx_storeu)
    with pytest.raises(TypeError, match=r"expected `dst` argument in DRAM"):
        compile_procs_to_strings([p], "test.h")


def test_replace_nonconstant_N():
    # INTENTIONALLY RED (2026-12-03) until ProcCallGen_make_call raises the
    # InstrTemplateError it constructs; currently int(a.val) fails with
    # AttributeError on the deduced non-constant N.
    @proc
    def foo(
        n: size,
        a: f32[n] @ AVXReg(512),
        b: f32[n] @ AVXReg(512),
        c: f32[n] @ AVXReg(512),
    ):
        for i in seq(0, n):
            c[i] = a[i] + b[i]

    with pytest.raises(
        InstrTemplateError, match=r"non-constant control value template parameter N"
    ):
        replace(foo, foo.find_loop("i"), avx_add, quiet=True)


# --------------------------------------------------------------------------- #
# Negative tests
# --------------------------------------------------------------------------- #


def test_unsupported_type_bf16_add():
    with pytest.raises(ParseError, match=r"unsupported precision dst=bf16"):

        @proc
        def foo(x: bf16[32] @ AVXReg(512)):
            avx_add(x[:], x[:], x[:], N=32, dst=bf16, x=bf16, y=bf16)


def test_unsupported_type_i8_mul():
    with pytest.raises(ParseError, match=r"unsupported precision dst=i8"):

        @proc
        def foo(x: i8[64] @ AVXReg(512)):
            avx_mul(x[:], x[:], x[:], N=64, dst=i8, x=i8, y=i8)


def test_unsupported_type_i32_div():
    with pytest.raises(ParseError, match=r"unsupported precision dst=i32"):

        @proc
        def foo(x: i32[16] @ AVXReg(512)):
            avx_div(x[:], x[:], x[:], N=16, dst=i32, x=i32, y=i32)


def test_bad_width():
    with pytest.raises(ParseError, match=r"12 x f32 = 384 bits"):

        @proc
        def foo(x: f32[12] @ DRAM):
            avx_add(x[:], x[:], x[:], N=12, dst=f32, x=f32, y=f32)


def test_bad_width_bf16_cvt():
    with pytest.raises(ParseError, match=r"4 x bf16 = 64 bits"):

        @proc
        def foo(x: f32[4] @ DRAM, y: bf16[4] @ DRAM):
            avx_cvt_f32_to_bf16(y[:], x[:], N=4, dst=bf16, src=f32)


def test_wrong_packed_extent():
    @proc
    def foo():
        x: f32[8] @ AVXReg(512)

    with pytest.raises(MemGenError, match=r"\[8\] packed tensor shape not supported"):
        compile_procs_to_strings([foo], "test.h")


def test_nonconstant_packed_extent():
    @proc
    def foo(n: size):
        x: f32[n] @ AVXReg(512)

    with pytest.raises(MemGenError, match=r"Required constant packed tensor shape"):
        compile_procs_to_strings([foo], "test.h")


def test_point_in_packed_dim():
    # y[:, 3] has the right shape ([16]) and memory, but
    # selects one lane per vector instead of whole vectors.
    @proc
    def foo(Y: f32[16]):
        y: f32[16, 16] @ AVXReg(512)
        avx_loadu(y[:, 3], Y[:], N=16, dst=f32, src=f32)

    with pytest.raises(ValueError, match=r"must not have point expressions for packed"):
        compile_procs_to_strings([foo], "test.h")


def test_unsupported_element_type():
    @proc
    def foo():
        x: f16[32] @ AVXReg(512)

    with pytest.raises(MemGenError, match=r"unsupported element type f16"):
        compile_procs_to_strings([foo], "test.h")


def test_scalar_read():
    @proc
    def foo(A: f32[16]):
        x: f32[16] @ AVXReg(512)
        avx_setzero(x[:], N=16, dst=f32)
        A[0] = x[0]

    with pytest.raises(MemGenError, match=r"cannot read"):
        compile_procs_to_strings([foo], "test.h")
