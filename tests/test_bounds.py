from __future__ import annotations

import pytest

from exo import proc, config, DRAM
from exo.libs.externs import sin
from exo.libs.memories import GEMM_SCRATCH
from exo.stdlib.scheduling import SchedulingError


# ------- Bounds check tests ---------


def test_seq_write1():
    @proc
    def foo(n: size, A: i8[n]):
        a: i8
        for i in seq(0, n):
            a = A[i]


def test_new_stride1():
    @proc
    def foo(s: stride, scale: f32):
        assert s == 1
        pass

    @proc
    def bar(n: size, A: i8[n]):
        scale: f32
        scale = 0.0
        foo(stride(A, 0), scale)


def test_write_write3():
    @proc
    def foo(n: size, A: i8[n]):
        a: i8
        for i in seq(0, n):
            a = 3.0


def test_different_id():
    @proc
    def foo(n: size):
        for ihi in seq(0, n):
            a: i8 @ DRAM
            for ilo in seq(0, 16):
                a = 0.0
        if False:
            b: i8 @ DRAM
            b = 0.0


# This is fine
def test_reduce_write1():
    @proc
    def foo(n: size, A: i8[n]):
        a: i8
        a = 4.0
        for i in seq(0, n):
            a += A[i]
            a = 0.0


# This is fine
def test_reduce_write2():
    @proc
    def foo(n: size, A: i8[n]):
        a: i8
        a = 4.0
        for i in seq(0, n):
            a = 0.0
            a += A[i]


def test_index1():
    with pytest.raises(TypeError, match="to always be non-negative"):

        @proc
        def foo(n: index, m: index, A: i8[n, m]):
            assert n > 0 and m > 0
            for i in seq(0, n):
                for j in seq(0, m):
                    for k in seq(0, i - j):
                        a: i8
                        a = 0.0


def test_extern_arg_read_out_of_bounds():
    with pytest.raises(TypeError, match="src is read out-of-bounds"):

        @proc
        def foo(dst: f32[1], src: f32[4], n: size):
            dst[0] = sin(src[n])


def test_extern_arg_read_in_bounds():
    @proc
    def foo(dst: f32[1], src: f32[4], n: size):
        assert n < 4
        dst[0] = sin(src[n])


def test_index2():
    with pytest.raises(TypeError, match="A is read out-of-bounds"):

        @proc
        def foo(n: index, m: index, A: i8[n, m]):
            assert n > 0 and m > 0
            for i in seq(0, n):
                for j in seq(0, m):
                    a: i8
                    a = A[i, j - 1]


def test_index3():
    @proc
    def foo():
        for i in seq(0, 0):
            a: i8
            a = 0.0


def test_index4():
    with pytest.raises(TypeError, match="to always be non-negative"):

        @proc
        def foo(n: index):
            for i in seq(0, n):
                a: i8
                a = 0.0


# For-loop bound non-negative check tests
def test_good_bound1():
    @proc
    def good_bound1(n: size, dst: R[n] @ DRAM, src: R[n] @ DRAM):
        for i in seq(0, (n + 7) / 8):
            if n - 8 * i >= 8:
                pass
            else:
                for j in seq(0, n - 8 * i):
                    dst[8 * i + j] = src[8 * i + j]


def test_bad_bound1():
    with pytest.raises(TypeError, match="Errors occurred during effect checking"):

        @proc
        def bar():
            for i in seq(0, -2):
                pass


def test_bad_bound2():
    with pytest.raises(TypeError, match="Errors occurred during effect checking"):

        @proc
        def bar(n: size):
            for i in seq(0, n):
                for j in seq(0, i - 1):
                    pass


def test_bad_bound3():
    with pytest.raises(TypeError, match="Errors occurred during effect checking"):

        @proc
        def bar(n: size):
            for i in seq(0, n):
                for j in seq(0, i - n):
                    pass


def test_bad_bound4():
    with pytest.raises(TypeError, match="Errors occurred during effect checking"):

        @proc
        def bar(n: size, dst: R[n] @ DRAM, src: R[n] @ DRAM):
            for i in seq(0, (n + 7) / 8):
                if n - 8 * i >= 8:
                    pass
                else:
                    for j in seq(0, n - 9 * i):
                        dst[8 * i + j] = src[8 * i + j]


def test_bad_access1():
    with pytest.raises(TypeError, match="Errors occurred during effect checking"):

        @proc
        def bad_access1(n: size, m: size, x: R[n, m], y: R[n, m], res: R[n, m]):
            rloc: R[m]
            for i in seq(0, m):
                xloc: R[m]
                yloc: R[m]
                for j in seq(0, n):
                    xloc[j] = x[i, j]
                for j in seq(0, m):
                    yloc[j] = y[i, j]
                for j in seq(0, m):
                    rloc[j] = xloc[j] + yloc[j]
                for j in seq(0, m):
                    res[i, j] = rloc[j]


def test_bad_access2():
    with pytest.raises(TypeError, match="Errors occurred during effect checking"):

        @proc
        def bad_access2(
            n: size, m: size, x: R[n, m], y: R[n, m] @ DRAM, res: R[n, m] @ DRAM
        ):
            rloc: R[m]
            for i in seq(0, n):
                xloc: R[m]
                yloc: R[m]
                for j in seq(0, m):
                    xloc[j] = x[i + 1, j]
                for j in seq(0, m):
                    yloc[j] = y[i, j]
                for j in seq(0, m):
                    rloc[j] = xloc[j] + yloc[j - 1]
                for j in seq(0, m):
                    res[i, j] = rloc[j]


def test_bad_access3():
    with pytest.raises(TypeError, match="x2 is read out-of-bounds"):

        @proc
        def foo():
            x2: R[1]
            huga: R
            huga = x2[100]


def test_assert1():
    with pytest.raises(TypeError, match="Could not verify assertion"):

        @proc
        def foo(n: size, x: i8[n, n]):
            assert n == 1
            pass

        @proc
        def bar():
            z: i8[3, 3]
            foo(3, z)


def test_size1():
    with pytest.raises(TypeError, match="type-shape of calling argument"):

        @proc
        def foo(x: i8[3, 3]):
            pass

        @proc
        def bar():
            z: i8[3, 4]
            foo(z)


# Data Race? No
def test_race2():
    @proc
    def foo(n: size, x: R[n, n]):
        for i in seq(0, n):
            if i + 1 < n:
                x[i, i] = x[i + 1, i]


# Data Race? No
def test_race3():
    @proc
    def foo(n: size, x: R[n, n]):
        y = x[1:, :]
        for i in seq(0, n):
            if i + 1 < n:
                x[i, i] = y[i, i]


# one big issue is aliasing in sub-procedure arguments
def test_race4():
    @proc
    def foo(n: size, x: [R][n, n], y: [R][n, n]):
        for i in seq(0, n):
            if i + 1 < n:
                x[i, i] = y[i, i]

    with pytest.raises(SchedulingError, match="Cannot Pass the same buffer"):

        @proc
        def bar(n: size, z: R[n, n]):
            foo(n, z, z)


def test_div1():
    @proc
    def foo(n: size):
        assert n == 3
        pass

    @proc
    def bar():
        foo(10 / 3)


def test_mod1():
    @proc
    def foo(n: size):
        assert n == 1
        pass

    @proc
    def bar():
        foo(10 % 3)


# Callee has a window but caller has a tensor case
def test_stride_assert1():
    @proc
    def foo(
        n: size,
        m: size,
        src: [i8][n, m] @ DRAM,
        dst: [i8][n, 16] @ GEMM_SCRATCH,
    ):
        assert stride(src, 1) == 1
        assert stride(dst, 0) == 16
        assert stride(dst, 1) == 1
        pass

    @proc
    def bar(x: i8[30, 10] @ DRAM, y: i8[30, 16] @ GEMM_SCRATCH):
        foo(30, 10, x, y)


# Both callee and caller has a window case
def test_stride_assert2():
    with pytest.raises(TypeError, match="Could not verify assertion"):

        @proc
        def foo(
            n: size,
            m: size,
            src: [i8][n, m] @ DRAM,
            dst: [i8][n, 16] @ GEMM_SCRATCH,
        ):
            assert stride(src, 1) == 1
            assert stride(dst, 0) == 16
            assert stride(dst, 1) == 1
            pass

        @proc
        def bar(x: i8[30, 10] @ DRAM, y: [i8][30, 16] @ GEMM_SCRATCH):
            foo(30, 10, x, y)


# Both callee and caller has a window case, but with top level assert
def test_stride_assert3():
    @proc
    def foo(
        n: size,
        m: size,
        src: [i8][n, m] @ DRAM,
        dst: [i8][n, 16] @ GEMM_SCRATCH,
    ):
        assert stride(src, 1) == 1
        assert stride(dst, 0) == 16
        assert stride(dst, 1) == 1
        pass

    @proc
    def bar(x: i8[30, 10] @ DRAM, y: [i8][30, 16] @ GEMM_SCRATCH):
        assert stride(y, 0) == 16
        assert stride(y, 1) == 1
        foo(30, 10, x, y)


# callee is Tensor case and caller is a window case.
# this will be an error because we don't know anything about incoming stride
def test_stride_assert4():
    with pytest.raises(TypeError, match="Could not verify assertion"):

        @proc
        def foo(
            n: size,
            m: size,
            src: i8[n, m] @ DRAM,
            dst: i8[n, 16] @ GEMM_SCRATCH,
        ):
            assert stride(src, 1) == 1
            assert stride(dst, 0) == 16
            assert stride(dst, 1) == 1
            pass

        @proc
        def bar(x: [i8][30, 10] @ DRAM, y: [i8][30, 16] @ GEMM_SCRATCH):
            foo(30, 10, x, y)


# Tensor with wrong size and stride
def test_stride_assert5():
    with pytest.raises(TypeError, match="is always unsatisfiable"):

        @proc
        def bar(x: i8[30, 10] @ DRAM, y: i8[30, 16] @ GEMM_SCRATCH):
            assert stride(x, 0) == 9
            pass


# Tensor asserting last dimension is fine
def test_stride_assert6():
    @proc
    def bar(n: size, m: size, x: i8[n, m] @ DRAM):
        assert stride(x, 1) == 1
        pass


# Test Tensor having insufficient information (sizes)
def test_stride_assert7():
    # with changes, this should not trigger an error
    # since it might be true, even if it is highly unlikely
    # i.e. this would have to be always called with m == 10
    @proc
    def bar(n: size, m: size, x: i8[n, m] @ DRAM):
        assert stride(x, 0) == 10
        pass


# Test Windowstmt
def test_stride_assert8():
    @proc
    def foo(
        n: size,
        m: size,
        src: [i8][n, m] @ DRAM,
        dst: [i8][n, 16] @ GEMM_SCRATCH,
    ):
        assert stride(src, 1) == 1
        assert stride(dst, 0) == 16
        assert stride(dst, 1) == 1
        pass

    @proc
    def bar(x: i8[8, 30, 10] @ DRAM, y: i8[50, 4, 100, 16] @ GEMM_SCRATCH):
        xx = x[0, :, :]
        yy = y[3, 1, 3:33, :]

        foo(30, 10, xx, yy)


# Test Windowexpr within call arg
def test_stride_assert9():
    @proc
    def foo(
        n: size,
        m: size,
        src: [i8][n, m] @ DRAM,
        dst: [i8][n, 16] @ GEMM_SCRATCH,
    ):
        assert stride(src, 1) == 1
        assert stride(dst, 0) == 16
        assert stride(dst, 1) == 1
        pass

    @proc
    def bar(x: i8[8, 30, 10] @ DRAM, y: i8[50, 4, 100, 16] @ GEMM_SCRATCH):
        foo(30, 10, x[0, :, :], y[3, 1, 3:33, :])


# Test Alloc
def test_stride_assert10():
    @proc
    def foo(
        n: size,
        m: size,
        src: [i8][n, m] @ DRAM,
        dst: [i8][n, 16] @ GEMM_SCRATCH,
    ):
        assert stride(src, 1) == 1
        assert stride(dst, 0) == 16
        assert stride(dst, 1) == 1
        pass

    @proc
    def bar():
        x: i8[8, 30, 10] @ DRAM
        y: i8[50, 4, 100, 16] @ GEMM_SCRATCH

        foo(30, 10, x[0, :, :], y[3, 1, 3:33, :])


# Test stride arguments
def test_stride_assert11():
    @proc
    def foo(
        n: size,
        m: size,
        s: stride,
        src: [i8][n, m] @ DRAM,
        dst: [i8][n, 16] @ GEMM_SCRATCH,
    ):
        assert stride(src, 0) == s
        assert stride(src, 1) == 1
        assert stride(dst, 0) == 16
        assert stride(dst, 1) == 1
        pass

    @proc
    def bar():
        x: i8[8, 30, 10] @ DRAM
        y: i8[50, 4, 100, 16] @ GEMM_SCRATCH

        foo(30, 10, stride(x, 1), x[0, :, :], y[3, 1, 3:33, :])


def test_partial_eval_bounds():
    @proc
    def foo(n: size, m: size, A: f32[n, m]):
        for i in seq(0, n):
            for j in seq(0, m):
                A[i, j] = 0.0

    foo = foo.partial_eval(10, 20)

    @proc
    def bar(A: f32[10, 20]):
        foo(A)


def test_branch_stride1():
    @proc
    def bar(B: [i8][3, 4], res: f32):
        if stride(B, 0) == 8:
            res = 1.0

    @proc
    def foo(A: i8[3, 4], res: f32):
        bar(A[:, :], res)


def test_branch_stride2():
    @proc
    def bar(B: [i8][3, 4], res: f32):
        if stride(B, 0) == 8:
            res = 1.0
        else:
            res = 2.0

    @proc
    def foo_tensor(A: i8[3, 4], res: f32):
        bar(A, res)

    @proc
    def foo_winstmt(A: i8[3, 4], res: f32):
        w = A[:, :]
        bar(w, res)


def test_branch_stride3():
    @proc
    def bar(s: stride, res: f32):
        if s == 8:
            res = 1.0
        else:
            res = 2.0

    @proc
    def foo(A: i8[3, 4], res: f32):
        w = A[1, :]
        bar(stride(A, 0), res)
        bar(stride(w, 0), res)


def test_branch_stride_window_2d_bounds():
    @proc
    def bar_eq8(B: [i8][3, 4], out: [f32][4]):
        if stride(B, 0) == 8:
            out[3] = 1.0

    @proc
    def bar_eq4(B: [i8][3, 4], out: [f32][4]):
        if stride(B, 0) == 4:
            out[3] = 1.0

    # A is i8[3, 4], so stride(A, 0) == 4.
    # stride(B, 0) == 8 is unreachable -> out[3] (res[5]) never executes.
    @proc
    def foo_ok(A: i8[3, 4], res: f32[4]):
        bar_eq8(A[:, :], res[2:6])

    # stride(B, 0) == 4 is true -> out[3] (res[5]) is out-of-bounds on res[4].
    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def foo_bad(A: i8[3, 4], res: f32[4]):
            bar_eq4(A[:, :], res[2:6])

    # Test else-branch negation on stride equality
    @proc
    def bar_else_on_neq4(B: [i8][3, 4], out: [f32][4]):
        if stride(B, 0) == 4:
            out[0] = 1.0
        else:
            out[3] = 2.0

    @proc
    def bar_else_on_neq8(B: [i8][3, 4], out: [f32][4]):
        if stride(B, 0) == 8:
            out[0] = 1.0
        else:
            out[3] = 2.0

    # stride(A, 0) == 4 -> else branch is unreachable -> valid
    @proc
    def foo_else_ok(A: i8[3, 4], res: f32[4]):
        bar_else_on_neq4(A[:, :], res[2:6])

    # stride(A, 0) == 4 != 8 -> else branch is taken -> out[3] (res[5]) is OOB
    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def foo_else_bad(A: i8[3, 4], res: f32[4]):
            bar_else_on_neq8(A[:, :], res[2:6])


def test_branch_stride_sliced_window_bounds():
    @proc
    def row_eq4(r: [i8][4], out: [f32][4]):
        if stride(r, 0) == 4:
            out[3] = 1.0

    @proc
    def row_eq1(r: [i8][4], out: [f32][4]):
        if stride(r, 0) == 1:
            out[3] = 1.0

    @proc
    def col_eq1(c: [i8][3], out: [f32][4]):
        if stride(c, 0) == 1:
            out[3] = 1.0

    @proc
    def col_eq4(c: [i8][3], out: [f32][4]):
        if stride(c, 0) == 4:
            out[3] = 1.0

    # A[1, :] point-slices dim 0 and keeps dim 1 (stride 1).
    # A[:, 2] keeps dim 0 (stride 4) and point-slices dim 1.
    @proc
    def foo_ok(A: i8[3, 4], res: f32[4]):
        row_eq4(A[1, :], res[2:6])
        col_eq1(A[:, 2], res[2:6])

    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def foo_row_bad(A: i8[3, 4], res: f32[4]):
            row_eq1(A[1, :], res[2:6])

    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def foo_col_bad(A: i8[3, 4], res: f32[4]):
            col_eq4(A[:, 2], res[2:6])


def test_branch_stride_nested_windows_bounds():
    @proc
    def vec_eq12(v: [i8][4], out: [f32][4]):
        if stride(v, 0) == 12:
            out[3] = 1.0

    @proc
    def vec_eq1(v: [i8][4], out: [f32][4]):
        if stride(v, 0) == 1:
            out[3] = 1.0

    @proc
    def col_eq4(c: [i8][3], out: [f32][4]):
        if stride(c, 0) == 4:
            out[3] = 1.0

    # A: i8[2, 3, 4] has strides (12, 4, 1).
    # w = A[0, :, :] has strides (4, 1).
    # w[1, :] has stride 1; w[:, 2] has stride 4.
    @proc
    def foo_nested_ok(A: i8[2, 3, 4], res: f32[4]):
        w = A[0, :, :]
        r = w[1, :]
        vec_eq12(w[1, :], res[2:6])
        vec_eq12(r, res[2:6])

    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def foo_nested_expr_bad(A: i8[2, 3, 4], res: f32[4]):
            w = A[0, :, :]
            vec_eq1(w[1, :], res[2:6])

    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def foo_nested_winstmt_bad(A: i8[2, 3, 4], res: f32[4]):
            w = A[0, :, :]
            r = w[1, :]
            vec_eq1(r, res[2:6])

    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def foo_nested_col_bad(A: i8[2, 3, 4], res: f32[4]):
            w = A[0, :, :]
            col_eq4(w[:, 2], res[2:6])

    # Local WindowStmt inside callee
    @proc
    def callee_with_subwin_eq4(B: [i8][3, 4], out: [f32][4]):
        sub = B[1, :]
        if stride(sub, 0) == 4:
            out[3] = 1.0

    @proc
    def callee_with_subwin_eq1(B: [i8][3, 4], out: [f32][4]):
        sub = B[1, :]
        if stride(sub, 0) == 1:
            out[3] = 1.0

    @proc
    def foo_callee_subwin_ok(A: i8[3, 4], res: f32[4]):
        callee_with_subwin_eq4(A[:, :], res[2:6])

    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def foo_callee_subwin_bad(A: i8[3, 4], res: f32[4]):
            callee_with_subwin_eq1(A[:, :], res[2:6])


def test_branch_stride_config_and_index():
    @config
    class StrideCfg:
        idx: index
        s: stride

    @proc
    def set_idx_on_eq8(B: [i8][3, 4]):
        if stride(B, 0) == 8:
            StrideCfg.idx = 5

    @proc
    def set_idx_on_eq4(B: [i8][3, 4]):
        if stride(B, 0) == 4:
            StrideCfg.idx = 5

    # Warning: `mid_*` has `res: f32[6]` so `mid_*` itself is valid for all B,
    # while `out: [f32][4]` receives `res_caller[2:6]` or `StrideCfg.idx` indexes
    # into a windowed buffer!
    @proc
    def mid_eq8(M: [i8][3, 4], out: [f32][6]):
        StrideCfg.idx = 0
        set_idx_on_eq8(M)
        if 0 <= StrideCfg.idx and StrideCfg.idx < 6:
            out[StrideCfg.idx] = 1.0

    @proc
    def mid_eq4(M: [i8][3, 4], out: [f32][6]):
        StrideCfg.idx = 0
        set_idx_on_eq4(M)
        if 0 <= StrideCfg.idx and StrideCfg.idx < 6:
            out[StrideCfg.idx] = 1.0

    # A: i8[2, 3, 4] -> A[1, :, :] has dim-0 stride 4.
    # For mid_eq8, StrideCfg.idx stays 0, so out[0] writes res[0] (in bounds of res[4]).
    @proc
    def top_idx_ok(A: i8[2, 3, 4], res: f32[4]):
        mid_eq8(A[1, :, :], res[0:6])

    # For mid_eq4, StrideCfg.idx becomes 5, so out[5] writes res[5] (OOB on res[4]).
    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def top_idx_bad(A: i8[2, 3, 4], res: f32[4]):
            mid_eq4(A[1, :, :], res[0:6])

    # Test translating E.Stride in config_writes value
    @proc
    def record_stride(B: [i8][4]):
        StrideCfg.s = stride(B, 0)

    @proc
    def top_cfg_stride_ok(A: i8[3, 4], res: f32[4]):
        record_stride(A[1, :])
        if StrideCfg.s == 4:
            res[0] = 1.0

    @proc
    def write_on_cfg_s_eq4(out: [f32][4]):
        if StrideCfg.s == 4:
            out[3] = 1.0

    @proc
    def write_on_cfg_s_eq1(out: [f32][4]):
        if StrideCfg.s == 1:
            out[3] = 1.0

    # A[1, :] has stride 1 != 4 -> write_on_cfg_s_eq4 does not execute
    @proc
    def top_cfg_val_ok(A: i8[3, 4], res: f32[4]):
        record_stride(A[1, :])
        write_on_cfg_s_eq4(res[2:6])

    # A[1, :] has stride 1 == 1 -> write_on_cfg_s_eq1 writes res[5] (OOB)
    with pytest.raises(TypeError, match="res is written out-of-bounds"):

        @proc
        def top_cfg_val_bad(A: i8[3, 4], res: f32[4]):
            record_stride(A[1, :])
            write_on_cfg_s_eq1(res[2:6])
