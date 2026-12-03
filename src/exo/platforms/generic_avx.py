"""Generic AVX platform: one register memory and one instr template per op.

AI-generated prototype; not human reviewed.

Proof of concept for InstrClass features on the CPU (see endgame_plan/plan_generic_avx512.md);
not a replacement for platforms/x86.py.

* AVXReg(bits): register memory for 128/256/512-bit vectors of any supported
  element type. Tensors are [..., lanes], with the lanes dimension packed
  (MemWin.packed_tensor_shape), so the compiler checks the vector width.

* Each instr is templated on the lane count N (control template parameter)
  and the element types (precision template parameters), e.g.

      avx_add(d[0, :], a[0, :], b[0, :], N=16, dst=f32, x=f32, y=f32)

  instance() derives each register parameter's width from its lane count
  and element type, and assigns it AVXReg(width).

Compile with -mavx512f -mavx512bw -mavx512dq -mavx512vl
(plus -mavx512bf16 for the bf16 instrs, -mavx512vnni for avx_dot4_u8i8).
"""

from __future__ import annotations

from typing import List

from .. import instr, DRAM, InstrInfo, InstrArgs
from ..core.memory import (
    Memory,
    MemGenError,
    MemGlobalC,
    MemIncludeC,
    memwin_template,
    window_indexer,
)
from ..core.c_window import WindowIndexer
from ..core.prelude import ScalarInfo
from ..scalars import bf16, f32, f64, i8, ui8, ui16, i32

__all__ = []


# --------------------------------------------------------------------------- #
# Register memory
# --------------------------------------------------------------------------- #


_vec_ctype_suffix = {
    f32: "",
    f64: "d",
    i32: "i",
    ui16: "i",
    i8: "i",
    ui8: "i",
    bf16: "bh",
}


def avx_vec_ctype(bits: int, scalar_info: ScalarInfo) -> str:
    """C vector type, e.g. __m512 for (512, f32), __m256i for (256, i8)"""
    suffix = _vec_ctype_suffix.get(ScalarInfo(scalar_info))
    if suffix is None:
        raise MemGenError(f"AVXReg: unsupported element type {scalar_info}")
    return f"__m{bits}{suffix}"


class AVXRegIndexer(WindowIndexer):
    def index(self, utils, features):
        # Array dimensions index the C array of vectors;
        # the packed (lanes) dimension is the vector itself.
        data = features.get_dataptr()
        for i in range(features.n_array_dims()):
            data = data[features.get_array_offset(i)]
        return self.pack_result(data, False)


_immintrin_global = MemGlobalC("exo_generic_avx", "", [MemIncludeC("immintrin.h")])


@memwin_template
def AVXReg(bits: int):
    assert bits in (128, 256, 512), f"AVXReg: unsupported width {bits}"

    @window_indexer(AVXRegIndexer)
    class AVXRegImpl(Memory):
        @classmethod
        def global_(cls):
            return _immintrin_global

        @classmethod
        def packed_tensor_shape(cls, scalar_info):
            return (bits // ScalarInfo(scalar_info).bits,)

        @classmethod
        def alloc(cls, new_name, prim_type, shape, srcinfo):
            try:
                vec_ctype = avx_vec_ctype(bits, ScalarInfo(prim_type))
            except MemGenError as e:
                raise MemGenError(f"{srcinfo}: {new_name}: {e}") from e
            # Last dimension is the packed (lanes) dimension, already checked.
            leading = "".join(f"[{c}]" for c in shape[:-1])
            return f"{vec_ctype} {new_name}{leading};"

        @classmethod
        def free(cls, new_name, prim_type, shape, srcinfo):
            return ""

        @classmethod
        def can_read(cls):
            return False

    return AVXRegImpl


__all__.append("AVXReg")


# --------------------------------------------------------------------------- #
# Instr helpers
# --------------------------------------------------------------------------- #


_intrin_prefix = {128: "_mm", 256: "_mm256", 512: "_mm512"}

# Element-type suffix for arithmetic intrinsics.
_intrin_suffix = {
    f32: "ps",
    f64: "pd",
    i32: "epi32",
    ui16: "epi16",
    i8: "epi8",
    ui8: "epi8",
}

_int_types = (i32, ui16, i8, ui8)


def _set_reg(info: InstrInfo, name: str, lanes: int) -> int:
    """Assign AVXReg to the register parameter `name` with `lanes` elements.

    Returns the register width in bits.
    """
    access = info.access_info[name]
    width = lanes * access.scalar_info.bits
    if width not in (128, 256, 512):
        raise ValueError(
            f"{name}: {lanes} x {access.scalar_info} = {width} bits; "
            f"expected 128, 256, or 512"
        )
    access.mem = AVXReg(width)
    return width


def _prefix(width: int) -> str:
    return _intrin_prefix[width]


def _loadu(width: int, scalar_info: ScalarInfo, ptr: str) -> str:
    p = _prefix(width)
    if scalar_info in (f32, f64):
        return f"{p}_loadu_{_intrin_suffix[scalar_info]}({ptr})"
    code = f"{p}_loadu_si{width}((const void*) {ptr})"
    if scalar_info == bf16:
        code = f"(__m{width}bh) {code}"
    return code


def _storeu(width: int, scalar_info: ScalarInfo, ptr: str, value: str) -> str:
    p = _prefix(width)
    if scalar_info in (f32, f64):
        return f"{p}_storeu_{_intrin_suffix[scalar_info]}({ptr}, {value});"
    if scalar_info == bf16:
        value = f"(__m{width}i) {value}"
    return f"{p}_storeu_si{width}((void*) {ptr}, {value});"


# --------------------------------------------------------------------------- #
# Load, store, setzero, broadcast
# --------------------------------------------------------------------------- #


_all_types = (f32, f64, i32, ui16, i8, ui8, bf16)


@instr
class avx_loadu(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N], src: [R][N] @ DRAM):
        assert stride(src, 0) == 1
        for i in seq(0, N):
            dst[i] = src[i]

    valid_num_types = {(t, t) for t in _all_types}

    def instance(self, N):
        self.width = _set_reg(self, "dst", N)

    def codegen(self, args: InstrArgs) -> List[str]:
        T = args.dst.get_scalar_info()
        load = _loadu(self.width, T, args.src.index_ptr())
        return [f"{args.dst.index()} = {load};"]


@instr
class avx_storeu(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N] @ DRAM, src: [R][N]):
        assert stride(dst, 0) == 1
        for i in seq(0, N):
            dst[i] = src[i]

    valid_num_types = {(t, t) for t in _all_types}

    def instance(self, N):
        self.width = _set_reg(self, "src", N)

    def codegen(self, args: InstrArgs) -> List[str]:
        T = args.src.get_scalar_info()
        return [_storeu(self.width, T, args.dst.index_ptr(), args.src.index())]


@instr
class avx_setzero(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N]):
        for i in seq(0, N):
            dst[i] = 0.0

    valid_num_types = {(t,) for t in _all_types}

    def instance(self, N):
        self.width = _set_reg(self, "dst", N)

    def codegen(self, args: InstrArgs) -> List[str]:
        T = args.dst.get_scalar_info()
        p = _prefix(self.width)
        if T in (f32, f64):
            code = f"{p}_setzero_{_intrin_suffix[T]}()"
        else:
            code = f"{p}_setzero_si{self.width}()"
            if T == bf16:
                code = f"(__m{self.width}bh) {code}"
        return [f"{args.dst.index()} = {code};"]


# set1 intrinsics take signed C types; cast to avoid implicit-conversion warnings.
_set1_cast = {
    f32: "",
    f64: "",
    i32: "",
    ui16: "(short) ",
    i8: "(char) ",
    ui8: "(char) ",
}


@instr
class avx_broadcast(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N], src: R @ DRAM):
        for i in seq(0, N):
            dst[i] = src

    valid_num_types = {(t, t) for t in _intrin_suffix}

    def instance(self, N):
        self.width = _set_reg(self, "dst", N)

    def codegen(self, args: InstrArgs) -> List[str]:
        T = args.dst.get_scalar_info()
        p = _prefix(self.width)
        value = f"{_set1_cast[T]}{args.src.index()}"
        return [f"{args.dst.index()} = {p}_set1_{_intrin_suffix[T]}({value});"]


__all__ += ["avx_loadu", "avx_storeu", "avx_setzero", "avx_broadcast"]


# --------------------------------------------------------------------------- #
# Elementwise arithmetic
# --------------------------------------------------------------------------- #


def _binop_codegen(self, args: InstrArgs, op: str) -> List[str]:
    T = args.dst.get_scalar_info()
    p = _prefix(self.width)
    return [
        f"{args.dst.index()} = {p}_{op}_{_intrin_suffix[T]}({args.x.index()}, {args.y.index()});"
    ]


def _binop_instance(self, N):
    for name in ("dst", "x", "y"):
        self.width = _set_reg(self, name, N)


@instr
class avx_add(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N], x: [R][N], y: [R][N]):
        for i in seq(0, N):
            dst[i] = x[i] + y[i]

    valid_num_types = {(t, t, t) for t in (f32, f64, i32, ui16, i8, ui8)}

    def instance(self, N):
        _binop_instance(self, N)

    def codegen(self, args: InstrArgs) -> List[str]:
        return _binop_codegen(self, args, "add")


@instr
class avx_sub(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N], x: [R][N], y: [R][N]):
        for i in seq(0, N):
            dst[i] = x[i] - y[i]

    valid_num_types = {(t, t, t) for t in (f32, f64, i32, ui16, i8, ui8)}

    def instance(self, N):
        _binop_instance(self, N)

    def codegen(self, args: InstrArgs) -> List[str]:
        return _binop_codegen(self, args, "sub")


@instr
class avx_mul(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N], x: [R][N], y: [R][N]):
        for i in seq(0, N):
            dst[i] = x[i] * y[i]

    # No 8-bit multiply on x86; integer multiply keeps the low half (mullo).
    valid_num_types = {(t, t, t) for t in (f32, f64, i32, ui16)}

    def instance(self, N):
        _binop_instance(self, N)

    def codegen(self, args: InstrArgs) -> List[str]:
        T = args.dst.get_scalar_info()
        return _binop_codegen(self, args, "mullo" if T in _int_types else "mul")


@instr
class avx_div(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N], x: [R][N], y: [R][N]):
        for i in seq(0, N):
            dst[i] = x[i] / y[i]

    valid_num_types = {(t, t, t) for t in (f32, f64)}

    def instance(self, N):
        _binop_instance(self, N)

    def codegen(self, args: InstrArgs) -> List[str]:
        return _binop_codegen(self, args, "div")


@instr
class avx_fmadd(InstrInfo):
    width: int

    def behavior(N: size, dst: [R][N], x: [R][N], y: [R][N]):
        for i in seq(0, N):
            dst[i] += x[i] * y[i]

    valid_num_types = {(t, t, t) for t in (f32, f64)}

    def instance(self, N):
        _binop_instance(self, N)

    def codegen(self, args: InstrArgs) -> List[str]:
        T = args.dst.get_scalar_info()
        p = _prefix(self.width)
        dst = args.dst.index()
        return [
            f"{dst} = {p}_fmadd_{_intrin_suffix[T]}({args.x.index()}, {args.y.index()}, {dst});"
        ]


__all__ += ["avx_add", "avx_sub", "avx_mul", "avx_div", "avx_fmadd"]


# --------------------------------------------------------------------------- #
# Mixed precision: bf16 conversion and dot products, VNNI
# --------------------------------------------------------------------------- #


@instr
class avx_cvt_f32_to_bf16(InstrInfo):
    width: int  # Of the f32 (src) register; dst is half as wide.

    def behavior(N: size, dst: [R][N], src: [R][N]):
        for i in seq(0, N):
            dst[i] = src[i]

    valid_num_types = {(bf16, f32)}

    def instance(self, N):
        self.width = _set_reg(self, "src", N)
        _set_reg(self, "dst", N)  # Rejects N=4 (64-bit bf16 side)

    def codegen(self, args: InstrArgs) -> List[str]:
        p = _prefix(self.width)
        return [f"{args.dst.index()} = {p}_cvtneps_pbh({args.src.index()});"]


@instr
class avx_cvt_bf16_to_f32(InstrInfo):
    width: int  # Of the f32 (dst) register; src is half as wide.

    def behavior(N: size, dst: [R][N], src: [R][N]):
        for i in seq(0, N):
            dst[i] = src[i]

    valid_num_types = {(f32, bf16)}

    def instance(self, N):
        self.width = _set_reg(self, "dst", N)
        _set_reg(self, "src", N)  # Rejects N=4 (64-bit bf16 side)

    def codegen(self, args: InstrArgs) -> List[str]:
        # No single intrinsic: zero-extend 16 -> 32 bits, then shift into
        # the high half (bf16 is the high half of an f32). AVX512F/AVX2 only.
        w = self.width
        p = _prefix(w)
        src = f"(__m{w // 2}i) {args.src.index()}"
        bits = f"{p}_slli_epi32({p}_cvtepu16_epi32({src}), 16)"
        return [f"{args.dst.index()} = {p}_castsi{w}_ps({bits});"]


@instr
class avx_dot2_bf16(InstrInfo):
    width: int

    def behavior(N: size, acc: [R][N], a: [R][2 * N], b: [R][2 * N]):
        for i in seq(0, N):
            acc[i] += a[2 * i] * b[2 * i] + a[2 * i + 1] * b[2 * i + 1]

    valid_num_types = {(f32, bf16, bf16)}

    def instance(self, N):
        self.width = _set_reg(self, "acc", N)
        _set_reg(self, "a", 2 * N)
        _set_reg(self, "b", 2 * N)

    def codegen(self, args: InstrArgs) -> List[str]:
        p = _prefix(self.width)
        acc = args.acc.index()
        return [f"{acc} = {p}_dpbf16_ps({acc}, {args.a.index()}, {args.b.index()});"]


@instr
class avx_dot4_u8i8(InstrInfo):
    """VNNI vpdpbusd (non-saturating; the i32 accumulate wraps)"""

    width: int

    # fmt: off
    def behavior(N: size, acc: [R][N], a: [R][4 * N], b: [R][4 * N]):
        for i in seq(0, N):
            acc[i] += (
                a[4 * i] * b[4 * i]
                + a[4 * i + 1] * b[4 * i + 1]
                + a[4 * i + 2] * b[4 * i + 2]
                + a[4 * i + 3] * b[4 * i + 3]
            )
    # fmt: on

    valid_num_types = {(i32, ui8, i8)}

    def instance(self, N):
        self.width = _set_reg(self, "acc", N)
        _set_reg(self, "a", 4 * N)
        _set_reg(self, "b", 4 * N)

    def codegen(self, args: InstrArgs) -> List[str]:
        p = _prefix(self.width)
        acc = args.acc.index()
        return [f"{acc} = {p}_dpbusd_epi32({acc}, {args.a.index()}, {args.b.index()});"]


__all__ += [
    "avx_cvt_f32_to_bf16",
    "avx_cvt_bf16_to_f32",
    "avx_dot2_bf16",
    "avx_dot4_u8i8",
]
