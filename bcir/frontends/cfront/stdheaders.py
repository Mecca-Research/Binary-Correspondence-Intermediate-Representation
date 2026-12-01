"""The standard headers the frontend supplies itself (CSUB-1): the text of `<stdint.h>`, `<stddef.h>`, `<stdbool.h>`,
`<limits.h>`, `<float.h>`, `<iso646.h>`, `<stdalign.h>` and `<math.h>`'s constants, for one target.

A `#include <...>` no search path holds had been read as nothing, the frontend modeling the standard *types*
intrinsically (`uint32_t`, `size_t`, `wchar_t`) and none of the *macros*: `UINT64_C(1)` was a call of an undefined
function, `INT_MAX` an undeclared name, `offsetof` unknown (the C subset audit's CSUB-1). Each header below is now
read where one is named, as the text of a header file would be, so a unit sees exactly the macros and typedefs the
standard puts in it -- and `#ifndef UINT64_C` before a unit's own fallback definition reads what a real header gives.

The values are the target's, as Clang lays the target out (`abi.TargetABI`), and each macro's type is the one C
gives it: a limit has the type of an object of its type after the integer promotions (C11 7.20.2p2, 5.2.4.2.1p1), so
`UINT8_MAX` and `UINT8_C(1)` are `int`s and `UINT32_MAX` an `unsigned int`; `SIZE_MAX` and `PTRDIFF_MAX` are typed
as the target's `size_t` and `ptrdiff_t` are (`unsigned long` on LP64 Linux, `unsigned long long` on Windows x64,
`unsigned int` on i386). Clang's freestanding headers agree everywhere except where they give an `unsigned` type C
gives `int` (`UINT8_C`, `UINT16_C`, and the `wchar_t` and `wint_t` limits of Windows); the C library's own headers
agree with C there, and `MB_LEN_MAX` is the hosted C library's (16 in glibc, 5 in the MSVC runtime), as the rails
declare a hosted implementation (`__STDC_HOSTED__ 1`). The floating limits are spelled as Clang predefines them, so
the resident backend reads the same constants.

What is left out is left out on purpose, and a unit that names it is refused for that name, never miscompiled:
`<stdint.h>`'s `int_fastN_t` family, whose width the C library chooses (glibc and Clang's freestanding header disagree
on x86-64); `FLT_ROUNDS`, the current rounding mode, a runtime query; `<float.h>`'s C23 additions; `<stddef.h>`'s
`nullptr_t`; and `<stdnoreturn.h>`, whose `_Noreturn` neither rail reads yet. Of `<math.h>` only
its constants (`NAN`, `INFINITY`, `HUGE_VAL`, `HUGE_VALF`, `HUGE_VALL`) and its classification macros (`isfinite`,
`isnan`, `isinf`, `signbit`, `isnormal`, as glibc spells them) are here; its functions are the calls the lowering
already knows, and `fpclassify` and the comparison macros (`isgreater`, ...) are not yet modeled.

A typedef here is marked `__bcir_builtin`: the parser defines it and the linkable emit does not write it out again,
including the real header instead (`emit._STDDEF_NAME`). The twin builds the same texts (`bcir_cpp.c`,
`builtin_header`), and `bcir/tests/test_c_cfront.py` holds each rail's expansion of every macro to the other's and
to Clang's on every target."""

from __future__ import annotations

from .abi import TargetABI

#: The headers this module supplies.
NAMES = (
    "stdint.h",
    "stddef.h",
    "stdbool.h",
    "limits.h",
    "float.h",
    "iso646.h",
    "stdalign.h",
    "stdckdint.h",
    "stdatomic.h",
    "stdbit.h",
    "math.h",
    "stdio.h",
    "stdlib.h",
    "errno.h",
    "time.h",
    "inttypes.h",
    "unistd.h",
    "sys/stat.h",
    "dirent.h",
)

_I8, _I16, _I32 = 127, 32767, 2147483647
_I64 = 9223372036854775807
_U64 = 18446744073709551615


def _facts(abi: TargetABI) -> dict:
    """The parts of the target the headers read: the C type of each typedef'd integer and its constant suffixes."""
    i64 = "long" if abi.long_size == 8 else "long long"
    s64 = "L" if abi.long_size == 8 else "LL"
    ptr = i64 if abi.pointer_size == 8 else "int"
    sptr = s64 if abi.pointer_size == 8 else ""
    msvc = abi.triple.endswith("msvc")
    if abi.long_double_size == 8:
        ldbl = "double"
    elif abi.triple.startswith(("x86_64", "i386")):
        ldbl = "x87"
    else:
        ldbl = "quad"
    return {
        "i64": i64,
        "s64": s64,
        "ptr": ptr,
        "sptr": sptr,
        "msvc": msvc,
        "ldbl": ldbl,
        "eval": 2 if abi.triple.startswith("i386") else 0,
    }


def _signed(name: str, bits: int, suffix: str) -> list[str]:
    top = {8: _I8, 16: _I16, 32: _I32, 64: _I64}[bits]
    return [f"#define {name}_MIN (-{top}{suffix}-1)", f"#define {name}_MAX {top}{suffix}"]


def _unsigned_max(name: str, bits: int, suffix: str) -> str:
    """`name_MAX` of an unsigned type of `bits`: a 8- or 16-bit one is promoted to `int` (no suffix)."""
    top = {8: 255, 16: 65535, 32: 4294967295, 64: _U64}[bits]
    return f"#define {name}_MAX {top}{suffix}"


def _stdint(abi: TargetABI) -> list[str]:
    f = _facts(abi)
    s64 = f["s64"]
    out = []
    for bits in (8, 16, 32, 64):
        out.append(f"__bcir_builtin typedef int{bits}_t int_least{bits}_t;")
        out.append(f"__bcir_builtin typedef uint{bits}_t uint_least{bits}_t;")
    out.append(f"__bcir_builtin typedef {f['i64']} intmax_t;")
    out.append(f"__bcir_builtin typedef unsigned {f['i64']} uintmax_t;")
    for bits, sfx, usfx in ((8, "", ""), (16, "", ""), (32, "", "U"), (64, s64, "U" + s64)):
        for kind in (f"INT{bits}", f"INT_LEAST{bits}"):
            out += _signed(kind, bits, sfx)
        for kind in (f"UINT{bits}", f"UINT_LEAST{bits}"):
            out.append(_unsigned_max(kind, bits, usfx))
    if abi.pointer_size == 8:
        out += _signed("INTPTR", 64, f["sptr"]) + [_unsigned_max("UINTPTR", 64, "U" + f["sptr"])]
        out += _signed("PTRDIFF", 64, f["sptr"]) + [_unsigned_max("SIZE", 64, "U" + f["sptr"])]
    else:
        out += _signed("INTPTR", 32, "") + [_unsigned_max("UINTPTR", 32, "U")]
        out += _signed("PTRDIFF", 32, "") + [_unsigned_max("SIZE", 32, "U")]
    out += _signed("INTMAX", 64, s64) + [_unsigned_max("UINTMAX", 64, "U" + s64)]
    out += _signed("SIG_ATOMIC", 32, "")
    if abi.wchar_size == 2:  # an `unsigned short`: promoted to `int`
        out += ["#define WCHAR_MIN 0", "#define WCHAR_MAX 65535"]
        out += ["#define WINT_MIN 0", "#define WINT_MAX 65535"]
    else:
        if abi.wchar_signed:
            out += _signed("WCHAR", 32, "")
        else:
            out += ["#define WCHAR_MIN 0U", "#define WCHAR_MAX 4294967295U"]
        out += ["#define WINT_MIN 0U", "#define WINT_MAX 4294967295U"]
    for bits in (8, 16):
        out += [f"#define INT{bits}_C(c) c", f"#define UINT{bits}_C(c) c"]
    out += ["#define INT32_C(c) c", "#define UINT32_C(c) c ## U"]
    out += [f"#define INT64_C(c) c ## {s64}", f"#define UINT64_C(c) c ## U{s64}"]
    out += [f"#define INTMAX_C(c) c ## {s64}", f"#define UINTMAX_C(c) c ## U{s64}"]
    wbits = 8 * abi.pointer_size
    out.append("#if __STDC_VERSION__ >= 202311L")
    for bits in (8, 16, 32, 64):
        for kind in (f"INT{bits}", f"UINT{bits}", f"INT_LEAST{bits}", f"UINT_LEAST{bits}"):
            out.append(f"#define {kind}_WIDTH {bits}")
    for kind in ("INTPTR", "UINTPTR", "PTRDIFF", "SIZE"):
        out.append(f"#define {kind}_WIDTH {wbits}")
    out += ["#define INTMAX_WIDTH 64", "#define UINTMAX_WIDTH 64", "#define SIG_ATOMIC_WIDTH 32"]
    out += [f"#define WCHAR_WIDTH {8 * abi.wchar_size}", f"#define WINT_WIDTH {8 * abi.wchar_size}"]
    out.append("#endif")
    return out


def _stddef(abi: TargetABI) -> list[str]:
    f = _facts(abi)
    out = [f"__bcir_builtin typedef {f['ptr']} ptrdiff_t;"]
    if f["msvc"]:
        out.append("__bcir_builtin typedef double max_align_t;")
    else:  # Clang's: a `long long` aligned as `__alignof__` reads it (8, on i386 too), then a `long double`
        out.append(
            "__bcir_builtin typedef struct { _Alignas(8) long long __bcir_max_align_ll; "
            "long double __bcir_max_align_ld; } max_align_t;"
        )
    out += ["#define NULL ((void*)0)", "#define offsetof(t, d) __builtin_offsetof(t, d)"]
    # C23's `unreachable()` (7.21.1), as Clang spells it (CSUB-6c)
    out.append("#define unreachable() __builtin_unreachable()")
    return out


def _stdbool(abi: TargetABI) -> list[str]:
    # C23 makes `bool`, `true` and `false` keywords: the header then defines only its obsolescent flag (7.18)
    return [
        "#if __STDC_VERSION__ < 202311L",
        "#define bool _Bool",
        "#define true 1",
        "#define false 0",
        "#endif",
        "#define __bool_true_false_are_defined 1",
    ]


def _limits(abi: TargetABI) -> list[str]:
    f = _facts(abi)
    long_bits = 8 * abi.long_size
    lsfx = "L"
    out = ["#define CHAR_BIT 8", f"#define MB_LEN_MAX {5 if f['msvc'] else 16}"]
    out += ["#define SCHAR_MIN (-127-1)", "#define SCHAR_MAX 127", "#define UCHAR_MAX 255"]
    if abi.char_signed:
        out += ["#define CHAR_MIN (-127-1)", "#define CHAR_MAX 127"]
    else:
        out += ["#define CHAR_MIN 0", "#define CHAR_MAX 255"]
    out += ["#define SHRT_MIN (-32767-1)", "#define SHRT_MAX 32767", "#define USHRT_MAX 65535"]
    out += [
        "#define INT_MIN (-2147483647-1)",
        "#define INT_MAX 2147483647",
        "#define UINT_MAX 4294967295U",
    ]
    if long_bits == 64:
        out += _signed("LONG", 64, lsfx) + ["#define ULONG_MAX 18446744073709551615UL"]
    else:
        out += _signed("LONG", 32, lsfx) + ["#define ULONG_MAX 4294967295UL"]
    out += _signed("LLONG", 64, "LL") + ["#define ULLONG_MAX 18446744073709551615ULL"]
    out.append("#if __STDC_VERSION__ >= 202311L")
    out += ["#define BOOL_WIDTH 1"]
    for kind, bits in (
        ("CHAR", 8),
        ("SCHAR", 8),
        ("UCHAR", 8),
        ("SHRT", 16),
        ("USHRT", 16),
        ("INT", 32),
        ("UINT", 32),
        ("LONG", long_bits),
        ("ULONG", long_bits),
        ("LLONG", 64),
        ("ULLONG", 64),
    ):
        out.append(f"#define {kind}_WIDTH {bits}")
    out.append("#endif")
    # POSIX's longest path, glibc's 4096, where a POSIX feature macro asks for it -- C's own <limits.h> reserves no
    # such name; the UCRT spells its own `_MAX_PATH` (CSUB-5g)
    if not _windows(abi):
        out += [
            "#if defined(_POSIX_C_SOURCE) || defined(_XOPEN_SOURCE) || defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE)",
            "#define PATH_MAX 4096",
            "#endif",
        ]
    return out


#: <float.h>'s limits of `float` and `double`, as Clang predefines them on every target here.
_FLT = (
    ("MANT_DIG", "24"),
    ("DIG", "6"),
    ("MIN_EXP", "(-125)"),
    ("MIN_10_EXP", "(-37)"),
    ("MAX_EXP", "128"),
    ("MAX_10_EXP", "38"),
    ("MAX", "3.40282347e+38F"),
    ("EPSILON", "1.19209290e-7F"),
    ("MIN", "1.17549435e-38F"),
    ("TRUE_MIN", "1.40129846e-45F"),
    ("DECIMAL_DIG", "9"),
    ("HAS_SUBNORM", "1"),
)
_DBL = (
    ("MANT_DIG", "53"),
    ("DIG", "15"),
    ("MIN_EXP", "(-1021)"),
    ("MIN_10_EXP", "(-307)"),
    ("MAX_EXP", "1024"),
    ("MAX_10_EXP", "308"),
    ("MAX", "1.7976931348623157e+308"),
    ("EPSILON", "2.2204460492503131e-16"),
    ("MIN", "2.2250738585072014e-308"),
    ("TRUE_MIN", "4.9406564584124654e-324"),
    ("DECIMAL_DIG", "17"),
    ("HAS_SUBNORM", "1"),
)
#: ... and of `long double`, by its format: the x87 80-bit one (x86-64 and i386 Linux), IEEE binary128 (AArch64 and
#: RISC-V Linux) and `double` (Windows).
_LDBL = {
    "x87": (
        ("MANT_DIG", "64"),
        ("DIG", "18"),
        ("MIN_EXP", "(-16381)"),
        ("MIN_10_EXP", "(-4931)"),
        ("MAX_EXP", "16384"),
        ("MAX_10_EXP", "4932"),
        ("MAX", "1.18973149535723176502e+4932L"),
        ("EPSILON", "1.08420217248550443401e-19L"),
        ("MIN", "3.36210314311209350626e-4932L"),
        ("TRUE_MIN", "3.64519953188247460253e-4951L"),
        ("DECIMAL_DIG", "21"),
        ("HAS_SUBNORM", "1"),
    ),
    "quad": (
        ("MANT_DIG", "113"),
        ("DIG", "33"),
        ("MIN_EXP", "(-16381)"),
        ("MIN_10_EXP", "(-4931)"),
        ("MAX_EXP", "16384"),
        ("MAX_10_EXP", "4932"),
        ("MAX", "1.18973149535723176508575932662800702e+4932L"),
        ("EPSILON", "1.92592994438723585305597794258492732e-34L"),
        ("MIN", "3.36210314311209350626267781732175260e-4932L"),
        ("TRUE_MIN", "6.47517511943802511092443895822764655e-4966L"),
        ("DECIMAL_DIG", "36"),
        ("HAS_SUBNORM", "1"),
    ),
    "double": tuple((k, v + "L" if "e" in v else v) for k, v in _DBL),
}


def _float(abi: TargetABI) -> list[str]:
    f = _facts(abi)
    ldbl = _LDBL[f["ldbl"]]
    out = [f"#define FLT_EVAL_METHOD {f['eval']}", "#define FLT_RADIX 2"]
    out.append(f"#define DECIMAL_DIG {dict(ldbl)['DECIMAL_DIG']}")
    for prefix, table in (("FLT", _FLT), ("DBL", _DBL), ("LDBL", ldbl)):
        out += [f"#define {prefix}_{k} {v}" for k, v in table]
    return out


def _iso646(abi: TargetABI) -> list[str]:
    pairs = (
        ("and", "&&"),
        ("and_eq", "&="),
        ("bitand", "&"),
        ("bitor", "|"),
        ("compl", "~"),
        ("not", "!"),
        ("not_eq", "!="),
        ("or", "||"),
        ("or_eq", "|="),
        ("xor", "^"),
        ("xor_eq", "^="),
    )
    return [f"#define {k} {v}" for k, v in pairs]


def _stdalign(abi: TargetABI) -> list[str]:
    # C23 makes `alignas` and `alignof` keywords (6.4.1), and the header then defines nothing -- not its old flags
    # either, as GCC 13 and Clang 18 and 23 read C23 (7.15)
    return [
        "#if __STDC_VERSION__ < 202311L",
        "#define alignas _Alignas",
        "#define alignof _Alignof",
        "#define __alignas_is_defined 1",
        "#define __alignof_is_defined 1",
        "#endif",
    ]


def _stdckdint(abi: TargetABI) -> list[str]:
    # C23's checked arithmetic (7.20) as Clang and GCC spell it: each macro the overflow builtin, true when the
    # mathematical result does not fit `*R`, which takes it wrapped (CSUB-3)
    return [
        "#define __STDC_VERSION_STDCKDINT_H__ 202311L",
        "#define ckd_add(R, A, B) __builtin_add_overflow((A), (B), (R))",
        "#define ckd_sub(R, A, B) __builtin_sub_overflow((A), (B), (R))",
        "#define ckd_mul(R, A, B) __builtin_mul_overflow((A), (B), (R))",
    ]


def _stdatomic(abi: TargetABI) -> list[str]:
    # C11's atomics (7.17), the macros: each standard type's lock-free property -- 2, always lock-free, of every
    # type on every target of the matrix, as Clang's `__CLANG_ATOMIC_*_LOCK_FREE` read there -- the flag's
    # initializer, and `kill_dependency`. The generics themselves, and `memory_order_*`, are both rails' own
    # (`_C11_EXPLICIT`, the twin's `atomic_kind`); C23 removed `ATOMIC_VAR_INIT`, and Clang 18 has no
    # `ATOMIC_CHAR8_T_LOCK_FREE` (CSUB-4)
    return [
        *(
            f"#define ATOMIC_{t}_LOCK_FREE 2"
            for t in (
                "BOOL",
                "CHAR",
                "CHAR16_T",
                "CHAR32_T",
                "WCHAR_T",
                "SHORT",
                "INT",
                "LONG",
                "LLONG",
                "POINTER",
            )
        ),
        "#define ATOMIC_FLAG_INIT { 0 }",
        "#define kill_dependency(y) (y)",
        # the flag: one byte the operations set and clear (7.17.8), a structure a compiler's own header defines --
        # Clang's tagged, GCC's not -- so the emit names it by its typedef, as any untagged structure's (CSUB-5d)
        "__bcir_builtin typedef struct { _Bool __bcir_flag; } atomic_flag;",
        # the order's type (7.17.1p4), an enumeration whose constants are both rails' own: its compatible type, the
        # `unsigned int` Clang and GCC give an enumeration of 0 to 5, so an order a variable holds is declared (CSUB-8)
        "__bcir_builtin typedef unsigned int memory_order;",
    ]


#: <stdbit.h>'s operations (C23 7.18.3-7.18.16), in the standard's order, and each one's result: a count (`unsigned
#: int`), a `bool`, or a value of the argument's type
_STDBIT_OPS = (
    "leading_zeros",
    "leading_ones",
    "trailing_zeros",
    "trailing_ones",
    "first_leading_zero",
    "first_leading_one",
    "first_trailing_zero",
    "first_trailing_one",
    "count_zeros",
    "count_ones",
    "has_single_bit",
    "bit_width",
    "bit_floor",
    "bit_ceil",
)


def _stdbit(abi: TargetABI) -> list[str]:
    # C23's bit utilities (7.18), each typed function a `static inline` one in the subset's own C over the integer
    # builtins both rails lower verbatim, so a unit's calls are ordinary calls of functions it defines: a builtin's
    # count is taken in its own type's width and narrowed to the argument's, a zero argument's count is the width,
    # and `bit_ceil` of a value whose ceiling the type cannot hold is 0, as glibc's is for the narrow types and C23
    # leaves unspecified. The type-generic forms select the typed function by `_Generic` (CSUB-3)
    long_bits = 8 * abi.long_size
    out = [
        "#define __STDC_VERSION_STDBIT_H__ 202311L",
        "#define __STDC_ENDIAN_LITTLE__ 1234",
        "#define __STDC_ENDIAN_BIG__ 4321",
        f"#define __STDC_ENDIAN_NATIVE__ {1234 if abi.endian == 'little' else 4321}",
    ]
    types = (
        ("uc", "unsigned char", 8, ""),
        ("us", "unsigned short", 16, ""),
        ("ui", "unsigned int", 32, ""),
        ("ul", "unsigned long", long_bits, "l"),
        ("ull", "unsigned long long", 64, "ll"),
    )
    for suf, ty, w, b in types:
        pad = (32 if b == "" else long_bits if b == "l" else 64) - w
        clz = f"(unsigned int)__builtin_clz{b}(x)" + (f" - {pad}u" if pad else "")
        ones = f"(({ty})~({ty})0)"
        body = {
            "leading_zeros": f"return x ? {clz} : {w}u;",
            "leading_ones": f"return stdc_leading_zeros_{suf}(({ty})~x);",
            "trailing_zeros": f"return x ? (unsigned int)__builtin_ctz{b}(x) : {w}u;",
            "trailing_ones": f"return stdc_trailing_zeros_{suf}(({ty})~x);",
            "first_leading_zero": f"return x == {ones} ? 0u : stdc_leading_ones_{suf}(x) + 1u;",
            "first_leading_one": f"return x ? stdc_leading_zeros_{suf}(x) + 1u : 0u;",
            "first_trailing_zero": f"return x == {ones} ? 0u : stdc_trailing_ones_{suf}(x) + 1u;",
            "first_trailing_one": f"return x ? stdc_trailing_zeros_{suf}(x) + 1u : 0u;",
            "count_zeros": f"return {w}u - stdc_count_ones_{suf}(x);",
            "count_ones": f"return (unsigned int)__builtin_popcount{b}(x);",
            "has_single_bit": f"return stdc_count_ones_{suf}(x) == 1u;",
            "bit_width": f"return {w}u - stdc_leading_zeros_{suf}(x);",
            "bit_floor": f"return x ? ({ty})(({ty})1 << (stdc_bit_width_{suf}(x) - 1u)) : ({ty})0;",
            "bit_ceil": f"return x <= 1u ? ({ty})1 : stdc_bit_width_{suf}(({ty})(x - 1u)) >= {w}u ? ({ty})0"
            f" : ({ty})(({ty})1 << stdc_bit_width_{suf}(({ty})(x - 1u)));",
        }
        # defined in dependency order: each body calls only the ones above it
        for op in (
            "leading_zeros",
            "leading_ones",
            "trailing_zeros",
            "trailing_ones",
            "first_leading_zero",
            "first_leading_one",
            "first_trailing_zero",
            "first_trailing_one",
            "count_ones",
            "count_zeros",
            "has_single_bit",
            "bit_width",
            "bit_floor",
            "bit_ceil",
        ):
            ret = (
                "_Bool"
                if op == "has_single_bit"
                else ty
                if op in ("bit_floor", "bit_ceil")
                else "unsigned int"
            )
            out.append(f"static inline {ret} stdc_{op}_{suf}({ty} x) {{ {body[op]} }}")
    for op in _STDBIT_OPS:
        out.append(
            f"#define stdc_{op}(x) _Generic((x), unsigned char: stdc_{op}_uc, unsigned short: stdc_{op}_us,"
            f" unsigned int: stdc_{op}_ui, unsigned long: stdc_{op}_ul, unsigned long long: stdc_{op}_ull)(x)"
        )
    return out


# The hosted profile (CSUB-5): what the runtime's tools call of the C library, declared as the target's library
# declares it -- glibc's tags and `__errno_location` on Linux, the UCRT's `_iobuf` and `_errno` on Windows -- so each
# call is a typed external edge the host linker resolves (a prototype, Phase 3 linking), and each emitted `extern`
# declaration agrees with the library's own header the artifact is built beside. No body: the library is the host's.
def _windows(abi: TargetABI) -> bool:
    return abi.name.endswith("-windows")


def _stdio(abi: TargetABI) -> list[str]:
    tag = "_iobuf" if _windows(abi) else "_IO_FILE"
    out = [
        "#define EOF (-1)",
        "#define SEEK_SET 0",
        "#define SEEK_CUR 1",
        "#define SEEK_END 2",
        f"typedef struct {tag} FILE;",
        "extern FILE *stdin;",
        "extern FILE *stdout;",
        "extern FILE *stderr;",
        "FILE *fopen(const char *, const char *);",
        "int fclose(FILE *);",
        "size_t fread(void *, size_t, size_t, FILE *);",
        "size_t fwrite(const void *, size_t, size_t, FILE *);",
        "int fputs(const char *, FILE *);",
        "int fputc(int, FILE *);",
        "int putc(int, FILE *);",
        "int putchar(int);",
        "int puts(const char *);",
        "int fgetc(FILE *);",
        "int getc(FILE *);",
        "int getchar(void);",
        "int ungetc(int, FILE *);",
        "char *fgets(char *, int, FILE *);",
        "int fflush(FILE *);",
        "int ferror(FILE *);",
        "int feof(FILE *);",
        "void clearerr(FILE *);",
        "int fseek(FILE *, long, int);",
        "long ftell(FILE *);",
        "void rewind(FILE *);",
        "int remove(const char *);",
        "int rename(const char *, const char *);",
        "FILE *tmpfile(void);",
        "void perror(const char *);",
    ]
    if not _windows(abi):  # POSIX's; the UCRT's are `_fileno` and `_fdopen`
        out += ["int fileno(FILE *);", "FILE *fdopen(int, const char *);"]
    return out


def _stdlib(abi: TargetABI) -> list[str]:
    # the allocator's four are both rails' own edges (`_STDLIB_ALLOC`), each with its lifetime event
    out = [
        "#define EXIT_SUCCESS 0",
        "#define EXIT_FAILURE 1",
        "void exit(int);",
        "void abort(void);",
        "long strtol(const char *, char **, int);",
        "unsigned long strtoul(const char *, char **, int);",
        "long long strtoll(const char *, char **, int);",
        "unsigned long long strtoull(const char *, char **, int);",
        "double strtod(const char *, char **);",
        "int atoi(const char *);",
        "long atol(const char *);",
        "char *getenv(const char *);",
        "void qsort(void *, size_t, size_t, int (*)(const void *, const void *));",
        "void *bsearch(const void *, const void *, size_t, size_t, int (*)(const void *, const void *));",
        "int abs(int);",
        "long labs(long);",
    ]
    if not _windows(abi):
        out.append("int mkstemp(char *);")  # POSIX's
        out.append("char *realpath(const char *, char *);")  # ... and XSI's (CSUB-5g)
    return out


def _errno(abi: TargetABI) -> list[str]:
    loc = "_errno" if _windows(abi) else "__errno_location"
    # the codes both libraries give the same values (POSIX's on Linux, the UCRT's on Windows)
    codes = (
        ("EPERM", 1),
        ("ENOENT", 2),
        ("EINTR", 4),
        ("EIO", 5),
        ("EBADF", 9),
        ("EAGAIN", 11),
        ("ENOMEM", 12),
        ("EACCES", 13),
        ("EEXIST", 17),
        ("EINVAL", 22),
        ("ENOSPC", 28),
        ("ERANGE", 34),
    )
    return [
        f"int *{loc}(void);",
        f"#define errno (*{loc}())",
        *(f"#define {n} {v}" for n, v in codes),
    ]


def _timespec(abi: TargetABI) -> list[str]:
    """`time_t` and `struct timespec`, once however many headers declare them: `<time.h>` and `<sys/stat.h>`, whose
    times are three of them (CSUB-5f)."""
    return [
        "#ifndef __BCIR_TIMESPEC",
        "#define __BCIR_TIMESPEC 1",
        "typedef long long time_t;" if _windows(abi) else "typedef long time_t;",
        "struct timespec { time_t tv_sec; long tv_nsec; };",
        "#endif",
    ]


#: ISO C's broken-down time (C11 7.27.1p4): its nine `int`s, in the order every C library lays them out (CSUB-2f)
_TM_FIELDS = "int tm_sec; int tm_min; int tm_hour; int tm_mday; int tm_mon; int tm_year; int tm_wday; int tm_yday; int tm_isdst;"


def _tm(abi: TargetABI) -> list[str]:
    """`struct tm` as the target's C library lays it out, and the three calls that make one or read one: the UCRT's is
    the nine `int`s alone, glibc's and musl's add the zone's offset and its name after them -- `__tm_gmtoff` and
    `__tm_zone`, as musl names them and glibc does in strict ISO C, which these headers are (glibc's `tm_gmtoff` is a
    `_DEFAULT_SOURCE` spelling; the twin's `h_tm`)."""
    zone = "" if _windows(abi) else " long __tm_gmtoff; const char *__tm_zone;"
    return [
        f"struct tm {{ {_TM_FIELDS}{zone} }};",
        "struct tm *gmtime(const time_t *);",
        "struct tm *localtime(const time_t *);",
        "time_t mktime(struct tm *);",
    ]


def _time(abi: TargetABI) -> list[str]:
    out = [
        *_timespec(abi),
        "#define TIME_UTC 1",
        "int timespec_get(struct timespec *, int);",
        "time_t time(time_t *);",
        *_tm(abi),
    ]
    if not _windows(abi):  # POSIX's clocks; the UCRT has none
        out += [
            "#define CLOCK_REALTIME 0",
            "#define CLOCK_MONOTONIC 1",
            "int clock_gettime(int, struct timespec *);",
        ]
    return out


def _inttypes(abi: TargetABI) -> list[str]:
    # the format macros' length modifiers, as the target's library spells them: `l` for a 64-bit integer where `long`
    # is one (LP64 Linux), `ll` where it is not (i386, Windows); a pointer's and `intmax_t`'s likewise
    lp64 = abi.long_size == 8
    widths = {"8": "", "16": "", "32": "", "64": "l" if lp64 else "ll"}
    widths["PTR"] = "l" if lp64 else "" if abi.pointer_size == 4 else "ll"
    widths["MAX"] = "l" if lp64 else "ll"
    return [
        f'#define PRI{c}{w} "{m}{c}"'
        for w, m in widths.items()
        for c in ("d", "i", "u", "x", "X", "o")
    ]


def _unistd(abi: TargetABI) -> list[str] | None:
    # POSIX's descriptor and process calls the runtime's tools make, as glibc declares them: `ssize_t` its `long` where
    # pointers are 64 bits and its `int` where they are 32. The UCRT has no `<unistd.h>`, so on Windows it is a header
    # this module does not supply, read as nothing as any other is (CSUB-5c)
    if _windows(abi):
        return None
    return [
        "typedef long ssize_t;" if abi.pointer_size == 8 else "typedef int ssize_t;",
        "typedef int pid_t;",
        "int close(int);",
        "int fsync(int);",
        "ssize_t read(int, void *, size_t);",
        "ssize_t write(int, const void *, size_t);",
        "int unlink(const char *);",
        "pid_t getpid(void);",
        "pid_t fork(void);",
        "void _exit(int);",
    ]


# POSIX's file status and directory reading, which the runtime's build tool walks a tree by (`bcir_make.c`), as glibc
# lays them out and spells them, its classifiers token for token as its `__S_ISTYPE` expands (CSUB-5f). The emit reads a member at its offset, so each layout is the C library's exactly, witnessed
# against it per target: glibc's x86 layout on x86-64 and on i386 (one header, `__x86_64__` choosing), and its generic
# Linux one where `long double` is a quad and pointers are 64 bits (aarch64, riscv64). The rails read the layout off
# the target's facts they already share -- its pointer size and its `long double` -- so they choose it alike. The
# UCRT has no `<dirent.h>`, and its `<sys/stat.h>` is another interface (`_stat`, no `lstat`), so on Windows neither
# is a header this module supplies, as `<unistd.h>` is not.
def _stat_layout(abi: TargetABI) -> str:
    if abi.pointer_size == 4:
        return "i386"
    return "x86_64" if _facts(abi)["ldbl"] == "x87" else "generic"


_STAT_FIELDS = {
    "x86_64": (
        "unsigned long st_dev; unsigned long st_ino; unsigned long st_nlink; unsigned int st_mode; "
        "unsigned int st_uid; unsigned int st_gid; int __pad0; unsigned long st_rdev; long st_size; "
        "long st_blksize; long st_blocks; struct timespec st_atim; struct timespec st_mtim; "
        "struct timespec st_ctim; long __glibc_reserved[3];"
    ),
    "i386": (
        "unsigned long long st_dev; unsigned short __pad1; unsigned long st_ino; unsigned int st_mode; "
        "unsigned int st_nlink; unsigned int st_uid; unsigned int st_gid; unsigned long long st_rdev; "
        "unsigned short __pad2; long st_size; long st_blksize; long st_blocks; struct timespec st_atim; "
        "struct timespec st_mtim; struct timespec st_ctim; unsigned long __glibc_reserved4; "
        "unsigned long __glibc_reserved5;"
    ),
    "generic": (
        "unsigned long st_dev; unsigned long st_ino; unsigned int st_mode; unsigned int st_nlink; "
        "unsigned int st_uid; unsigned int st_gid; unsigned long st_rdev; unsigned long __pad1; long st_size; "
        "int st_blksize; int __pad2; long st_blocks; struct timespec st_atim; struct timespec st_mtim; "
        "struct timespec st_ctim; int __glibc_reserved[2];"
    ),
}


def _sys_stat(abi: TargetABI) -> list[str] | None:
    if _windows(abi):
        return None
    return [
        *_timespec(abi),
        "typedef unsigned int mode_t;",
        f"struct stat {{ {_STAT_FIELDS[_stat_layout(abi)]} }};",
        "#define S_IFMT 0170000",
        "#define S_IFDIR 0040000",
        "#define S_IFREG 0100000",
        "#define S_IFLNK 0120000",
        "#define S_ISDIR(m) ((((m)) & 0170000) == (0040000))",
        "#define S_ISREG(m) ((((m)) & 0170000) == (0100000))",
        "#define S_ISLNK(m) ((((m)) & 0170000) == (0120000))",
        "int stat(const char *, struct stat *);",
        "int lstat(const char *, struct stat *);",
        "int fstat(int, struct stat *);",
    ]


def _dirent(abi: TargetABI) -> list[str] | None:
    if _windows(abi):
        return None
    return [
        "typedef struct __dirstream DIR;",
        "struct dirent { unsigned long d_ino; long d_off; unsigned short d_reclen; unsigned char d_type; "
        "char d_name[256]; };",
        "DIR *opendir(const char *);",
        "struct dirent *readdir(DIR *);",
        "int closedir(DIR *);",
    ]


def _math(abi: TargetABI) -> list[str]:
    # the constants and the classification macros, spelled as glibc spells them: `isinf` its sign-returning builtin
    return [
        '#define NAN (__builtin_nanf(""))',
        "#define INFINITY (__builtin_inff())",
        "#define HUGE_VAL (__builtin_huge_val())",
        "#define HUGE_VALF (__builtin_huge_valf())",
        "#define HUGE_VALL (__builtin_huge_vall())",
        "#define isfinite(x) __builtin_isfinite(x)",
        "#define isnan(x) __builtin_isnan(x)",
        "#define isinf(x) __builtin_isinf_sign(x)",
        "#define signbit(x) __builtin_signbit(x)",
        "#define isnormal(x) __builtin_isnormal(x)",
    ]


_BUILDERS = {
    "stdint.h": _stdint,
    "stddef.h": _stddef,
    "stdbool.h": _stdbool,
    "limits.h": _limits,
    "float.h": _float,
    "iso646.h": _iso646,
    "stdalign.h": _stdalign,
    "stdckdint.h": _stdckdint,
    "stdatomic.h": _stdatomic,
    "stdbit.h": _stdbit,
    "math.h": _math,
    "stdio.h": _stdio,
    "stdlib.h": _stdlib,
    "errno.h": _errno,
    "time.h": _time,
    "inttypes.h": _inttypes,
    "unistd.h": _unistd,
    "sys/stat.h": _sys_stat,
    "dirent.h": _dirent,
}


def clang_source(text: str) -> str:
    """The preprocessed text `text` as a C compiler reads it beside the real headers: each `__bcir_builtin` typedef
    line blank, its line kept so every other line keeps its number. The frontend reads those typedefs; a compiler
    that includes the real header defines them itself, `max_align_t` as a type no other definition is compatible
    with -- so the text Clang compiles in a behaviour-equivalence harness (`CompileResult.source`) is this one."""
    return "\n".join("" if ln.startswith("__bcir_builtin ") else ln for ln in text.split("\n"))


def header_text(name: str, abi: TargetABI) -> str | None:
    """The text of the standard header `name` on `abi`'s target, guarded so a second include reads nothing; None for
    a header this module does not supply."""
    build = _BUILDERS.get(name)
    lines = None if build is None else build(abi)
    if (
        lines is None
    ):  # not one, or not on this target (`<unistd.h>`, `<sys/stat.h>`, `<dirent.h>` on Windows)
        return None
    guard = "__BCIR_" + name.replace(".", "_").replace("/", "_").upper()
    return "\n".join([f"#ifndef {guard}", f"#define {guard} 1", *lines, "#endif"]) + "\n"
