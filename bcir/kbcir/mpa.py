"""BCIR-MPA: Multiple-Precision Arithmetic Architecture (Python Conformance Oracle).

Reference oracle for the 5-level BCIR-MPA architecture (L1-L5) and milestones
MPA-0 through MPA-7. Its native C11 twin lives in ``runtime/c/bcir_mpa.c``;
both rails must agree on every exact arithmetic, NTT, CRT, Farey, linear
algebra, F4 RREF, and cyclotomic kernel.

Pure Python standard library only (zero external dependencies). Inputs at the
numerical-contract boundary use exact ``int`` / ``Fraction`` values; floats are
rejected so rounding budgets cannot drift silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from typing import Mapping, Sequence


class MpaError(ValueError):
    """Base error for BCIR-MPA contract violations and exact-arithmetic failures."""


class ModularSingularError(MpaError):
    """Raised when a system or prime image is singular (unlucky prime or rank-deficient)."""


class ReconstructionBoundError(MpaError):
    """Raised when CRT modulus M is too small for unique Farey rational reconstruction."""


class VerificationFailedError(MpaError):
    """Raised when an exact verification check (A*x == b or ideal membership) fails."""


# Three standard 30-bit NTT-friendly primes matching runtime/c/bcir_mpa.h
NTT_P1 = 998244353  # 119 * 2^23 + 1, primitive root 3
NTT_P2 = 469762049  # 7 * 2^26 + 1, primitive root 3
NTT_P3 = 167772161  # 5 * 2^25 + 1, primitive root 3
NTT_PRIM_ROOT = 3

# Default pool of distinct 30-bit primes (< 2^30) for multi-prime linear solves & modular F4
DEFAULT_MODULAR_PRIMES: tuple[int, ...] = (
    1073741789,
    1073741783,
    1073741741,
    1073741723,
    1073741719,
    1073741717,
    1073741689,
    1073741671,
    1073741663,
    1073741651,
    1073741621,
    1073741567,
    1073741561,
    1073741527,
    1073741503,
    1073741477,
    1073741467,
    1073741441,
    1073741419,
    1073741399,
    1073741387,
    1073741381,
    1073741371,
    1073741357,
    1073741333,
    1073741323,
    1073741311,
    1073741309,
    1073741287,
    1073741263,
    1073741239,
    1073741213,
)


# ---------------------------------------------------------------------------
# L3: Mathematical Domain Registry & MPA-0 Numerical Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainSpec:
    """Descriptor for one mathematical domain in the L3 BCIR-MPA registry."""

    domain_id: str
    exactness_class: str  # "exact" | "certified_enclosure" | "approximate"
    supports_exact_div: bool
    supports_ordering: bool
    supports_ntt: bool
    bcir_role: str


DOMAIN_REGISTRY: Mapping[str, DomainSpec] = {
    "binary_fixed_point": DomainSpec(
        domain_id="binary_fixed_point",
        exactness_class="exact",
        supports_exact_div=False,
        supports_ordering=True,
        supports_ntt=False,
        bcir_role="Embedded kernels, Q8 and constrained fixed-grid computation",
    ),
    "binary_float": DomainSpec(
        domain_id="binary_float",
        exactness_class="approximate",
        supports_exact_div=False,
        supports_ordering=True,
        supports_ntt=False,
        bcir_role="General training and scientific computation",
    ),
    "big_int": DomainSpec(
        domain_id="big_int",
        exactness_class="exact",
        supports_exact_div=False,
        supports_ordering=True,
        supports_ntt=True,
        bcir_role="CRT, modular arithmetic, exact integer products and symbolic computation",
    ),
    "rational": DomainSpec(
        domain_id="rational",
        exactness_class="exact",
        supports_exact_div=True,
        supports_ordering=True,
        supports_ntt=False,
        bcir_role="Arithmetic oracles, proofs, exact linear algebra and Farey reconstruction",
    ),
    "modular_prime_field": DomainSpec(
        domain_id="modular_prime_field",
        exactness_class="exact",
        supports_exact_div=True,
        supports_ordering=False,
        supports_ntt=True,
        bcir_role="NTT, polynomial multiplication, modular LU and modular F4 elimination",
    ),
    "cyclotomic_field": DomainSpec(
        domain_id="cyclotomic_field",
        exactness_class="exact",
        supports_exact_div=True,
        supports_ordering=False,
        supports_ntt=False,
        bcir_role="Symbolic transforms and exact algebraic identities over Q(zeta_n)",
    ),
    "complex_float": DomainSpec(
        domain_id="complex_float",
        exactness_class="approximate",
        supports_exact_div=False,
        supports_ordering=False,
        supports_ntt=False,
        bcir_role="Spectral operations and phase-sensitive approximate models",
    ),
    "real_ball": DomainSpec(
        domain_id="real_ball",
        exactness_class="certified_enclosure",
        supports_exact_div=False,
        supports_ordering=False,
        supports_ntt=False,
        bcir_role="Certified real numerical enclosures, error bounds and fallbacks",
    ),
    "complex_ball": DomainSpec(
        domain_id="complex_ball",
        exactness_class="certified_enclosure",
        supports_exact_div=False,
        supports_ordering=False,
        supports_ntt=False,
        bcir_role="Certified complex spectral enclosures and phase-error bounds",
    ),
    "posit_quire": DomainSpec(
        domain_id="posit_quire",
        exactness_class="approximate",
        supports_exact_div=False,
        supports_ordering=True,
        supports_ntt=False,
        bcir_role="Experimental tapered precision with exact quire accumulation",
    ),
}


_VALID_EXACTNESS = frozenset({"exact", "certified_enclosure", "approximate"})
_VALID_ROUNDING = frozenset({"exact", "nearest_even", "toward_zero", "directed", "stochastic"})
_VALID_OVERFLOW = frozenset({"reject", "grow_arena", "modular_wrap", "saturate", "ieee_inf"})
_VALID_VERIFICATION = frozenset(
    {
        "exact_substitution",
        "crt_farey_and_substitution",
        "ideal_two_way_membership",
        "ball_enclosure",
        "residual_and_condition",
        "none",
    }
)


def _exact_fraction(value: int | Fraction, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise MpaError(f"{label} must be an exact int or Fraction (got {type(value).__name__})")
    return Fraction(value)


@dataclass(frozen=True)
class MpaNumericalContract:
    """Typed numerical contract governing an MPA operation (MPA-0)."""

    domain_id: str
    representation_id: str
    operation_id: str
    exactness_class: str
    precision_bits: int
    exponent_range: tuple[int, int]
    rounding_mode: str
    overflow_policy: str
    coefficient_modulus: int | None
    scale_descriptor: str
    error_bound: Fraction
    verification_method: str
    target_hardware: str
    memory_budget: int
    deterministic_execution: bool
    provenance_id: str

    def __post_init__(self) -> None:
        if self.domain_id not in DOMAIN_REGISTRY:
            raise MpaError(f"unknown domain_id: {self.domain_id!r}")
        if not isinstance(self.representation_id, str) or not self.representation_id.strip():
            raise MpaError("representation_id must be a non-empty string")
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise MpaError("operation_id must be a non-empty string")
        if self.exactness_class not in _VALID_EXACTNESS:
            raise MpaError(f"invalid exactness_class: {self.exactness_class!r}")
        domain = DOMAIN_REGISTRY[self.domain_id]
        if self.exactness_class == "exact" and domain.exactness_class != "exact":
            raise MpaError(
                f"domain {self.domain_id!r} ({domain.exactness_class}) cannot certify exactness"
            )
        if type(self.precision_bits) is not int or self.precision_bits < 0:
            raise MpaError("precision_bits must be a non-negative int")
        if (
            not isinstance(self.exponent_range, tuple)
            or len(self.exponent_range) != 2
            or type(self.exponent_range[0]) is not int
            or type(self.exponent_range[1]) is not int
            or self.exponent_range[0] > self.exponent_range[1]
        ):
            raise MpaError("exponent_range must be a sorted (min_exp, max_exp) integer pair")
        if self.rounding_mode not in _VALID_ROUNDING:
            raise MpaError(f"invalid rounding_mode: {self.rounding_mode!r}")
        if self.exactness_class == "exact" and self.rounding_mode != "exact":
            raise MpaError("exact contracts require rounding_mode='exact'")
        if self.overflow_policy not in _VALID_OVERFLOW:
            raise MpaError(f"invalid overflow_policy: {self.overflow_policy!r}")
        if self.coefficient_modulus is not None:
            if type(self.coefficient_modulus) is not int or self.coefficient_modulus < 2:
                raise MpaError("coefficient_modulus must be None or an int >= 2")
        if self.domain_id == "modular_prime_field" and self.coefficient_modulus is None:
            raise MpaError("modular_prime_field contracts require coefficient_modulus")
        err = _exact_fraction(self.error_bound, "error_bound")
        if err < 0:
            raise MpaError("error_bound must be non-negative")
        if self.exactness_class == "exact" and err != 0:
            raise MpaError("exact contracts require error_bound == 0")
        object.__setattr__(self, "error_bound", err)
        if self.verification_method not in _VALID_VERIFICATION:
            raise MpaError(f"invalid verification_method: {self.verification_method!r}")
        if type(self.memory_budget) is not int or self.memory_budget <= 0:
            raise MpaError("memory_budget must be a positive byte count")
        if type(self.deterministic_execution) is not bool:
            raise MpaError("deterministic_execution must be a bool")
        if not isinstance(self.provenance_id, str) or not self.provenance_id.strip():
            raise MpaError("provenance_id must be a non-empty string")

    def canonical_dict(self) -> dict[str, object]:
        return {
            "domain_id": self.domain_id,
            "representation_id": self.representation_id,
            "operation_id": self.operation_id,
            "exactness_class": self.exactness_class,
            "precision_bits": self.precision_bits,
            "exponent_range": list(self.exponent_range),
            "rounding_mode": self.rounding_mode,
            "overflow_policy": self.overflow_policy,
            "coefficient_modulus": self.coefficient_modulus,
            "scale_descriptor": self.scale_descriptor,
            "error_bound": f"{self.error_bound.numerator}/{self.error_bound.denominator}",
            "verification_method": self.verification_method,
            "target_hardware": self.target_hardware,
            "memory_budget": self.memory_budget,
            "deterministic_execution": self.deterministic_execution,
            "provenance_id": self.provenance_id,
        }

    def digest(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Certified Real & Complex Ball Arithmetic (Exact Rational Midpoint/Radius)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealBall:
    """Certified real enclosure [mid - rad, mid + rad] using exact rationals."""

    mid: Fraction
    rad: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        m = _exact_fraction(self.mid, "RealBall.mid")
        r = _exact_fraction(self.rad, "RealBall.rad")
        if r < 0:
            raise MpaError("RealBall radius must be non-negative")
        object.__setattr__(self, "mid", m)
        object.__setattr__(self, "rad", r)

    def __add__(self, other: RealBall) -> RealBall:
        return RealBall(self.mid + other.mid, self.rad + other.rad)

    def __sub__(self, other: RealBall) -> RealBall:
        return RealBall(self.mid - other.mid, self.rad + other.rad)

    def __mul__(self, other: RealBall) -> RealBall:
        mid = self.mid * other.mid
        rad = abs(self.mid) * other.rad + abs(other.mid) * self.rad + self.rad * other.rad
        return RealBall(mid, rad)

    def contains(self, value: int | Fraction) -> bool:
        v = _exact_fraction(value, "value")
        return abs(v - self.mid) <= self.rad


@dataclass(frozen=True)
class ComplexBall:
    """Certified rectangular complex ball Re in real_ball, Im in imag_ball."""

    re: RealBall
    im: RealBall

    def __add__(self, other: ComplexBall) -> ComplexBall:
        return ComplexBall(self.re + other.re, self.im + other.im)

    def __sub__(self, other: ComplexBall) -> ComplexBall:
        return ComplexBall(self.re - other.re, self.im - other.im)

    def __mul__(self, other: ComplexBall) -> ComplexBall:
        return ComplexBall(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )

    def max_radius(self) -> Fraction:
        return max(self.re.rad, self.im.rad)


# ---------------------------------------------------------------------------
# L2: MPA-1 Integer Multiplication & Finite-Field NTT
# ---------------------------------------------------------------------------


def ntt_crt_coefficient_bound(max_overlap_len: int, base_bits: int) -> int:
    """Elementary convolution coefficient bound: 0 <= c_k <= L * (B - 1)^2."""
    if max_overlap_len <= 0 or base_bits <= 0:
        raise MpaError("max_overlap_len and base_bits must be positive")
    base = 1 << base_bits
    return max_overlap_len * (base - 1) * (base - 1)


def ntt_forward_mod(values: Sequence[int], prime: int, prim_root: int) -> list[int]:
    """Iterative power-of-2 Number-Theoretic Transform over F_prime."""
    n = len(values)
    if n == 0 or (n & (n - 1)) != 0:
        raise MpaError("NTT length must be a positive power of 2")
    if prime < 2 or (prime - 1) % n != 0:
        raise MpaError(f"prime {prime} does not support length-{n} NTT")
    a = [int(v) % prime for v in values]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        wlen = pow(prim_root, (prime - 1) // length, prime)
        half = length >> 1
        for i in range(0, n, length):
            w = 1
            for k in range(half):
                u = a[i + k]
                v = (a[i + k + half] * w) % prime
                a[i + k] = (u + v) % prime
                a[i + k + half] = (u - v) % prime
                w = (w * wlen) % prime
        length <<= 1
    return a


def ntt_inverse_mod(values: Sequence[int], prime: int, prim_root: int) -> list[int]:
    """Inverse power-of-2 NTT over F_prime."""
    n = len(values)
    if n == 0 or (n & (n - 1)) != 0:
        raise MpaError("NTT length must be a positive power of 2")
    if prime < 2 or (prime - 1) % n != 0:
        raise MpaError(f"prime {prime} does not support length-{n} NTT")
    inv_root = pow(prim_root, prime - 2, prime)
    a = ntt_forward_mod(values, prime, inv_root)
    inv_n = pow(n, prime - 2, prime)
    return [(v * inv_n) % prime for v in a]


def ntt_convolve_mod(
    a: Sequence[int], b: Sequence[int], prime: int, prim_root: int = NTT_PRIM_ROOT
) -> list[int]:
    """Exact linear convolution of two sequences over F_prime via NTT."""
    if not a or not b:
        return []
    out_len = len(a) + len(b) - 1
    n = 1
    while n < out_len:
        n <<= 1
    fa = ntt_forward_mod(list(a) + [0] * (n - len(a)), prime, prim_root)
    fb = ntt_forward_mod(list(b) + [0] * (n - len(b)), prime, prim_root)
    fc = [(fa[i] * fb[i]) % prime for i in range(n)]
    return ntt_inverse_mod(fc, prime, prim_root)[:out_len]


def ntt_convolve_exact(a: Sequence[int], b: Sequence[int], *, cyclic: bool = False) -> list[int]:
    """Exact signed integer convolution using 3-prime 30-bit NTT + Garner CRT."""
    if not a or not b:
        return []
    if cyclic and len(a) != len(b):
        raise MpaError("cyclic convolution requires equal-length sequences")
    max_a = max(abs(int(x)) for x in a)
    max_b = max(abs(int(x)) for x in b)
    overlap = min(len(a), len(b))
    bound = overlap * max_a * max_b
    modulus_prod = NTT_P1 * NTT_P2 * NTT_P3
    if 2 * bound >= modulus_prod:
        raise MpaError(
            f"convolution coefficient bound {bound} exceeds 3-prime CRT half-range {modulus_prod // 2}"
        )

    c1 = ntt_convolve_mod(a, b, NTT_P1, NTT_PRIM_ROOT)
    c2 = ntt_convolve_mod(a, b, NTT_P2, NTT_PRIM_ROOT)
    c3 = ntt_convolve_mod(a, b, NTT_P3, NTT_PRIM_ROOT)

    inv_p1_p2 = pow(NTT_P1, NTT_P2 - 2, NTT_P2)
    p1p2 = NTT_P1 * NTT_P2
    inv_p1p2_p3 = pow(p1p2 % NTT_P3, NTT_P3 - 2, NTT_P3)
    half_mod = modulus_prod // 2

    linear: list[int] = []
    for r1, r2, r3 in zip(c1, c2, c3):
        t1 = ((r2 - r1) * inv_p1_p2) % NTT_P2
        x12 = r1 + NTT_P1 * t1
        t2 = ((r3 - (x12 % NTT_P3)) * inv_p1p2_p3) % NTT_P3
        val = x12 + p1p2 * t2
        if val > half_mod:
            val -= modulus_prod
        linear.append(val)

    if not cyclic:
        return linear
    n = len(a)
    out = [0] * n
    for idx, val in enumerate(linear):
        out[idx % n] += val
    return out


def select_multiplication_algorithm(
    bit_width: int,
    *,
    karatsuba_bits: int = 1024,
    toom3_bits: int = 4096,
    ntt_bits: int = 16384,
) -> str:
    """Hardware-calibrated multiplication crossover policy (MPA-1)."""
    if bit_width <= 0:
        raise MpaError("bit_width must be positive")
    if bit_width < karatsuba_bits:
        return "schoolbook"
    if bit_width < toom3_bits:
        return "karatsuba"
    if bit_width < ntt_bits:
        return "toom3"
    return "ntt_crt"


# ---------------------------------------------------------------------------
# L2: MPA-2 Chinese Remainder Theorem & Farey Rational Reconstruction
# ---------------------------------------------------------------------------


def crt_reconstruct(residues: Sequence[int], moduli: Sequence[int]) -> tuple[int, int]:
    """Combine modular residues (r_i mod m_i) into (R mod M) for pairwise-coprime moduli."""
    if not residues or len(residues) != len(moduli):
        raise MpaError("residues and moduli must be non-empty sequences of equal length")
    r_acc = int(residues[0]) % int(moduli[0])
    m_acc = int(moduli[0])
    if m_acc < 2:
        raise MpaError("each modulus must be >= 2")
    for r_i, m_i in zip(residues[1:], moduli[1:]):
        m_i = int(m_i)
        if m_i < 2:
            raise MpaError("each modulus must be >= 2")
        if math.gcd(m_acc, m_i) != 1:
            raise MpaError(f"moduli {m_acc} and {m_i} are not coprime")
        r_i = int(r_i) % m_i
        inv = pow(m_acc % m_i, -1, m_i)
        k = ((r_i - r_acc) * inv) % m_i
        r_acc += k * m_acc
        m_acc *= m_i
    return r_acc, m_acc


def farey_rational_reconstruct(
    r: int,
    modulus: int,
    *,
    num_bound: int | None = None,
    den_bound: int | None = None,
) -> tuple[int, int]:
    """Wang / Farey rational reconstruction via extended Euclidean algorithm.

    Recovers the unique reduced fraction ``p / q`` with ``|p| <= N``, ``1 <= q <= D``,
    ``2 * N * D < modulus``, ``gcd(|p|, q) == 1``, and ``p ≡ r * q (mod modulus)``.
    """
    if modulus < 2:
        raise MpaError("modulus must be >= 2")
    r_mod = int(r) % modulus
    if num_bound is None or den_bound is None:
        # Balanced default bound: floor(sqrt((M - 1) / 2)) satisfies 2*N*D < M
        b = math.isqrt((modulus - 1) // 2)
        if b < 1:
            raise ReconstructionBoundError("modulus too small for balanced Farey bound")
        n_bnd = b if num_bound is None else int(num_bound)
        d_bnd = b if den_bound is None else int(den_bound)
    else:
        n_bnd = int(num_bound)
        d_bnd = int(den_bound)
    if n_bnd < 0 or d_bnd < 1 or 2 * n_bnd * d_bnd >= modulus:
        raise ReconstructionBoundError(
            f"invalid Farey bounds N={n_bnd}, D={d_bnd} for modulus M={modulus} (need 2*N*D < M)"
        )
    if r_mod == 0:
        return (0, 1)

    r0, r1 = modulus, r_mod
    t0, t1 = 0, 1
    while r1 > n_bnd:
        q_step = r0 // r1
        r0, r1 = r1, r0 - q_step * r1
        t0, t1 = t1, t0 - q_step * t1

    p, q = r1, t1
    if q < 0:
        p, q = -p, -q
    if q == 0 or q > d_bnd or abs(p) > n_bnd or math.gcd(abs(p), q) != 1:
        raise ReconstructionBoundError("no reduced rational within Farey bounds")
    if (r_mod * q - p) % modulus != 0:
        raise ReconstructionBoundError("reconstructed fraction failed modular congruence")
    return (p, q)


# ---------------------------------------------------------------------------
# L4: MPA-3 Exact Linear Algebra (Mod-LU, Bareiss, Multi-Prime CRT, Dixon)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearSolveResult:
    """Verified exact rational solution of A * x = b with execution telemetry."""

    x: tuple[Fraction, ...]
    algorithm: str
    primes_used: int
    unlucky_primes_skipped: int
    steps_used: int
    verified: bool
    scratch_resets: int


def _validate_linear_system(A: Sequence[Sequence[int]], b: Sequence[int]) -> int:
    n = len(A)
    if n == 0 or len(b) != n:
        raise MpaError("linear system A must be non-empty n x n matching len(b)")
    for row in A:
        if len(row) != n:
            raise MpaError("matrix A must be square")
    return n


def verify_rational_solution(
    A: Sequence[Sequence[int]], b: Sequence[int], x: Sequence[Fraction]
) -> bool:
    """Exact verification that A * x == b over Q (never floating-point)."""
    n = _validate_linear_system(A, b)
    if len(x) != n:
        return False
    for i in range(n):
        acc = Fraction(0)
        for j in range(n):
            acc += Fraction(int(A[i][j])) * Fraction(x[j])
        if acc != Fraction(int(b[i])):
            return False
    return True


def mod_lu_solve(A: Sequence[Sequence[int]], b: Sequence[int], prime: int) -> tuple[list[int], int]:
    """Exact Gaussian elimination over F_prime returning (x_mod, det_mod)."""
    n = _validate_linear_system(A, b)
    if prime < 2:
        raise MpaError("prime must be >= 2")
    M = [[int(A[i][j]) % prime for j in range(n)] + [int(b[i]) % prime] for i in range(n)]
    det = 1
    for col in range(n):
        piv = -1
        for row in range(col, n):
            if M[row][col] != 0:
                piv = row
                break
        if piv < 0:
            raise ModularSingularError(f"matrix is singular modulo {prime}")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            det = (prime - det) % prime
        pv = M[col][col]
        det = (det * pv) % prime
        inv_pv = pow(pv, -1, prime)
        for row in range(col + 1, n):
            factor = (M[row][col] * inv_pv) % prime
            if factor == 0:
                continue
            M[row][col] = 0
            for j in range(col + 1, n + 1):
                M[row][j] = (M[row][j] - factor * M[col][j]) % prime
    x = [0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n]
        for j in range(i + 1, n):
            s = (s - M[i][j] * x[j]) % prime
        x[i] = (s * pow(M[i][i], -1, prime)) % prime
    return x, det


def bareiss_solve_exact(A: Sequence[Sequence[int]], b: Sequence[int]) -> LinearSolveResult:
    """Fraction-free Bareiss elimination with exact integer divisions and verification."""
    n = _validate_linear_system(A, b)
    M = [[int(A[i][j]) for j in range(n)] + [int(b[i])] for i in range(n)]
    prev_piv = 1
    for k in range(n - 1):
        piv = -1
        for r in range(k, n):
            if M[r][k] != 0:
                piv = r
                break
        if piv < 0:
            raise ModularSingularError("matrix is singular in Bareiss elimination")
        if piv != k:
            M[k], M[piv] = M[piv], M[k]
        p_k = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n + 1):
                num = p_k * M[i][j] - M[i][k] * M[k][j]
                q, rem = divmod(num, prev_piv)
                if rem != 0:
                    raise VerificationFailedError("Bareiss division was not exact")
                M[i][j] = q
            M[i][k] = 0
        prev_piv = p_k

    det = M[n - 1][n - 1]
    if det == 0:
        raise ModularSingularError("matrix is singular (zero final Bareiss pivot)")

    # Exact Cramer-scaled back-substitution: y_i = det * x_i (all integers)
    y = [0] * n
    for i in range(n - 1, -1, -1):
        rhs = det * M[i][n]
        for j in range(i + 1, n):
            rhs -= M[i][j] * y[j]
        q, rem = divmod(rhs, M[i][i])
        if rem != 0:
            raise VerificationFailedError("Bareiss back-substitution was not exact")
        y[i] = q

    sol = tuple(Fraction(y[i], det) for i in range(n))
    if not verify_rational_solution(A, b, sol):
        raise VerificationFailedError("Bareiss solution failed exact A*x == b check")
    return LinearSolveResult(
        x=sol,
        algorithm="bareiss_fraction_free",
        primes_used=0,
        unlucky_primes_skipped=0,
        steps_used=n,
        verified=True,
        scratch_resets=0,
    )


def multimodular_solve_exact(
    A: Sequence[Sequence[int]],
    b: Sequence[int],
    primes: Sequence[int] = DEFAULT_MODULAR_PRIMES,
) -> LinearSolveResult:
    """Multi-prime modular LU + incremental CRT + Farey + exact A*x == b verification."""
    n = _validate_linear_system(A, b)
    if not primes:
        raise MpaError("primes sequence must be non-empty")

    R = [0] * n
    M = 1
    used = 0
    unlucky = 0
    resets = 0

    for idx, p in enumerate(primes):
        resets += 1
        try:
            x_mod, _ = mod_lu_solve(A, b, p)
        except ModularSingularError:
            unlucky += 1
            continue

        if used == 0:
            R = list(x_mod)
            M = p
        else:
            if math.gcd(M, p) != 1:
                unlucky += 1
                continue
            inv_m = pow(M % p, -1, p)
            for i in range(n):
                k = ((x_mod[i] - R[i]) * inv_m) % p
                R[i] += k * M
            M *= p
        used += 1

        if used <= 4 or used % 2 == 0 or idx + 1 == len(primes):
            try:
                cand = tuple(Fraction(*farey_rational_reconstruct(R[i], M)) for i in range(n))
            except ReconstructionBoundError:
                continue
            if verify_rational_solution(A, b, cand):
                return LinearSolveResult(
                    x=cand,
                    algorithm="multimodular_lu_crt",
                    primes_used=used,
                    unlucky_primes_skipped=unlucky,
                    steps_used=used,
                    verified=True,
                    scratch_resets=resets,
                )

    if used == 0:
        raise ModularSingularError("matrix is singular modulo every supplied prime")
    raise ReconstructionBoundError(
        f"exhausted {len(primes)} primes (used={used}, unlucky={unlucky}) without exact verification"
    )


def dixon_padic_solve_exact(
    A: Sequence[Sequence[int]],
    b: Sequence[int],
    *,
    prime: int = DEFAULT_MODULAR_PRIMES[0],
    max_steps: int = 64,
) -> LinearSolveResult:
    """Dixon p-adic lifting exact solver with Farey reconstruction and exact A*x == b check."""
    n = _validate_linear_system(A, b)
    # Invert A mod prime via Gauss-Jordan
    aug = [
        [int(A[i][j]) % prime for j in range(n)] + [1 if i == j else 0 for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv < 0:
            raise ModularSingularError(f"matrix singular modulo Dixon prime {prime}")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv_pv = pow(aug[col][col], -1, prime)
        aug[col] = [(v * inv_pv) % prime for v in aug[col]]
        for r in range(n):
            if r == col or aug[r][col] == 0:
                continue
            f = aug[r][col]
            aug[r] = [(aug[r][c] - f * aug[col][c]) % prime for c in range(2 * n)]
    A_inv = [row[n:] for row in aug]

    res = [int(v) for v in b]
    acc = [0] * n
    p_pow = 1
    for step in range(1, max_steps + 1):
        r_mod = [v % prime for v in res]
        d_k = [sum(A_inv[i][j] * r_mod[j] for j in range(n)) % prime for i in range(n)]
        for i in range(n):
            acc[i] += d_k[i] * p_pow
        for i in range(n):
            ad = sum(int(A[i][j]) * d_k[j] for j in range(n))
            diff = res[i] - ad
            q, rem = divmod(diff, prime)
            if rem != 0:
                raise VerificationFailedError("Dixon residual update not divisible by prime")
            res[i] = q
        p_pow *= prime
        if step <= 4 or step % 2 == 0 or step == max_steps:
            try:
                cand = tuple(Fraction(*farey_rational_reconstruct(acc[i], p_pow)) for i in range(n))
            except ReconstructionBoundError:
                continue
            if verify_rational_solution(A, b, cand):
                return LinearSolveResult(
                    x=cand,
                    algorithm="dixon_padic",
                    primes_used=1,
                    unlucky_primes_skipped=0,
                    steps_used=step,
                    verified=True,
                    scratch_resets=1,
                )
    raise ReconstructionBoundError(
        f"Dixon p-adic lifting did not converge within {max_steps} steps"
    )


@dataclass(frozen=True)
class LinearSolvePlan:
    """Hardware- and memory-aware solver selection plan derived from a contract."""

    selected_algorithm: str
    candidate_order: tuple[str, ...]
    estimated_peak_bytes: int
    fits_memory_budget: bool
    requires_ham_streaming: bool
    rationale: str


def plan_exact_linear_solve(
    n: int,
    max_entry_bits: int,
    memory_budget_bytes: int,
    *,
    density: float = 1.0,
    bareiss_crossover_n: int = 16,
) -> LinearSolvePlan:
    """Select exact rational solver using Hadamard bit-bound and memory budget (MPA-3/MPA-6)."""
    if n <= 0 or max_entry_bits <= 0 or memory_budget_bytes <= 0:
        raise MpaError("n, max_entry_bits, and memory_budget_bytes must be positive")
    # Hadamard determinant bit bound: log2(|det(A)|) <= n * (max_entry_bits + 0.5*log2(n))
    det_bits = int(math.ceil(n * (max_entry_bits + 0.5 * math.log2(max(n, 2)))))
    bareiss_peak = n * (n + 1) * max(8, (det_bits // 8) + 8)
    # Sequential single-arena multimodular reuses one n*n uint32 matrix + CRT accumulators
    primes_needed = max(2, int(math.ceil((2.0 * det_bits + 2.0) / 29.5)))
    mod_matrix_bytes = n * (n + 1) * 4
    crt_accum_bytes = (n + 2) * primes_needed * 4
    multimod_seq_peak = mod_matrix_bytes + crt_accum_bytes
    dixon_peak = n * n * 4 + (n + 2) * primes_needed * 4

    if n <= bareiss_crossover_n and bareiss_peak <= memory_budget_bytes and density >= 0.4:
        return LinearSolvePlan(
            selected_algorithm="bareiss_fraction_free",
            candidate_order=("bareiss_fraction_free", "multimodular_lu_crt", "dixon_padic"),
            estimated_peak_bytes=bareiss_peak,
            fits_memory_budget=True,
            requires_ham_streaming=False,
            rationale=f"n={n} <= crossover {bareiss_crossover_n} and Bareiss peak {bareiss_peak}B fits budget",
        )
    if dixon_peak <= memory_budget_bytes and n >= 24:
        return LinearSolvePlan(
            selected_algorithm="dixon_padic",
            candidate_order=("dixon_padic", "multimodular_lu_crt", "bareiss_fraction_free"),
            estimated_peak_bytes=dixon_peak,
            fits_memory_budget=True,
            requires_ham_streaming=False,
            rationale=f"n={n} favors O(n^3) single-inversion Dixon lifting ({primes_needed} p-adic steps)",
        )
    if multimod_seq_peak <= memory_budget_bytes:
        return LinearSolvePlan(
            selected_algorithm="multimodular_lu_crt",
            candidate_order=("multimodular_lu_crt", "dixon_padic", "bareiss_fraction_free"),
            estimated_peak_bytes=multimod_seq_peak,
            fits_memory_budget=True,
            requires_ham_streaming=False,
            rationale=(
                f"sequential arena-reused multimodular ({multimod_seq_peak}B peak across "
                f"~{primes_needed} primes) fits budget {memory_budget_bytes}B"
            ),
        )
    return LinearSolvePlan(
        selected_algorithm="ham_streamed_multimodular",
        candidate_order=("ham_streamed_multimodular", "multimodular_lu_crt", "dixon_padic"),
        estimated_peak_bytes=min(multimod_seq_peak, memory_budget_bytes),
        fits_memory_budget=False,
        requires_ham_streaming=True,
        rationale=(
            f"in-core peak {multimod_seq_peak}B exceeds budget {memory_budget_bytes}B; "
            "stage inactive prime matrices and CRT checkpoints through HAM"
        ),
    )


# ---------------------------------------------------------------------------
# L4: MPA-4 Cyclotomic Polynomials & Exact Arithmetic in Q(zeta_n)
# ---------------------------------------------------------------------------


def euler_totient(n: int) -> int:
    """Exact Euler totient phi(n) = deg(Phi_n(x))."""
    if n <= 0:
        raise MpaError("n must be positive")
    result = n
    m = n
    p = 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            result -= result // p
        p += 1
    if m > 1:
        result -= result // m
    return result


def _int_poly_divexact(num: list[int], den: list[int]) -> list[int]:
    a = list(num)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    b = list(den)
    while len(b) > 1 and b[-1] == 0:
        b.pop()
    if b[-1] != 1:
        raise MpaError("divisor must be monic")
    deg_a = len(a) - 1
    deg_b = len(b) - 1
    if deg_a < deg_b:
        return [0]
    q = [0] * (deg_a - deg_b + 1)
    for k in range(deg_a - deg_b, -1, -1):
        c = a[k + deg_b]
        q[k] = c
        if c != 0:
            for j in range(deg_b + 1):
                a[k + j] -= c * b[j]
    if any(v != 0 for v in a):
        raise MpaError("exact polynomial division left non-zero remainder")
    return q


def cyclotomic_polynomial(n: int) -> tuple[int, ...]:
    """Return monic coefficients (low-to-high degree) of the n-th cyclotomic polynomial Phi_n(x)."""
    if n <= 0:
        raise MpaError("n must be positive")
    cache: dict[int, list[int]] = {}
    divisors = sorted(d for d in range(1, n + 1) if n % d == 0)
    for d in divisors:
        poly = [0] * (d + 1)
        poly[0] = -1
        poly[d] = 1
        for k in divisors:
            if k < d and d % k == 0:
                poly = _int_poly_divexact(poly, cache[k])
        cache[d] = poly
    return tuple(cache[n])


class CyclotomicElement:
    """Exact element of Q(zeta_n) = Q[x] / (Phi_n(x))."""

    __slots__ = ("n", "phi", "deg", "coeffs")

    def __init__(self, n: int, coeffs: Sequence[int | Fraction]) -> None:
        self.n = int(n)
        self.phi = cyclotomic_polynomial(self.n)
        self.deg = len(self.phi) - 1
        raw = [_exact_fraction(c, "cyclotomic coeff") for c in coeffs]
        self.coeffs: tuple[Fraction, ...] = self._reduce(raw)

    def _reduce(self, poly: list[Fraction]) -> tuple[Fraction, ...]:
        a = list(poly)
        d = self.deg
        while len(a) > d:
            lead = a.pop()
            if lead != 0:
                shift = len(a) - d
                for j in range(d):
                    a[shift + j] -= lead * self.phi[j]
        while len(a) < d:
            a.append(Fraction(0))
        return tuple(a)

    @classmethod
    def zeta(cls, n: int, power: int = 1) -> CyclotomicElement:
        k = power % n
        coeffs = [0] * (k + 1)
        coeffs[k] = 1
        return cls(n, coeffs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CyclotomicElement):
            return False
        return self.n == other.n and self.coeffs == other.coeffs

    def __add__(self, other: CyclotomicElement) -> CyclotomicElement:
        if self.n != other.n:
            raise MpaError("cannot add cyclotomic elements from different fields")
        return CyclotomicElement(
            self.n, [self.coeffs[i] + other.coeffs[i] for i in range(self.deg)]
        )

    def __sub__(self, other: CyclotomicElement) -> CyclotomicElement:
        if self.n != other.n:
            raise MpaError("cannot subtract cyclotomic elements from different fields")
        return CyclotomicElement(
            self.n, [self.coeffs[i] - other.coeffs[i] for i in range(self.deg)]
        )

    def __mul__(self, other: CyclotomicElement) -> CyclotomicElement:
        if self.n != other.n:
            raise MpaError("cannot multiply cyclotomic elements from different fields")
        prod = [Fraction(0)] * (2 * self.deg - 1)
        for i, ci in enumerate(self.coeffs):
            if ci == 0:
                continue
            for j, cj in enumerate(other.coeffs):
                if cj != 0:
                    prod[i + j] += ci * cj
        return CyclotomicElement(self.n, prod)

    def __pow__(self, exp: int) -> CyclotomicElement:
        if exp < 0:
            raise MpaError("negative exponent not supported in CyclotomicElement.__pow__")
        acc = CyclotomicElement(self.n, [1])
        base = self
        e = exp
        while e > 0:
            if e & 1:
                acc = acc * base
            base = base * base
            e >>= 1
        return acc


def verify_roots_of_unity_orthogonality(n: int) -> bool:
    """Verify exact orthogonality sum_{k=0}^{n-1} zeta_n^{k*(j-l)} == n*delta_{j,l} in Q(zeta_n)."""
    zero = CyclotomicElement(n, [0])
    n_elem = CyclotomicElement(n, [n])
    for diff in range(n):
        acc = zero
        for k in range(n):
            acc = acc + CyclotomicElement.zeta(n, k * diff)
        expected = n_elem if diff == 0 else zero
        if acc != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# L4: MPA-3/MPA-5/MPA-8 Sparse Polynomials, Buchberger, Modular F4/F5 & Rewrites
# ---------------------------------------------------------------------------

Monomial = tuple[int, ...]


def grevlex_key(m: Monomial) -> tuple[int, tuple[int, ...]]:
    """Graded reverse lexicographic (grevlex) monomial ordering key."""
    return (sum(m), tuple(-e for e in reversed(m)))


def _mon_mul(a: Monomial, b: Monomial, max_degree: int = 256) -> Monomial:
    out = tuple(x + y for x, y in zip(a, b))
    if sum(out) > max_degree:
        raise MpaError(f"monomial degree {sum(out)} exceeds max_degree={max_degree}")
    return out


def _mon_divides(a: Monomial, b: Monomial) -> bool:
    return all(x <= y for x, y in zip(a, b))


def _mon_div(a: Monomial, b: Monomial) -> Monomial:
    return tuple(x - y for x, y in zip(a, b))


def _mon_lcm(a: Monomial, b: Monomial) -> Monomial:
    return tuple(max(x, y) for x, y in zip(a, b))


def _mon_coprime(a: Monomial, b: Monomial) -> bool:
    return all(x == 0 or y == 0 for x, y in zip(a, b))


class Poly:
    """Sparse multivariate polynomial over Q (mod_p=None) or F_p (mod_p=prime)."""

    __slots__ = ("nvars", "mod_p", "terms")

    def __init__(
        self,
        nvars: int,
        terms: Mapping[Monomial, int | Fraction],
        *,
        mod_p: int | None = None,
    ) -> None:
        self.nvars = int(nvars)
        self.mod_p = mod_p
        cleaned: dict[Monomial, int | Fraction] = {}
        for mon, coeff in terms.items():
            if len(mon) != self.nvars or any(e < 0 for e in mon):
                raise MpaError(f"invalid monomial exponent tuple {mon} for nvars={nvars}")
            if mod_p is not None:
                c = int(coeff) % mod_p
                if c != 0:
                    cleaned[mon] = c
            else:
                c_f = _exact_fraction(coeff, "poly coeff")
                if c_f != 0:
                    cleaned[mon] = c_f
        self.terms = cleaned

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def lm(self) -> Monomial:
        if not self.terms:
            raise MpaError("zero polynomial has no leading monomial")
        return max(self.terms.keys(), key=grevlex_key)

    def lc(self) -> int | Fraction:
        return self.terms[self.lm()]

    def monic(self) -> Poly:
        if self.is_zero():
            return self
        c = self.lc()
        if self.mod_p is not None:
            inv = pow(int(c), -1, self.mod_p)
            return Poly(
                self.nvars,
                {m: (int(v) * inv) % self.mod_p for m, v in self.terms.items()},
                mod_p=self.mod_p,
            )
        return Poly(self.nvars, {m: Fraction(v) / Fraction(c) for m, v in self.terms.items()})

    def mod(self, prime: int) -> Poly:
        if self.mod_p is not None:
            raise MpaError("polynomial is already modular")
        out: dict[Monomial, int] = {}
        for m, v in self.terms.items():
            f = Fraction(v)
            if f.denominator % prime == 0:
                raise ModularSingularError(f"prime {prime} divides polynomial denominator")
            out[m] = (f.numerator * pow(f.denominator, -1, prime)) % prime
        return Poly(self.nvars, out, mod_p=prime)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Poly):
            return False
        return self.nvars == other.nvars and self.mod_p == other.mod_p and self.terms == other.terms

    def __add__(self, other: Poly) -> Poly:
        if self.nvars != other.nvars or self.mod_p != other.mod_p:
            raise MpaError("polynomial ring mismatch")
        merged: dict[Monomial, int | Fraction] = dict(self.terms)
        for m, c in other.terms.items():
            if m in merged:
                merged[m] = merged[m] + c
            else:
                merged[m] = c
        return Poly(self.nvars, merged, mod_p=self.mod_p)

    def __sub__(self, other: Poly) -> Poly:
        if self.nvars != other.nvars or self.mod_p != other.mod_p:
            raise MpaError("polynomial ring mismatch")
        merged: dict[Monomial, int | Fraction] = dict(self.terms)
        for m, c in other.terms.items():
            if m in merged:
                merged[m] = merged[m] - c
            else:
                merged[m] = -c
        return Poly(self.nvars, merged, mod_p=self.mod_p)

    def scale_mon(self, mon: Monomial, coeff: int | Fraction) -> Poly:
        if coeff == 0 or self.is_zero():
            return Poly(self.nvars, {}, mod_p=self.mod_p)
        return Poly(
            self.nvars,
            {_mon_mul(m, mon): v * coeff for m, v in self.terms.items()},
            mod_p=self.mod_p,
        )

    def __mul__(self, other: Poly) -> Poly:
        if self.nvars != other.nvars or self.mod_p != other.mod_p:
            raise MpaError("polynomial ring mismatch")
        out: dict[Monomial, int | Fraction] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                m = _mon_mul(m1, m2)
                out[m] = out.get(m, 0) + c1 * c2
        return Poly(self.nvars, out, mod_p=self.mod_p)


def poly_s_polynomial(f: Poly, g: Poly) -> Poly:
    """Compute the S-polynomial S(f, g)."""
    lm_f, lm_g = f.lm(), g.lm()
    lcm = _mon_lcm(lm_f, lm_g)
    mf = _mon_div(lcm, lm_f)
    mg = _mon_div(lcm, lm_g)
    if f.mod_p is not None:
        inv_f = pow(int(f.lc()), -1, f.mod_p)
        inv_g = pow(int(g.lc()), -1, f.mod_p)
        return f.scale_mon(mf, inv_f) - g.scale_mon(mg, inv_g)
    return f.scale_mon(mf, Fraction(1, Fraction(f.lc()))) - g.scale_mon(
        mg, Fraction(1, Fraction(g.lc()))
    )


def poly_reduce(f: Poly, basis: Sequence[Poly]) -> Poly:
    """Multivariate polynomial normal-form reduction modulo a basis under grevlex."""
    rem_terms: dict[Monomial, int | Fraction] = {}
    p = f
    non_zero = [g for g in basis if not g.is_zero()]
    while not p.is_zero():
        lm_p = p.lm()
        lc_p = p.lc()
        reduced = False
        for g in non_zero:
            lm_g = g.lm()
            if _mon_divides(lm_g, lm_p):
                q_mon = _mon_div(lm_p, lm_g)
                if p.mod_p is not None:
                    q_coeff: int | Fraction = (int(lc_p) * pow(int(g.lc()), -1, p.mod_p)) % p.mod_p
                else:
                    q_coeff = Fraction(lc_p) / Fraction(g.lc())
                p = p - g.scale_mon(q_mon, q_coeff)
                reduced = True
                break
        if not reduced:
            rem_terms[lm_p] = lc_p
            p = Poly(p.nvars, {m: c for m, c in p.terms.items() if m != lm_p}, mod_p=p.mod_p)
    return Poly(f.nvars, rem_terms, mod_p=f.mod_p)


def _autoreduce_basis(basis: Sequence[Poly]) -> list[Poly]:
    """Compute the canonical reduced monic Gröbner basis."""
    minimal: list[Poly] = []
    ordered = sorted(
        (g.monic() for g in basis if not g.is_zero()), key=lambda p: grevlex_key(p.lm())
    )
    for g in ordered:
        lm_g = g.lm()
        if any(_mon_divides(h.lm(), lm_g) for h in minimal):
            continue
        minimal.append(g)
    reduced: list[Poly] = []
    for i, g in enumerate(minimal):
        others = [minimal[j] for j in range(len(minimal)) if j != i]
        r = poly_reduce(g, others).monic()
        if not r.is_zero():
            reduced.append(r)
    reduced.sort(key=lambda p: grevlex_key(p.lm()))
    return reduced


@dataclass(frozen=True)
class GroebnerResult:
    """Verified Gröbner basis result with algebraic and matrix statistics."""

    basis: tuple[Poly, ...]
    algorithm: str
    spairs_processed: int
    zero_reductions: int
    avoided_reductions: int
    max_matrix_rows: int
    max_matrix_cols: int
    mean_matrix_density: float
    primes_used: int
    verified_ideal_equivalence: bool


def _poly_reduce_with_quotients(f: Poly, basis: Sequence[Poly]) -> tuple[Poly, list[Poly]]:
    """Multivariate reduction returning (remainder, quotients) such that f == sum(q_i * b_i) + rem."""
    rem_terms: dict[Monomial, int | Fraction] = {}
    p = f
    quots = [Poly(f.nvars, {}, mod_p=f.mod_p) for _ in basis]
    while not p.is_zero():
        lm_p = p.lm()
        lc_p = p.lc()
        reduced = False
        for idx, g in enumerate(basis):
            if g.is_zero():
                continue
            lm_g = g.lm()
            if _mon_divides(lm_g, lm_p):
                q_mon = _mon_div(lm_p, lm_g)
                if p.mod_p is not None:
                    q_coeff: int | Fraction = (int(lc_p) * pow(int(g.lc()), -1, p.mod_p)) % p.mod_p
                else:
                    q_coeff = Fraction(lc_p) / Fraction(g.lc())
                p = p - g.scale_mon(q_mon, q_coeff)
                quots[idx] = quots[idx] + Poly(f.nvars, {q_mon: q_coeff}, mod_p=f.mod_p)
                reduced = True
                break
        if not reduced:
            rem_terms[lm_p] = lc_p
            p = Poly(p.nvars, {m: c for m, c in p.terms.items() if m != lm_p}, mod_p=p.mod_p)
    return Poly(f.nvars, rem_terms, mod_p=f.mod_p), quots


def verify_ideal_cofactors(
    generators: Sequence[Poly],
    basis: Sequence[Poly],
    cofactors: Sequence[Sequence[Poly]],
) -> bool:
    """Verify reverse ideal containment <basis> subset <generators> via exact cofactor identities.

    Checks ``sum_i cofactors[r][i] * generators[i] == basis[r]`` for every basis element ``r``.
    """
    if len(cofactors) != len(basis):
        return False
    if not basis:
        return True
    nvars = basis[0].nvars
    mod_p = basis[0].mod_p
    for h, row_cofs in zip(basis, cofactors):
        if len(row_cofs) != len(generators):
            return False
        acc = Poly(nvars, {}, mod_p=mod_p)
        for c, g in zip(row_cofs, generators):
            if not c.is_zero() and not g.is_zero():
                acc = acc + c * g
        if acc != h:
            return False
    return True


def verify_groebner_ideal_equivalence(
    generators: Sequence[Poly],
    basis: Sequence[Poly],
    *,
    cofactors: Sequence[Sequence[Poly]] | None = None,
    _reverse_by_construction: bool = False,
) -> bool:
    """Verify two-way ideal equivalence (<generators> == <basis>) and Buchberger S-poly criterion.

    Checks:
      1. Forward containment: every original generator reduces to 0 modulo ``basis`` (I subset <basis>).
      2. Gröbner criterion: every S-polynomial S(h_i, h_j) of ``basis`` reduces to 0 modulo ``basis``.
      3. Reverse containment (<basis> subset I): verified either via exact generator ``cofactors``
         (``sum_i cofactors[r][i] * generators[i] == basis[r]``), by exact in-ring construction
         (internal exact solvers over Q/F_p), or by reducing every candidate element against an
         exact Gröbner basis of ``generators`` when called standalone.
    """
    nz_gens = [g for g in generators if not g.is_zero()]
    if not nz_gens:
        return len(basis) == 0
    if not basis:
        return False
    for g in nz_gens:
        if not poly_reduce(g, basis).is_zero():
            return False
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            if _mon_coprime(basis[i].lm(), basis[j].lm()):
                continue
            sp = poly_s_polynomial(basis[i], basis[j])
            if not poly_reduce(sp, basis).is_zero():
                return False
    if cofactors is not None:
        return verify_ideal_cofactors(generators, basis, cofactors)
    if _reverse_by_construction:
        return True
    ref_basis = buchberger_groebner_basis(nz_gens).basis
    return all(poly_reduce(h, ref_basis).is_zero() for h in basis)


def _buchberger_chain_criterion(
    i: int, j: int, basis: Sequence[Poly], done: set[tuple[int, int]]
) -> bool:
    lcm_ij = _mon_lcm(basis[i].lm(), basis[j].lm())
    for k in range(len(basis)):
        if k == i or k == j:
            continue
        if not _mon_divides(basis[k].lm(), lcm_ij):
            continue
        p1 = (min(i, k), max(i, k))
        p2 = (min(j, k), max(j, k))
        if p1 in done and p2 in done:
            return True
    return False


def buchberger_groebner_basis(generators: Sequence[Poly]) -> GroebnerResult:
    """Conventional Buchberger algorithm with Buchberger's first & second criteria."""
    basis = [g.monic() for g in generators if not g.is_zero()]
    if not basis:
        return GroebnerResult((), "buchberger", 0, 0, 0, 0, 0, 0.0, 0, True)
    pairs: list[tuple[int, int]] = [
        (i, j) for i in range(len(basis)) for j in range(i + 1, len(basis))
    ]
    done: set[tuple[int, int]] = set()
    spairs = 0
    zeros = 0
    avoided = 0

    while pairs:
        # Sugar / normal selection: lowest lcm degree first
        pairs.sort(key=lambda ij: grevlex_key(_mon_lcm(basis[ij[0]].lm(), basis[ij[1]].lm())))
        i, j = pairs.pop(0)
        done.add((i, j))
        if _mon_coprime(basis[i].lm(), basis[j].lm()) or _buchberger_chain_criterion(
            i, j, basis, done
        ):
            avoided += 1
            continue
        spairs += 1
        sp = poly_s_polynomial(basis[i], basis[j])
        rem = poly_reduce(sp, basis)
        if rem.is_zero():
            zeros += 1
        else:
            new_idx = len(basis)
            basis.append(rem.monic())
            for k in range(new_idx):
                pairs.append((k, new_idx))

    reduced = tuple(_autoreduce_basis(basis))
    ok = verify_groebner_ideal_equivalence(generators, reduced, _reverse_by_construction=True)
    return GroebnerResult(
        basis=reduced,
        algorithm="buchberger",
        spairs_processed=spairs,
        zero_reductions=zeros,
        avoided_reductions=avoided,
        max_matrix_rows=0,
        max_matrix_cols=0,
        mean_matrix_density=0.0,
        primes_used=1 if basis[0].mod_p is not None else 0,
        verified_ideal_equivalence=ok,
    )


def _rref_macaulay(
    rows: list[list[int | Fraction]], mod_p: int | None
) -> list[list[int | Fraction]]:
    """Reduced row echelon form for F4 Macaulay matrices over Q or F_p."""
    if not rows:
        return []
    m = len(rows)
    n = len(rows[0])
    A = [list(r) for r in rows]
    piv_row = 0
    for col in range(n):
        if piv_row >= m:
            break
        piv = -1
        for r in range(piv_row, m):
            if A[r][col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != piv_row:
            A[piv_row], A[piv] = A[piv], A[piv_row]
        pv = A[piv_row][col]
        if mod_p is not None:
            inv_pv = pow(int(pv), -1, mod_p)
            for c in range(col, n):
                A[piv_row][c] = (int(A[piv_row][c]) * inv_pv) % mod_p
            for r in range(m):
                if r == piv_row or A[r][col] == 0:
                    continue
                f = int(A[r][col])
                for c in range(col, n):
                    A[r][c] = (int(A[r][c]) - f * int(A[piv_row][c])) % mod_p
        else:
            inv_pv_f = Fraction(1) / Fraction(pv)
            for c in range(col, n):
                A[piv_row][c] = Fraction(A[piv_row][c]) * inv_pv_f
            for r in range(m):
                if r == piv_row or A[r][col] == 0:
                    continue
                f_f = Fraction(A[r][col])
                for c in range(col, n):
                    A[r][c] = Fraction(A[r][c]) - f_f * Fraction(A[piv_row][c])
        piv_row += 1
    return A[:piv_row]


def _rref_macaulay_with_transform(
    rows: list[list[int]], mod_p: int
) -> tuple[list[list[int]], list[list[int]]]:
    """RREF over F_p returning (rref_rows, transform_rows) with rref[r] == sum_j T[r][j] * rows[j]."""
    if not rows:
        return [], []
    m = len(rows)
    n = len(rows[0])
    A = [list(r) for r in rows]
    T = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
    piv_row = 0
    for col in range(n):
        if piv_row >= m:
            break
        piv = -1
        for r in range(piv_row, m):
            if A[r][col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != piv_row:
            A[piv_row], A[piv] = A[piv], A[piv_row]
            T[piv_row], T[piv] = T[piv], T[piv_row]
        inv_pv = pow(A[piv_row][col], -1, mod_p)
        for c in range(col, n):
            A[piv_row][c] = (A[piv_row][c] * inv_pv) % mod_p
        for j in range(m):
            if T[piv_row][j] != 0:
                T[piv_row][j] = (T[piv_row][j] * inv_pv) % mod_p
        for r in range(m):
            if r == piv_row or A[r][col] == 0:
                continue
            f = A[r][col]
            for c in range(col, n):
                A[r][c] = (A[r][c] - f * A[piv_row][c]) % mod_p
            for j in range(m):
                if T[piv_row][j] != 0:
                    T[r][j] = (T[r][j] - f * T[piv_row][j]) % mod_p
        piv_row += 1
    return A[:piv_row], T[:piv_row]


def _autoreduce_basis_with_cofactors(
    basis: Sequence[Poly], cofactors: Sequence[list[Poly]]
) -> tuple[list[Poly], list[list[Poly]]]:
    """Canonical reduced monic Gröbner basis preserving exact generator cofactors."""
    nvars = basis[0].nvars
    mod_p = basis[0].mod_p
    zero_mon = (0,) * nvars

    indexed = []
    for g, cof in zip(basis, cofactors):
        if g.is_zero():
            continue
        c = g.lc()
        scale: int | Fraction = (
            pow(int(c), -1, mod_p) if mod_p is not None else Fraction(1) / Fraction(c)
        )
        indexed.append((g.scale_mon(zero_mon, scale), [p.scale_mon(zero_mon, scale) for p in cof]))
    indexed.sort(key=lambda item: grevlex_key(item[0].lm()))

    min_b: list[Poly] = []
    min_c: list[list[Poly]] = []
    for g, cof in indexed:
        lm_g = g.lm()
        if any(_mon_divides(h.lm(), lm_g) for h in min_b):
            continue
        min_b.append(g)
        min_c.append(cof)

    red_b: list[Poly] = []
    red_c: list[list[Poly]] = []
    n_gens = len(min_c[0]) if min_c else 0
    for i, (g, cof) in enumerate(zip(min_b, min_c)):
        others_b = [min_b[j] for j in range(len(min_b)) if j != i]
        others_c = [min_c[j] for j in range(len(min_b)) if j != i]
        rem, quots = _poly_reduce_with_quotients(g, others_b)
        if rem.is_zero():
            continue
        new_cof = list(cof)
        for q_poly, oc in zip(quots, others_c):
            if q_poly.is_zero():
                continue
            for gi in range(n_gens):
                if not oc[gi].is_zero():
                    new_cof[gi] = new_cof[gi] - q_poly * oc[gi]
        lc_r = rem.lc()
        scale_r: int | Fraction = (
            pow(int(lc_r), -1, mod_p) if mod_p is not None else Fraction(1) / Fraction(lc_r)
        )
        red_b.append(rem.scale_mon(zero_mon, scale_r))
        red_c.append([p.scale_mon(zero_mon, scale_r) for p in new_cof])

    order = sorted(range(len(red_b)), key=lambda idx: grevlex_key(red_b[idx].lm()))
    return [red_b[i] for i in order], [red_c[i] for i in order]


def f4_groebner_basis(
    generators: Sequence[Poly],
    *,
    use_f5_signature: bool = False,
    max_batch_pairs: int | None = None,
) -> GroebnerResult:
    """Faugère's F4 degree-batched sparse Macaulay elimination (with optional F5 syzygy filter)."""
    basis = [g.monic() for g in generators if not g.is_zero()]
    if not basis:
        return GroebnerResult((), "f4", 0, 0, 0, 0, 0, 0.0, 0, True)
    nvars = basis[0].nvars
    mod_p = basis[0].mod_p

    # Track Koszul/F5 principal syzygy leading monomials per generator index
    pairs: list[tuple[int, int]] = [
        (i, j) for i in range(len(basis)) for j in range(i + 1, len(basis))
    ]
    done: set[tuple[int, int]] = set()
    # F5 signature criterion tracks known trivial-syzygy lcms for earlier basis indices
    f5_syz_lms: dict[int, list[Monomial]] = {i: [] for i in range(len(basis))}
    for i in range(len(basis)):
        for k in range(i):
            f5_syz_lms[i].append(basis[k].lm())

    spairs = 0
    zeros = 0
    avoided = 0
    max_rows = 0
    max_cols = 0
    densities: list[float] = []

    while pairs:
        # Select minimum-degree batch (F4 normal strategy)
        min_deg = min(sum(_mon_lcm(basis[i].lm(), basis[j].lm())) for i, j in pairs)
        batch: list[tuple[int, int]] = []
        remaining: list[tuple[int, int]] = []
        for ij in pairs:
            d = sum(_mon_lcm(basis[ij[0]].lm(), basis[ij[1]].lm()))
            if d == min_deg and (max_batch_pairs is None or len(batch) < max_batch_pairs):
                batch.append(ij)
            else:
                remaining.append(ij)
        pairs = remaining

        # Filter batch via Buchberger criteria + optional F5 signature syzygy criterion
        active_rows: list[Poly] = []
        batch_spairs = 0
        for i, j in batch:
            done.add((i, j))
            if _mon_coprime(basis[i].lm(), basis[j].lm()) or _buchberger_chain_criterion(
                i, j, basis, done
            ):
                avoided += 1
                continue
            lcm = _mon_lcm(basis[i].lm(), basis[j].lm())
            if use_f5_signature:
                mult_j = _mon_div(lcm, basis[j].lm())
                if any(_mon_divides(slm, mult_j) for slm in f5_syz_lms.get(j, ())):
                    avoided += 1
                    continue
            batch_spairs += 1
            spairs += 1
            active_rows.append(basis[i].scale_mon(_mon_div(lcm, basis[i].lm()), 1))
            active_rows.append(basis[j].scale_mon(_mon_div(lcm, basis[j].lm()), 1))

        if not active_rows:
            continue

        # Symbolic preprocessing: collect all reachable monomials & add one reducer per monomial
        seen_mons: set[Monomial] = set()
        todo_mons: list[Monomial] = []
        for p in active_rows:
            for m in p.terms:
                if m not in seen_mons:
                    seen_mons.add(m)
                    todo_mons.append(m)

        macaulay_polys: list[Poly] = list(active_rows)
        reducer_added: set[Monomial] = set()
        while todo_mons:
            m = todo_mons.pop()
            if m in reducer_added:
                continue
            for g in basis:
                lm_g = g.lm()
                if _mon_divides(lm_g, m):
                    red = g.scale_mon(_mon_div(m, lm_g), 1)
                    macaulay_polys.append(red)
                    reducer_added.add(m)
                    for rm in red.terms:
                        if rm not in seen_mons:
                            seen_mons.add(rm)
                            todo_mons.append(rm)
                    break

        cols = sorted(seen_mons, key=grevlex_key, reverse=True)
        col_idx = {m: idx for idx, m in enumerate(cols)}
        zero_val: int | Fraction = 0 if mod_p is not None else Fraction(0)
        mat: list[list[int | Fraction]] = []
        nnz = 0
        for p in macaulay_polys:
            row = [zero_val] * len(cols)
            for m, c in p.terms.items():
                row[col_idx[m]] = c
                nnz += 1
            mat.append(row)

        n_r = len(mat)
        n_c = len(cols)
        max_rows = max(max_rows, n_r)
        max_cols = max(max_cols, n_c)
        if n_r * n_c > 0:
            densities.append(nnz / float(n_r * n_c))

        rref = _rref_macaulay(mat, mod_p)

        # Extract new basis elements whose leading monomial is NOT divisible by current basis LMs
        added_this_batch = 0
        for row in rref:
            terms = {cols[c]: row[c] for c in range(n_c) if row[c] != 0}
            if not terms:
                continue
            poly = Poly(nvars, terms, mod_p=mod_p).monic()
            lm_p = poly.lm()
            if not any(_mon_divides(g.lm(), lm_p) for g in basis):
                new_idx = len(basis)
                basis.append(poly)
                f5_syz_lms[new_idx] = [basis[k].lm() for k in range(new_idx)]
                for k in range(new_idx):
                    pairs.append((k, new_idx))
                added_this_batch += 1
        if added_this_batch < batch_spairs:
            zeros += batch_spairs - added_this_batch

    reduced = tuple(_autoreduce_basis(basis))
    ok = verify_groebner_ideal_equivalence(generators, reduced, _reverse_by_construction=True)
    # If F5 aggressive syzygy pruning missed any non-regular sequence relation, fall back cleanly
    if not ok and use_f5_signature:
        return f4_groebner_basis(
            generators, use_f5_signature=False, max_batch_pairs=max_batch_pairs
        )
    mean_dens = sum(densities) / len(densities) if densities else 0.0
    return GroebnerResult(
        basis=reduced,
        algorithm="f4_f5_signature" if use_f5_signature else "f4",
        spairs_processed=spairs,
        zero_reductions=zeros,
        avoided_reductions=avoided,
        max_matrix_rows=max_rows,
        max_matrix_cols=max_cols,
        mean_matrix_density=mean_dens,
        primes_used=1 if mod_p is not None else 0,
        verified_ideal_equivalence=ok,
    )


def _f4_modp_with_cofactors(
    generators: Sequence[Poly], *, use_f5_signature: bool = False
) -> tuple[GroebnerResult, tuple[tuple[Poly, ...], ...]]:
    """Run F4 over F_p while tracking exact generator cofactors for reverse-containment lifting."""
    nz = [g for g in generators if not g.is_zero()]
    if not nz:
        return GroebnerResult((), "f4", 0, 0, 0, 0, 0, 0.0, 0, True), ()
    nvars = nz[0].nvars
    mod_p = nz[0].mod_p
    if mod_p is None:
        raise MpaError("_f4_modp_with_cofactors requires modular polynomials")
    n_gens = len(nz)
    zero_mon = (0,) * nvars
    zero_poly = Poly(nvars, {}, mod_p=mod_p)

    basis: list[Poly] = []
    cofactors: list[list[Poly]] = []
    for idx, g in enumerate(nz):
        inv_lc = pow(int(g.lc()), -1, mod_p)
        basis.append(g.scale_mon(zero_mon, inv_lc))
        row_c = [zero_poly] * n_gens
        row_c[idx] = Poly(nvars, {zero_mon: inv_lc}, mod_p=mod_p)
        cofactors.append(row_c)

    pairs: list[tuple[int, int]] = [
        (i, j) for i in range(len(basis)) for j in range(i + 1, len(basis))
    ]
    done: set[tuple[int, int]] = set()
    f5_syz_lms: dict[int, list[Monomial]] = {
        i: [basis[k].lm() for k in range(i)] for i in range(len(basis))
    }
    spairs = 0
    zeros = 0
    avoided = 0
    max_rows = 0
    max_cols = 0
    densities: list[float] = []

    while pairs:
        min_deg = min(sum(_mon_lcm(basis[i].lm(), basis[j].lm())) for i, j in pairs)
        batch: list[tuple[int, int]] = []
        remaining: list[tuple[int, int]] = []
        for ij in pairs:
            if sum(_mon_lcm(basis[ij[0]].lm(), basis[ij[1]].lm())) == min_deg:
                batch.append(ij)
            else:
                remaining.append(ij)
        pairs = remaining

        active_rows: list[Poly] = []
        active_cofs: list[list[Poly]] = []
        batch_spairs = 0
        for i, j in batch:
            done.add((i, j))
            if _mon_coprime(basis[i].lm(), basis[j].lm()) or _buchberger_chain_criterion(
                i, j, basis, done
            ):
                avoided += 1
                continue
            lcm = _mon_lcm(basis[i].lm(), basis[j].lm())
            if use_f5_signature:
                mult_j = _mon_div(lcm, basis[j].lm())
                if any(_mon_divides(slm, mult_j) for slm in f5_syz_lms.get(j, ())):
                    avoided += 1
                    continue
            batch_spairs += 1
            spairs += 1
            mi = _mon_div(lcm, basis[i].lm())
            mj = _mon_div(lcm, basis[j].lm())
            active_rows.append(basis[i].scale_mon(mi, 1))
            active_cofs.append([c.scale_mon(mi, 1) for c in cofactors[i]])
            active_rows.append(basis[j].scale_mon(mj, 1))
            active_cofs.append([c.scale_mon(mj, 1) for c in cofactors[j]])

        if not active_rows:
            continue

        seen_mons: set[Monomial] = set()
        todo_mons: list[Monomial] = []
        for p in active_rows:
            for m in p.terms:
                if m not in seen_mons:
                    seen_mons.add(m)
                    todo_mons.append(m)

        mac_polys: list[Poly] = list(active_rows)
        mac_cofs: list[list[Poly]] = list(active_cofs)
        reducer_added: set[Monomial] = set()
        while todo_mons:
            m = todo_mons.pop()
            if m in reducer_added:
                continue
            for idx_b, g in enumerate(basis):
                lm_g = g.lm()
                if _mon_divides(lm_g, m):
                    dm = _mon_div(m, lm_g)
                    red = g.scale_mon(dm, 1)
                    mac_polys.append(red)
                    mac_cofs.append([c.scale_mon(dm, 1) for c in cofactors[idx_b]])
                    reducer_added.add(m)
                    for rm in red.terms:
                        if rm not in seen_mons:
                            seen_mons.add(rm)
                            todo_mons.append(rm)
                    break

        cols = sorted(seen_mons, key=grevlex_key, reverse=True)
        col_idx = {m: idx for idx, m in enumerate(cols)}
        mat: list[list[int]] = []
        nnz = 0
        for p in mac_polys:
            row = [0] * len(cols)
            for m, c in p.terms.items():
                row[col_idx[m]] = int(c)
                nnz += 1
            mat.append(row)

        n_r = len(mat)
        n_c = len(cols)
        max_rows = max(max_rows, n_r)
        max_cols = max(max_cols, n_c)
        if n_r * n_c > 0:
            densities.append(nnz / float(n_r * n_c))

        rref, T = _rref_macaulay_with_transform(mat, mod_p)
        added_this_batch = 0
        for row, t_row in zip(rref, T):
            terms = {cols[c]: row[c] for c in range(n_c) if row[c] != 0}
            if not terms:
                continue
            raw_poly = Poly(nvars, terms, mod_p=mod_p)
            inv_lc = pow(int(raw_poly.lc()), -1, mod_p)
            poly = raw_poly.scale_mon(zero_mon, inv_lc)
            lm_p = poly.lm()
            if not any(_mon_divides(g.lm(), lm_p) for g in basis):
                new_cof = [zero_poly] * n_gens
                for r_src, mult in enumerate(t_row):
                    if mult == 0:
                        continue
                    sc = (mult * inv_lc) % mod_p
                    for gi in range(n_gens):
                        if not mac_cofs[r_src][gi].is_zero():
                            new_cof[gi] = new_cof[gi] + mac_cofs[r_src][gi].scale_mon(zero_mon, sc)
                new_idx = len(basis)
                basis.append(poly)
                cofactors.append(new_cof)
                f5_syz_lms[new_idx] = [basis[k].lm() for k in range(new_idx)]
                for k in range(new_idx):
                    pairs.append((k, new_idx))
                added_this_batch += 1
        if added_this_batch < batch_spairs:
            zeros += batch_spairs - added_this_batch

    red_b, red_c = _autoreduce_basis_with_cofactors(basis, cofactors)
    ok = verify_groebner_ideal_equivalence(nz, red_b, cofactors=red_c)
    if not ok and use_f5_signature:
        return _f4_modp_with_cofactors(generators, use_f5_signature=False)
    res = GroebnerResult(
        basis=tuple(red_b),
        algorithm="f4_f5_signature" if use_f5_signature else "f4",
        spairs_processed=spairs,
        zero_reductions=zeros,
        avoided_reductions=avoided,
        max_matrix_rows=max_rows,
        max_matrix_cols=max_cols,
        mean_matrix_density=sum(densities) / len(densities) if densities else 0.0,
        primes_used=1,
        verified_ideal_equivalence=ok,
    )
    return res, tuple(tuple(row) for row in red_c)


def _lift_poly_from_modular(
    nvars: int,
    mons: tuple[Monomial, ...],
    mod_polys: Sequence[Poly],
    used_primes: Sequence[int],
) -> Poly:
    terms_q: dict[Monomial, Fraction] = {}
    for m in mons:
        residues = [int(p.terms[m]) for p in mod_polys]
        r_crt, m_crt = crt_reconstruct(residues, used_primes)
        num, den = farey_rational_reconstruct(r_crt, m_crt)
        terms_q[m] = Fraction(num, den)
    return Poly(nvars, terms_q)


def modular_f4_groebner_basis_exact(
    generators: Sequence[Poly],
    *,
    primes: Sequence[int] = DEFAULT_MODULAR_PRIMES,
    use_f5_signature: bool = True,
) -> GroebnerResult:
    """Multi-prime modular F4 + CRT + Farey + strict two-way exact ideal equivalence certificate.

    Rejects unlucky primes that drop any generator's leading monomial, lifts both the reduced
    Gröbner basis and its generator cofactor representation over Q, and accepts a lift only after
    verifying forward containment (I subset <G>), the Buchberger S-polynomial criterion, AND
    exact reverse containment (sum_i c_{r,i} * g_i == h_r over Q, proving <G> subset I).
    """
    nz = [g for g in generators if not g.is_zero()]
    if not nz:
        return GroebnerResult((), "modular_f4_crt", 0, 0, 0, 0, 0, 0.0, 0, True)
    nvars = nz[0].nvars

    shape_groups: dict[
        tuple[tuple[tuple[Monomial, ...], ...], tuple[tuple[tuple[Monomial, ...], ...], ...]],
        list[tuple[int, tuple[Poly, ...], tuple[tuple[Poly, ...], ...]]],
    ] = {}
    tot_spairs = 0
    tot_zeros = 0
    tot_avoided = 0
    max_rows = 0
    max_cols = 0
    densities: list[float] = []

    for p in primes:
        try:
            mod_gens = [g.mod(p) for g in nz]
        except ModularSingularError:
            continue
        # Reject unlucky primes that drop any generator's leading term
        if any(mg.is_zero() or mg.lm() != g.lm() for mg, g in zip(mod_gens, nz)):
            continue

        res, mod_cofs = _f4_modp_with_cofactors(mod_gens, use_f5_signature=use_f5_signature)
        tot_spairs += res.spairs_processed
        tot_zeros += res.zero_reductions
        tot_avoided += res.avoided_reductions
        max_rows = max(max_rows, res.max_matrix_rows)
        max_cols = max(max_cols, res.max_matrix_cols)
        if res.mean_matrix_density > 0.0:
            densities.append(res.mean_matrix_density)

        b_shape = tuple(tuple(sorted(poly.terms.keys(), key=grevlex_key)) for poly in res.basis)
        c_shape = tuple(
            tuple(tuple(sorted(cpoly.terms.keys(), key=grevlex_key)) for cpoly in row_c)
            for row_c in mod_cofs
        )
        key = (b_shape, c_shape)
        group = shape_groups.setdefault(key, [])
        group.append((p, res.basis, mod_cofs))

        # Attempt CRT + Farey lift of BOTH basis and cofactors for this prime group
        used_primes = [item[0] for item in group]
        try:
            lifted_basis = [
                _lift_poly_from_modular(nvars, mons, [item[1][bi] for item in group], used_primes)
                for bi, mons in enumerate(b_shape)
            ]
            lifted_cofs = [
                [
                    _lift_poly_from_modular(
                        nvars, cmons, [item[2][bi][gi] for item in group], used_primes
                    )
                    for gi, cmons in enumerate(row_cmons)
                ]
                for bi, row_cmons in enumerate(c_shape)
            ]
        except ReconstructionBoundError:
            continue

        if verify_groebner_ideal_equivalence(nz, lifted_basis, cofactors=lifted_cofs):
            return GroebnerResult(
                basis=tuple(lifted_basis),
                algorithm="modular_f4_f5_crt" if use_f5_signature else "modular_f4_crt",
                spairs_processed=tot_spairs,
                zero_reductions=tot_zeros,
                avoided_reductions=tot_avoided,
                max_matrix_rows=max_rows,
                max_matrix_cols=max_cols,
                mean_matrix_density=sum(densities) / len(densities) if densities else 0.0,
                primes_used=len(group),
                verified_ideal_equivalence=True,
            )

    raise ReconstructionBoundError("modular F4 exhausted primes without verified Q-basis")


@dataclass(frozen=True)
class RewriteCertification:
    """MPA-8 algebraic compiler rewrite certification verdict."""

    rewrite_name: str
    certified: bool
    normal_form_zero: bool
    groebner_verified: bool
    basis_size: int
    remainder_terms: int


def certify_algebraic_rewrite(
    rewrite_name: str,
    lhs: Poly,
    rhs: Poly,
    identity_ideal: Sequence[Poly] = (),
) -> RewriteCertification:
    """Certify whether lhs == rhs modulo polynomial constraints I (MPA-8).

    Zero false certifications: returns ``certified=True`` if and only if
    ``(lhs - rhs)`` reduces to exact ``0`` modulo a verified Gröbner basis of ``I``.
    """
    diff = lhs - rhs
    if not identity_ideal:
        is_zero = diff.is_zero()
        return RewriteCertification(
            rewrite_name=rewrite_name,
            certified=is_zero,
            normal_form_zero=is_zero,
            groebner_verified=True,
            basis_size=0,
            remainder_terms=len(diff.terms),
        )
    gb = f4_groebner_basis(identity_ideal, use_f5_signature=False)
    rem = poly_reduce(diff, gb.basis)
    ok = gb.verified_ideal_equivalence and rem.is_zero()
    return RewriteCertification(
        rewrite_name=rewrite_name,
        certified=ok,
        normal_form_zero=rem.is_zero(),
        groebner_verified=gb.verified_ideal_equivalence,
        basis_size=len(gb.basis),
        remainder_terms=len(rem.terms),
    )


# ---------------------------------------------------------------------------
# L5: MPA-5 Adaptive Precision Ladder & MPA-7 Joint G5+MPA Pareto Selector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrecisionLadderCandidate:
    """One rung on the MPA-5 adaptive precision ladder."""

    rung_id: str
    domain_id: str
    representation: str
    algorithm: str
    accumulator: str
    memory_layout: str
    machine_eps: Fraction  # 0 for exact domains
    measured_op_error: Fraction  # certified or measured operation error
    qualified_cost_us: float
    peak_bytes: int
    certified_exact: bool = False


@dataclass(frozen=True)
class LadderDecision:
    """MPA-5 adaptive escalation decision separating op error from input uncertainty."""

    selected_rung: str
    total_error_bound: Fraction
    op_error_bound: Fraction
    input_uncertainty: Fraction
    input_uncertainty_dominated: bool
    qualified_cost_us: float
    escalated_steps: int


def evaluate_precision_ladder(
    candidates: Sequence[PrecisionLadderCandidate],
    target_error: Fraction,
    input_uncertainty: Fraction = Fraction(0),
    *,
    memory_budget_bytes: int | None = None,
) -> LadderDecision:
    """Select cheapest qualified precision rung, stopping when input uncertainty dominates."""
    target = _exact_fraction(target_error, "target_error")
    in_unc = _exact_fraction(input_uncertainty, "input_uncertainty")
    if target < 0 or in_unc < 0:
        raise MpaError("target_error and input_uncertainty must be non-negative")
    if not candidates:
        raise MpaError("candidates must be non-empty")

    # Effective operation error budget: do not waste precision driving op error << input_uncertainty
    # when input uncertainty already dominates (keep op_error <= max(target - in_unc, in_unc / 10))
    if in_unc > 0 and target > 0 and in_unc >= target:
        # Input uncertainty already exceeds target; stop escalating once op_error <= in_unc / 10
        op_budget = in_unc / 10
        input_dominated = True
    else:
        op_budget = target - in_unc if target >= in_unc else Fraction(0)
        input_dominated = False

    ordered = sorted(candidates, key=lambda c: (c.qualified_cost_us, c.peak_bytes, c.rung_id))
    for steps, cand in enumerate(ordered, 1):
        if memory_budget_bytes is not None and cand.peak_bytes > memory_budget_bytes:
            continue
        if cand.measured_op_error <= op_budget:
            return LadderDecision(
                selected_rung=cand.rung_id,
                total_error_bound=cand.measured_op_error + in_unc,
                op_error_bound=cand.measured_op_error,
                input_uncertainty=in_unc,
                input_uncertainty_dominated=input_dominated,
                qualified_cost_us=cand.qualified_cost_us,
                escalated_steps=steps,
            )
    raise MpaError(
        f"no candidate satisfies op_error <= {op_budget} within memory_budget={memory_budget_bytes}"
    )


@dataclass(frozen=True)
class ParetoSelectionResult:
    """MPA-7 joint (representation, algorithm, accumulator, memory_layout) Pareto frontier."""

    selected: PrecisionLadderCandidate
    frontier: tuple[PrecisionLadderCandidate, ...]
    rejected_error: int
    rejected_memory: int


def select_mpa_execution_plan(
    candidates: Sequence[PrecisionLadderCandidate],
    target_error: Fraction,
    memory_budget_bytes: int,
) -> ParetoSelectionResult:
    """Compute Pareto frontier over (qualified_cost_us, peak_bytes, measured_op_error) and select min-cost."""
    target = _exact_fraction(target_error, "target_error")
    qualified: list[PrecisionLadderCandidate] = []
    rej_err = 0
    rej_mem = 0
    for c in candidates:
        if c.measured_op_error > target:
            rej_err += 1
            continue
        if c.peak_bytes > memory_budget_bytes:
            rej_mem += 1
            continue
        qualified.append(c)
    if not qualified:
        raise MpaError("no candidate met both error contract and memory budget")

    # Non-dominated frontier on (cost, peak_bytes, error)
    frontier: list[PrecisionLadderCandidate] = []
    for a in qualified:
        dominated = False
        for b in qualified:
            if b is a:
                continue
            if (
                b.qualified_cost_us <= a.qualified_cost_us
                and b.peak_bytes <= a.peak_bytes
                and b.measured_op_error <= a.measured_op_error
                and (
                    b.qualified_cost_us < a.qualified_cost_us
                    or b.peak_bytes < a.peak_bytes
                    or b.measured_op_error < a.measured_op_error
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(a)

    frontier.sort(key=lambda c: (c.qualified_cost_us, c.peak_bytes, c.measured_op_error))
    return ParetoSelectionResult(
        selected=frontier[0],
        frontier=tuple(frontier),
        rejected_error=rej_err,
        rejected_memory=rej_mem,
    )
