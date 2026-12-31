"""`ExecutionScopeV1` — the ten-component identity a TMSAO certificate is *about*.

    S = digest(P, H, W, Theta, A, B, O, M, U, G)

A certificate says "this plan is optimal / bounded / measured best". None of those words mean
anything without saying **over what**, and that is what `S` is: the complete declared model
the claim ranges over. Two certificates may be compared only when their scopes are equal, and
a certificate whose scope omits a plan-affecting input is a claim about a model nobody wrote
down.

WHY THIS IS A NEW OBJECT RATHER THAN (ONLY) A WIDER `hash_target`.

The obvious repair for the gap the 2026-08-12 audit found — `hash_target` omits the memory
hierarchy, so scaling one tier's factors moved a plan's score thirty-fold with the digest
unchanged — is to add the tiers to `hash_target`. Doing that ALONE was the wrong move, and
it took a failed attempt to see why.

`hash_module` and `hash_target` are not general-purpose identity functions. They are one half
of R13's **cross-rail** check: `BCIRVerifyPass.cpp` recomputes both field for field from the
IR, and the two must agree exactly. Widening them is therefore a change to the MLIR dialect,
the C++ walk, and the pinned constants in `verify_provenance.mlir` — all of which must land in
one commit or the rails silently disagree about a content address, which is worse than the gap.

So the two jobs were separated: G0 landed `ExecutionScopeV1` as the *complete* identity
certificates bind to, and S0-D (S0-1 of the staged plan) then widened the two cross-rail
hashes on both rails in one commit — `hash_target` folds the memory hierarchy
(`target.capability`'s `mem_tier_names` / `mem_tier_values`, absent = the default hierarchy)
and `hash_module` folds
the claims in DECLARED order. The scope keeps naming the tiers and the order as components of
its own: a hash says *that* two scopes differ, `diff` says *which* component moved, and the
scope is what a certificate class is judged against.

THE COMPONENTS, and the honest state of each. `absent` is a first-class value here. A scope
that silently omits `W` is indistinguishable from one where the workload happened to be
empty, and the difference decides whether a TMSAO-3 claim is available at all — so an
undeclared component is recorded as undeclared, digested as such, and reported by
`undeclared()` so a certificate can refuse to over-claim.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

#: Bump when the serialization changes shape. A scope digest is only comparable within a
#: version, and a silent format change would make two incomparable scopes look equal --
#: exactly the failure this object exists to prevent.
SCOPE_VERSION = "ExecutionScopeV1"

#: What a component holds when nothing has been declared for it. Distinct from an empty
#: mapping, which means "declared, and empty".
UNDECLARED = "<undeclared>"

#: The ten components, in the order the proposal names them, with what each one carries.
COMPONENTS: tuple[tuple[str, str], ...] = (
    ("P", "program, input contract, BCIR laws, semantics, precision, admitted approximation"),
    ("H", "hardware topology, instruction/capability set, memory banks, links, capacities"),
    ("W", "workload shapes, input distribution, concurrency, service level, horizon"),
    ("Theta", "firmware, microcode, driver, OS, clocks, thermal, contention, wear"),
    ("A", "admitted transformations, libraries, kernels, schedules, candidate boundary"),
    ("B", "capacity, security, reliability, temperature, power, policy constraints"),
    ("O", "objective relation: lexicographic, Pareto, robust, constrained, scalarized"),
    ("M", "measurement protocol, warm-up, sampling, counters, outlier policy, environment"),
    ("U", "uncertainty model and confidence/prediction coverage"),
    ("G", "generations of hardware profile, calibration, firmware, driver, model, artifacts"),
)
_NAMES = tuple(name for name, _ in COMPONENTS)


#: How deep a component may nest: the containers (mappings, sequences, sets) on the path from
#: the component to any value in it, the component's own included. A scope is a model's
#: identity, a few levels deep in every caller; the bound makes a deeper value a refusal of the
#: scope's own, where it had been a `RecursionError` at whatever depth the interpreter allowed.
MAX_DEPTH = 64

#: The most decimal digits an integer may have: Python's default for writing an integer as
#: text, made the scope's own so a longer integer is refused HERE, by one rule, and not by a
#: limit the process happens to set.
MAX_DIGITS = 4300
_INT_BOUND = 10**MAX_DIGITS

#: The two keys the encoding writes for values JSON has no form for. A mapping that used one
#: as its own key would write as a byte string or a set does -- `{"__set__": [1]}` and `{1}`
#: were one scope -- so neither is a key a mapping may have.
TAGS = ("__bytes__", "__set__")


def _text(value: str, what: str) -> str:
    """A string the scope writes: Unicode scalar values, so it has one UTF-8 form. A lone
    surrogate does not (JSON writes it as an escape a valid pair writes too, so the two code
    points `\\ud83d\\ude00` and the one they pair to were one scope)."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"{what} holds a code point that is not a Unicode scalar value (a lone surrogate at "
            f"{exc.start}), so it has no UTF-8 form to write"
        ) from None
    return value


def _written(canonical: object) -> str:
    """The octets a canonical value is written as: what a digest reads, and what orders a set."""
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical(value, depth: int = 0) -> object:
    """A value's canonical form, so equal scopes serialize to equal bytes -- and only equal
    scopes do: the canonical form is defined by the WRITTEN form, never by how Python spells a
    value.

    Mappings are emitted in sorted key order and sets as sequences in the order of their
    members' written octets, because Python's iteration order is an artifact of insertion and
    hashing, not of the value. That is not a hypothetical concern here: the same audit found a
    certificate's `value_digest` following dict insertion order, so `{"a": 1, "b": 2}` and
    `{"b": 2, "a": 1}` -- byte-identical once encoded -- produced two different digests and two
    certificates for one value.

    The same holds for every other choice the form makes. A set was ordered by its members'
    `repr`, which for a frozenset follows string hashing, so one set of frozensets had three
    digests across processes; a mapping's keys were written by `str`, so `{1: x, "1": y}` was
    the scope `{"1": y}` (one value dropped) and a float key passed the float refusal. A key is
    therefore a string (a JSON key is one), and a set's order is its members' written order,
    which a native twin computes from the same octets.

    Floats are rejected rather than rounded. A scope is an identity, and a value whose
    equality depends on the last bit of an IEEE double is not one; a caller with a measured
    quantity should declare it as a rational or a fixed-point integer so the scope says what
    precision it meant.
    """
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        if not -_INT_BOUND < value < _INT_BOUND:
            raise ValueError(f"an integer of a scope has at most {MAX_DIGITS} decimal digits")
        return value
    if isinstance(value, str):
        return _text(value, "a string")
    if isinstance(value, float):
        raise TypeError(
            "a scope component may not hold a float: identity must not depend on binary "
            "rounding. Declare a rational, a fixed-point integer, or a string."
        )
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": bytes(value).hex()}
    if not isinstance(value, (dict, set, frozenset, list, tuple)):
        raise TypeError(
            f"a scope component may not hold {type(value).__name__}; a scope is serialized, so "
            f"every part of it has to have a written form"
        )
    if depth >= MAX_DEPTH:
        raise ValueError(f"a scope component nests at most {MAX_DEPTH} containers deep")
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(
                    f"a mapping's key is written as a JSON string, so it must be one, not "
                    f"{type(key).__name__}"
                )
            _text(key, "a mapping's key")
            if key in TAGS:
                raise ValueError(
                    f"a mapping may not use {key!r} as a key: the encoding writes a "
                    f"{'byte string' if key == '__bytes__' else 'set'} with it"
                )
        return {key: _canonical(value[key], depth + 1) for key in sorted(value)}
    if isinstance(value, (set, frozenset)):
        members = sorted(
            ((_written(member), member) for member in (_canonical(m, depth + 1) for m in value)),
            key=lambda pair: pair[0],
        )
        for (before, _), (after, _) in zip(members, members[1:]):
            if before == after:
                raise ValueError("two members of a set write the same octets")
        return {"__set__": [member for _, member in members]}
    return [_canonical(item, depth + 1) for item in value]


@dataclass(frozen=True)
class ExecutionScope:
    """The ten components and the digest over them."""

    P: object = UNDECLARED
    H: object = UNDECLARED
    W: object = UNDECLARED
    Theta: object = UNDECLARED
    A: object = UNDECLARED
    B: object = UNDECLARED
    O: object = UNDECLARED
    M: object = UNDECLARED
    U: object = UNDECLARED
    G: object = UNDECLARED
    version: str = SCOPE_VERSION
    #: Free-form provenance for a human. Deliberately NOT digested: a note must never be able
    #: to change an identity, or two runs of the same plan stop comparing.
    note: str = field(default="", compare=False)

    def component(self, name: str) -> object:
        if name not in _NAMES:
            raise KeyError(f"{name!r} is not one of {_NAMES}")
        return getattr(self, name)

    def undeclared(self) -> tuple[str, ...]:
        """The components nothing was declared for.

        A certificate consults this before choosing its class: an optimality statement over a
        model with an undeclared workload or objective is a statement about an unwritten
        model, and `certificate_class_allowed` uses exactly this to refuse one.
        """
        return tuple(name for name in _NAMES if self.component(name) == UNDECLARED)

    def _version(self) -> str:
        """The version as written: a string, of Unicode scalar values like any other."""
        if not isinstance(self.version, str):
            raise TypeError(f"a scope's version is a string, not {type(self.version).__name__}")
        return _text(self.version, "the version")

    def to_canonical_json(self) -> str:
        body = {
            "version": self._version(),
            "components": {name: _canonical(self.component(name)) for name in _NAMES},
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def digest(self) -> str:
        """`S`. SHA-256 over the canonical serialization."""
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()

    def component_digest(self, name: str) -> str:
        """One component's digest, so `diff` can say WHICH input moved.

        Domain-separated by the component's name, so two components that happen to hold the
        same value do not produce the same digest and a diff cannot confuse them.
        """
        body = json.dumps(
            {
                "version": self._version(),
                "component": name,
                "value": _canonical(self.component(name)),
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def diff(self, other: "ExecutionScope") -> tuple[str, ...]:
        """Which components differ. The debugging view the manifest's `diff` gives today."""
        if self.version != other.version:
            return ("version",)
        return tuple(
            name for name in _NAMES if self.component_digest(name) != other.component_digest(name)
        )


def scope_for(
    module=None,
    target=None,
    theta=None,
    policy=None,
    *,
    workload=None,
    admitted=None,
    budget=None,
    objective=None,
    measurement=None,
    uncertainty=None,
    generations=None,
    knowledge_epoch=None,
    note: str = "",
) -> ExecutionScope:
    """Build a scope from the objects BCIR already has, declaring only what is supplied.

    `H` carries the MEMORY HIERARCHY, which is the component `hash_target` omits and the
    reason a plan's score could move thirty-fold under an unchanged digest. It also carries
    `hash_target` itself, so R13's cross-rail check remains inside the scope rather than
    being replaced by it: the scope is strictly stronger, and the two never disagree about
    the part they share.
    """
    from .provenance import hash_policy, hash_target, hash_theta, module_identity

    program = UNDECLARED
    if module is not None:
        program = {
            "module_hash": module_identity(module).digest,  # computed once per revision (G3)
            "name": module.name,
            # DECLARED order. Two claims declared `a, b` and `b, a` plan to different scores;
            # `hash_module` folds the order too since S0-D, and the scope names it as a
            # component so `diff` can say that P moved because of the order.
            "claim_order": [
                [phase.phase_id, [claim.id for claim in phase.claims]] for phase in module.phases
            ],
            "laws": "R1-R25",
        }

    hardware = UNDECLARED
    if target is not None:
        tiers = [
            [tier.name, tier.latency_cyc, tier.bw_factor, tier.lat_factor, tier.capacity]
            for tier in getattr(getattr(target, "mem", None), "tiers", ())
        ]
        hardware = {
            "target_hash": hash_target(target),
            "name": target.name,
            "triple": target.triple,
            "lane_widths": sorted(target.lane_widths),
            "affinity_domains": target.affinity_domains,
            # Named as a component so `diff` can say that H moved because of the tiers;
            # `hash_target` folds them too since S0-D (`target.capability` `mem_tier_names` /
            # `mem_tier_values`).
            "memory_hierarchy": tiers,
            "cal_gen": int(getattr(target, "cal_gen", 0)),
        }

    runtime = UNDECLARED if theta is None else {"theta_hash": hash_theta(theta)}
    admitted_set = UNDECLARED
    if policy is not None or admitted is not None:
        admitted_set = {
            "policy_hash": hash_policy(policy) if policy is not None else None,
            "admitted": admitted if admitted is not None else UNDECLARED,
        }

    if workload is not None and callable(getattr(workload, "component", None)):
        workload = workload.component()  # a `kbcir.workload.Workload` (G13): its W component
    if uncertainty is not None and callable(getattr(uncertainty, "component", None)):
        # a `kbcir.expectation.BranchProfile` (G22): the measured branch counts an expected
        # cost was priced under, so two plans priced under different profiles differ in U
        uncertainty = uncertainty.component()

    scope = ExecutionScope(
        P=program,
        H=hardware,
        W=workload if workload is not None else UNDECLARED,
        Theta=runtime,
        A=admitted_set,
        B=budget if budget is not None else UNDECLARED,
        O=objective if objective is not None else UNDECLARED,
        M=measurement if measurement is not None else UNDECLARED,
        U=uncertainty if uncertainty is not None else UNDECLARED,
        G=generations if generations is not None else UNDECLARED,
        note=note,
    )
    if knowledge_epoch is not None:
        from .knowledge import bind_scope

        return bind_scope(scope, knowledge_epoch)
    return scope


# --- the certificate classes ---------------------------------------------------------------

#: What each class is permitted to say, and what has to exist before it may say it. Ordered
#: strongest first; `certificate_class_allowed` walks it in this order.
CLASS_REQUIREMENTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "TMSAO-1",
        "exact optimum over the declared finite model",
        ("candidate_census", "proof", "lower_bound", "incumbent"),
    ),
    ("TMSAO-2", "best bounded result, with an explicit gap", ("lower_bound", "incumbent")),
    (
        "TMSAO-3",
        "best measured admitted realization",
        ("prediction_interval", "search_coverage", "incumbent"),
    ),
    (
        "TMSAO-4",
        "heuristic incumbent; legality and reproducibility only, no optimality",
        ("incumbent",),
    ),
)

#: Components whose absence makes an OPTIMALITY claim meaningless, whatever evidence exists.
#: `O` because "optimal" needs an objective relation to be optimal under; `A` because a
#: candidate census is a census of the admitted set; `H` and `P` because they are what is
#: being optimized and what it runs on. `W`, `M` and `U` are not here: a scope may legitimately
#: be optimal over a model that declares no workload, and TMSAO-3 checks its own evidence.
OPTIMALITY_COMPONENTS = ("P", "H", "A", "O")

#: Components whose absence makes a MEASURED-best claim (TMSAO-3) meaningless: `W` because a
#: measurement is of a program under a workload -- a scope that omits it cannot say what was
#: measured, which is the availability question the module docstring names; `M` because the
#: protocol (warm-up, sampling, outliers, environment) is what makes samples evidence; `P`
#: and `H` because they are what ran and where. (G13 / S2-E.)
MEASURED_COMPONENTS = ("P", "H", "W", "M")


def certificate_class_allowed(scope: ExecutionScope, evidence: dict) -> tuple[str, str]:
    """The strongest class this scope and evidence support, and why not a stronger one.

    Returns `(class, reason)`. The reason is always populated, including for the strongest
    class, because "why is this only TMSAO-4" is the question a reader actually has and
    answering it is what turns the ladder into a work list.
    """
    missing_scope = [name for name in OPTIMALITY_COMPONENTS if scope.component(name) == UNDECLARED]
    missing_measured = [name for name in MEASURED_COMPONENTS if scope.component(name) == UNDECLARED]

    for name, statement, required in CLASS_REQUIREMENTS:
        if name == "TMSAO-4":
            break  # the floor: its reason is always the diagnosis below
        if any(not evidence.get(key) for key in required):
            continue
        if name in ("TMSAO-1", "TMSAO-2") and missing_scope:
            continue
        if name == "TMSAO-3" and missing_measured:
            continue
        if name == "TMSAO-1" and not evidence.get("census_complete"):
            continue
        return name, statement

    # Landing on the floor, the useful answer is not "this is a heuristic incumbent" -- the
    # caller can see that. It is what would have to exist for the next rung up, because that
    # is a work item. Reported most-actionable first: a missing scope component blocks an
    # optimality claim no matter how much evidence is gathered, so it outranks a missing bound.
    if not evidence.get("incumbent"):
        return "TMSAO-4", ("no incumbent was recorded, so there is nothing to certify")
    if evidence.get("search_coverage") is not None and not evidence.get("lower_bound"):
        # A measured-best claim was attempted (its coverage is the census it measured):
        # diagnose it as one. The two-target rule (staged plan section 4, item 12) is what
        # separates a prediction interval from a set of samples: no TMSAO-3 without two
        # materially different physical targets with counters.
        if missing_measured:
            return "TMSAO-4", (
                f"a measured-best claim needs a declared {', '.join(missing_measured)}; "
                f"without it the samples are of a model nobody wrote down"
            )
        if not evidence.get("search_coverage"):
            stale = evidence.get("stale") or 0
            if stale:
                return "TMSAO-4", (
                    f"the corpus's evidence for this scope is stale ({stale} candidates "
                    "measured on plans the planner no longer selects): nothing live to "
                    "rank, so the fast rail's incumbent stands"
                )
            return "TMSAO-4", (
                "no admitted candidate has measured evidence for this scope: there is "
                "nothing to rank, so the fast rail's incumbent stands"
            )
        if not evidence.get("prediction_interval"):
            tenancy = evidence.get("tenancy", "unattested")
            return "TMSAO-4", (
                "a measured-best claim needs a prediction interval from attested silicon -- "
                "two materially different physical targets with counters (the two-target "
                f"rule); the samples here come from a {tenancy} host"
            )
    if missing_scope:
        return "TMSAO-4", (
            f"an optimality claim needs a declared {', '.join(missing_scope)}; without it "
            f"the claim ranges over a model nobody wrote down"
        )
    if not evidence.get("lower_bound"):
        return "TMSAO-4", (
            "no lower bound was computed, so the distance to optimal is unknown -- a gap is "
            "only a gap when its size is known"
        )
    return "TMSAO-4", (
        "the evidence present supports no stronger statement; see CLASS_REQUIREMENTS for "
        "what each rung needs"
    )


def gap(incumbent: int | float, lower_bound: int | float, *, epsilon: float = 1e-9) -> dict:
    """The absolute and relative gap a TMSAO-2 statement reports.

    `(U - L) / max(|U|, epsilon)`, as the proposal specifies. A lower bound above the
    incumbent is a contradiction rather than a negative gap -- one of the two is wrong, and
    reporting a tidy negative number would hide which. `epsilon` is a positive finite floor:
    at zero or below, an incumbent of zero divided by zero, and a NaN floor answered whatever
    `max` met first.
    """
    if not (isinstance(epsilon, (int, float)) and math.isfinite(epsilon) and epsilon > 0):
        raise ValueError(f"the gap's epsilon is a positive finite number, not {epsilon!r}")
    if lower_bound > incumbent:
        raise ValueError(
            f"lower bound {lower_bound} exceeds incumbent {incumbent}: a bound above the "
            f"best known result means the bound or the incumbent is wrong, not that the gap "
            f"is negative"
        )
    absolute = incumbent - lower_bound
    return {
        "incumbent": incumbent,
        "lower_bound": lower_bound,
        "absolute": absolute,
        "relative": absolute / max(abs(incumbent), epsilon),
    }


__all__ = [
    "CLASS_REQUIREMENTS",
    "COMPONENTS",
    "ExecutionScope",
    "MAX_DEPTH",
    "MAX_DIGITS",
    "MEASURED_COMPONENTS",
    "OPTIMALITY_COMPONENTS",
    "SCOPE_VERSION",
    "TAGS",
    "UNDECLARED",
    "certificate_class_allowed",
    "gap",
    "scope_for",
]
