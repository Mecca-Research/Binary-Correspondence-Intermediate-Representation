"""The native microbench protocol — and the measurement that justifies J6's refusal.

J6 refuses to decide a timing objective from a Python-oracle table, on the argument in §2
that `json.loads` is native C while the other decoders are Python, so an oracle timing
orders candidates by which implementation happens to be compiled. That was an argument.
`test_the_oracle_ordering_is_inverted_by_the_native_measurement` turns it into evidence:
on this rail the Python harness reports JER decoding **faster** than DER, and the native
measurement reports DER decoding several times faster than JER. The ordering is not merely
noisy — it is backwards.

Everything else here is the protocol that makes such a number worth trusting: one corpus,
warmup discarded, interleaved rounds so drift cannot bias one candidate, per-round medians,
and a table that contains **only** what was natively measured.

Skips cleanly when no C compiler is visible, exactly as the other native tests do.
"""

from __future__ import annotations

import os
import pathlib

from bcir.asn1.certified import (
    MIN_SAMPLES,
    CostRow,
    EncodingCostTable,
    UnmeasuredTarget,
    interval_of,
    select_certified,
)
from bcir.asn1.codec import decode_one, encode_der, encode_tlv
from bcir.asn1.jer import encode_jer
from bcir.asn1.native_bench import (
    ENCODE_OPS,
    NATIVE_OPS,
    NativeOp,
    build_harness,
    measured_table,
    native_available,
    directed_decode_table,
    observed_encode_partition,
    oer_fields_for,
    run_native_bench,
    run_native_directed_decode_bench,
    run_native_encode_bench,
)
from bcir.asn1.schema import Component, Primitive, Sequence
from bcir.asn1.selection import ALL_CANDIDATES, Objective, measure_one
from bcir.asn1.tags import Asn1Error, Universal

_ROOT_C = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runtime", "c"
)

_RECORD = Sequence(
    (
        Component("id", Primitive(Universal.INTEGER)),
        Component("name", Primitive(Universal.UTF8_STRING)),
    ),
    name="Record",
)
_VALUE = {"id": 42, "name": "a-name"}


def _named(*names):
    return [c for c in ALL_CANDIDATES if c.name in set(names)]


def _rounds_with_the_faster_decode(faster, slower, rounds: int = 33) -> int:
    """In how many of `rounds` does the Python harness report `faster` as the faster decode of the two.

    One `measure_one` keeps the least of five runs, and a decode of this record takes some microseconds: each
    candidate is measured in less than a tenth of a millisecond, the one after the other. Where other tests run
    beside this one, a burst of load falls on the one candidate's runs and misses the other's, and then the order
    of the two turns now and then; a shared runner did that. So the two are measured back to back many times,
    the one first and then the other first, and the rounds are counted: what the harness reports is what it
    reports in most of them. The least time over all the rounds would not do: under load that stays, one clean
    run of the one candidate alone moves it.
    """
    count = 0
    for number in range(rounds):
        pair = (faster, slower) if number % 2 else (slower, faster)
        measured = {m.candidate: m for m in (measure_one(c, _RECORD, _VALUE) for c in pair)}
        assert all(m.legal for m in measured.values()), [m.refusal for m in measured.values()]
        count += measured[faster.name].decode_ns < measured[slower.name].decode_ns
    return count


# --- the finding ----------------------------------------------------------------------------


def test_the_oracle_ordering_is_inverted_by_the_native_measurement():
    """§2's warning, as evidence rather than as an argument.

    The Python harness times `json.loads` (C) against a Python DER decoder and concludes
    JER is the faster one. The native harness times two C decoders against each other and
    concludes the opposite, by a wide margin. Same values, same encodings, opposite answer
    — which is precisely why J6 refuses to let an oracle table decide a timing objective.

    The candidate is `JER`, read as BASIC-JER. The oracle's decode of the canonical profile
    also re-encodes the value to prove the document canonical, and the C reader leaves that
    proof to it, so the two rails do the same work on `JER` alone.

    If this test ever fails because the two rails AGREE, that is worth investigating rather
    than relaxing: it would most likely mean the Python DER decoder had been replaced by a
    native one, at which point §2's caveat needs rewriting rather than the test.
    """
    if not native_available():
        return
    pair = _named("DER", "JER")
    named = {candidate.name: candidate for candidate in pair}
    rounds = 33
    faster = _rounds_with_the_faster_decode(named["JER"], named["DER"], rounds)
    assert 2 * faster > rounds, (
        "the Python harness no longer reports JER as the faster decode; §2's caveat and "
        f"this test both need revisiting (JER the faster in {faster} of {rounds} measurements)"
    )

    table = measured_table(_RECORD, _VALUE, target="host", cal_gen=1, candidates=pair)
    rows = {row.candidate: row for row in table.rows}
    assert rows["DER"].decode.median < rows["JER"].decode.median, (
        "the native measurement agrees with the oracle; that would be a real change in "
        "the C rail, not a flaky benchmark"
    )
    # And the two are separable, so this is not a coin flip between overlapping intervals.
    assert not rows["DER"].decode.overlaps(rows["JER"].decode)


def test_a_measured_table_lets_a_timing_objective_be_decided_at_last():
    """The point of the whole exercise: J6's guard stops being a permanent refusal.

    Before this module existed, every timing objective raised `UnmeasuredTarget` because no
    `measured` table could be produced. The same call now returns a certificate.
    """
    if not native_available():
        return
    only = _named("DER", "JER-BCIR-CANONICAL")
    table = measured_table(_RECORD, _VALUE, target="host", cal_gen=1, candidates=only)
    certificate = select_certified(
        _RECORD, _VALUE, table, objective=Objective.DECODE_LATENCY, candidates=only
    )
    assert certificate.selected == "DER"
    assert certificate.provenance == "measured"
    assert certificate.table_digest == table.digest()
    assert certificate.interval_rank_coverage_ppm > 900_000


# --- what is measured, and what is refused ---------------------------------------------------


def test_every_candidate_has_an_explicit_native_decision():
    """Adding a candidate must force a decision here rather than dropping it silently.

    A candidate absent from `NATIVE_OPS` would simply not appear in a measured table, and
    `select_certified` would then refuse objectives for a reason nobody wrote down.
    """
    assert {c.name for c in ALL_CANDIDATES} == set(NATIVE_OPS)
    for name, entry in NATIVE_OPS.items():
        assert isinstance(entry, NativeOp)
        if entry.op is None:
            assert entry.reason, f"{name} is unmeasured with no reason given"


def test_per_and_oer_are_both_refused_by_law_not_by_a_missing_decoder():
    """The correction. This test asserted the opposite when it was written.

    OER's entry read "no C OER decoder exists yet", which called a law an ordinary gap.
    X.696 §6.2 states the same rule as X.691 §7.2 — whoever does not know the type of a
    value cannot tell where anything in its octets begins or ends — so neither has a
    schema-free structural pass to time.

    `runtime/c/bcir_oer.c` now decodes OER natively, and writing it is what exposed the
    mislabel: the decoder is schema-**directed**, while every row in this table is a
    schema-free structural scan. Timing the two against each other would compare unlike
    work and report the difference as an encoding cost, which is the error §2 warns about
    one level up. So the decoder exists AND the row is still absent, for a stated reason.
    """
    for name in (
        "CANONICAL-PER-ALIGNED",
        "CANONICAL-PER-UNALIGNED",
        "BASIC-PER-ALIGNED",
        "BASIC-PER-UNALIGNED",
    ):
        entry = NATIVE_OPS[name]
        assert entry.op is None and entry.permanent, name
        assert "7.2" in entry.reason and "self-delimiting" in entry.reason, name
    for name in ("COER", "BASIC-OER"):
        entry = NATIVE_OPS[name]
        assert entry.op is None and entry.permanent, name
        assert "6.2" in entry.reason, name
        assert "yet" not in entry.reason, f"{name} still describes a law as a temporary gap"
    # The native decoder really is there — the absence is about comparability, not capability.
    assert os.path.exists(os.path.join(_ROOT_C, "bcir_oer.c"))


def test_the_measured_table_contains_only_natively_measured_rows():
    """The refusal that keeps a `measured` label honest.

    A table row for a candidate with no native decoder could only come from a Python
    timing — the very substitution J6 exists to prevent, smuggled in one layer lower.
    """
    if not native_available():
        return
    table = measured_table(_RECORD, _VALUE, target="host", cal_gen=1)
    measured = {row.candidate for row in table.rows}
    expected = {name for name, entry in NATIVE_OPS.items() if entry.op is not None}
    assert measured == expected, sorted(measured ^ expected)
    assert table.provenance == "measured"


def test_an_unmeasurable_candidate_still_blocks_the_objective_that_needs_it():
    """The refusal chain, end to end.

    The table honestly omits COER; `select_certified` then refuses a decode-latency
    decision that would have needed it. Nothing is filled in at either step, and the error
    names what is missing.
    """
    if not native_available():
        return
    only = _named("DER", "COER")
    table = measured_table(_RECORD, _VALUE, target="host", cal_gen=1, candidates=only)
    assert {row.candidate for row in table.rows} == {"DER"}
    try:
        select_certified(
            _RECORD, _VALUE, table, objective=Objective.DECODE_LATENCY, candidates=only
        )
    except UnmeasuredTarget as error:
        assert "COER" in str(error)
    else:
        raise AssertionError("a missing COER row was silently skipped")


def test_a_candidate_that_cannot_carry_the_value_is_skipped_with_its_refusal():
    """Legality still comes first, even in the measurement harness."""
    if not native_available():
        return
    _samples, skipped = run_native_bench(_RECORD, {"id": 1}, candidates=_named("DER"))
    assert "DER" in skipped and "not representable" in skipped["DER"]


# --- the protocol -----------------------------------------------------------------------------


def test_the_harness_builds_warning_clean():
    """Strict warnings, like every other C translation unit in the repository."""
    import tempfile

    if not native_available():
        return
    with tempfile.TemporaryDirectory() as tmp:
        assert build_harness(tmp) is not None


def test_enough_rounds_are_collected_for_an_order_statistic_interval():
    """A narrower table is not a more precise one — the floor is enforced end to end."""
    if not native_available():
        return
    samples, _skipped = run_native_bench(_RECORD, _VALUE, candidates=_named("DER"))
    assert samples and len(samples[0].decode_ns) >= MIN_SAMPLES


def test_too_few_rounds_is_refused_rather_than_averaged():
    """Asking for fewer rounds than the interval needs fails loudly."""
    if not native_available():
        return
    try:
        measured_table(
            _RECORD, _VALUE, target="host", cal_gen=1, rounds=3, candidates=_named("DER")
        )
    except Asn1Error as error:
        assert str(MIN_SAMPLES) in str(error)
    else:
        raise AssertionError("a table was built from three rounds")


def test_the_same_octets_are_timed_every_round():
    """One corpus, identical bytes. A benchmark that regenerated its input would be timing
    the generator, and the octets a candidate produces ARE the candidate."""
    if not native_available():
        return
    first, _ = run_native_bench(_RECORD, _VALUE, candidates=_named("DER", "BER"))
    second, _ = run_native_bench(_RECORD, _VALUE, candidates=_named("DER", "BER"))
    assert {s.candidate: s.octets for s in first} == {s.candidate: s.octets for s in second}


def test_the_measurement_is_stable_enough_to_separate_what_it_claims_to_separate():
    """Repeatability, as the gate asks — checked by re-running, not asserted.

    Two independent runs must reach the same verdict about which candidate is faster. A
    protocol whose answer changed between runs would be reporting scheduler noise with a
    confidence interval attached, which is worse than reporting nothing.
    """
    if not native_available():
        return
    only = _named("DER", "JER-BCIR-CANONICAL")
    verdicts = []
    for _ in range(2):
        table = measured_table(_RECORD, _VALUE, target="host", cal_gen=1, candidates=only)
        rows = {r.candidate: r for r in table.rows}
        verdicts.append(rows["DER"].decode.median < rows["JER-BCIR-CANONICAL"].decode.median)
    assert verdicts[0] == verdicts[1], "two runs disagreed about which decode is faster"


def test_a_measured_table_is_content_addressed_and_generation_tagged():
    """It is data with an identity, so a certificate can bind to it."""
    if not native_available():
        return
    table = measured_table(_RECORD, _VALUE, target="alpha", cal_gen=7, candidates=_named("DER"))
    assert (table.target, table.cal_gen, table.provenance) == ("alpha", 7, "measured")
    rebuilt = EncodingCostTable(target="alpha", cal_gen=7, provenance="measured", rows=table.rows)
    assert rebuilt.digest() == table.digest()


# --- the encode column, and why it is not the decode table's mirror ------------------------


def test_the_recorded_encode_partition_matches_the_encoders_themselves():
    """`ENCODE_OPS` is derived-checkable, not a comment.

    The table above records which candidates have a schema-free encoder. That is a claim
    about the oracle's own code, so it is checked against the oracle's own code — a table
    that drifted from the encoders would be worse than no table, because it would be
    consulted.
    """
    observed = observed_encode_partition()
    assert {name: op.schema_free for name, op in ENCODE_OPS.items()} == observed
    assert set(ENCODE_OPS) == {c.name for c in ALL_CANDIDATES}, (
        "every candidate needs an encode verdict, or the column has a silent hole"
    )


def test_only_the_x690_family_can_be_encoded_without_a_schema():
    """The finding, as a fact rather than as prose.

    X.690 is self-describing in *both* directions: a TLV tree carries its own tags and
    lengths, so `encode_der` takes a value and no type and a re-emit is the whole operation.
    Every other candidate needs the type — X.697 §27.3.2 puts member identifiers in a JER
    document and identifiers live only in the schema.
    """
    free = {name for name, op in ENCODE_OPS.items() if op.schema_free}
    assert free == {"DER", "BER"}
    # The complete operation, not a stand-in: octets in, tree, octets out, byte-identical.
    source = encode_der([1, 2, b"abc"])
    assert encode_tlv(decode_one(source)) == source
    # And the JER encoder refuses without a type rather than inventing identifiers.
    try:
        encode_jer(None, {"id": 1})
    except Asn1Error as error:
        assert "schema type" in str(error)
    else:
        raise AssertionError("JER must not encode without a schema")


def test_the_encode_and_decode_absences_are_different_absences():
    """The asymmetry that decides what an encode harness has to be.

    PER and OER are permanently absent from the *decode* table because X.691 §7.2 and
    X.696 §6.2 say the structure cannot be recovered without the type. Neither says anything
    about the write side, so both are perfectly encodable *given a plan* — while JER, which
    the decode table measures, is not encodable without one. A schema-free encode harness
    would therefore produce a two-row table with JER missing, which reads as an unfinished
    implementation rather than as the law it is.
    """
    decode_permanent = {name for name, op in NATIVE_OPS.items() if op.permanent}
    encode_directed = {name for name, op in ENCODE_OPS.items() if not op.schema_free}
    assert decode_permanent < encode_directed, "encode should be the stricter partition"
    # The two candidates that are measurable one way and not the other.
    assert {"JER", "JER-BCIR-CANONICAL"} <= encode_directed - decode_permanent
    # And the ones absent from decode are NOT absent for a write-side reason.
    for name in decode_permanent:
        assert (
            "not self-delimiting" in NATIVE_OPS[name].reason
            or "structure" in NATIVE_OPS[name].reason
        )
        assert "self-delimiting" not in ENCODE_OPS[name].reason


# --- E2: the native encode column ------------------------------------------------------------


def test_the_encode_column_is_measured_natively_and_covers_oer_and_per():
    """The payoff of E1/E2: OER **and PER** encode numbers the DECODE table can never hold.

    X.696 §6.2 denies OER a schema-free decode forever, and X.691 §7.2 denies PER one for a
    different reason — a PER encoding is not self-delimiting at all. Both clauses are about
    *reading*. They say nothing about the write side, where an encoder is handed the type
    either way, so the encode column reaches two rows the decode column is permanently
    barred from.

    PER contributes **four** rows rather than one: ALIGNED/UNALIGNED is a real cost trade and
    CANONICAL/BASIC decides §19.5's DEFAULT rule, so one row for the pair would report one
    number for two encodings.
    """
    if not native_available():
        return
    samples, skipped = run_native_encode_bench(_RECORD, _VALUE)
    assert set(samples) >= {
        "DER",
        "BER",
        "JER",
        "COER",
        "CANONICAL-PER-ALIGNED",
        "CANONICAL-PER-UNALIGNED",
        "BASIC-PER-ALIGNED",
        "BASIC-PER-UNALIGNED",
    }, sorted(samples)
    for name, rounds in samples.items():
        assert len(rounds) >= MIN_SAMPLES, f"{name}: {len(rounds)} rounds"
        assert all(value >= 0 for value in rounds)
    # Whatever is still skipped is skipped for a STATED reason rather than missing silently.
    for name in skipped:
        assert ENCODE_OPS[name].reason, name


def test_ber_encodes_faster_than_der_because_the_standard_says_it_may():
    """A cost difference the standard predicts, not an artefact of this implementation.

    X.690 §10.1 forbids DER the indefinite length form, so a DER encoder must know each
    constructed length before writing its header — two passes, or a shift. §8.1.3.6 lets BER
    leave the length open and close with an EOC, so it needs one pass and no scratch. The
    gap between the two rows is therefore a property of the encodings.

    Asserted on each encoding's LOWER ENVELOPE -- its fastest round -- over rounds that time
    only these two, back to back. Contention, preemption and a neighbour's cache traffic can
    only add time to a round, never remove it, so the fastest round is the estimate closest to
    the encoding's own cost, and a loaded runner moves it least. The medians this test used to
    compare are where load lands: once, on a shared runner, BER's median read 108 ns against
    DER's 95 (2026-11-07, `BCIR oracle 1/2 on LLVM 23` on #823, which touches no ASN.1 code;
    its re-run passed). On the development host BER's fastest round is about 38 ns against DER's
    61, BER is the faster of the pair in every round, and two busy loops sharing its CPU moved
    the medians about twice as far as the fastest rounds.

    The intervals are still not required to separate: on a contended runner they will
    sometimes overlap, and widening the claim to non-overlap would make this test report the
    runner's load as an encoding fact. An extra pass on BER's side does fail it: that makes
    BER do DER's work, and its fastest round no longer beats DER's.
    """
    if not native_available():
        return
    samples, _ = run_native_encode_bench(
        _RECORD, _VALUE, rounds=4 * MIN_SAMPLES + 13, candidates=_named("DER", "BER")
    )
    der, ber = samples["DER"], samples["BER"]
    assert len(der) == len(ber) >= 4 * MIN_SAMPLES, (len(der), len(ber))
    faster = sum(b <= d for b, d in zip(ber, der))
    assert min(ber) <= min(der), (
        f"BER's fastest round {min(ber)}ns did not beat DER's {min(der)}ns; §8.1.3.6 says it "
        f"should (BER was the faster of the pair in {faster} of {len(ber)} rounds)"
    )


def test_a_measured_table_now_carries_a_real_encode_interval():
    """It used to copy the decode figure, because the C rail had no encoder. It has one."""
    if not native_available():
        return
    table = measured_table(
        _RECORD, _VALUE, target="host", cal_gen=1, candidates=_named("DER", "BER")
    )
    rows = {row.candidate: row for row in table.rows}
    assert set(rows) == {"DER", "BER"}
    # The two axes are now independent measurements, so demanding they differ would be
    # asserting on noise; what must hold is that both are real intervals over real samples.
    for row in rows.values():
        assert row.encode.samples >= MIN_SAMPLES and row.decode.samples >= MIN_SAMPLES
        assert row.encode.low <= row.encode.median <= row.encode.high


def test_oer_has_an_encode_row_but_still_no_two_axis_row():
    """`CostRow` needs both axes, and OER can never close the decode half.

    Refusing to fabricate the missing half is the same discipline §6.2 applies one level up:
    the number that exists is available, and the row that would need an invented number is
    not produced.
    """
    if not native_available():
        return
    samples, _ = run_native_encode_bench(_RECORD, _VALUE)
    assert "COER" in samples and len(samples["COER"]) >= MIN_SAMPLES
    table = measured_table(_RECORD, _VALUE, target="host", cal_gen=1)
    assert "COER" not in {row.candidate for row in table.rows}
    assert NATIVE_OPS["COER"].permanent and ENCODE_OPS["COER"].native_op == "coer"


# --- the schema-directed decode table, which is a second table and not a column ------------


def test_the_two_decode_tables_answer_different_questions_and_cannot_be_confused():
    """`measured_table` asks *can these octets be walked with no type in hand* — a
    trust-boundary cost. `directed_decode_table` asks *what does decode cost in deployment,
    where the type is always known*. Both are true and neither substitutes for the other.

    `decode_kind` is inside the table's digest rather than beside it, so a certificate bound
    to one can never be mistaken for a certificate bound to the other. Same argument that
    moves ECN's `SYNTAX_VERSION` when a spelling changes what a decoder reads.
    """
    if not native_available():
        return
    directed = directed_decode_table(_RECORD, _VALUE, target="host", cal_gen=1)
    free = measured_table(_RECORD, _VALUE, target="host", cal_gen=1)

    assert directed.decode_kind == "schema-directed"
    assert free.decode_kind == "schema-free"
    assert directed.digest() != free.digest(), (
        "two tables answering different questions must not share a digest"
    )

    # The rows are disjoint, and that is the clause rather than a coincidence: X.696 §6.2
    # bars OER from the schema-free table, and the X.690/X.697 candidates have no
    # plan-driven decoder in the C rail to put them in the directed one.
    directed_names = {r.candidate for r in directed.rows}
    free_names = {r.candidate for r in free.rows}
    assert directed_names == {"COER", "CANONICAL-PER-ALIGNED", "CANONICAL-PER-UNALIGNED"}
    # Disjoint, and that is the clause rather than a coincidence: every candidate here is one
    # X.696 §6.2 or X.691 §7.2 denies a schema-free decode, so none of them can appear in a
    # table built by walking octets without a type.
    assert not (directed_names & free_names), directed_names & free_names


def test_oer_gains_a_two_axis_row_it_could_never_have_had():
    """The point of the whole exercise. `CostRow` needs an encode *and* a decode interval;
    CANONICAL-OER has always had the encode number and never a decode one, because §6.2 denies
    it a schema-free decode permanently. A schema-directed decode closes the row."""
    if not native_available():
        return
    row = next(
        r
        for r in directed_decode_table(_RECORD, _VALUE, target="host", cal_gen=1).rows
        if r.candidate == "COER"
    )
    assert row.encode.median > 0 and row.decode.median > 0
    assert row.octets == len(_named("COER")[0].encode(_RECORD, _VALUE))


def test_a_table_is_exactly_one_of_the_two_kinds():
    """Not a flag with a default that could drift — a value the constructor checks."""
    rows = (
        CostRow(
            candidate="COER",
            octets=9,
            encode=interval_of([10] * MIN_SAMPLES),
            decode=interval_of([10] * MIN_SAMPLES),
        ),
    )
    EncodingCostTable(
        target="t", cal_gen=1, provenance="measured", rows=rows, decode_kind="schema-directed"
    )
    try:
        EncodingCostTable(
            target="t", cal_gen=1, provenance="measured", rows=rows, decode_kind="whichever"
        )
    except Asn1Error as error:
        assert "schema-free or schema-directed" in str(error), str(error)
    else:
        raise AssertionError("an unnamed decode_kind was accepted")


def test_the_field_array_refuses_a_member_it_cannot_map():
    """A decode timed against the wrong field array is a real number for the wrong work,
    which is worse than no number. §X.696's kinds are enumerated, so anything outside them is
    an `Asn1Error` naming the member rather than a guessed field."""
    from bcir.asn1.encode_plan import compile_encode_plan

    plan = compile_encode_plan(_RECORD, module="bench", type_name="Bench")
    fields = oer_fields_for(plan)
    # Eight octets per member, and _RECORD has two.
    assert len(fields) == 16
    assert fields[0] == 0  # BCIR_OER_INTEGER for `id`
    assert fields[8] == 4  # BCIR_OER_VAR_OCTETS for `name`

    nested = Sequence((Component("inner", _RECORD),))
    try:
        oer_fields_for(compile_encode_plan(nested, module="b", type_name="B"))
    except Asn1Error as error:
        assert "no field kind" in str(error), str(error)
    else:
        raise AssertionError("an unmappable member was silently given a field kind")


def test_the_directed_table_reports_why_each_candidate_is_absent():
    """Nine of ten candidates have no schema-directed row, and the reasons are *different
    kinds* of reason — which is why they are recorded per candidate rather than as one note.

    This test used to assert that PER's absence was a **gap** — `bcir_per.h` was a bit reader,
    and X.691 §7.2 bars only the schema-*free* decode, so a plan-driven PER decoder was
    buildable work rather than a prohibition. It was built, so PER is no longer absent at all
    and the remaining reasons are of two kinds:

    * **A law.** DER belongs in the schema-free table, because X.690 candidates can be walked
      without a type. That will never move.
    * **A duplicate.** BASIC-PER and BASIC-OER encode what the canonical decoders already
      accept, so a row for either would time the same decoder twice and report it as a second
      measurement.

    The distinction is why the reasons are recorded per candidate rather than as one note: a
    single "not supported" would have flattened a gap that closed into laws that cannot.
    """
    if not native_available():
        return
    _, skipped = run_native_directed_decode_bench(_RECORD, _VALUE)
    for present in ("COER", "CANONICAL-PER-ALIGNED", "CANONICAL-PER-UNALIGNED"):
        assert present not in skipped, f"{present} has a directed decoder now"
    assert "schema-free" in skipped["DER"]
    assert "same decoder twice" in skipped["BASIC-PER-ALIGNED"]
    assert "same decoder twice" in skipped["BASIC-OER"]


def test_an_extensible_root_is_timed_decoding_what_it_claims_to():
    """Both rules lead an extensible type's preamble with an extension bit (X.691 §19.1,
    X.696 §16.2.2), and neither field table can say a type is extensible -- a field describes
    a component. The harness passed zero for it unconditionally, so an extensible root was
    timed with its presence bits read one position early: a decode that failed at once, and
    a perfectly good-looking number for it, because a timed decoder's status only feeds the
    sink. Now the verb carries the flag (`dircasex`) and every directed case is decoded once,
    untimed, and must succeed over the whole encoding before anything is timed.

    Driven both ways: the extensible root is measured on all three decoders, and the SAME
    octets handed over as a non-extensible case are refused by name rather than timed.
    """
    import subprocess
    import tempfile

    from bcir.asn1.constraints import ValueRange
    from bcir.asn1.native_bench import build_harness, oer_fields_for
    from bcir.asn1.encode_plan import compile_encode_plan

    if not native_available():
        return
    byte = Primitive(Universal.INTEGER, "I", constraint=ValueRange(0, 255))
    kind = Sequence(
        (Component("a", byte, optional=True), Component("b", byte)),
        name="Extensible",
        extensible=True,
    )
    value = {"a": 5, "b": 6}
    samples, skipped = run_native_directed_decode_bench(kind, value, rounds=MIN_SAMPLES)
    for present in ("COER", "CANONICAL-PER-ALIGNED", "CANONICAL-PER-UNALIGNED"):
        assert present in samples and present not in skipped, (present, skipped)

    plan = compile_encode_plan(kind, module="bench", type_name="Bench")
    octets = _named("COER")[0].encode(kind, value)
    with tempfile.TemporaryDirectory() as tmp:
        binary = build_harness(tmp)
        assert binary is not None
        lines = f"rounds 1 {MIN_SAMPLES} 4\ndircase COER coer-d {oer_fields_for(plan).hex()} {octets.hex()}\nrun\n"
        proc = subprocess.run([binary], input=lines, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0, "a plan that misreads its octets was timed"
    assert "decode-failed COER" in proc.stdout, proc.stdout


def test_the_directed_field_tables_read_the_constraint_the_plan_records():
    """`oer_fields_for` and `per_fields_for` predate plan version 3, which moved a member's
    constraint into `node.constraint`. They kept reading attributes no node has any more, so
    every INTEGER was declared unconstrained and variable-size and every string unbounded:
    `INTEGER (0..255)` -- one octet in OER, eight bits in PER -- was decoded as a length
    determinant it never had. The corpus had no constrained member, and a timed decode's
    status only feeds the sink, so the bench timed that misread for as long as it existed.

    The field tables now come from the emitter's predicates, and the schema here has every
    shape they select: a fixed word, a signed word, a SIZE-fixed string, a SIZE-ranged one and
    an unconstrained INTEGER. Each candidate must clear the harness's untimed decode -- the
    whole encoding, status OK -- before it is timed at all.
    """
    from bcir.asn1.constraints import Size, ValueRange
    from bcir.asn1.encode_plan import compile_encode_plan
    from bcir.asn1.native_bench import per_fields_for

    def octets(low, high):
        return Primitive(Universal.OCTET_STRING, "O", constraint=Size(ValueRange(low, high)))

    kind = Sequence(
        (
            Component("u8", Primitive(Universal.INTEGER, "I", constraint=ValueRange(0, 255))),
            Component("s16", Primitive(Universal.INTEGER, "I", constraint=ValueRange(-300, 300))),
            Component("key", octets(32, 32)),
            Component("ssp", octets(1, 31), optional=True),
            Component("n", Primitive(Universal.INTEGER)),
        ),
        name="Shapes",
    )
    value = {"u8": 200, "s16": -7, "key": bytes(range(32)), "ssp": b"\x01\xff", "n": 1 << 40}
    plan = compile_encode_plan(kind, module="bench", type_name="Bench")
    assert oer_fields_for(plan).hex() == (
        "0001000000000000"  # u8: a one-octet unsigned word (X.696 10.3 b)
        "0002010000000000"  # s16: a two-octet signed word (10.4 c)
        "0300000020000000"  # key: SIZE(32), no length determinant (14.1)
        "0400000100000000"  # ssp: optional, length-prefixed (14.2)
        "0000010000000000"  # n: unconstrained, variable-size signed (10.4 e)
    )
    # `ssp` carries its SIZE whole -- `lb` 1 and, under CONSTRAINED, `ub` 31 -- beside 11.9.3.3's
    # constrained-length bound in the `fixed` slot, so the decoder holds the SIZE on every form.
    assert (
        per_fields_for(plan)
        == "0:2:0:255:0:0,0:2:-300:300:0:0,3:0:0:0:32:0,4:2:1:31:31:1,0:0:0:0:0:0"
    )
    if not native_available():
        return
    samples, skipped = run_native_directed_decode_bench(kind, value, rounds=MIN_SAMPLES)
    for present in ("COER", "CANONICAL-PER-ALIGNED", "CANONICAL-PER-UNALIGNED"):
        assert present in samples and present not in skipped, (present, skipped)


def test_a_constraint_a_plan_field_cannot_carry_is_refused_by_name():
    """The PER field has no extension bit and reads octets, so an extensible value or SIZE
    constraint and a known-multiplier string (characters of `b` bits, X.691 30.5) are
    refusals naming the clause -- never a table that would time the wrong work."""
    from bcir.asn1.constraints import Extensible, Size, ValueRange
    from bcir.asn1.encode_plan import compile_encode_plan
    from bcir.asn1.native_bench import per_fields_for

    cases = [
        ("13.1", Primitive(Universal.INTEGER, "I", constraint=Extensible(ValueRange(0, 7)))),
        (
            "17.3",
            Primitive(Universal.OCTET_STRING, "O", constraint=Extensible(Size(ValueRange(1, 4)))),
        ),
        ("no field kind", Primitive(Universal.IA5_STRING, "IA5String")),
    ]
    for clause, node in cases:
        plan = compile_encode_plan(
            Sequence((Component("v", node),), name="R"), module="b", type_name="B"
        )
        try:
            per_fields_for(plan)
            raise AssertionError(f"{clause}: a field table was built")
        except Asn1Error as error:
            assert clause in str(error), error


def test_the_gate_and_the_harness_link_the_same_sources():
    """`native_bench._SOURCES` and what the `#asn1bench` gate links are two lists that must
    agree, and nothing made them.

    They drifted the moment `bcir_oer.c` joined one of them: the Python harness built fine and
    the C gate failed with an undefined reference to `bcir_oer_decode_sequence` — a link error,
    minutes into a slow gate, for a one-word omission. This asserts the agreement in the fast
    tier instead. The gate's list is the manifest closure of `tools/bcir_asn1_bench`, which BCIR
    Make links (BUILD-8).
    """
    from bcir.asn1.native_bench import _SOURCES
    from bcir.tests.gate_links import assert_fixture_links

    assert_fixture_links("tools", "bcir_asn1_bench", _SOURCES)


def test_the_directed_table_now_has_something_to_select_against():
    """The whole point of the plan-driven PER decoder.

    PR #719 built `directed_decode_table` as a second table because X.696 §6.2 denies OER a
    schema-free decode permanently, and `CostRow` needs both axes. It had **one** row, which
    made "selects OER on decode latency" true and *vacuous*: a selection over one candidate is
    not a selection.

    X.691 §7.2 bars only the schema-**free** decode of PER, so the missing rows were a gap in
    this repository rather than a prohibition in the standard — and closing it needed no
    hardware, which is why it outranked every other phase-H item.
    """
    from bcir.asn1.native_bench import directed_decode_table

    if not native_available():
        return
    table = directed_decode_table(_RECORD, _VALUE, target="host", cal_gen=1)
    assert table.decode_kind == "schema-directed"
    names = {row.candidate for row in table.rows}
    assert "COER" in names
    assert {"CANONICAL-PER-ALIGNED", "CANONICAL-PER-UNALIGNED"} <= names, names
    # Every row carries BOTH axes, which is what the schema-free table could never give OER.
    for row in table.rows:
        assert row.encode.median > 0 and row.decode.median > 0, row


def test_the_two_per_variants_are_timed_separately_because_they_differ_everywhere():
    """ALIGNED and UNALIGNED are one field table and two decoders.

    `bcir_per_align` is the only difference at a field boundary — but it is at *every*
    boundary, so a rail that timed one and reported it for both would be reporting a number it
    never measured. They get separate rows and separate ops for that reason.
    """
    from bcir.asn1.native_bench import DIRECTED_DECODE_OPS

    assert DIRECTED_DECODE_OPS["CANONICAL-PER-ALIGNED"] == "per-d-aligned"
    assert DIRECTED_DECODE_OPS["CANONICAL-PER-UNALIGNED"] == "per-d-unaligned"
    assert (
        DIRECTED_DECODE_OPS["CANONICAL-PER-ALIGNED"]
        != DIRECTED_DECODE_OPS["CANONICAL-PER-UNALIGNED"]
    )


def test_the_per_field_table_refuses_a_member_it_cannot_map():
    """Same discipline as `oer_fields_for`: a member outside the stated subset raises rather
    than becoming a guessed field, because a decode timed against the wrong field array is a
    real number for the wrong work."""
    from bcir.asn1.native_bench import per_fields_for
    from bcir.asn1.encode_plan import compile_encode_plan

    plan = compile_encode_plan(_RECORD, module="t", type_name="T")
    text = per_fields_for(plan)
    # kind:bounds:lb:ub:fixed:optional, one per member, and nothing else.
    assert all(len(field.split(":")) == 6 for field in text.split(",")), text

    nested = Sequence((Component("inner", _RECORD),), name="Outer")
    try:
        per_fields_for(compile_encode_plan(nested, module="t", type_name="Outer"))
    except Asn1Error as error:
        assert "no field kind" in str(error), str(error)
    else:
        raise AssertionError("a member outside the stated subset was mapped anyway")
