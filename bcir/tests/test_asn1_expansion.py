"""What a module's definitions stand for: how much it is counted as, the bound on it, and the work of reading them.

Each line of a module may have the next one twice, so a few lines can stand for more types, values and elements of
constraints than any machine holds. The front end counts what it makes, and refuses a module past a bound of its own
(`lower._MAX_EXPANSION`). The count is a matter of the definitions and not of how they came to be read: it is as much in
every order of the assignments, and for modules that are read together as much in every order of those too. And it bounds
the work, because what is not counted is done once: a definition that is long and means no more than it says is read in
steps in proportion to its length. That is held here without a clock, by the lines of this package that Python runs.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import itertools
import math
import os
import random
import sys

from bcir.frontends.asn1 import corpus, lexer, lower_modules
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError
from bcir.frontends.asn1.parser import parse_module
from bcir.tests import asn1_expansion_fixtures as ef
from bcir.tests.asn1_lower_fixtures import orders
from bcir.tests.asn1_order_gen import link_modules

lowering = importlib.import_module(
    "bcir.frontends.asn1.lower"
)  # the package has a function of that name

_MANY = 4 if os.environ.get("BCIR_THOROUGH") == "1" else 1
#: Where the code of this package is.
_PACKAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "")


@contextlib.contextmanager
def _at_most(amount: int):
    """While modules are read, the bound is `amount`."""
    was = lowering._MAX_EXPANSION
    lowering._MAX_EXPANSION = amount
    try:
        yield
    finally:
        lowering._MAX_EXPANSION = was


def _size(*texts: str) -> int:
    """How much modules that are read together stand for together; which of them is counted something that two ask for is
    a matter of which asks first."""
    parsed = [parse_module(text, "x") for text in texts]
    return sum(one.size for one in lower_modules({one.name: one for one in parsed}).values())


def _refused(text: str, amount: int, name: str = "M") -> bool:
    """Whether a module is refused for what it stands for, and in the words for that."""
    try:
        _size(text)
    except Asn1SemanticError as refusal:
        said = f"module {name}: its definitions stand for more than {amount} types, values and elements of constraints"
        assert str(refusal) == said, str(refusal)
        return True
    return False


def test_what_the_definitions_of_a_module_stand_for():
    """Each thing that is counted, where it is counted and how much it is: in either order of the lines, and with a bound
    of just that much the module is read, with one less it is refused."""
    for size, what, body in ef.SIZES:
        for lines in (body.split("\n"), body.split("\n")[::-1]):
            text = ef.module(lines)
            assert _size(text) == size, (what, size, _size(text), text)
            with _at_most(size):
                assert not _refused(text, size), (what, size)
            if size:
                with _at_most(size - 1):
                    assert _refused(text, size - 1), (what, size)


def test_it_is_as_much_in_every_order():
    for what in ef.ORDERS:
        sizes: tuple[set, set] = set(), set()
        for modules in ef.in_orders(what, 16 * _MANY):
            sizes[len(modules) - 1].add(_size(*(text for _, text in modules)))
        assert [len(each) for each in sizes] == [1, 1], (what, sizes)


def test_what_has_to_wait_is_counted_once():
    """What is read up to where it needs something that is still being read is read again after that: in every order of the
    assignments it is as much, and what is counted on the way is no more, whatever was kept, or put off, before."""
    for what, sets in ef.waiting().items():
        read = [[text for _, text in modules] for modules in sets]
        sizes = {_size(*texts) for texts in read}
        assert len(sizes) == 1, (what, sizes)
        if len(sets[0]) == 1:
            (size,) = sizes
            for (text,) in read[:: 1 if len(read) <= 6 else 5]:
                with _at_most(size):
                    assert not _refused(text, size), (what, size, text)
                with _at_most(size - 1):
                    assert _refused(text, size - 1), (what, size, text)


def test_what_is_read_for_a_module_counts_for_that_module():
    """Of modules that are read together each stands for what it asks for, in whichever module that is written, and it is
    the one that passes the bound where that is too much. Of which a module may be asked for more after it was read."""
    for what, modules in ef.TOGETHER.items():
        for turn in (1, -1):
            texts = {name: ef.module(modules[name][1], name) for name in list(modules)[::turn]}
            expected = {name: modules[name][0] for name in texts}
            parsed = {name: parse_module(text, "x") for name, text in texts.items()}
            sizes = {name: one.size for name, one in lower_modules(parsed).items()}
            assert sizes == expected, (what, list(texts), sizes)
            sources = [corpus.Module("s", *each) for each in texts.items()]
            corpus.census(sources, lowered_out=(made := {}))
            assert {f"s/{name}": size for name, size in expected.items()} == {
                key: one.size for key, one in made.items()
            }, (what, list(texts))
            name, amount = max(expected, key=expected.get), max(expected.values()) - 1
            with _at_most(amount):
                rows = corpus.census(sources)
            other = next(each for each in texts if each != name)
            assert {key: row.get("message") for key, row in rows.items()} == {
                f"s/{name}": f"module {name}: its definitions stand for more than {amount} types, values and "
                "elements of constraints",
                f"s/{other}": f"imports {name} (s/{name}), which is refused",
            }, (what, list(texts), rows)


def test_what_is_taken_of_a_module_read_before_is_read_once():
    """The census reads each module after those that it imports from, in whatever order they are given."""
    for what, modules in ef.TAKEN.items():
        expected = {f"s/{name}": size for name, (size, _lines) in modules.items()}
        for order in itertools.permutations(modules):
            sources = [
                corpus.Module("s", name, ef.module(modules[name][1], name)) for name in order
            ]
            rows = corpus.census(sources, lowered_out=(made := {}))
            assert {key: one.size for key, one in made.items()} == expected, (what, order, rows)


def test_the_bound_is_what_the_front_end_says_it_is():
    assert _size(ef.standing_for(2**19)) == 2**19
    assert _refused(ef.standing_for(2**19 + 1), 2**19)


def test_a_module_is_refused_exactly_where_it_passes_the_bound():
    """Random modules in some orders of their assignments, and the halves of them whose other half is not there: with a bound
    of just what it stands for each is read, and with one less it is refused. So nothing is counted on the way that is not
    in the end, not what has to wait and is read again, nor what is passed over because it is not there."""
    seen = {"whole": 0, "half": 0}
    for at, made in enumerate(link_modules(96 * _MANY, seed=780, back=0.2)):
        rng, names = random.Random(at), list(made.lines)
        first, sizes = {name for name in names if rng.random() < 0.5}, {}
        for order in orders(names, 3, rng):
            halves = made.cut(first, order, named=rng.random() < 0.5)
            for what, (name, text) in [("whole", ("M", made.module(order))), *enumerate(halves)]:
                try:
                    size = _size(text)
                except (
                    Asn1SemanticError
                ):  # it leads to itself, or what it needs at once is not there
                    continue
                sizes.setdefault(what, set()).add(size)
                with _at_most(size):
                    assert not _refused(text, size, name), (what, size, text)
                if size:
                    with _at_most(size - 1):
                        assert _refused(text, size - 1, name), (what, size, text)
                    seen["whole" if what == "whole" else "half"] += 1
        assert all(len(each) == 1 for each in sizes.values()), (at, sizes)
    assert min(seen.values()) > 100 * _MANY, seen


@functools.cache
def _is_ours(source: str) -> bool:
    return os.path.abspath(source).startswith(_PACKAGE)


def _work(call) -> int:
    """How much `call` is, on any machine: the lines of this package that Python runs, and the calls and returns. (Those
    of its own library are no measure: `decimal` is some lines for each digit in a Python that was built without libmpdec,
    and none in another.)"""
    steps = 0

    def step(frame, event, arg):
        nonlocal steps
        if not _is_ours(frame.f_code.co_filename):
            return None
        steps += 1
        return step

    was = sys.gettrace()
    sys.settrace(step)
    try:
        call()
    finally:
        sys.settrace(was)
    return steps


def test_definitions_that_have_the_next_one_twice_are_refused_before_they_are_made():
    """The forms double: with two more definitions they stand for some four times as much. So a few dozen are refused, and
    what is done until then is in proportion to the bound and not to what they stand for, which here is eight times the
    bound or more."""
    for what, lines in ef.DOUBLED.items():
        sizes = [_size(ef.module(lines(depth))) for depth in range(2, 10, 2)]
        steps = [more - less for less, more in zip(sizes, sizes[1:])]
        assert all(3 < more / less < 6 for less, more in zip(steps, steps[1:])), (what, sizes)
        for amount in (2048, 4096 * _MANY):
            depth = 8 + max(0, math.ceil(math.log2(8 * amount / steps[-1])))
            for order in (lines(depth), lines(depth)[::-1]):
                text = ef.module(order)
                with _at_most(amount):
                    assert _refused(text, amount), (what, amount)
                    work = _work(lambda text=text, amount=amount: _refused(text, amount))
                assert work < 400 * amount, (what, amount, work)


def test_what_is_made_once_is_known_by_a_few_characters():
    """Templates that hand each of their actuals on twice: the text of an instance would have twice that of the one it is
    made with. What it is looked up by has a digest of a long part, and is as short at every depth."""
    for what in (
        "types that are actuals",
        "value sets that are actuals",
        "values that are actuals",
    ):
        for depth in (4, 8):
            lowerer = lowering.Lowerer(parse_module(ef.module(ef.DOUBLED[what](depth)), "x"))
            lowerer.run()
            keys = [
                key
                for held in vars(lowerer).values()
                if isinstance(held, dict)
                for key in held
                if isinstance(key, str)
            ]
            assert len(keys) > depth, (what, depth, keys)
            assert max(map(len, keys)) < 200, (what, depth, max(keys, key=len)[:300])


def test_what_is_only_looked_at_is_held_to_the_bound_too():
    """It is no part of what the module stands for, and is given up once it is as much as the bound: until then the module
    is refused for what is wrong with it, which is two components of one name."""
    wrong = "T0: 'x' names two components (X.680 25.14)"
    for depth, said in ((1, wrong), (6, wrong), (14, None)):
        text = ef.module(ef.looked_at(depth))
        with _at_most(2048):
            if said is None:
                assert _refused(text, 2048)
                assert _work(lambda text=text: _refused(text, 2048)) < 400 * 2048
            else:
                try:
                    _size(text)
                    raise AssertionError(depth)
                except Asn1SemanticError as refusal:
                    assert str(refusal) == said, (depth, str(refusal))


def test_definitions_that_name_the_next_one_twice_and_have_it_once():
    for what, lines in ef.NAMED_TWICE.items():
        for turn in (1, -1):
            sizes = [_size(ef.module(lines(depth)[::turn])) for depth in (8, 16, 24)]
            assert sizes[2] - sizes[1] == sizes[1] - sizes[0] > 0, (what, turn, sizes)


def _size_after(*texts: str) -> int:
    """How much modules stand for of which each is read after those that it imports from, as the census has them."""
    sources = [corpus.Module("s", text.split()[0], text) for text in texts]
    rows = corpus.census(sources, lowered_out=(made := {}))
    assert len(made) == len(texts), rows
    return sum(one.size for one in made.values())


def _in_proportion(forms, many: int = 8 * _MANY, size=_size) -> None:
    """Each form with so many parts, with twice and with three times as many: the third step from one to the next is as
    long as the second, but for what is counted as more. (What is read once in a process is read before.)"""
    for name, form in forms.items():
        texts = [form(many * times) for times in (1, 2, 3)]
        texts = [(each,) if isinstance(each, str) else each for each in texts]
        sizes = [size(*each) for each in texts]
        less, more, most = (_work(lambda each=each: size(*each)) for each in texts)
        bend, counted = most - 2 * more + less, sizes[2] - 2 * sizes[1] + sizes[0]
        assert bend <= many + 300 * counted, (name, bend, counted, (less, more, most), sizes)


#: The parts of `asn1_expansion_fixtures.PARTS` whose uses each of the next four tests goes through.
_MEMBERS = (
    "components",
    "a SET's components",
    "added components",
    "components with a DEFAULT",
    "alternatives",
)
_NUMBERS = "items", "added items", "named numbers", "named bits"
_ELEMENTS = "numbers", "ranges", "real numbers", "strings", "characters", "sizes"
_ROWS = "a column's cells", "a table's rows"


def _uses_of(*parts: str) -> dict:
    return {name: text for name, text in ef.wide().items() if name.rpartition(": ")[0] in parts}


def test_uses_of_a_type_of_many_components_or_alternatives_are_read_in_proportion():
    _in_proportion(_uses_of(*_MEMBERS))


def test_uses_of_a_type_of_many_named_numbers_are_read_in_proportion():
    _in_proportion(_uses_of(*_NUMBERS))


def test_uses_of_a_type_with_a_long_constraint_are_read_in_proportion():
    _in_proportion(_uses_of(*_ELEMENTS))


def test_a_range_of_a_million_characters_is_read_as_one_of_a_few_is():
    """It is told by its ends, and no character of it is gone through."""
    texts = [ef.module([f'T ::= UTF8String (FROM ("a"..{end}))']) for end in ('"z"', "MAX")]
    assert _size(texts[0]) == _size(texts[1])
    few, many = (_work(lambda text=text: _size(text)) for text in texts)
    assert many <= few + 100, (few, many)


def test_uses_of_a_table_of_many_rows_are_read_in_proportion():
    _in_proportion(_uses_of(*_ROWS))


def test_what_many_objects_say_alike_is_read_once():
    _in_proportion(_uses_of("objects that say the same"))


def test_long_definitions_are_read_in_proportion():
    forms = ef.wide()
    others = {name: text for name, text in forms.items() if name in ef.MANY or name in ef.TAGGED}
    assert sorted(ef.PARTS) == sorted(_MEMBERS + _NUMBERS + _ELEMENTS + _ROWS)
    uses = sum(map(len, map(_uses_of, ef.PARTS)))
    assert len(others) + uses + len(ef.ALIKE) + len(ef.CHAINS) == len(forms)
    _in_proportion(others)


def test_chains_of_definitions_are_read_in_proportion():
    """Definitions that each name the one before: whoever goes through all that a type leads to, for each type, goes
    through a chain of them as often as it is long. Written the other way round each is read inside the one before it, so
    a chain that is long there is deeper than Python's stack."""
    _in_proportion({name: functools.partial(ef.chain, name) for name in ef.CHAINS})
    _in_proportion({name: functools.partial(ef.chain, name, forth=True) for name in ef.CHAINS}, 8)


def test_sets_of_many_modules_are_read_in_proportion():
    """What the text of a module says of names is found once for all that import from it, and so is which module makes a
    name that others pass on: whether they are read together or each after those that it imports from."""
    _in_proportion(ef.LIBRARIES | ef.SETS)
    _in_proportion(ef.LIBRARIES, size=_size_after)


def test_a_name_is_of_at_most_1024_characters():
    """A type that has no name is known by where it stands, `T.a.b`, and each of so many is as long as the one it is in; so
    a front end that reads a name of any length writes texts that grow with the square of it."""
    longest = lexer.MAX_NAME
    assert longest == 1024
    for what, name, text, _where in ef.with_a_name_of(longest):
        assert parse_module(text, "x").name == name, what
    for what, _name, text, where in ef.with_a_name_of(longest + 1):
        try:
            parse_module(text, "x")
        except Asn1SyntaxError as refusal:
            said = f"x:{where}: a name of {longest + 1} characters is longer than the {longest} this front end reads"
            assert str(refusal) == said, (what, str(refusal))
        else:
            raise AssertionError(f"{what} is read with a name of {longest + 1} characters")


def test_a_number_is_of_at_most_4096_characters():
    """The work to read a number grows with the square of its length, and Python's own bound on the digits it reads
    says nothing of ASN.1."""
    longest = lexer.MAX_NUMBER
    assert longest == 4096
    for _what, text, _where in ef.with_a_number_of(longest):
        parse_module(text, "x")
    for what, text, where in ef.with_a_number_of(longest + 1):
        try:
            parse_module(text, "x")
        except Asn1SyntaxError as refusal:
            said = f"x:{where}: a number of {longest + 1} characters is longer than the {longest} this front end reads"
            assert str(refusal) == said, (what, str(refusal)[:200])
        else:
            raise AssertionError(f"{what} is read with a number of {longest + 1} characters")


def test_the_inventory_says_what_types_share_once():
    """The text that tells one lowering from another: what is long, and is the same for many types, stands in it once, by a
    digest, and short things stand where they are. So it is in proportion to the module, and as telling as before; and the
    work to write it is in proportion to what the module's definitions stand for."""

    def aliases(text):
        return lambda many: "\n".join(
            [text(many) % "T", *(f"A{k} ::= T" for k in range(1000, 1000 + many))]
        )

    forms = {part: aliases(text) for part, (text, _value, _constraint) in ef.PARTS.items()}
    forms["a table"] = ef.MANY["types of their own with one table"]
    was = corpus._LONG_PART
    corpus._LONG_PART = 32
    try:
        for part, text in forms.items():
            sizes, works, counts = [], [], []
            for many in (16, 32, 48):
                lowered = lower_modules({"M": parse_module(ef.module([text(many)]), "x")})["M"]
                lines = corpus.type_inventory(lowered)
                works.append(_work(lambda lowered=lowered: corpus.type_inventory(lowered)))
                told = [line for line in lines if line.startswith("#")]
                # named numbers and named bits are no part of it
                assert bool(told) != (part in ("named numbers", "named bits")), (part, lines)
                assert len(told) == len(set(told)), (part, lines)
                assert all(len(line.partition(" = ")[2]) > 32 for line in told), (part, lines)
                sizes.append(sum(map(len, lines)))
                counts.append(lowered.size)
            assert sizes[2] - sizes[1] == sizes[1] - sizes[0], (part, sizes)
            bend, counted = (one[2] - 2 * one[1] + one[0] for one in (works, counts))
            assert bend <= 16 + 20 * counted, (part, bend, counted, works, counts)
    finally:
        corpus._LONG_PART = was
    # what stands where it is has at most so many octets
    shortest = []
    for text in ef.with_a_part_near(corpus._LONG_PART):
        lines = corpus.type_inventory(lower_modules({"M": parse_module(text, "x")})["M"])
        shortest += [
            [len(line.partition(" = ")[2].encode()) for line in lines if line.startswith("#")]
        ]
    assert [] in shortest and next(filter(None, shortest)) == [corpus._LONG_PART + 1], shortest
