"""ABNF-2: core rules, reference resolution and grammar validation over the reader's model.

A `Grammar` is a read rule list resolved into one definition per rule:

* `=/` appends alternatives to a rule defined earlier with `=` (RFC 5234 §3.3); an incremental
  alternative to a rule not yet defined is refused, and so is a second `=` for the same name --
  names compared case-insensitively (§2.1);
* a reference to a rule the grammar does not define resolves to an imported grammar, then to the
  core rules (Appendix B.1), and otherwise is refused by name with every site that uses it;
* a prose value (`<...>`, §4's "last resort") is a description, not a definition: it is legal in a
  grammar, and refused when recognition reaches it unbound. `bind` gives a prose value an ABNF
  meaning, named by the rule it defines or by its text, and nothing else rewrites one;
* a rule that derives itself without consuming input (`a = a / "x"`, `a = [b] a`, b nullable)
  gives some inputs unboundedly many derivations, so it is refused, which keeps ABNF-3's count
  of derivations finite.

`report()` lists what is legal but worth knowing: rules unreachable from the roots, the rules
whose definitions hold prose, core rules a grammar redefines. Every refusal is an
`AbnfGrammarError` carrying the rule names it is about.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from bcir.refusals import Refusal

from . import reader as R

#: RFC 5234 Appendix B.1's core rules, in the RFC's order, as this module spells them: the same
#: definitions, written once here so that every grammar can reference them.
CORE_SOURCE = """\
ALPHA  = %x41-5A / %x61-7A
BIT    = "0" / "1"
CHAR   = %x01-7F
CR     = %x0D
CRLF   = CR LF
CTL    = %x00-1F / %x7F
DIGIT  = %x30-39
DQUOTE = %x22
HEXDIG = DIGIT / "A" / "B" / "C" / "D" / "E" / "F"
HTAB   = %x09
LF     = %x0A
LWSP   = *(WSP / CRLF WSP)
OCTET  = %x00-FF
SP     = %x20
VCHAR  = %x21-7E
WSP    = SP / HTAB
"""


class AbnfGrammarError(Refusal, ValueError):
    """A grammar refused at resolution or validation; `rules` names what it is about."""

    def __init__(self, message: str, rules=()):
        super().__init__(message)
        self.rules = tuple(rules)


@dataclass(frozen=True)
class Grammar:
    """One definition per rule (lower-cased name), with the spelling and position of the first
    definition, the order rules were defined in, and the grammars it imports."""

    rules: dict
    spelled: dict
    positions: dict
    order: tuple
    imports: tuple = ()
    core: bool = True
    shadowed_core: tuple = field(default=())
    exports: frozenset | None = None  # the names an importer may see; None: every rule

    # -- lookup ------------------------------------------------------------------------------

    def lookup(self, name: str):
        """`(grammar, definition)` for a lower-cased rule name: this grammar's own rule, then an
        import's (in order), then a core rule; None when none defines it."""
        if name in self.rules:
            return self, self.rules[name]
        for g in self.imports:
            found = g.exported(name)
            if found is not None:
                return found
        if self.core and name in CORE.rules:
            return CORE, CORE.rules[name]
        return None

    def exported(self, name: str):
        """`lookup` as an importer sees it: limited to `exports` when the grammar names any."""
        if self.exports is not None and name not in self.exports:
            return None
        return self.lookup(name)

    def definition(self, name: str):
        found = self.lookup(name.lower())
        if found is None:
            raise AbnfGrammarError(
                f"no rule {name} in this grammar, its imports or the core", [name]
            )
        return found[1]

    def reach(self, roots) -> list:
        """Every rule reachable from `roots`, as `(key, owner, name, definition)`, roots first.
        A reference resolves in the grammar that holds the rule it is written in -- its own rules,
        then its imports, then the core -- so two grammars may use one name for two rules. `key`
        is `(id(owner), name)`; a reference nothing defines is skipped (`require_defined`
        refuses it)."""
        out: list = []
        marked: set = set()
        stack = []
        for r in reversed(list(roots)):
            hit = self.lookup(r.lower())
            if hit is not None:
                stack.append((hit[0], r.lower(), hit[1]))
        while stack:
            owner, name, definition = stack.pop()
            key = (id(owner), name)
            if key in marked:
                continue
            marked.add(key)
            out.append((key, owner, name, definition))
            for ref in reversed(references(definition)):
                hit = owner.lookup(ref.name)
                if hit is not None and (id(hit[0]), ref.name) not in marked:
                    stack.append((hit[0], ref.name, hit[1]))
        return out

    def closure(self, roots) -> list[str]:
        """The names of every rule reachable from `roots`, in `reach` order."""
        return [name for _, _, name, _ in self.reach(roots)]

    def text(self) -> str:
        """The grammar's own rules in canonical form (one definition each, `=/` merged)."""
        return R.print_rules(
            [
                R.RuleDef(n, self.spelled[n], self.rules[n], False, self.positions[n])
                for n in self.order
            ]
        )


# --- walking the model --------------------------------------------------------------------------


def children(node) -> tuple:
    if isinstance(node, (R.Alt, R.Cat)):
        return node.items
    if isinstance(node, (R.Rep, R.Group)):
        return (node.item,)
    return ()


def walk(node):
    """Every node of a definition, pre-order, without recursion."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(children(n)))


def references(node):
    return [n for n in walk(node) if isinstance(n, R.Ref)]


def proses(node):
    """The prose values recognition can reach: none under a repetition of at most zero
    (RFC 3986's `path-empty = 0<pchar>` names a description it never matches)."""
    out = []
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, R.Prose):
            out.append(n)
        elif not (isinstance(n, R.Rep) and n.max == 0):
            stack.extend(reversed(children(n)))
    return out


# --- resolution -----------------------------------------------------------------------------


def _merge(old, new):
    """`old =/ new`: the alternatives of both, flattened (RFC 5234 §3.3)."""
    left = old.items if isinstance(old, R.Alt) else (old,)
    right = new.items if isinstance(new, R.Alt) else (new,)
    return R.Alt(left + right)


def resolve(rules, *, imports=(), core: bool = True) -> Grammar:
    """A rule list (or grammar text) resolved: `=/` merged, duplicates refused. References are
    not checked here (`require_defined` does), so that a grammar may be built before the grammars
    it imports are chosen."""
    if isinstance(rules, str):
        rules = R.read_rules(rules)
    defs: dict = {}
    spelled: dict = {}
    positions: dict = {}
    order: list = []
    for r in rules:
        if r.incremental:
            if r.name not in defs:
                raise AbnfGrammarError(
                    f"{r.pos.line}:{r.pos.column}: {r.spelled} =/ adds alternatives to a rule "
                    f"not defined before it (RFC 5234 §3.3)",
                    [r.name],
                )
            defs[r.name] = _merge(defs[r.name], r.definition)
            continue
        if r.name in defs:
            first = positions[r.name]
            raise AbnfGrammarError(
                f"{r.pos.line}:{r.pos.column}: rule {r.spelled} is defined twice (first at "
                f"{first.line}:{first.column}); a second alternative is written =/ (RFC 5234 §3.3)",
                [r.name],
            )
        defs[r.name] = r.definition
        spelled[r.name] = r.spelled
        positions[r.name] = r.pos
        order.append(r.name)
    shadowed = tuple(n for n in order if core and n in _CORE_NAMES)
    return Grammar(defs, spelled, positions, tuple(order), tuple(imports), core, shadowed)


def require_defined(g: Grammar, roots=None) -> None:
    """Refuse every reference no rule defines: from `roots` when given, else from every rule of
    `g` -- each resolved in the grammar its rule is written in."""
    if roots is not None:
        reached = [(owner, name, d) for _, owner, name, d in g.reach(roots)]
    else:
        reached = [(g, n, g.rules[n]) for n in g.order]
    missing: dict = {}
    for owner, name, definition in reached:
        for ref in references(definition):
            if owner.lookup(ref.name) is None:
                missing.setdefault(ref.name, []).append((name, ref))
    for r in roots or ():
        if g.lookup(r.lower()) is None:
            missing.setdefault(r.lower(), []).append(("(root)", R.Ref(r.lower(), r)))
    if missing:
        parts = []
        for name, sites in sorted(missing.items()):
            where = ", ".join(
                f"{owner} at {ref.pos.line}:{ref.pos.column}" if ref.pos.line else owner
                for owner, ref in sites[:4]
            )
            more = f" (+{len(sites) - 4} more)" if len(sites) > 4 else ""
            parts.append(f"{sites[0][1].spelled} (used by {where}{more})")
        raise AbnfGrammarError("undefined rule: " + "; ".join(parts), sorted(missing))


# --- prose bindings -------------------------------------------------------------------------


class _Import:
    def __repr__(self) -> str:
        return "IMPORT"


#: A binding value: the prose rule is defined by an import's rule of the same name, so it is
#: taken out of this grammar and the lookup reaches the import (RFC 9112's `<BWS, see [HTTP]>`).
IMPORT = _Import()


def bind(g: Grammar, bindings: dict) -> Grammar:
    """`g` with prose values given meanings. A key is a rule name whose whole definition is one
    prose value (`BWS = <BWS, see [HTTP], Section 5.6.3>` is bound as `"BWS"`), or the text of a
    prose value as written between the angle brackets; a value is ABNF elements, or a rule name of
    an import. A key that names nothing prose in `g` is refused, so a binding cannot go stale
    silently."""
    rules = dict(g.rules)
    order = list(g.order)
    by_text: dict = {}
    for key, value in bindings.items():
        name = key.lower()
        if value is IMPORT:
            if not (name in rules and isinstance(rules[name], R.Prose)):
                raise AbnfGrammarError(
                    f"{key} is bound to an import but is not a prose rule", [name]
                )
            if not any(i.exported(name) for i in g.imports):
                raise AbnfGrammarError(
                    f"{key} is bound to an import, and no import defines it", [name]
                )
            del rules[name]
            order.remove(name)
            continue
        element = _element(value)
        if name in rules and isinstance(rules[name], R.Prose):
            rules[name] = element
            continue
        by_text[key] = element
    used = set()

    def rewrite(node):
        if isinstance(node, R.Prose):
            if node.text in by_text:
                used.add(node.text)
                return by_text[node.text]
            return node
        if isinstance(node, R.Alt):
            return R.Alt(tuple(rewrite(i) for i in node.items))
        if isinstance(node, R.Cat):
            return R.Cat(tuple(rewrite(i) for i in node.items))
        if isinstance(node, R.Rep):
            return R.Rep(node.min, node.max, rewrite(node.item), node.option)
        if isinstance(node, R.Group):
            return R.Group(rewrite(node.item))
        return node

    if by_text:
        rules = {n: rewrite(d) if proses(d) else d for n, d in rules.items()}
    stale = sorted(set(by_text) - used)
    if stale:
        raise AbnfGrammarError(
            "a prose binding names no prose value of this grammar: "
            + ", ".join(f"<{s}>" for s in stale),
            stale,
        )
    return Grammar(
        rules, g.spelled, g.positions, tuple(order), g.imports, g.core, g.shadowed_core, g.exports
    )


def _element(value):
    if not isinstance(value, str):
        return value
    rules = R.read_rules(f"bound = {value}\n")
    return rules[0].definition


def require_bound(g: Grammar, roots) -> None:
    """Refuse a prose value reachable from `roots`: recognition cannot reach a description."""
    found = []
    for _, owner, name, definition in g.reach(roots):
        for p in proses(definition):
            found.append((owner.spelled.get(name, name), p))
    if found:
        listed = "; ".join(f"{n} holds <{p.text}>" for n, p in found[:6])
        more = f" (+{len(found) - 6} more)" if len(found) > 6 else ""
        raise AbnfGrammarError(
            f"prose values need an explicit binding before recognition: {listed}{more}",
            sorted({n.lower() for n, _ in found}),
        )


# --- static properties ----------------------------------------------------------------------


def _key(owner: Grammar, name: str):
    hit = owner.lookup(name)
    return None if hit is None else (id(hit[0]), name)


def nullable_keys(g: Grammar, roots) -> set:
    """The keys (`Grammar.reach`) of the rules reachable from `roots` that derive the empty
    string, by fixpoint: a rule is looked at again where one that it names has been found."""
    todo = g.reach(roots)
    named_in: dict = {}
    for rule in todo:
        for key in {_key(rule[1], r.name) for r in references(rule[3])}:
            named_in.setdefault(key, []).append(rule)
    todo, out = list(todo), set()
    while todo:
        key, owner, _, definition = todo.pop()
        if key not in out and nullable(definition, out, owner):
            out.add(key)
            todo.extend(named_in.get(key, ()))
    return out


def nullable(node, keys: set, owner: Grammar) -> bool:
    if isinstance(node, R.Alt):
        return any(nullable(i, keys, owner) for i in node.items)
    if isinstance(node, R.Cat):
        return all(nullable(i, keys, owner) for i in node.items)
    if isinstance(node, R.Rep):
        return node.min == 0 or nullable(node.item, keys, owner)
    if isinstance(node, R.Group):
        return nullable(node.item, keys, owner)
    if isinstance(node, R.Ref):
        return _key(owner, node.name) in keys
    if isinstance(node, R.Str):
        return node.text == ""
    return False  # Num, Range, Prose (a description is not known to be empty)


def _unit_edges(node, null: set, owner: Grammar, out: set) -> None:
    """The rules `node` can derive alone, every sibling around them deriving nothing."""
    if isinstance(node, R.Ref):
        key = _key(owner, node.name)
        if key is not None:
            out.add(key)
    elif isinstance(node, R.Alt):
        for i in node.items:
            _unit_edges(i, null, owner, out)
    elif isinstance(node, R.Cat):
        full = [i for i in node.items if not nullable(i, null, owner)]
        for i in full if len(full) == 1 else () if full else node.items:
            _unit_edges(i, null, owner, out)
    elif isinstance(node, R.Rep):
        if (node.max is None or node.max >= 1) and (
            node.min <= 1 or nullable(node.item, null, owner)
        ):
            _unit_edges(node.item, null, owner, out)
    elif isinstance(node, R.Group):
        _unit_edges(node.item, null, owner, out)


def require_acyclic(g: Grammar, roots) -> None:
    """Refuse a rule that derives itself without consuming input (a ⇒+ a): its derivations of
    some input are unbounded, so no count of them is finite. Each rule is looked into once, by an
    explicit stack."""
    reached = g.reach(roots)
    null = nullable_keys(g, roots)
    edges = {}
    spelled = {}
    for key, owner, name, definition in reached:
        out: set = set()
        _unit_edges(definition, null, owner, out)
        edges[key] = out
        spelled[key] = owner.spelled.get(name, name)
    done: set = set()
    for start in edges:
        if start in done:
            continue
        way, stack = {start: None}, [iter(edges[start])]
        while stack:
            k = next(stack[-1], None)
            if k is None:
                stack.pop()
                done.add(way.popitem()[0])
            elif k in way:
                circle = list(way)[list(way).index(k) :]
                first = next(key for key in edges if key in circle)
                raise AbnfGrammarError(
                    f"rule {spelled[first]} derives itself without consuming input, so some "
                    f"input has unboundedly many derivations",
                    [first[1]],
                )
            elif k in edges and k not in done:
                way[k] = None
                stack.append(iter(edges[k]))


@dataclass(frozen=True)
class Report:
    rules: int
    roots: tuple
    unreachable: tuple
    prose: tuple
    shadowed_core: tuple
    imported: tuple
    core_used: tuple


def report(g: Grammar, roots=None) -> Report:
    """What validation found that is legal: unreachable rules (from `roots`, or else from the
    rules nothing references), rules holding prose, core rules redefined, imports used."""
    if roots is None:
        referenced = {r.name for n in g.order for r in references(g.rules[n])}
        roots = [n for n in g.order if n not in referenced]
    reached = g.reach(roots)
    names = {name for key, owner, name, _ in reached if owner is g}
    unreachable = tuple(n for n in g.order if n not in names)
    prose = tuple(n for n in g.order if proses(g.rules[n]))
    imported = tuple(n for _, owner, n, _ in reached if owner is not g and owner is not CORE)
    core_used = tuple(n for _, owner, n, _ in reached if owner is CORE)
    return Report(
        len(g.order),
        tuple(r.lower() for r in roots),
        unreachable,
        prose,
        g.shadowed_core,
        imported,
        core_used,
    )


def validate(g: Grammar, roots) -> Grammar:
    """Everything recognition from `roots` needs: every reference defined, every prose value
    bound, no rule deriving itself without consuming input. Returns `g`."""
    require_defined(g, roots)
    require_bound(g, roots)
    require_acyclic(g, roots)
    return g


def alias(name: str, target: Grammar, rule: str | None = None) -> Grammar:
    """A grammar exporting exactly `name`, defined as `target`'s rule `rule` (default: `name`):
    how a binding names one import's rule when another grammar in scope uses the same name --
    RFC 9110's `uri-host = <host, see [URI]>` against its own `Host`, names being
    case-insensitive."""
    key = name.lower()
    if rule is None or rule.lower() == key:
        return Grammar({}, {}, {}, (), (target,), False, (), frozenset([key]))
    g = resolve(f"{name} = {rule}\n", imports=(target,), core=False)
    return Grammar(g.rules, g.spelled, g.positions, g.order, g.imports, False, (), frozenset([key]))


def load(text: str, *, imports=(), bindings=None, core: bool = True) -> Grammar:
    """Read, resolve and bind a grammar text in one step (references are checked later, by the
    roots the caller recognizes from)."""
    g = resolve(R.read_rules(text), imports=imports, core=core)
    return bind(g, bindings) if bindings else g


CORE = resolve(R.read_rules(CORE_SOURCE), core=False)
_CORE_NAMES = frozenset(CORE.rules)

__all__ = [
    "AbnfGrammarError",
    "CORE",
    "CORE_SOURCE",
    "IMPORT",
    "alias",
    "Grammar",
    "Report",
    "bind",
    "load",
    "nullable_keys",
    "references",
    "report",
    "require_acyclic",
    "require_bound",
    "require_defined",
    "resolve",
    "validate",
    "walk",
]
