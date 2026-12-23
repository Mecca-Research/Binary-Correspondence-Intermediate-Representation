"""Print a parsed module back as ASN.1 notation.

This exists for the round-trip law, not for pretty output: `parse(print(parse(t)))`
must equal `parse(t)`. That law is what makes the front-end's AST *complete* --
anything the parser silently dropped would vanish here too, and the two would agree
with each other while both disagreeing with the module. Comparing ASTs rather than
text is deliberate: layout and comments are not semantic, so requiring byte-identical
output would fail on formatting instead of on meaning.

The printer therefore emits everything the AST carries, including the tag mode when
the source stated one -- a module printed with its tags resolved would round-trip to a
DIFFERENT AST in an IMPLICIT-TAGS module, and the law would catch that.
"""

from __future__ import annotations

from . import ast

_INDENT = "    "


def _number(number) -> str:
    """A number, or the name of the value that is one (X.680 19.1, 20.1, 22.1, 31.2.1, 32.3)."""
    return number.name if isinstance(number, ast.RefValue) else str(number)


def _oid(value: ast.OidValue) -> str:
    parts = []
    for arc in value.arcs:
        if arc.name is not None and arc.number is not None:
            parts.append(f"{arc.name}({_number(arc.number)})")
        elif arc.name is not None:
            parts.append(arc.name)
        else:
            parts.append(_number(arc.number))
    return "{ " + " ".join(parts) + " }"


def _value(node) -> str:
    if isinstance(node, ast.IntValue):
        return str(node.value)
    if isinstance(node, ast.StrValue):
        return '"' + node.value.replace('"', '""') + '"'
    if isinstance(node, ast.BoolValue):
        return "TRUE" if node.value else "FALSE"
    if isinstance(node, ast.NullValue):
        return "NULL"
    if isinstance(node, ast.SpecialReal):
        return node.name
    if isinstance(node, ast.RealNumber):
        return node.text
    if isinstance(node, ast.BitsValue):
        # Print as hstring when the bit count is a whole number of hex digits, so a
        # value written that way survives the round trip in the same form.
        if node.bits % 4 == 0:
            return "'" + node.data.hex().upper()[: node.bits // 4] + "'H"
        bits = "".join(f"{byte:08b}" for byte in node.data)[: node.bits]
        return "'" + bits + "'B"
    if isinstance(node, ast.OidValue):
        return _oid(node)
    if isinstance(node, ast.BracedValue):
        # Print whichever reading the text supported; when more than one did, each spelling
        # re-parses into the same readings, so the law still holds.
        if node.items is not None:
            if not node.items:
                return "{}"
            return "{ " + ", ".join(_value(v) for v in node.items) + " }"
        if node.arcs is not None:
            return _oid(ast.OidValue(node.arcs))
        return "{ " + ", ".join(f"{n.name} {_value(n.value)}" for n in node.named or ()) + " }"
    if isinstance(node, ast.RefValue):
        return node.name
    if isinstance(node, ast.ChoiceValue):
        return f"{node.name} : {_value(node.value)}"
    if isinstance(node, ast.OpenTypeValue):
        return f"{_type(node.type, 0)} : {_value(node.value)}"
    if isinstance(node, ast.FieldValue):
        return node.object + "".join(f".{f}" for f in node.fields)
    if isinstance(node, ast.ContainingValue):
        return f"CONTAINING {_value(node.value)}"
    raise TypeError(f"cannot print value {type(node).__name__}")


def _constraint(node) -> str:
    """A constraint as written: the X.680 element-set forms render themselves; X.682's contents
    constraint is an AST node, printed here (a repr would not re-read)."""
    if isinstance(node, ast.ContentsConstraintNode):
        parts = []
        if node.contained is not None:
            parts.append(f"CONTAINING {_type(node.contained, 0)}")
        if node.encoded_by is not None:
            parts.append(f"ENCODED BY {_value(node.encoded_by)}")
        return "(" + " ".join(parts) + ")"
    if isinstance(node, ast.UserDefinedConstraintNode):  # X.682 9.1, kept as its tokens
        # no brace list at all prints as the one it re-reads as: `{}`'s tokens render `{ }`
        return f"(CONSTRAINED BY {node.raw or '{ }'})"
    return str(node)


def _named_numbers(
    named: tuple[ast.NamedNumber, ...], extensible: bool = False, additions: tuple = ()
) -> str:
    """`{ a(0), ..., b(1) }`: the root, the marker, and the additions after it (X.680 20.1), which
    a printer that stopped at the marker dropped from every extensible ENUMERATED."""
    parts = [_named_number(n) for n in named]
    if extensible:
        parts.append("...")
        parts.extend(map(_named_number, additions))
    return " { " + ", ".join(parts) + " }"


def _named_number(item: ast.NamedNumber) -> str:
    return item.name if item.number is None else f"{item.name}({_number(item.number)})"


def _type(node, depth: int) -> str:
    if isinstance(node, ast.SelectionType):
        return f"{node.name} < {_type(node.type, depth)}"
    if isinstance(node, ast.TypeRef):
        return f"{node.module}.{node.name}" if node.module else node.name

    if isinstance(node, ast.Builtin):
        if node.named or node.extensible:
            return node.name + _named_numbers(node.named, node.extensible, node.extension_named)
        return node.name

    if isinstance(node, ast.Tagged):
        number = _number(node.number)
        head = f"[{node.tag_class} {number}]" if node.tag_class else f"[{number}]"
        mode = f" {node.mode}" if node.mode else ""
        return f"{head}{mode} {_type(node.inner, depth)}"

    if isinstance(node, ast.Constrained):
        # A SIZE on a sequence-of belongs between the keyword and OF (§51.5), not after
        # the element type -- printing it in the trailing position would re-parse as a
        # constraint on the ELEMENT and change what the module means.
        rendered = " ".join(_constraint(c) for c in node.constraints)
        if isinstance(node.inner, (ast.SequenceOfType, ast.SetOfType)):
            keyword, rest = _type(node.inner, depth).split(" OF ", 1)
            return f"{keyword} {rendered} OF {rest}"
        return f"{_type(node.inner, depth)} {rendered}"

    if isinstance(node, ast.ParameterizedRef):
        head = f"{node.module}.{node.name}" if node.module else node.name
        return head + " { " + ", ".join(_actual(a) for a in node.actuals) + " }"

    if isinstance(node, ast.OpenTypeNode):
        if node.object_class is not None:
            return f"{node.object_class}.{node.field}{_table(node.table)}"
        if node.governed_by is not None:
            return f"ANY DEFINED BY {node.governed_by}"
        return "ANY"

    if isinstance(node, ast.SequenceOfType):
        name = f"{node.element_name} " if node.element_name else ""
        return f"SEQUENCE OF {name}{_type(node.element, depth)}"

    if isinstance(node, ast.SetOfType):
        name = f"{node.element_name} " if node.element_name else ""
        return f"SET OF {name}{_type(node.element, depth)}"

    if isinstance(node, ast.SequenceType):
        return "SEQUENCE " + _components(node.components, depth)
    if isinstance(node, ast.SetType):
        return "SET " + _components(node.components, depth)
    if isinstance(node, ast.ChoiceType):
        return "CHOICE " + _components(node.alternatives, depth)

    raise TypeError(f"cannot print type {type(node).__name__}")


def _actual(actual) -> str:
    """X.683 §9.5 an actual parameter as written: a name, a braced actual's tokens, a value, a
    type."""
    if isinstance(actual, str):
        return actual
    if isinstance(actual, ast.BracedActual):
        return actual.raw
    if isinstance(actual, ast.VALUES):
        return _value(actual)
    return _type(actual, 1)


def _table(table) -> str:
    """X.682 §10.3/§10.7 the table constraint after `CLASS.&field`, or nothing."""
    if table is None:
        return ""
    body = table.spec.raw if table.spec is not None else "{" + table.object_set + "}"
    ats = "{" + ", ".join(table.at_notations) + "}" if table.at_notations else ""
    return f" ({body}{ats})"


def _parameters(assignment: ast.ParameterizedAssignment) -> str:
    """X.683 §8.3 `{ [Governor :] DummyReference, ... }`."""
    parts = []
    for index, name in enumerate(assignment.params):
        governor = assignment.governors[index] if index < len(assignment.governors) else None
        parts.append(f"{_type(governor, 1)} : {name}" if governor is not None else name)
    return "{ " + ", ".join(parts) + " }"


def _assignment(assignment, params: str = "") -> str:
    """One assignment as written; `params` is a parameterized assignment's ParameterList."""
    name = assignment.name + (f" {params}" if params else "")
    if isinstance(assignment, ast.TypeAssignment):
        return f"{name} ::= {_type(assignment.type, 0)}"
    if isinstance(assignment, ast.ValueAssignment):
        return f"{name} {_type(assignment.type, 0)} ::= {_value(assignment.value)}"
    if isinstance(assignment, ast.ClassAssignment) and assignment.alias is not None:
        return f"{name} ::= {assignment.alias}"
    if isinstance(assignment, ast.ClassAssignment):
        syntax = ""
        if assignment.with_syntax:
            syntax = " WITH SYNTAX { " + " ".join(assignment.with_syntax) + " }"
        return f"{name} ::= CLASS {_class_fields(assignment)}{syntax}"
    if isinstance(assignment, (ast.ObjectAssignment, ast.ObjectSetAssignment)):
        return f"{name} {assignment.object_class} ::= {assignment.raw}"
    raise TypeError(f"cannot print assignment {type(assignment).__name__}")


def _components(items: tuple[object, ...], depth: int) -> str:
    if not items:
        return "{}"
    pad = _INDENT * (depth + 1)
    rendered = []
    for item in items:
        if isinstance(item, ast.ExtensionMarker):
            rendered.append(pad + "...")
            continue
        if isinstance(item, ast.ExtensionGroup):  # a version bracket (X.680 25.1)
            version = "" if item.version is None else f"{item.version}: "
            members = ", ".join(_component(m, depth + 1) for m in item.components)
            rendered.append(f"{pad}[[ {version}{members} ]]")
            continue
        rendered.append(pad + _component(item, depth))
    return "{\n" + ",\n".join(rendered) + "\n" + _INDENT * depth + "}"


def _component(item, depth: int) -> str:
    if isinstance(item, ast.ComponentsOf):
        return f"COMPONENTS OF {_type(item.type, depth + 1)}"
    line = f"{item.name} {_type(item.type, depth + 1)}"
    if item.optional:
        line += " OPTIONAL"
    elif item.has_default:
        line += f" DEFAULT {_value(item.default)}"
    return line


def _class_fields(assignment: ast.ClassAssignment) -> str:
    """X.681 §9.1 the field list. WITH SYNTAX follows it in `_assignment`: the parser keeps
    its tokens (an object of the class is READ by them, §11.4), so the printer reproduces
    them, or a module printed and re-read would lose the syntax its objects are written in."""
    parts = []
    for field in assignment.fields:
        piece = field.name
        if field.governor is not None:  # an object or object set field (X.681 9.10, 9.11)
            piece += f" {field.governor}"
        elif field.type is not None:
            piece += f" {_type(field.type, 1)}"
        elif field.type_field is not None:  # a variable-type value (set) field (X.681 9.8, 9.9)
            piece += f" {field.type_field}"
        if field.unique:
            piece += " UNIQUE"
        if field.optional:
            piece += " OPTIONAL"
        parts.append(piece)
    return "{ " + ", ".join(parts) + " }" if parts else "{}"


def print_module(node: ast.ModuleNode) -> str:
    lines: list[str] = []
    header = node.name
    if node.oid is not None:
        header += " " + _oid(node.oid)
    if node.iri is not None:
        header += f' "{node.iri}"'
    lines.append(header)
    tags = f"{node.tag_default} TAGS "
    extend = "EXTENSIBILITY IMPLIED " if node.extensibility_implied else ""
    lines.append(f"DEFINITIONS {tags}{extend}::= BEGIN")
    lines.append("")

    if node.exports is not None:
        lines.append("EXPORTS " + ", ".join(node.exports) + ";")
    elif node.imports:
        lines.append("EXPORTS ALL;")
    if node.imports:
        groups = []
        for group in node.imports:
            target = group.module + (f" {_oid(group.oid)}" if group.oid else "")
            target += f" {group.defined_value}" if group.defined_value else ""
            target += f" WITH {group.selection}" if group.selection else ""
            groups.append(f"{', '.join(group.symbols)} FROM {target}")
        lines.append("IMPORTS " + "\n    ".join(groups) + ";")
    if node.exports is not None or node.imports:
        lines.append("")

    for assignment in node.assignments:
        if isinstance(assignment, ast.ParameterizedAssignment):
            lines.append(_assignment(assignment.body, _parameters(assignment)))
        else:
            lines.append(_assignment(assignment))
        lines.append("")

    lines.append("END")
    return "\n".join(lines) + "\n"


__all__ = ["print_module"]
