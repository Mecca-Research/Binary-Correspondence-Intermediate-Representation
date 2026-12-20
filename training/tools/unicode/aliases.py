"""Property, scoped value and formal name aliases for the Unicode 17 source profile."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import NamedTuple

import ucd

PROPERTIES = "PropertyAliases.txt"
VALUES = "PropertyValueAliases.txt"
NAMES = "NameAliases.txt"
SYMBOL = re.compile(rb"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*")
NAME = re.compile(rb"[A-Z][A-Z0-9]*(?:(?: |-[ ]?)[A-Z0-9]+)*")
TYPES = {b"abbreviation", b"alternate", b"control", b"correction", b"figment"}


class Symbol(NamedTuple):
    short: str
    long: str
    extra: tuple[str, ...]
    number: int | None = None  # Only Canonical_Combining_Class.


class NameAlias(NamedTuple):
    point: int
    name: str
    kind: str


def _symbol_key(text: str) -> str:
    """UAX44-LM3 on ASCII: remove at most one prefix; 'IS' is itself an alias."""
    if not text.isascii():
        return ""
    key = re.sub(r"[\s_-]", "", text.lower(), flags=re.ASCII)
    return key[2:] if key.startswith("is") and len(key) > 2 else key


def _name_key(text: str) -> str:
    # LM2: decide which hyphens are medial BEFORE dropping spaces. The U+1180
    # exception is a primary character name, outside this formal-alias index.
    if not text.isascii():
        return ""
    key = re.sub(r"(?<=[A-Z0-9])-(?=[A-Z0-9])", "", text.upper())
    return re.sub(r"[\s_]", "", key, flags=re.ASCII)


class AliasIndex(NamedTuple):
    properties: Mapping[str, Symbol]
    values: Mapping[tuple[str, str], Symbol]
    by_name: Mapping[str, NameAlias]
    by_point: Mapping[int, tuple[NameAlias, ...]]

    def property(self, alias: str) -> Symbol | None:
        return self.properties.get(_symbol_key(alias))

    def value(self, prop: str, alias: str) -> Symbol | None:
        scope = self.property(prop)
        if scope is None:
            return None
        key = _symbol_key(alias)
        if scope.short == "ccc" and key[:1].isdigit():
            # Match an unsigned decimal spelling exactly, without rounding.
            match = re.fullmatch(r"0*([0-9]{1,3})(?:\.0+)?", alias.strip(" \t\r\n\v\f"))
            if not match:
                return None
            key = str(int(match[1]))
        return self.values.get((scope.short, key))

    def name(self, alias: str) -> NameAlias | None:
        return self.by_name.get(_name_key(alias))

    def names(self, point: int) -> tuple[NameAlias, ...]:
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected a Unicode code point")
        return self.by_point.get(point, ())


class _Line(NamedTuple):
    source: str
    data: bytes

    def error(
        self, field: int, reason: str, pattern: re.Pattern[bytes] | None = None
    ) -> ValueError:
        """Locate the offending field on the original, padded byte line."""
        parts = self.data.split(b";")
        start = sum(len(p) + 1 for p in parts[:field])
        if field < len(parts):
            raw = parts[field]
            token = raw if self.source.startswith(NAMES) else raw.lstrip(b" ")
            start += len(raw) - len(token)
            if pattern and (prefix := pattern.match(token)):
                start += prefix.end()
        return ValueError(f"{self.source}: byte {min(start, len(self.data))}: {reason}")


def _rows(files: dict[str, bytes], name: str) -> Iterator[tuple[_Line, list[bytes]]]:
    for line, raw in enumerate(files[name].split(b"\n"), 1):
        data = raw.partition(b"#")[0].rstrip(b" ")
        if not data:
            continue
        at = _Line(f"{name}:{line}", data)
        if name == NAMES:
            fields = data.split(b";")
        else:
            fields = [part.strip(b" ") for part in data.split(b";")]
        if not all(fields):
            raise at.error(fields.index(b""), "empty field")
        yield at, fields


def _symbol(at: _Line, fields: list[bytes], scope: str | None = None) -> Symbol:
    offset = 0 if scope is None else 1
    numeric = None
    if scope == "ccc":
        if len(fields) != 3:
            raise at.error(4, "expected numeric, short and long combining class")
        numeric = fields[0]
        if not re.fullmatch(rb"0|[1-9][0-9]{0,2}", numeric):
            raise at.error(1, "invalid combining class")
        fields = fields[1:]
        offset += 1
    if not 2 <= len(fields) <= 4:
        raise at.error(offset + 4, "expected short and long names and up to two alternatives")
    for i, field in enumerate(fields):
        if i >= 2 and field in fields[:i]:
            raise at.error(offset + i, "repeated alternative spelling")
        if scope == "age" and i == 0:
            if field not in ucd.VERSIONS and field != b"NA":
                raise at.error(offset, "invalid age")
        elif scope == "blk" and i >= 2 and field == b"Arabic_Presentation_Forms-A":
            continue
        elif not SYMBOL.fullmatch(field):
            raise at.error(offset + i, "invalid symbolic alias", SYMBOL)
    if scope == "age":
        expected = b"Unassigned" if fields[0] == b"NA" else b"V" + fields[0].replace(b".", b"_")
        if fields[1] != expected:
            raise at.error(offset + 1, "age and long alias disagree")
    number = int(numeric) if numeric is not None else None
    if number is not None and number > 255:
        raise at.error(1, "combining class out of bounds")
    short, long, *extra = (field.decode("ascii") for field in fields)
    return Symbol(short, long, tuple(extra), number)


def parse(files: dict[str, bytes]) -> AliasIndex:
    """Admit the whole profile before exposing any lookup."""
    properties = {}
    values = {}
    by_name = {}
    by_point = {}
    for filename in (PROPERTIES, VALUES):
        for at, fields in _rows(files, filename):
            scope = None
            if filename == VALUES:
                raw = fields[0]
                if not SYMBOL.fullmatch(raw):
                    raise at.error(0, "invalid property key", SYMBOL)
                scope = raw.decode("ascii")
                prop = properties.get(_symbol_key(scope))
                if prop is None or prop.short != scope:
                    raise at.error(0, "expected a declared short property name")
                fields = fields[1:]
            symbol = _symbol(at, fields, scope)
            # A short name can equal the long name or another spelling on
            # this row. No other row can own any of these keys in this scope.
            seen = set()
            for i, field in enumerate(fields):
                key = _symbol_key(field.decode("ascii"))
                if key in seen:
                    continue
                seen.add(key)
                if scope is None:
                    if key in properties:
                        raise at.error(i, f"duplicate property alias {key!r}")
                    properties[key] = symbol
                else:
                    if (scope, key) in values:
                        raise at.error(i + 1, f"duplicate value alias {key!r} for {scope}")
                    values[scope, key] = symbol

    previous = -1
    for at, fields in _rows(files, NAMES):
        if len(fields) != 3:
            raise at.error(3, "expected code point, name and type")
        raw, name, kind = fields
        if not re.fullmatch(ucd.POINT, raw):
            raise at.error(0, "invalid code point", re.compile(rb"[A-F0-9]+"))
        if not NAME.fullmatch(name):
            raise at.error(1, "invalid character alias", NAME)
        if kind not in TYPES:
            raise at.error(2, "invalid alias type")
        point = int(raw, 16)
        if point < previous or 0xD800 <= point <= 0xDFFF:
            raise at.error(0, "unordered or non-scalar code point")
        previous = point
        entry = NameAlias(point, name.decode("ascii"), kind.decode("ascii"))
        key = _name_key(entry.name)
        if key in by_name:
            raise at.error(1, f"duplicate character name alias {entry.name!r}")
        by_name[key] = entry
        by_point.setdefault(point, []).append(entry)

    # Identically spelled rows (e.g. Y/Yes) recur under different properties.
    scoped_values = {(scope, row.short) for (scope, _), row in values.items()}
    inventory = len(set(properties.values())), len(scoped_values), len(by_name), len(by_point)
    if inventory != (145, 1194, 481, 388):
        raise ValueError(f"incomplete Unicode 17.0.0 alias inventory: {inventory}")
    return AliasIndex(
        MappingProxyType(properties),
        MappingProxyType(values),
        MappingProxyType(by_name),
        MappingProxyType({point: tuple(entries) for point, entries in by_point.items()}),
    )
