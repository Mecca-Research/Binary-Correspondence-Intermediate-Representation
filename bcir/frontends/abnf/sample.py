"""Words of an ABNF grammar, drawn at random: the inputs of ABNF-8's parity runs and ABNF-9's
qualification (a sampled word goes to two parsers that must agree on it).

`sample(g, root, rng)` expands the root over the reader's model: each alternative and each
repeat count drawn uniformly, a repeat past its minimum stopped with probability one half, a
case-insensitive letter drawn in either case, a range's value drawn uniformly (as UTF-8 under
the utf-8 profile). It returns None when the draw runs past `longest` octets or `depth` levels,
and the caller draws again: a recursive grammar's expected size can be unbounded, so the bound is
the termination argument, not a bias. `mutate` replaces, inserts or deletes one to three octets.
Neither uses the recognizer, so a word's membership is decided only by the parsers it is given to.
"""

from __future__ import annotations

import random

from . import grammar as G
from . import reader as R


class _TooLong(Exception):
    pass


def sample(
    g: G.Grammar,
    root: str,
    rng: random.Random,
    *,
    longest: int = 512,
    depth: int = 24,
    utf8: bool = False,
) -> bytes | None:
    """A random word of `root`'s language, by random expansion over the reader's model: each
    alternative and repeat count drawn uniformly, a repeat past its minimum stopped with
    probability one half, recursion past `depth` steered to the first alternative that does not
    recurse. None when the draw ran past `longest` octets or `depth`; the caller draws again."""
    out = bytearray()

    def emit(owner, node, d: int) -> None:
        if len(out) > longest or d > depth:
            raise _TooLong
        if isinstance(node, R.Ref):
            hit = owner.lookup(node.name)
            emit(hit[0], hit[1], d + 1)
        elif isinstance(node, R.Group):
            emit(owner, node.item, d)
        elif isinstance(node, R.Alt):
            emit(owner, rng.choice(node.items), d + 1)
        elif isinstance(node, R.Cat):
            for x in node.items:
                emit(owner, x, d)
        elif isinstance(node, R.Rep):
            n = node.min
            while node.max is None or n < node.max:
                if n >= node.min and rng.random() < 0.5:
                    break
                n += 1
            for _ in range(n):
                emit(owner, node.item, d + 1)
        elif isinstance(node, R.Str):
            for ch in node.text:
                c = (
                    ch
                    if node.sensitive or not ch.isalpha()
                    else rng.choice((ch.lower(), ch.upper()))
                )
                out.append(ord(c))
        elif isinstance(node, R.Num):
            for v in node.values:
                out.extend(chr(v).encode("utf-8") if utf8 and v > 0x7F else bytes([v]))
        elif isinstance(node, R.Range):
            lo, hi = node.lo, node.hi
            if utf8 and hi > 0x7F:
                while True:
                    v = rng.randint(lo, min(hi, 0x10FFFF))
                    if not 0xD800 <= v <= 0xDFFF:
                        break
                out.extend(chr(v).encode("utf-8"))
            else:
                out.append(rng.randint(lo, min(hi, 0xFF)))
        else:
            raise TypeError(type(node).__name__)

    hit = g.lookup(root.lower())
    try:
        emit(hit[0], hit[1], 0)
    except _TooLong:
        return None
    return bytes(out)


def mutate(data: bytes, rng: random.Random, alphabet: bytes) -> bytes:
    """`data` with one to three octets replaced, inserted or deleted."""
    b = bytearray(data)
    for _ in range(rng.randint(1, 3)):
        k = rng.randrange(len(b) + 1)
        op = rng.random()
        if op < 0.4 and b:
            b[min(k, len(b) - 1)] = rng.choice(alphabet)
        elif op < 0.7:
            b.insert(k, rng.choice(alphabet))
        elif b:
            del b[min(k, len(b) - 1)]
    return bytes(b)


__all__ = ["mutate", "sample"]
