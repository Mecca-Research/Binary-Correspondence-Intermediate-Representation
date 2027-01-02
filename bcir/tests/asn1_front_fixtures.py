"""The ASN.1 front end's cases, for the oracle's round-trip law and the C++ port's parity (PORT-9).

Named constructs, modules generated from the notation's grammar, token-level mutants of a module and character-level
texts aimed at the lexer, and the corpus: IF-1's vendored modules, the fetched ones when `BCIR_ASN1_SOURCES` names a
directory of their sources (as `tools/asn1/corpus.py --sources` reads), and the repository's own modules.
`test_asn1_if2` holds the oracle's printed module to a fixed point over them; `test_cpp_asn1_front` holds the C++ front
end to the oracle over them.
"""

from __future__ import annotations

import contextlib
import glob
import os
import random

from bcir.frontends.asn1 import corpus as asn1_corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError, tokenize

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))

H = "M DEFINITIONS ::= BEGIN\n"

_ALIAS = "CLS ::= CLASS { &id INTEGER }\nALIAS ::= CLS\n"

# Constructs by name: each line of a module below is one the front end reads, or refuses, in a way of its own.
CONSTRUCTS = (
    ("repr escapes in a refusal", H + '"a\tb\nc\rd" END'),
    # X.208's open type: a value and a value set of ANY, never an object or an object set of a class of that name
    ("ANY where a class would be read", H + "x ANY ::= { a 1 }\nX ANY ::= { 1 | 2 }\nEND"),
    (
        "implicit enumeration numbers across negatives",
        H + "T ::= ENUMERATED { a(-5), b, c(-1), d }\nU ::= ENUMERATED { a(-1), b }\n"
        "V ::= ENUMERATED { a(-10), b(-20), c }\nW ::= ENUMERATED { a(-100), b, ..., c(-1000), d }\n"
        "X ::= ENUMERATED { a(1), b, c }\nY ::= ENUMERATED { a(99), b, c(9), d, ... }\nEND",
    ),
    (
        "implicit enumeration numbers around the ones written",
        H + "T ::= ENUMERATED { a, b, c(0), ..., d }\nU ::= ENUMERATED { a, z(25), ..., d }\n"
        "V ::= ENUMERATED { a, b(3), c, ..., d, e(9), f }\nW ::= ENUMERATED { a(5), b(1), c, d, ..., e, f(9), g }\n"
        "X ::= ENUMERATED { a(18446744073709551615), b, ..., c(99999999999999999999), d }\n"
        "Y ::= ENUMERATED { a(2), b(2), c(1), d, ..., e(1), f(0), g }\n"
        "Z ::= ENUMERATED { a, ..., b(9), c(4), d }\nEND",
    ),
    ("a signed zero is no number", H + "X ::= ENUMERATED { a(-0), b }\nEND"),
    (
        "names of other modules",
        "M DEFINITIONS ::= BEGIN\nIMPORTS Ty, CLS, ob, top, low, P{}, Os, oid, arc, PSet{}, Se, Ch FROM N;\n"
        "A ::= SEQUENCE { a N.Ty DEFAULT 5, b [1] N.Ty }\n"
        "B ::= INTEGER (N.top | N.low..N.top | 0..N.top)\nC ::= OCTET STRING (SIZE (N.top))\n"
        "D ::= INTEGER (N.Ty)\nE ::= N.P { N.Ty, INTEGER }\nF ::= P { N.top, N.Ty, n }\n"
        "G ::= SEQUENCE { i N.CLS.&id ({N.Os}), t N.CLS.&Type ({N.Os}{@i}), u CLS.&Type }\n"
        "H1 ::= N.CLS.&id\nv INTEGER ::= N.top\nw N.Ty ::= N.top\nx Ch ::= a : N.top\ny Se ::= { a N.top, b 3 }\n"
        "z So ::= { N.top, 3, N.low }\no OBJECT IDENTIFIER ::= { N.oid 5 N.arc }\np INTEGER ::= N.ob.&id\n"
        "q INTEGER ::= N.ob.&in.&id\nob2 N.CLS ::= { ID 5 TYPE N.Ty }\nS N.CLS ::= { N.ob | ob2, ..., N.Os }\n"
        "S2 CLS ::= { N.PSet { N.ob } | PSet { ob2 }, ... }\nVs INTEGER ::= { N.top | 1 }\n"
        "J ::= SEQUENCE { COMPONENTS OF N.Se }\nK ::= a < N.Ch\nEND",
    ),
    (
        "another module's class before its object",
        H + "a N.CLS ::= { ID 1 }\nB N.CLS ::= { a }\nEND",
    ),
    ("another module's type before a value", H + "a N.CLS ::= { id 1 }\nB N.CLS ::= { a }\nEND"),
    ("an object's field where a value is read", H + "T ::= INTEGER (0..ob.&id)\nEND"),
    ("another module's object's field there", H + "T ::= INTEGER (0..N.ob.&id)\nEND"),
    ("a type assigned twice", H + "T ::= NULL\nU ::= T\nT ::= BOOLEAN\nEND"),
    ("a value assigned twice", H + "v INTEGER ::= 1\nT ::= NULL\nv INTEGER ::= 1\nEND"),
    ("a template and a type of one name", H + "T {X} ::= SEQUENCE { x X }\nT ::= NULL\nEND"),
    (
        "a class and an object set of one name",
        H + "T ::= CLASS { &id INTEGER }\nT T ::= { { &id 1 } }\nEND",
    ),
    (
        "a parameterized value set and class alias",
        H + "P {INTEGER:n} INTEGER ::= { 1 | n }\nQ {X} ::= TYPE-IDENTIFIER\nEND",
    ),
    (
        "real numbers",
        H + "a REAL ::= 1.5\nb REAL ::= -1.5E3\nc REAL ::= 2E-3\nd REAL ::= -0\ne REAL ::= 1.\n"
        "f REAL ::= 0.50e10\ng REAL ::= -3\nh REAL ::= PLUS-INFINITY\ni REAL ::= MINUS-INFINITY\n"
        "j REAL ::= NOT-A-NUMBER\nk Ty ::= { 1.5, -0.05, 2.5, -0., 0.001E-7 }\nl Ty ::= { a 1.5, b PLUS-INFINITY }\n"
        "m BIG ::= 1.5\nT ::= P { 1.5, -2E3 }\nU ::= SEQUENCE { a REAL DEFAULT 1.5E-10 }\nEND",
    ),
    ("an exponent with a plus sign", H + "a REAL ::= 1.5E+3\nEND"),
    ("a real zero with a fraction", H + "a REAL ::= 0.\nb REAL ::= 0.0\nEND"),
    ("a real zero with an exponent", H + "a REAL ::= 0E5\nEND"),
    ("a real of two leading zeros", H + "a REAL ::= 00.5\nEND"),
    ("a real with no fraction before its exponent", H + "a REAL ::= 0.e5\nEND"),
    ("a number and two dots", H + "T ::= INTEGER (1..5)\nU ::= INTEGER (1 ..5)\nEND"),
    (
        "real numbers in a constraint",
        H + "T ::= REAL (0.5..1.5)\nU ::= REAL (1.5)\nV ::= REAL (-1.5..1)\nW ::= REAL (1..2.5)\n"
        "X ::= REAL (0 | 1.5E3 ^ -2.5)\nY ::= REAL (PLUS-INFINITY)\nEND",
    ),
    (
        "string values over several lines",
        H
        + 'a Ty ::= "one  \n   two"\nb Ty ::= "one\t\r\n\ttwo\v\f three"\nc Ty ::= "\n"\nd Ty ::= " a "\n'
        'e Ty ::= "a\n\n""b  \n"\nT ::= IA5String ("a\n b" | "\n")\nEND',
    ),
    (
        "control characters in a constraint",
        H
        + 'T ::= IA5String (FROM ({0, 0}..{1, 15} | "\t" | {7, 15}))\nU ::= UTF8String (FROM ({0, 0, 0, 128}..{0, 0, '
        '0, 159}))\nV ::= UTF8String (FROM ("\xa0".."\xff" | "a\tb") | "\t\xa0")\nEND',
    ),
    ("a control character in a string", H + 'a Ty ::= "b\x01"\nEND'),
    (
        "a control character in a constraint's string",
        H + 'T ::= IA5String (FROM ("\x00".."\x1f"))\nEND',
    ),
    ("DEL in a string", H + 'a Ty ::= "\n  \x7f"\nEND'),
    ("a C1 control character in a string", H + 'a Ty ::= "\x9f"\nEND'),
    (
        "characters by their cells",
        H + "T ::= IA5String (FROM ({0, 10} | {4, 1}..{5, 10} | {2, 2}))\n"
        "U ::= UniversalString (FROM ({0, 0, 0, 65}..{0, 1, 246, 0} | {0, 0, 0, 133}))\n"
        "V ::= IA5String (FROM ({0,10}<..<{1,0}))\nEND",
    ),
    ("cells that name no character", H + "T ::= IA5String (FROM ({8, 0}))\nEND"),
    ("cells of a surrogate", H + "T ::= BMPString (FROM ({0, 0, 216, 0}))\nEND"),
    (
        "cells of a long number",
        H + "T ::= BMPString (FROM ({0, 0, 0, 1000000000000000000000}))\nEND",
    ),
    ("three cells", H + "T ::= BMPString (FROM ({0, 0, 1}))\nEND"),
    (
        "exception specifications",
        H
        + "T ::= INTEGER (0..255 ! 5)\nU ::= INTEGER (0..7, ... ! -5)\nV ::= INTEGER (0..7, ..., 8..9 ! err)\n"
        'W ::= INTEGER (0..7 ! IA5String : "bad")\nX ::= INTEGER (0..7 ! Mod.err)\n'
        "Y ::= SEQUENCE { a INTEGER, ... ! 3, b NULL, ..., c NULL }\nZ ::= ENUMERATED { a, ... ! INTEGER : 4, b }\n"
        "A ::= CHOICE { a INTEGER, ... ! e }\nB ::= OCTET STRING (CONTAINING INTEGER ! 1)\n"
        "C ::= OCTET STRING (CONSTRAINED BY { INTEGER : x } ! 2)\nD ::= INTEGER (SIZE (1 ! 2) | 4 ! 3)\nEND",
    ),
    (
        "exception specifications of a table and of REAL's components",
        H
        + "CLS ::= CLASS { &id INTEGER UNIQUE }\nT ::= SEQUENCE { a CLS.&id ({Set} ! 5), b CLS.&id ({Set}{@a} ! e) }\n"
        "U ::= REAL (WITH COMPONENTS { mantissa (1..2 ! 1), base (2) } ! 2)\nEND",
    ),
    ("an exception of a type without a value", H + "T ::= INTEGER (0..255 ! INTEGER)\nEND"),
    (
        "an exception after a second marker",
        H + "T ::= SEQUENCE { a NULL, ..., b NULL, ... ! 4 }\nEND",
    ),
    (
        "exclusions",
        H
        + "T ::= INTEGER (0..9 EXCEPT 5)\nU ::= INTEGER (ALL EXCEPT (1 | 2))\nV ::= INTEGER (1 | 2 EXCEPT 3 ^ 4)\n"
        "W ::= INTEGER ((1 | 2) EXCEPT (3 ^ 4), ..., ALL EXCEPT 9)\nX ::= INTEGER ((1 EXCEPT 2) EXCEPT 3)\n"
        "Y ::= INTEGER (1 | (ALL EXCEPT 2))\nZ INTEGER ::= { 1..9 EXCEPT 3 | 11 }\nEND",
    ),
    ("ALL without EXCEPT", H + "T ::= INTEGER (ALL)\nEND"),
    ("ALL EXCEPT beside another element", H + "T ::= INTEGER (1 | ALL EXCEPT 2)\nEND"),
    ("ALL EXCEPT after EXCEPT", H + "T ::= INTEGER (1..9 EXCEPT ALL EXCEPT 2)\nEND"),
    ("a marker in parentheses", H + "T ::= INTEGER ((1..9, ...) | 12)\nEND"),
    ("an exception in parentheses", H + "T ::= INTEGER ((1..9 ! 1) | 12)\nEND"),
    ("an exception in a value set", H + "T INTEGER ::= { 1..9 ! 1 }\nEND"),
    ("two exclusions in a row", H + "T ::= INTEGER (1 EXCEPT 2 EXCEPT 3)\nEND"),
    (
        "elements kept as their text",
        H
        + 'T ::= IA5String (SIZE (1..4) ^ PATTERN "a*")\nU ::= SEQUENCE OF INTEGER (WITH COMPONENT (1..5))\n'
        'V ::= TIME (SETTINGS "Basic=Date Date=YMD")\nW ::= OBJECT IDENTIFIER ({1 2 3} | { iso 4 })\n'
        "X ::= OCTET STRING ('0F'H | '01'B)\nY ::= CHOICE { a INTEGER } (a : 5)\nZ ::= NULL (NULL)\n"
        "B ::= SEQUENCE { a INTEGER } (WITH COMPONENTS { a (1) } | WITH COMPONENTS { a (2) })\n"
        "C ::= SEQUENCE OF B (WITH COMPONENTS { ..., a (1 | 2) } ^ B)\nEND",
    ),
    ("a table constraint on no field", H + "A ::= INTEGER ({Set})\nEND"),
    (
        "a component list that names nothing",
        H + "T ::= SEQUENCE OF Ty (WITH COMPONENTS { ... })\nEND",
    ),
    ("a PATTERN of a number", H + "T ::= IA5String (PATTERN 5)\nEND"),
    ("an unread element in a SIZE", H + "T ::= OCTET STRING (SIZE (1 | '0F'H))\nEND"),
    ("an unread element in a FROM", H + 'T ::= IA5String (FROM (PATTERN "a"))\nEND'),
    ("no element at all", H + "T ::= INTEGER ()\nEND"),
    ("an element of punctuation", H + "T ::= INTEGER (@)\nEND"),
    (
        "contained types written in place",
        H + "T ::= GeneralString (IA5String)\nU ::= INTEGER (INCLUDES INTEGER (0..3) | Other.Ty)\n"
        "V ::= INTEGER (P { 5 } ^ [0] INTEGER)\nW ::= ANY (SEQUENCE { a INTEGER, b BOOLEAN DEFAULT TRUE })\n"
        'X ::= IA5String (FROM (NumericString) | FROM (IA5String (FROM ("a".."c"))))\nEND',
    ),
    ("a value of a module in a constraint", H + "T ::= INTEGER (Mod.ub)\nEND"),
    ("a value of a module for an end", H + "T ::= INTEGER (0..Mod.ub)\nEND"),
    ("a value of an object in a constraint", H + "T ::= INTEGER (0..obj.&ub)\nEND"),
    ("MIN alone", H + "T ::= INTEGER (MIN)\nEND"),
    ("MIN for an upper end", H + "T ::= INTEGER (1..MIN)\nEND"),
    ("an open end without a range", H + "T ::= INTEGER (1 <)\nEND"),
    ("SIZE without its parentheses", H + "T ::= OCTET STRING SIZE 5\nEND"),
    ("WITH after a type", H + "T ::= INTEGER WITH COMPONENTS { a }\nEND"),
    (
        "a parameterized value",
        H + "Ty ::= INTEGER\nival {Ty} Ty ::= 1\nref {INTEGER : x} INTEGER ::= x\nEND",
    ),
    (
        "object, object-set and value-set fields",
        H + "CLS ::= CLASS { &Vs INTEGER, &v BIT STRING, &o CLS OPTIONAL, &Os CLS OPTIONAL }\n"
        "obj CLS ::= { &Vs {1 | 2}, &v '0101'B }\nobj2 CLS ::= { &Vs {Ref}, &v 'A0'H, &o obj, &Os { obj | obj3 } }\n"
        "obj3 CLS ::= { &Vs {Ref | 9}, &v '0'B, &o { &Vs {3}, &v '1'B }, &Os { { &Vs {4}, &v '11'B }, ... } }\n"
        "Ref ::= INTEGER (1..7)\nEND",
    ),
    (
        "table constraints that are extensible or unions",
        H
        + "ALG ::= CLASS { &id INTEGER UNIQUE }\nAlgs ALG ::= { ... }\nH1 ::= SEQUENCE { id ALG.&id ({ ... }) }\n"
        "H3 ::= SEQUENCE { id ALG.&id ({Algs UNION Algs, ...}) }\n"
        "H4 ::= SEQUENCE { id ALG.&id ({Algs}{@.id, @a.b}) }\nEND",
    ),
    (
        "a table constraint with a marker among its sets",
        H + "ALG ::= CLASS { &id INTEGER UNIQUE }\nAlgs ALG ::= { ... }\n"
        "H ::= SEQUENCE { id ALG.&id ({Algs | ...}) }\nEND",
    ),
    (
        "selection types where a name may stand",
        H + "S ::= SEQUENCE OF a < Ch\nT ::= SET (SIZE (1)) OF b < N.Ch\nv Ty ::= a < Ch : 5\n"
        "U ::= INTEGER (a < Ch | b < N.Ch | 1<..<5 | a<..b)\nw Ty ::= { a < Ch : 5, b < Ch : 6 }\n"
        "X ::= P { a < Ch, a < Ch : 5 }\nEND",
    ),
    (
        "values among the actual parameters",
        H
        + "T ::= P { a : 5, CONTAINING b, PLUS-INFINITY, ob.&id, N.ob.&in.&id, INTEGER : 5, Ty : { a 1 }, N.v, NULL }\nEND",
    ),
    ("a type from an object among them", H + "T ::= P { ob.&Type }\nEND"),
    (
        "values of an all-caps type that no object is",
        H
        + "a BIG ::= CONTAINING 5\nb BIG ::= x : 5\nc BIG ::= INTEGER : 5\nd N.BIG ::= Ty : 5\ne BIG ::= x < Ch : 5\n"
        "f BIG ::= [1] NULL : NULL\ng BIG ::= N.Ty : 5\nh BIG ::= SEQUENCE { a NULL } : { a NULL }\ni BIG ::= N.ob\n"
        "j BIG ::= ob.&in\nEND",
    ),
    (
        "braced and literal actual parameters",
        H
        + "P {X} ::= SEQUENCE { a X }\nT ::= P { {'0F'H} }\nU ::= P { '0F'H }\nV ::= P { \"a\"\"b\" }\n"
        "W ::= P { -1 }\nX ::= P { TRUE }\nEND",
    ),
    (
        "the two-word builtins and external references",
        H
        + "C ::= CHARACTER STRING\nE ::= EMBEDDED PDV\nX ::= EXTERNAL\nR ::= RELATIVE-OID\nT ::= Other.Type\n"
        "U ::= SEQUENCE { a Other.Type, b Other-Mod.T2 }\nEND",
    ),
    (
        "user-defined constraints",
        H
        + "T ::= OCTET STRING (CONSTRAINED BY { -- anything -- INTEGER })\nU ::= INTEGER (CONSTRAINED BY {})\nEND",
    ),
    ("CONSTRAINED by nothing", H + "V ::= INTEGER (CONSTRAINED)\nEND"),
    (
        "range endpoints",
        H + "T ::= INTEGER (MIN..MAX)\nU ::= INTEGER (MIN<..<MAX)\nV ::= INTEGER (1<..<5 | 7 ^ 8)\n"
        "Y ::= INTEGER (low..high)\nX ::= BOOLEAN (TRUE)\nEND",
    ),
    (
        "set specs of size, alphabet and exclusion",
        H
        + 'T ::= IA5String (SIZE (1..2 | SIZE (5)) ^ FROM ("a".."z"))\nU ::= IA5String (FROM ("a".."z") '
        'EXCEPT "q")\nV ::= IA5String (ALL EXCEPT "q")\nW ::= IA5String (PATTERN "a*")\nEND',
    ),
    (
        "component, contents and type constraints",
        H + "T ::= SEQUENCE { a INTEGER, b BOOLEAN } (WITH COMPONENTS { ..., a (1) })\n"
        "U ::= OCTET STRING (CONTAINING INTEGER ENCODED BY { 2 1 1 })\nV ::= OCTET STRING (ENCODED BY der)\n"
        "W ::= INTEGER (INCLUDES Other)\nX ::= INTEGER (Other)\nEND",
    ),
    (
        "a contents constraint among other elements",
        H + "Y ::= OCTET STRING (SIZE (1) | CONTAINING INTEGER)\nEND",
    ),
    ("one in parentheses", H + "Y ::= OCTET STRING ((ENCODED BY der))\nEND"),
    (
        "an EMBEDDED PDV's identification fixed",
        H
        + "T ::= EMBEDDED PDV (WITH COMPONENTS { ..., identification (WITH COMPONENTS { fixed }) })\nEND",
    ),
    (
        "a CHARACTER STRING's under an implicit tag",
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN\n"
        "T ::= [1] CHARACTER STRING (WITH COMPONENTS { ..., string-value })\nEND",
    ),
    (
        "a tagged one's by reference",
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN\nPdv ::= [1] EMBEDDED PDV\nT ::= SEQUENCE OF Pdv "
        "(WITH COMPONENTS { ..., data-value } | WITH COMPONENTS { ..., identification })\nEND",
    ),
    (
        "the components of a tagged one",
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN\nPdv ::= [1] EMBEDDED PDV\nT ::= SEQUENCE { COMPONENTS OF Pdv }\nEND",
    ),
    (
        "a value of a tagged one",
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN\nPdv ::= [1] EXTERNAL\nT ::= SEQUENCE { a Pdv DEFAULT {b 1} }\nEND",
    ),
    (
        "component lists that say nothing about an encoding",
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN\nA ::= [2] EXTERNAL (WITH COMPONENTS { ..., data-value-descriptor })\n"
        "B Se ::= { WITH COMPONENTS { ..., a }, ..., WITH COMPONENTS { a (1) } }\nC ::= SEQUENCE { a INTEGER (0..9), "
        "c C (ALL EXCEPT WITH COMPONENTS { ..., a (1) }) OPTIONAL }\nSe ::= SEQUENCE { a INTEGER, ... }\n"
        "D ::= SEQUENCE (WITH COMPONENT (WITH COMPONENTS { ..., a })) OF Se\nE ::= REAL (WITH COMPONENTS { ..., base (2) })\n"
        "F ::= [1] EMBEDDED PDV (CONSTRAINED BY { -- a comment -- })\nEND",
    ),
    (
        "SEQUENCE OF and SET OF with sizes and names",
        H + "T ::= SEQUENCE OF INTEGER\nU ::= SEQUENCE SIZE (1..4) OF item INTEGER\n"
        "V ::= SET (SIZE (2)) OF SET OF BOOLEAN\nW ::= SEQUENCE (SIZE (1..MAX)) (SIZE (2)) OF a INTEGER\nEND",
    ),
    (
        "selection, ANY and INSTANCE OF",
        H
        + "S ::= SEQUENCE { a INTEGER }\nT ::= a < S\nU ::= ANY\nV ::= SEQUENCE { a OBJECT IDENTIFIER, "
        "b ANY DEFINED BY a }\nW ::= INSTANCE OF TYPE-IDENTIFIER\nX ::= INSTANCE OF TYPE-IDENTIFIER ({Set})\nEND",
    ),
    (
        "INSTANCE OF with a component relation",
        H + "Y ::= INSTANCE OF TYPE-IDENTIFIER ({Set}{@a})\nEND",
    ),
    ("a value of ANY, and a value set of it", H + "x ANY ::= { a 1 }\nX ANY ::= { 1 | 2 }\nEND"),
    (
        "a value set of ANY by the values' names",
        H + "X ANY ::= { a }\nY ANY ::= { a | b, ... }\nEND",
    ),
    (
        "an open type's value of a tagged type",
        H + "v Values ::= [0] INTEGER : 5\nw Values ::= [APPLICATION 2] IMPLICIT BOOLEAN : TRUE\n"
        "x Values ::= INSTANCE OF TYPE-IDENTIFIER : y : 1\nEND",
    ),
    ("literal values of an all-caps type", H + "v BIG ::= -1\nw BIG ::= 'FF'H\nx BIG ::= -0\nEND"),
    (
        "an unbraced WITH SYNTAX",
        H + "C ::= CLASS { &id INTEGER } WITH SYNTAX SYNTAX { ID &id }\nEND",
    ),
    (
        "a variable-type value field",
        H
        + "C ::= CLASS { &Type, &value &Type, &Values &Type OPTIONAL } WITH SYNTAX { &Type &value [, &Values] }\nEND",
    ),
    (
        "inline objects in a table constraint, an optional group first",
        H
        + "CLS ::= CLASS { &id INTEGER UNIQUE, &Type OPTIONAL } WITH SYNTAX { [TYPE &Type] ID &id }\n"
        "Both CLS ::= { { ID 1 } | { TYPE BOOLEAN ID 2 } }\n"
        "H ::= SEQUENCE { id CLS.&id ({ { ID 1 } | { TYPE BOOLEAN ID 2 } }), val CLS.&Type ({Both}{@id}) }\nEND",
    ),
    (
        "value forms",
        H + "v SEQUENCE OF INTEGER ::= { 1, -2, 0 }\nw Ty ::= { a 1, b { 1 2 } }\n"
        "x Ty ::= { iso(1) member-body(2) 3 }\ny Ty ::= a : { b TRUE }\nz Ty ::= INTEGER : 5\nq Ty ::= obj.&id\n"
        "r Ty ::= obj.&a.&b\ns Ty ::= -0\nt REAL ::= { mantissa 1, base 2, exponent -3 }\nu Ty ::= {}\n"
        'p Ty ::= "é""x"\nEND',
    ),
    (
        "WITH SYNTAX optional groups, nested and adjacent",
        H
        + "CLS ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL, &val INTEGER DEFAULT 5 } "
        "WITH SYNTAX { [TYPE &Type] [[VALUE &val] ID &id] }\no1 CLS ::= { ID { 1 2 } }\n"
        "o2 CLS ::= { TYPE INTEGER VALUE 4 ID { 1 3 } }\no3 CLS ::= { ID {1 4} TYPE BOOLEAN }\n"
        "Set CLS ::= { o1 | o2, ..., o3 }\nEND",
    ),
    (
        "two brackets that are two groups",
        H + "CLS ::= CLASS { &id INTEGER } WITH SYNTAX { ID &id [[ X ]] }\nEND",
    ),
    ("unbalanced syntax groups", H + "CLS ::= CLASS { &id INTEGER } WITH SYNTAX { ID &id ] }\nEND"),
    (
        "a module header of every part",
        "M { iso(1) 2 x } DEFINITIONS AUTOMATIC TAGS EXTENSIBILITY IMPLIED ::= BEGIN\nEXPORTS A, b, C{};\n"
        "IMPORTS A, b FROM X { 1 2 } C{} FROM Y y-oid D FROM Z { 1 3 x(n) } WITH SUCCESSORS E FROM W w-oid WITH "
        "DESCENDANTS;\nEND",
    ),
    ("EXPORTS ALL and an empty IMPORTS", "M DEFINITIONS ::= BEGIN EXPORTS ALL; IMPORTS ; END"),
    ("an empty EXPORTS", "M DEFINITIONS ::= BEGIN EXPORTS ; END"),
    ("an EXPORTS that ends in a comma", "M DEFINITIONS ::= BEGIN EXPORTS A, ; END"),
    ("an IMPORTS that lists nothing from a module", "M DEFINITIONS ::= BEGIN IMPORTS FROM X; END"),
    ("a module that imports from itself", "M DEFINITIONS ::= BEGIN IMPORTS A FROM M; END"),
    (
        "a module imported from twice",
        "M DEFINITIONS ::= BEGIN IMPORTS A FROM X B FROM Y C FROM X; END",
    ),
    (
        "a selection of no identifier",
        "M DEFINITIONS ::= BEGIN IMPORTS A FROM X WITH SUCCESSORS; END",
    ),
    ("an identifier of no arc", "M { } DEFINITIONS ::= BEGIN END"),
    ("an import's identifier of no arc", "M DEFINITIONS ::= BEGIN IMPORTS A FROM X { }; END"),
    ("a module named by a value", "M { iso x(n) } DEFINITIONS ::= BEGIN END"),
    ("a module named by another's value", "M { N.oid 5 } DEFINITIONS ::= BEGIN END"),
    (
        "a module's IRI",
        'M { iso standard 10646 } "/ISO/Standard/10646/\u65e5\u672c" DEFINITIONS ::= BEGIN END',
    ),
    ("a module's IRI of no solidus", 'M { 1 0 5 } "ISO/5" DEFINITIONS ::= BEGIN END'),
    ("a module's IRI alone", 'M "/ISO/5" DEFINITIONS ::= BEGIN END'),
    ("a type of the module itself by its name", H + "T ::= NULL\nU ::= M.T\nEND"),
    (
        "what an IMPORTS clause does not list",
        "M DEFINITIONS ::= BEGIN IMPORTS A FROM N;\nT ::= SEQUENCE { a N.A, b N.B }\nEND",
    ),
    ("an empty IMPORTS clause lists nothing", "M DEFINITIONS ::= BEGIN IMPORTS ;\nT ::= N.A\nEND"),
    ("a universal type restated", H + "UTF8String ::= [UNIVERSAL 12] IMPLICIT OCTET STRING\nEND"),
    ("a universal type misstated", H + "UTF8String ::= [UNIVERSAL 13] IMPLICIT OCTET STRING\nEND"),
    (
        "tags of every class",
        H + "T ::= [APPLICATION 3] IMPLICIT [PRIVATE 4] EXPLICIT [5] SEQUENCE {}\nEND",
    ),
    (
        "extension groups and markers",
        H
        + "T ::= SEQUENCE { a INTEGER, COMPONENTS OF S, ..., [[ b INTEGER ]], c BOOLEAN, [[ d NULL, COMPONENTS OF S, "
        "e NULL OPTIONAL ]], ..., COMPONENTS OF S, f REAL }\nU ::= SET { ..., [[ a NULL ]], ... }\n"
        "V ::= CHOICE { a NULL, ..., [[ b NULL, c REAL ]], d NULL, ... }\nW ::= SEQUENCE { ..., ... }\nEND",
    ),
    (
        "version numbers",
        H
        + "T ::= SEQUENCE { a INTEGER, ..., [[ 2: b INTEGER ]], [[ 4: c BOOLEAN, d NULL ]], ... }\n"
        "U ::= CHOICE { a NULL, ..., [[ 2 : b SEQUENCE { ..., [[ 3: a NULL ]] } ]] }\nV ::= SEQUENCE { a NULL, ... }\nEND",
    ),
    (
        "a version number in one bracket alone",
        H + "T ::= SEQUENCE { ..., [[ 2: b INTEGER ]], [[ c BOOLEAN ]] }\nEND",
    ),
    (
        "a version number beside an addition of no bracket",
        H + "T ::= SEQUENCE { ..., [[ 2: b INTEGER ]] }\nU ::= CHOICE { a NULL, ..., b NULL }\nEND",
    ),
    ("a version number of 1", H + "T ::= SEQUENCE { ..., [[ 1: b INTEGER ]] }\nEND"),
    (
        "version numbers that do not ascend",
        H + "T ::= SEQUENCE { ..., [[ 10: b NULL ]], [[ 9: c NULL ]] }\nEND",
    ),
    ("a bracket of nothing", H + "T ::= SEQUENCE { ..., [[ ]] }\nEND"),
    ("a bracket in the root", H + "T ::= SEQUENCE { a NULL, [[ b NULL ]], ... }\nEND"),
    ("a bracket after a second marker", H + "T ::= SET { ..., ..., [[ b NULL ]] }\nEND"),
    ("three markers", H + "T ::= SEQUENCE { ..., a NULL, ..., b NULL, ... }\nEND"),
    ("a CHOICE of nothing", H + "T ::= CHOICE { }\nEND"),
    ("a CHOICE of a marker first", H + "T ::= CHOICE { ..., a NULL }\nEND"),
    (
        "a CHOICE with a root after its additions",
        H + "T ::= CHOICE { a NULL, ..., b NULL, ..., c NULL }\nEND",
    ),
    ("an enumeration of nothing", H + "T ::= ENUMERATED { }\nEND"),
    ("an enumeration of a marker first", H + "T ::= ENUMERATED { ..., a }\nEND"),
    ("an enumeration of two markers", H + "T ::= ENUMERATED { a, ..., b, ... }\nEND"),
    ("named numbers of nothing", H + "T ::= INTEGER { }\nEND"),
    ("a named bit below zero", H + "T ::= BIT STRING { a(0), b(-1) }\nEND"),
    ("named bits of nothing", H + "T ::= BIT STRING { }\nEND"),
    ("COMPONENTS OF in a CHOICE", H + "T ::= CHOICE { a INTEGER, COMPONENTS OF S }\nEND"),
    (
        "COMPONENTS OF in a CHOICE's bracket",
        H + "T ::= CHOICE { a NULL, ..., [[ COMPONENTS OF S ]] }\nEND",
    ),
    (
        "numbers that values give",
        H
        + "n INTEGER ::= 3\nT ::= INTEGER { a(n), b(-4), c(N.top) }\nU ::= BIT STRING { a(n), b(4) }\n"
        "V ::= ENUMERATED { a, b(n), c, ..., d(N.top), e }\nW ::= [n] SEQUENCE { a [APPLICATION N.top] IMPLICIT NULL }\n"
        "x OBJECT IDENTIFIER ::= { iso member-body(n) c(N.top) n }\nEND",
    ),
    (
        "a CONTAINING value",
        H
        + "v Ty ::= CONTAINING { a 5, b CONTAINING TRUE }\nT ::= SEQUENCE { a OCTET STRING DEFAULT CONTAINING 5 }\nEND",
    ),
    ("an encoding control section", H + "ENCODING-CONTROL PER\nEND"),
    ("one of XER", H + "T ::= NULL\nENCODING-CONTROL XER GLOBAL-DEFAULTS MODIFIED-ENCODINGS\nEND"),
    (
        "ones of references Annex E does not list",
        H
        + "T ::= NULL\nENCODING-CONTROL FOO a [b] ]] 'A'H-less { } [[ ENCODING-CONTROL BAR-2\nEND",
    ),
    ("two of one reference", H + "ENCODING-CONTROL FOO a ENCODING-CONTROL FOO b\nEND"),
    ("one of TAG", H + "ENCODING-CONTROL TAG a\nEND"),
    ("one of a reference with a lower-case letter", H + "ENCODING-CONTROL Foo a\nEND"),
    ("one that has no end", H + "T ::= NULL ENCODING-CONTROL FOO a"),
    ("an assignment after one", H + "ENCODING-CONTROL FOO a END T ::= NULL END"),
    (
        "encoding references",
        "M DEFINITIONS TAG INSTRUCTIONS IMPLICIT TAGS ::= BEGIN\nT ::= [TAG: 5] [TAG : APPLICATION 6] EXPLICIT "
        '[FOO: name "x" { 1 } 5] SEQUENCE { a [BAR:] [1] NULL }\nEND',
    ),
    (
        "a default encoding reference",
        "M DEFINITIONS FOO INSTRUCTIONS ::= BEGIN\nT ::= [5] [TAG: 6] NULL\nEND",
    ),
    (
        "one of JER",
        "M DEFINITIONS JER INSTRUCTIONS ::= BEGIN\nT ::= SEQUENCE { a [ARRAY] NULL }\nEND",
    ),
    ("an XER instruction", H + "T ::= [XER:ATTRIBUTE] NULL\nEND"),
    ("a PER instruction", H + "T ::= [PER: x] NULL\nEND"),
    ("an instruction with no end", H + "T ::= [FOO: x\nEND"),
    ("one with a bracket inside", H + "T ::= [FOO: x [1] ] NULL\nEND"),
    ("one with a version bracket's end", H + "T ::= SEQUENCE { ..., [[ a [FOO: x]] }\nEND"),
    ("a reference of a lower-case letter", H + "T ::= [Foo: 5] NULL\nEND"),
    ("a tag of no number", H + "T ::= [APPLICATION] NULL\nEND"),
    ("encoding control as a type", H + "T ::= ENCODING-CONTROL\nEND"),
    ("CLASS as a type", H + "T ::= CLASS\nEND"),
    (
        "value sets",
        H
        + "VS INTEGER ::= { 1 | 2, ... }\nVT INTEGER ::= { 1, ..., 3 }\nVU INTEGER ::= { ALL EXCEPT 1 }\nEND",
    ),
    (
        "the useful classes by name",
        H + "MY ::= TYPE-IDENTIFIER\nYOURS ::= ABSTRACT-SYNTAX\nT ::= MY.&id\nEND",
    ),
    ("a useful class assigned", H + "TYPE-IDENTIFIER ::= CLASS { &id INTEGER }\nEND"),
    ("the other", H + "ABSTRACT-SYNTAX ::= TYPE-IDENTIFIER\nEND"),
    (
        "a class alias and its object",
        H + "CLS ::= CLASS { &id INTEGER }\nALIAS ::= CLS\nobj ALIAS ::= { &id 1 }\nEND",
    ),
    ("no object in a set of an alias", H + _ALIAS + "Set ALIAS ::= { 1 }\nEND"),
    ("no object of an alias", H + _ALIAS + "obj ALIAS ::= { &id 1 } : 5\nEND"),
    (
        "no object of an alias as a DEFAULT",
        H + _ALIAS + "K ::= CLASS { &obj ALIAS DEFAULT 5 }\nEND",
    ),
    ("assignments on one line", H + "a INTEGER ::= 1 b INTEGER ::= 2 END"),
    (
        "object identifier arcs",
        H + "x OBJECT IDENTIFIER ::= { 1 0 x(2) }\nEND",
    ),
    ("an object identifier arc of a string", H + 'y OBJECT IDENTIFIER ::= { 1 "a" }\nEND'),
    (
        "bit strings and their values",
        H
        + "T ::= BIT STRING { a(0), b(1) } (SIZE (2..<3))\nv T ::= { a, b }\nw T ::= '0 1 0'B\nz T ::= ''B\n"
        "y T ::= '0F'H\nu T ::= '1010'B\nEND",
    ),
    (
        "DEFAULT values",
        H
        + "T ::= SET { a [0] INTEGER DEFAULT -5, b [1] BOOLEAN DEFAULT FALSE, c NULL DEFAULT NULL, "
        "d OCTET STRING DEFAULT ''H }\nEND",
    ),
    (
        "a parameter list with a comma past its last parameter",
        H
        + """Tmpl { A, INTEGER : b, } ::= SEQUENCE (SIZE (0..b)) OF A
END
""",
    ),
    (
        "parameter lists with governors",
        H + "PT {Type, INTEGER : n} ::= SEQUENCE SIZE (n) OF Type\nT ::= PT { BOOLEAN, 5 }\n"
        "pv {Type, Type : v} SEQUENCE OF Type ::= {v}\nCLS ::= CLASS { &id INTEGER }\n"
        "PC {CLS : Objs} ::= SEQUENCE { id CLS.&id ({Objs}) }\npo {INTEGER : x} CLS ::= { &id x }\nEND",
    ),
    ("a field for a parameter", H + "PF {&Kind} ::= SEQUENCE { a INTEGER }\nEND"),
    ("a type template with a value for its body", H + "PV {Type, Type : v} Type ::= v\nEND"),
    ("an identifier where a type belongs", H + "a b c END"),
    (
        "nested and line comments",
        H
        + "T ::= /* nested /* comment */ still */ INTEGER -- line -- (1)\nU ::= INTEGER -- to the end\n"
        "END -- done",
    ),
    ("an unterminated block comment", H + "T ::= INTEGER\nEND /* trailing"),
    ("an unterminated string", H + 'v Ty ::= "abc\nEND'),
    ("a bstring of other digits", H + "v Ty ::= '012'B\nEND"),
    ("an hstring of other digits", H + "v Ty ::= 'FG'H\nEND"),
    ("an hstring of lower-case digits", H + "v Ty ::= '0f'H\nEND"),
    ("a suffix of a lower-case letter", H + "v Ty ::= '01'b\nEND"),
    ("the other suffix in lower case", H + "v Ty ::= '01'h\nEND"),
    ("a quoted literal with no suffix", H + "v Ty ::= '01' END"),
    ("a leading zero", H + "v Ty ::= 007\nEND"),
    ("a lone ampersand and a field of no name", H + "CLS ::= CLASS { & INTEGER }\nEND"),
    ("text after END", H + "END\nN DEFINITIONS ::= BEGIN END"),
    ("no END", H + "T ::= INTEGER\n"),
    ("the empty text", ""),
    ("white space X.680 does not name", H + "T\u2003::= INTEGER\nEND"),
    (
        "a no-break space",
        H
        + "T\u00a0::=\u00a0INTEGER\nv T ::= '0\u00a01'B\nw IA5String ::= \"a \u00a0\n\u00a0 b\u00a0c\"\nEND",
    ),
    (
        "a non-breaking hyphen in a name",
        H
        + "Two-Parts ::= BIT\u2011LESS\nx\u2011y Two\u2011Parts ::= z\u2011--\u2011 a comment\n1\nEND",
    ),
    (
        "one between names",
        H
        + "Two\u2011Parts ::= NULL\nx-y Two-Parts ::= NULL\nU ::= SEQUENCE { a\u2011b Two-Parts DEFAULT x\u2011y }\n"
        "V ::= RELATIVE\u2011OID\nEND",
    ),
    (
        "a comment to each character that ends a line",
        H
        + "T ::= NULL -- a\vU ::= NULL -- b\fV ::= NULL -- c\rW ::= NULL -- d\nX ::= NULL -- e -- Y ::= NULL\nEND",
    ),
    ("an underscore in a name", H + "T ::= NULL\nTwo_Parts ::= NULL\nEND"),
    ("one at its end", H + "T_ ::= NULL\nEND"),
    ("a digit of another script", H + "v INTEGER ::= ٣\nEND"),
    ("a letter of another script", H + "ét INTEGER ::= 1\nEND"),
    ("an astral character", H + "T ::= INTEGER \U0001f600\nEND"),
    ("white space in a bstring", H + "v Ty ::= '0\t1\v0\f1\r0'B\nw Ty ::= '0 1'B\nEND"),
    (
        "REAL's inner type constraints, kept as text whatever they hold",
        H
        + "F ::= REAL (WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) })\n"
        "D ::= REAL (WITH COMPONENTS { mantissa (-9007199254740991..9007199254740991), base (2), "
        "exponent (-1074..971) })\nU ::= REAL\nI ::= U (WITH COMPONENTS { mantissa (5), base (2..2), "
        "exponent (MIN..3) })\nB ::= REAL (WITH COMPONENTS { mantissa (1..2), base (10), exponent (0..1) })\n"
        "P ::= REAL (WITH COMPONENTS { mantissa (1..2) PRESENT, base (2) })\n"
        "Q ::= INTEGER (WITH COMPONENTS { mantissa (1..2), base (2) })\n"
        "X ::= REAL (WITH COMPONENTS { mantissa (1<..2), base (2) })\n"
        "Y ::= REAL (WITH COMPONENTS { mantissa (a..2), base (2) })\nZ ::= REAL (WITH COMPONENTS { base (2), base (2) })\n"
        "W ::= REAL (WITH COMPONENTS { base (2), mantissa })\n"
        "V ::= REAL (WITH COMPONENTS { base (2) } ^ WITH COMPONENTS { base (2) })\na INTEGER ::= 3\nEND",
    ),
    (
        "elements only a REAL has, kept as text",
        H + "A ::= REAL (0 | -0 | PLUS-INFINITY | MINUS-INFINITY | NOT-A-NUMBER)\n"
        "B ::= REAL (-0..1.5E3 ^ {mantissa 1, base 2, exponent -4}<..MAX)\nC ::= REAL (MIN<..-1.5)\n"
        "D ::= REAL (-0 <.. 0 EXCEPT 1.0, ..., 1.25 | (2..3.5))\nE ::= REAL (- 1.5 .. - 0)\n"
        "F ::= REAL (0 | WITH COMPONENTS { ..., base (2) })\nEND",
    ),
    ("minus zero and `<`, and no range", H + "T ::= REAL (-0 <)\nEND"),
    ("minus zero as a size", H + "T ::= IA5String (SIZE (-0..4))\nEND"),
    ("a realnumber as a character", H + "T ::= IA5String (FROM (1.5))\nEND"),
)

#: The constructs that are no syntax, by name. Every other one is read to its end: one that comes to be refused before
#: that no longer tests what comes after it.
NO_SYNTAX = frozenset(
    " ".join(name.split())
    for name in """
    repr escapes in a refusal | a signed zero is no number | a type assigned twice | a value assigned twice | a
    template and a type of one name | a class and an object set of one name | an exponent with a plus sign | a
    real zero with a fraction | a real zero with an exponent | a real of two leading zeros | a real with no
    fraction before its exponent | a control character in a string | a control character in a constraint's
    string | DEL in a string | a C1 control character in a string | an exception of a type without a value | an
    exception after a second marker | ALL without EXCEPT | ALL EXCEPT beside another element | ALL EXCEPT after
    EXCEPT | a marker in parentheses | an exception in parentheses | an exception in a value set | two
    exclusions in a row | a table constraint on no field | a component list that names nothing | a PATTERN of a
    number | no element at all | an element of punctuation | MIN alone | MIN for an upper end | an open end
    without a range | SIZE without its parentheses | WITH after a type | a table constraint with a marker among
    its sets | CONSTRAINED by nothing | a contents constraint among other elements | one in parentheses |
    INSTANCE OF with a component relation | an unbraced WITH SYNTAX | unbalanced syntax groups | an EXPORTS that
    ends in a comma | an IMPORTS that lists nothing from a module | a module that imports from itself | a module
    imported from twice | a selection of no identifier | an identifier of no arc | an import's identifier of no
    arc | a module named by a value | a module named by another's value | a module's IRI of no solidus | a
    module's IRI alone | a type of the module itself by its name | what an IMPORTS clause does not list | an
    empty IMPORTS clause lists nothing | a universal type misstated | a version number in one bracket alone | a
    version number beside an addition of no bracket | a version number of 1 | version numbers that do not ascend
    | a bracket of nothing | a bracket in the root | a bracket after a second marker | three markers | a CHOICE
    of nothing | a CHOICE of a marker first | a CHOICE with a root after its additions | an enumeration of
    nothing | an enumeration of a marker first | an enumeration of two markers | named numbers of nothing | a
    named bit below zero | named bits of nothing | COMPONENTS OF in a CHOICE | COMPONENTS OF in a CHOICE's
    bracket | an encoding control section | two of one reference | one of TAG | one of a reference
    with a lower-case letter | one that has no end | an assignment after one |
    a PER instruction | an instruction with no end | one with a bracket inside | one with a version bracket's
    end | a reference of a lower-case letter | a tag of no number | encoding control as a type | CLASS as a type
    | a useful class assigned | the other | no object in a set of an alias | no object of an alias | no object of
    an alias as a DEFAULT | an object identifier arc of a string | a parameter list with a comma past its last
    parameter | a field for a parameter | a type template with a value for its body | an identifier where a type
    belongs | an unterminated block comment | an unterminated string | a bstring of
    other digits | an hstring of other digits | an hstring of lower-case digits | a suffix of a lower-case
    letter | the other suffix in lower case | a quoted literal with no suffix | a leading zero | a lone
    ampersand and a field of no name | no END | white space X.680 does not name | a non-breaking hyphen in a
    name | an underscore in a name | one at its end | a digit of another script | a letter of another script |
    an astral character | minus zero and `<`, and no range | the empty text | text after END
""".split("|")
)

# A module of the notation's grammar, generated: every construct the printer writes, nested, combined and named in
# ways the corpus never does.
UPPER = ("Alpha", "Beta-Two", "Gamma", "T1", "Kind", "Rec")
LOWER = ("alpha", "beta-two", "id", "v1", "flag", "rec")
SIMPLE = (
    "BOOLEAN", "NULL", "REAL", "UTF8String", "IA5String", "PrintableString", "BMPString", "NumericString",
    "VisibleString", "OCTET STRING", "OBJECT IDENTIFIER", "RELATIVE-OID", "GeneralizedTime", "UTCTime",
    "CHARACTER STRING", "EMBEDDED PDV", "EXTERNAL", "TIME", "DATE", "DURATION", "OID-IRI", "ObjectDescriptor",
)  # fmt: skip

#: The word a syntax has for each field of the generated class: none begins a setting (X.681 10.6).
WORDS = {
    "&id": "ID", "&Type": "TYPE", "&val": "VALUE", "&Vs": "VALUES", "&obj": "WITH", "&Set": "ANY-OF", "&code": "CODE",
    "&Codes": "CODES", "&far": "FAR", "&odd": "ODD", "&Odd": "ODDS",
}  # fmt: skip
FIELDS = (".&id", ".&Type", ".&val", ".&Vs", ".&obj.&Type", ".&Set.&obj.&id")


class Gen:
    """Modules X.680 allows, but for a name that is nothing: what makes one illegal is the mutants' and the constructs'."""

    def __init__(self, rng: random.Random):
        self.r = rng
        #: What the module being written has assigned, whether it numbers its versions (25.16), and the types and
        #: values it may write as `Module.name` (14.7): any, or what its IMPORTS clause lists.
        self.assigned: set[str] = set()
        self.numbered = False
        self.outside = (("Mod.Type",), ("Mod.err",))
        #: The structures around what is being written, outermost first, for the levels of an at-notation (X.682
        #: 10.10): "s" a SEQUENCE or SET, "c" a CHOICE, "l" a list. None in a text that is kept inside of one.
        self.around: list[str] | None = []

    @contextlib.contextmanager
    def inside(self, kind: str):
        """One more structure around what is written."""
        before = self.around
        self.around = None if before is None else [*before, kind]
        yield
        self.around = before

    @contextlib.contextmanager
    def apart(self, kept: bool = False):
        """A type that is read on its own, whose at-notations stay in it; or, `kept`, text no at-notation may be in
        where a structure is around it."""
        before = self.around
        self.around = None if before is None or kept and before else []
        yield
        self.around = before

    def pick(self, xs):
        return self.r.choice(xs)

    def fresh(self, names) -> str:
        """A name the module has not assigned: one of `names` while there is one."""
        left = [name for name in names if name not in self.assigned]
        name = self.pick(left) if left else f"{names[0]}-{len(self.assigned)}"
        self.assigned.add(name)
        return name

    def number(self) -> str:
        n = self.pick(("0", "1", "7", "42", "255", "65536", "18446744073709551616"))
        return ("-" + n) if self.r.random() < 0.25 and n != "0" else n

    def cstring(self) -> str:
        texts = (
            "",
            "a",
            'q""q',
            "éè",
            "a b",
            "\U0001f600",
            "x\ty",
            "a  \n  b",
            "\r\n",
        )
        return '"' + self.pick(texts) + '"'

    def real(self) -> str:
        n = self.pick(
            (
                "0",
                "1.5",
                "0.",
                "2.",
                "1E3",
                "15e-10",
                "3.25E7",
                "0.05",
                "PLUS-INFINITY",
                "NOT-A-NUMBER",
            )
        )
        return ("-" + n) if self.r.random() < 0.25 and n[0].isdigit() else n

    def value(self, depth: int = 0) -> str:
        k = self.r.randrange(15 if depth < 3 else 8)
        if k == 14:
            return "CONTAINING " + self.value(depth + 1)
        if k == 0:
            return self.pick((self.number, self.real))()
        if k == 1:
            return self.cstring()
        if k == 2:
            return "'" + "".join(self.pick("01") for _ in range(self.r.randrange(0, 11))) + "'B"
        if k == 3:
            return (
                "'"
                + "".join(self.pick("0123456789ABCDEF") for _ in range(self.r.randrange(0, 6)))
                + "'H"
            )
        if k == 4:
            return self.pick(("TRUE", "FALSE", "NULL"))
        if k in (5, 6, 7):
            return self.pick(LOWER)
        if k == 8:
            return (
                "{ "
                + ", ".join(self.value(depth + 1) for _ in range(self.r.randrange(0, 4)))
                + " }"
            )
        if k == 9:
            return (
                "{ "
                + ", ".join(f"{self.pick(LOWER)} {self.value(depth + 1)}" for _ in range(1, 4))
                + " }"
            )
        if k == 10:
            arcs = [
                self.pick(("0", "1", "2", "iso", "iso(1)", "member-body(2)", "39", "a(id)"))
                for _ in range(3)
            ]
            return "{ " + " ".join(arcs) + " }"
        if k == 11:
            return f"{self.pick(LOWER)} : {self.value(depth + 1)}"
        if k == 12:
            with self.apart():
                governor = self.type(depth + 2)
            return f"{governor} : {self.value(depth + 1)}"
        return self.pick(("o1.&id", "o2.&val", "o1.&obj.&val", "made { INTEGER, 5 }.&val"))

    def endpoint(self, lower: bool) -> str:
        return self.pick(
            (("MIN",) if lower else ("MAX",))
            + (self.number(), self.number(), '"a"', self.pick(LOWER), self.cells(), "o1.&val")
        )

    def cells(self) -> str:
        return self.pick(("{0, 9}", "{4, 1}", "{0, 0, 0, 65}", "{0, 0, 0, 133}", "{0,1,246,0}"))

    def exception(self) -> str:
        if self.r.random() < 0.85:
            return ""
        named = self.pick(self.outside[1])
        return " ! " + self.pick(
            ("5", "-5", "err", named, 'IA5String : "bad"', "INTEGER : 3", "o1.&Type : 3")
        )

    def sizes(self) -> str:
        """The elements of a SIZE: numbers, ranges of them and names (X.680 51.5)."""
        parts = [
            self.pick(("0", "4", "1..8", "0..MAX", "2<..<9", "ub", "1..ub", "Kind"))
            for _ in range(self.r.randrange(1, 4))
        ]
        return " | ".join(parts) + self.pick(("", "", ", ...", ", ..., 70..80"))

    def alphabet(self) -> str:
        """The elements of a FROM: characters, ranges of them, and names (X.680 51.7)."""
        parts = [
            self.pick(('"abc"', '"a".."z"', '"0"<..<"9"', "chars", "Kind", self.cells()))
            for _ in range(self.r.randrange(1, 4))
        ]
        return self.pick((" | ", " ^ ")).join(parts) + self.pick(("", "", ", ..."))

    def element(self, depth: int) -> str:
        k = self.r.randrange(16 if depth < 3 else 4)
        if k == 12:
            with self.apart():
                return self.type(depth + 1)
        if k == 13:
            return self.pick(
                ("'0F'H", "NULL", self.pick(LOWER) + " : 5", "{ 1 2 }", "{Set}", "1.5")
            )
        if k == 14:
            with self.apart(kept=True):
                return self.pick(
                    ('SETTINGS "Basic=Date"', "WITH COMPONENT " + self.constraint(depth + 1))
                )
        if k == 15:
            return self.cells()
        if k == 0:
            return self.number()
        if k == 1:
            lo, hi = self.endpoint(True), self.endpoint(False)
            return lo + self.pick(("", "<")) + ".." + self.pick(("", "<")) + hi
        if k == 2:
            return self.pick(('"x"', "TRUE", self.pick(LOWER), "o1.&val", "o1.&obj.&val"))
        if k == 3:
            return self.pick((*UPPER, "Set.&Vs", "o1.&Type"))
        if k == 4:
            return f"SIZE ({self.sizes()}{self.exception()})"
        if k == 5:
            return f"FROM ({self.alphabet()}{self.exception()})"
        if k in (6, 7):
            return f"({self.whole(depth + 1)})"
        if k == 8:
            return self.element(4) + " EXCEPT " + self.element(4)  # neither an EXCEPT itself
        if k == 9:
            return "INCLUDES " + self.pick(UPPER)
        if k == 10:
            return 'PATTERN "[a-z]*"'
        return "WITH COMPONENTS { ..., " + self.pick(LOWER) + " PRESENT }"

    def whole(self, depth: int) -> str:
        """X.680 50.1's ElementSetSpec: unions and intersections, or ALL EXCEPT an element."""
        if self.r.random() < 0.08:
            return "ALL EXCEPT " + self.element(4)
        parts = [self.element(depth) for _ in range(self.r.randrange(1, 4))]
        seps = [self.pick((" | ", " ^ ", " UNION ", " INTERSECTION ")) for _ in parts[1:]]
        return parts[0] + "".join(s + p for s, p in zip(seps, parts[1:]))

    def set_spec(self, depth: int) -> str:
        """X.680 50.1's ElementSetSpecs."""
        k = self.r.randrange(4)
        more = "" if k > 1 else ", ..." if k else ", ..., " + self.whole(depth)
        return self.whole(depth) + more

    def constraint(self, depth: int = 0) -> str:
        k = self.r.randrange(10)
        if k == 0:
            return (
                "(CONTAINING "
                + self.type(depth + 2)
                + self.pick(("", " ENCODED BY { 2 1 1 }"))
                + ")"
            )
        if k == 1:
            return "(ENCODED BY ber)"
        if k == 2:
            held = self.pick(("", "INTEGER", "-- a comment --"))
            return "(CONSTRAINED BY { " + held + " }" + self.exception() + ")"
        if k == 3:
            return f"SIZE ({self.sizes()})"
        return "(" + self.set_spec(depth + 1) + self.exception() + ")"

    def components(self, depth: int, choice: bool) -> str:
        """X.680 25.1's ComponentTypeLists, or 29.1's AlternativeTypeLists."""

        def some(least: int, most: int) -> list[str]:
            return [self.component(depth, choice) for _ in range(self.r.randrange(least, most))]

        items = some(int(choice), 5)
        if self.r.random() < 0.4:
            items.append("..." + self.exception())
            version = 2
            for _ in range(self.r.randrange(0, 4)):
                if self.numbered or self.r.random() < 0.3:
                    number = f"{version}{self.pick((':', ' : '))}" if self.numbered else ""
                    items.append("[[ " + number + ", ".join(some(1, 3)) + " ]]")
                    version += self.r.randrange(1, 3)
                else:
                    items += some(1, 2)
            if self.r.random() < 0.4:
                items += ["..."] + ([] if choice else some(0, 3))
        return "{ " + ", ".join(items) + " }"

    def component(self, depth: int, choice: bool) -> str:
        if not choice and self.r.random() < 0.08:
            return "COMPONENTS OF " + self.pick(UPPER)
        of = self.field() if self.r.random() < 0.12 else self.type(depth + 1)
        text = self.pick(LOWER) + " " + of
        if not choice:
            k = self.r.randrange(4)
            if k == 0:
                text += " OPTIONAL"
            elif k == 1:
                text += " DEFAULT " + self.value(depth + 1)
        return text

    def named(self, signed: bool = True) -> str:
        names = [f"{self.pick(LOWER)}({self.item(signed)})" for _ in range(self.r.randrange(1, 4))]
        return " { " + ", ".join(names) + " }"

    def item(self, signed: bool = True) -> str:
        """A number, or now and then the name of a value that is one (X.680 19.1, 20.1, 22.1, 31.2.1)."""
        if self.r.random() < 0.15:
            return self.pick((self.pick(LOWER), self.pick(self.outside[1])))
        return self.number() if signed else self.number().lstrip("-")

    def enumerated(self) -> str:
        items = []
        for _ in range(self.r.randrange(1, 6)):
            k = self.r.randrange(5)
            if k == 0 and items and "..." not in items:
                items.append("...")  # an exception after it is `CONSTRUCTS`'
            elif k == 1:
                items.append(f"{self.pick(LOWER)}({self.item()})")
            else:
                items.append(self.pick(LOWER))
        return "ENUMERATED { " + ", ".join(items) + " }"

    def type(self, depth: int = 0) -> str:
        k = self.r.randrange(22 if depth < 3 else 6)
        if k in (0, 1):
            return self.pick(SIMPLE)
        if k == 2:
            return "INTEGER" + (self.named() if self.r.random() < 0.5 else "")
        if k == 3:
            return self.pick(UPPER)
        if k == 4:
            return "BIT STRING" + (self.named(signed=False) if self.r.random() < 0.5 else "")
        if k == 5:
            return self.enumerated()
        if k in (6, 7):
            with self.inside("s"):
                return self.pick(("SEQUENCE ", "SET ")) + self.components(depth, False)
        if k == 8:
            with self.inside("c"):
                return "CHOICE " + self.components(depth, True)
        if k == 9:
            size = self.pick(("", "SIZE (1..8) ", "(SIZE (2)) ", "(SIZE (1..MAX)) (SIZE (3)) "))
            name = self.pick(("", self.pick(LOWER) + " "))
            with self.inside("l"):
                return self.pick(("SEQUENCE ", "SET ")) + size + "OF " + name + self.type(depth + 1)
        if k == 10:
            cls = self.pick(("", "UNIVERSAL ", "APPLICATION ", "PRIVATE "))
            mode = self.pick(("", " IMPLICIT", " EXPLICIT"))
            tag = f"[{self.pick(('', '', '', 'TAG:'))}{cls}{self.item(signed=False)}]{mode} "
            return self.pick(("", "", "", '[FOO: as "x"] ')) + tag + self.type(depth + 1)
        if k in (11, 12, 13):
            return (
                self.type(depth + 1)
                + " "
                + " ".join(self.constraint(depth) for _ in range(self.r.randrange(1, 3)))
            )
        if k == 14:
            return self.pick(self.outside[0])
        if k == 15:
            acts = []
            with self.apart():
                for _ in range(self.r.randrange(1, 4)):
                    a = self.r.randrange(4)
                    acts.append(
                        self.pick(UPPER) if a == 0 else self.value(depth + 2) if a == 1 else "{ 1 2 }" if a == 2
                        else self.type(depth + 2)
                    )  # fmt: skip
            return self.pick(UPPER) + " { " + ", ".join(acts) + " }"
        if k == 16:
            return self.pick(LOWER) + " < " + self.pick(UPPER)
        if k == 17:
            return self.pick(("ANY", "ANY DEFINED BY " + self.pick(LOWER)))
        if k == 18:
            return self.field()
        if k == 19:
            return (
                "INSTANCE OF "
                + self.pick(("TYPE-IDENTIFIER", "CLS", self.pick(self.outside[0])))
                + self.pick(("", " ({Set})", f" ({self.object_set()})"))
            )
        return self.pick(SIMPLE)

    def field(self) -> str:
        """X.681 14.1's ObjectClassFieldType, a table constraint on it perhaps, among others; or a type an object has
        (15.1), which no table constrains."""
        if self.r.random() < 0.25:
            return self.pick(("o1.&Type", "o1.&obj.&Type", "made { INTEGER, 5 }.&Vs"))
        table = self.pick(
            ("", f" ({self.object_set()}{self.exception()})", self.relation(), self.relation())
        )
        return (
            self.pick(("CLS", "CLS", "Set", self.pick(self.outside[0])))
            + self.pick(FIELDS)
            + self.pick(("", "", "", " (0..9)"))
            + table
            + self.pick(("", "", "", " (1 | 5)"))
        )

    def relation(self) -> str:
        """X.682 10.7's component relation constraint, where a SEQUENCE or SET is around: its set by one reference, and
        each at-notation to a structure that has components, or now and then to none."""
        around = self.around or []
        if "s" not in around:
            return ""
        innermost = max(at for at, kind in enumerate(around) if kind == "s")
        ups = [up for up in range(innermost + 1) if around[innermost - up] != "l"]
        ats = []
        for _ in range(self.pick((1, 1, 2, 3))):
            up = self.pick(ups) if self.r.random() < 0.97 else self.r.randrange(4)
            dots = self.pick(("", "." * (up + 1), "." * (up + 1)))
            names = [self.pick(LOWER) for _ in range(self.pick((1, 1, 2, 3)))]
            ats.append("@" + dots + ".".join(names))
        named = self.pick(("Set", "Set", "Made { { o1 } }", self.pick(self.outside[0])))
        return f" ({{{named}}}{{{', '.join(ats)}}}{self.exception()})"

    def klass(self) -> str:
        """`CLS`, some of whose fields are of each of X.681 9.4's kinds, and perhaps its syntax: a word for
        each field, but for one that no word shows, and groups that may be left out."""
        an_object, objects = self.obj(), self.object_set()
        kinds = {
            "&id": ("OBJECT IDENTIFIER UNIQUE", ""), "&Type": ("", self.type(2)), "&val": ("INTEGER", self.value(2)),
            "&Vs": ("INTEGER", "{ " + self.set_spec(2) + " }"), "&obj": ("CLS", an_object), "&Set": ("CLS", objects),
            "&code": ("&Type", self.value(2)), "&Codes": ("&obj.&Type", "{ " + self.set_spec(2) + " }"),
            "&far": (self.pick(self.outside[0]), self.number()), "&odd": ("KLS", self.number()), "&Odd": ("KLS", "{ 1 | 2 }"),
        }  # fmt: skip
        chosen = [name for name in kinds if self.r.random() < 0.5] or ["&id"]
        fields = []
        for name in chosen:
            of, default = kinds[name]
            ends = ("", " OPTIONAL", f" DEFAULT {default}" if default else "")
            fields.append(" ".join(filter(None, (name, of))) + self.pick(ends))
        text = "CLS ::= CLASS { " + ", ".join(fields) + " }"
        if self.r.random() < 0.7:
            parts = []
            for name in chosen:
                group = f"{WORDS[name]} {name}"
                parts.append(f"[{group}]" if self.r.random() < 0.4 else group)
            if self.r.random() < 0.3 and len(parts) > 1:
                parts = ["[" + " ".join(parts[:2]) + "]"] + parts[2:]
            text += " WITH SYNTAX { " + self.pick((" ", " , ")).join(parts) + " }"
        return text

    def braced(self) -> str:
        """An object in braces, whose class's syntax it need not follow: only the lowering reads it."""
        with self.apart(kept=True):
            of = self.type(2)
        settings = {
            "&id": "{ 1 2 " + self.pick(("3", "x(4)")) + " }", "&Type": of, "&val": self.number(),
            "&Set": "{ o1 | o2, ... }", "&obj": self.pick(("o1", "{ ID { 9 } }")), "&Vs": "{ 1 | 2 }", "&code": "1",
        }  # fmt: skip
        chosen = [f for f in settings if self.r.random() < 0.5]
        if self.r.random() < 0.5:
            return "{ " + " ".join(f"{WORDS[f]} {settings[f]}" for f in chosen) + " }"
        return "{ " + ", ".join(f"{f} {settings[f]}" for f in chosen) + " }"

    def obj(self) -> str:
        """X.681 11.3's Object: in braces, by its name, from another object, or a parameterized one."""
        named = ("o1", "o2", "o1.&obj", "o2.&obj.&obj", "made { INTEGER, 5 }", *self.outside[1])
        return self.braced() if self.r.random() < 0.5 else self.pick(named)

    def objects(self, depth: int = 0) -> str:
        """X.680 50.1's set arithmetic over X.681 12.10's elements."""
        parts = [self.object_element(depth) for _ in range(self.r.randrange(1, 4))]
        seps = [self.pick((" | ", " | ", " ^ ", " UNION ", " INTERSECTION ")) for _ in parts[1:]]
        return parts[0] + "".join(s + p for s, p in zip(seps, parts[1:]))

    def object_element(self, depth: int) -> str:
        k = self.r.randrange(7 if depth < 2 else 5)
        if k == 5:
            return f"({self.objects(depth + 1)})"
        if k == 6:
            return self.object_element(3) + " EXCEPT " + self.object_element(3)
        if k < 3:
            return self.obj()
        return self.pick(
            ("Set", "o1.&Set", "Set.&obj", "Set.&Set.&obj", "Made { { o1 } }", *self.outside[0])
        )

    def object_set(self) -> str:
        """X.681 12.3's ObjectSet, its marker and its additions among it."""
        root, more = self.objects(), self.objects()
        return (
            "{ "
            + self.pick((root, root, f"{root}, ...", f"{root}, ..., {more}", "...", f"..., {more}"))
            + " }"
        )

    def governor(self) -> str:
        """The class of an object or a set: `CLS`, one that no module defines, or another module's."""
        others = [name for name in self.outside[0] if name.rpartition(".")[2].isupper()]
        return self.pick(("CLS", "CLS", "CLS", "KLS", *others))

    def assignment(self) -> str:
        k = self.r.randrange(13)
        if k == 12:
            return f"{self.fresh(('KLS',))} ::= {self.pick(('CLS', 'T1'))}"
        if k < 5:
            return f"{self.fresh(UPPER)} ::= {self.type()}"
        if k < 8:
            return f"{self.fresh(LOWER)} {self.type(1)} ::= {self.value()}"
        if k == 8:
            made = self.pick(("", " { T, INTEGER : n }"))
            name = self.fresh(("made",) if made else ("o1", "o2", "obj"))
            return f"{name}{made} {self.governor()} ::= {self.obj()}"
        if k == 9:
            made = self.pick(("", " { CLS : Set }"))
            return f"{self.fresh(('Made',) if made else ('Set',))}{made} {self.governor()} ::= {self.object_set()}"
        if k == 10:
            gov = self.pick(("", "INTEGER : ", "CLS : "))
            name = self.fresh(("P",))
            return f"{name} {{T, {gov}n}} ::= SEQUENCE {{ a T, b {self.type(2)} }}"
        return f"{self.fresh(UPPER)} {self.type(1)} ::= {{ {self.set_spec(1)} }}"

    def module(self) -> str:
        self.assigned, self.numbered = set(), self.r.random() < 0.3
        self.outside = (("Mod.Type", "Alpha.KLS"), ("Mod.err", "Alpha.v1"))
        oid = self.pick(("", " { iso(1) 2 3 }", " { 1 2 x }", ' { 1 2 3 } "/ISO/2/3"'))
        tags = self.pick(("", "EXPLICIT TAGS ", "IMPLICIT TAGS ", "AUTOMATIC TAGS "))
        ext = self.pick(("", "", "EXTENSIBILITY IMPLIED "))
        reference = "TAG INSTRUCTIONS " if self.r.random() < 0.05 else ""
        head = f"Gen{oid} DEFINITIONS {reference}{tags}{ext}::= BEGIN\n"
        if self.r.random() < 0.3:
            head += self.pick(("EXPORTS ALL;\n", "EXPORTS Alpha, id;\n", "EXPORTS ;\n"))
        if self.r.random() < 0.4:
            head += "IMPORTS Beta-Two, rec FROM Other { 1 2 } T1 FROM Third ref WITH SUCCESSORS;\n"
            self.outside = (("Other.Beta-Two", "Third.T1"), ("Other.rec",))
        body = [self.klass()] if self.r.random() < 0.6 else []
        body += [self.assignment() for _ in range(self.r.randrange(1, 7))]
        if self.r.random() < 0.05:
            body.append("ENCODING-CONTROL FOO a { b } ENCODING-CONTROL BAR")
        return head + "\n".join(body) + "\nEND\n"


def generated(count: int, seed: int) -> list[tuple[str, str]]:
    gen = Gen(random.Random(seed))
    return [(f"gen{k}.asn1", gen.module()) for k in range(count)]


def mutants(source: str, text: str, rng: random.Random, count: int) -> list[tuple[str, str]]:
    """A module cut short, a token dropped, doubled or replaced by another of the same module."""
    try:
        tokens = tokenize(text, source)
    except Asn1SyntaxError:
        return []
    offsets = [0]
    for line in text.split("\n"):
        offsets.append(offsets[-1] + len(line) + 1)
    starts = [offsets[t.line - 1] + t.column - 1 for t in tokens[:-1]]
    if not starts:
        return []
    out = []
    for k in range(count):
        i, j = rng.randrange(len(starts)), rng.randrange(len(starts))
        a = starts[i]
        b = starts[i + 1] if i + 1 < len(starts) else len(text)
        c = starts[j]
        d = starts[j + 1] if j + 1 < len(starts) else len(text)
        op = k % 4
        mutant = (
            text[:a],
            text[:a] + text[b:],
            text[:b] + text[a:b] + text[b:],
            text[:a] + text[c:d] + text[b:],
        )[op]
        out.append((f"{source}~{k}", mutant))
    return out


PIECES = (
    "'", '"', "--", "/*", "*/", "\n", " ", " ", "٣", "é", "&", "&a", "&B", "0", "01", "1", "B", "H",
    "b", "h", "a-b", "a--b", "x-", "x-1", "::=", "...", "..", "[[", "]]", "{", "}", "(", ")", "<", "|", "^", "@", ".",
    ",", "\t", "\v", "\f", "\r", "\x1c", " ", "'0 1'B", "'A b'H", "'0 1'B", '"a""b"', '"é"', "MIN",
    "MAX", "SIZE", "FROM", "INTEGER", "SEQUENCE", "OF", "CHOICE", "T", "Ty", "v", ":", "-", "!", "/", ";", "[", "]",
    ">", "=", "\x00", "\x7f", "\\", "x_y", "_", "$", "Α", "Z9", "a1-", "WITH", "CLASS", "&id", "UNIQUE",
    "DEFAULT", "OPTIONAL", "TRUE", "NULL", "EXCEPT", "CONTAINING", "TYPE-IDENTIFIER", "ANY", "\U0001f600",
    "1.5", "2E3", "1.", ".5", "E", "e-", "-0", "1..5", "ALL", "UNION", "INTERSECTION", "PATTERN", "SETTINGS", "INCLUDES",
    "0.", "0.0", "0.05", "0E1", "00.5", "0.e1", "\u2011", "a\u2011b", "\u00a0", "'0\u00a01'B", '"a\u00a0\n b"', "'aF'H", "...",
    "[TAG:", "[FOO:", "[XER:", "ENCODING-CONTROL", "Mod.Ty", "Mod.v", "M.T", "2:", "[[2:", "COMPONENTS",
    '"a \n b"', '"\x01"', "PLUS-INFINITY",
)  # fmt: skip


def lexical(count: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    frames = (
        H + "{}\nEND\n", H + "T ::= {}\nEND\n", H + "v Ty ::= {}\nEND\n", H + "T ::= INTEGER ({})\nEND\n",
        H + "T ::= SEQUENCE {{ {} }}\nEND\n", "{}",
    )  # fmt: skip
    out = []
    for k in range(count):
        length = rng.choice((1, 2, rng.randrange(1, 25)))  # short ones are often read
        body = "".join(rng.choice(PIECES) + rng.choice(("", " ")) for _ in range(length))
        out.append((f"lex{k}", rng.choice(frames).format(body)))
    return out


def corpus() -> list[tuple[str, str]]:
    """IF-1's vendored modules, the fetched ones when BCIR_ASN1_SOURCES names their sources, and the repository's
    own modules."""
    out = [(m.key, m.text) for m in asn1_corpus.load_vendored()]
    sources = os.environ.get("BCIR_ASN1_SOURCES")
    if sources:
        for source in asn1_corpus.load_manifest()["sources"]:
            if source.get("vendored"):
                continue
            try:
                data = asn1_corpus.read_source(sources, source)
            except asn1_corpus.CorpusError:
                continue  # one that was not fetched: the ones that are there are read
            out += [(m.key, m.text) for m in asn1_corpus.extract_source(source, data)]
    paths = glob.glob(os.path.join(_ROOT, "bcir", "asn1", "*.asn1"))
    paths += glob.glob(os.path.join(_ROOT, "bcir", "frontends", "asn1", "testdata", "*.asn1"))
    for path in sorted(paths):
        with open(path, encoding="utf-8") as fh:
            out.append((os.path.relpath(path, _ROOT).replace(os.sep, "/"), fh.read()))
    return out
