"""The ASN.1 front end's cases, for the oracle's round-trip law and the C++ port's parity (PORT-9).

Named constructs, modules generated from the notation's grammar, token-level mutants of a module and character-level
texts aimed at the lexer, and the corpus: IF-1's vendored modules, the fetched ones when `BCIR_ASN1_SOURCES` names a
directory of their `<id>.txt` sources (as `tools/asn1/corpus.py --sources` reads), and the repository's own modules.
`test_asn1_if2` holds the oracle's printed module to a fixed point over them; `test_cpp_asn1_front` holds the C++ front
end to the oracle over them.
"""

from __future__ import annotations

import glob
import os
import random

from bcir.frontends.asn1 import corpus as asn1_corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError, tokenize

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))

H = "M DEFINITIONS ::= BEGIN\n"

# Constructs by name: each line of a module below is one the front end reads, or refuses, in a way of its own.
CONSTRUCTS = (
    ("repr escapes in a refusal", H + '"a\tb\nc\rd" END'),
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
        "Y ::= ENUMERATED { a(2), b(2), c(1), d, ..., e(1), f(0), g }\nEND",
    ),
    ("a signed zero is no number", H + "X ::= ENUMERATED { a(-0), b }\nEND"),
    (
        "names of other modules",
        "M DEFINITIONS ::= BEGIN\nIMPORTS Ty, CLS, ob FROM N;\nA ::= SEQUENCE { a N.Ty DEFAULT 5, b [1] N.Ty }\n"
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
    ("another module's type before a value", H + "a N.Cls ::= { id 1 }\nB N.Cls ::= { a }\nEND"),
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
        "f REAL ::= 00.50e10\ng REAL ::= -3\nh REAL ::= PLUS-INFINITY\ni REAL ::= MINUS-INFINITY\n"
        "j REAL ::= NOT-A-NUMBER\nk Ty ::= { 1.5, -0.0, 2.5 }\nl Ty ::= { a 1.5, b PLUS-INFINITY }\n"
        "m BIG ::= 1.5\nT ::= P { 1.5, -2E3 }\nU ::= SEQUENCE { a REAL DEFAULT 1.5E-10 }\nEND",
    ),
    ("an exponent with a plus sign", H + "a REAL ::= 1.5E+3\nEND"),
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
        + 'T ::= IA5String (FROM ("\x00".."\x1f" | "\t" | "\x7f"))\nU ::= UTF8String (FROM ("\x80".."\x9f"))\n'
        'V ::= UTF8String (FROM ("\xa0".."\xff") | "\x01\x02")\nEND',
    ),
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
        "Y ::= SEQUENCE { a INTEGER, ... ! 3, b NULL, ... ! INTEGER : 4 }\nZ ::= ENUMERATED { a, ... ! 1, b }\n"
        "A ::= CHOICE { a INTEGER, ... ! e }\nB ::= OCTET STRING (CONTAINING INTEGER ! 1)\n"
        "C ::= OCTET STRING (CONSTRAINED BY { x } ! 2)\nD ::= INTEGER (SIZE (1 ! 2) | 4 ! 3)\nEND",
    ),
    (
        "exception specifications of a table and of REAL's components",
        H
        + "CLS ::= CLASS { &id INTEGER UNIQUE }\nT ::= SEQUENCE { a CLS.&id ({Set} ! 5), b CLS.&id ({Set}{@a} ! e) }\n"
        "U ::= REAL (WITH COMPONENTS { mantissa (1..2 ! 1), base (2) } ! 2)\nEND",
    ),
    ("an exception of a type without a value", H + "T ::= INTEGER (0..255 ! INTEGER)\nEND"),
    (
        "exclusions",
        H
        + "T ::= INTEGER (0..9 EXCEPT 5)\nU ::= INTEGER (ALL EXCEPT (1 | 2))\nV ::= INTEGER (1 | 2 EXCEPT 3 ^ 4)\n"
        "W ::= INTEGER ((1 | 2) EXCEPT (3 ^ 4), ..., ALL EXCEPT 9)\nX ::= INTEGER ((1 EXCEPT 2) EXCEPT 3)\n"
        "Y ::= INTEGER (1 | (ALL EXCEPT 2))\nZ INTEGER ::= { 1..9 EXCEPT 3 | 11 }\nEND",
    ),
    ("ALL without EXCEPT", H + "T ::= INTEGER (ALL)\nEND"),
    ("two exclusions in a row", H + "T ::= INTEGER (1 EXCEPT 2 EXCEPT 3)\nEND"),
    (
        "elements kept as their text",
        H
        + 'T ::= IA5String (SIZE (1..4) ^ PATTERN "a*")\nU ::= SEQUENCE OF INTEGER (WITH COMPONENT (1..5))\n'
        'V ::= TIME (SETTINGS "Basic=Date Date=YMD")\nW ::= OBJECT IDENTIFIER ({1 2 3} | { iso 4 })\n'
        "X ::= OCTET STRING ('0F'H | '01'B)\nY ::= CHOICE { a INTEGER } (a : 5)\nZ ::= NULL (NULL)\n"
        "A ::= INTEGER ({Set}{@x})\nB ::= SEQUENCE { a INTEGER } (WITH COMPONENTS { a (1) } | WITH COMPONENTS { a (2) })\n"
        "C ::= SEQUENCE OF Ty (WITH COMPONENTS { ... } ^ PATTERN 5)\nEND",
    ),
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
        H + "Cls ::= CLASS { &Vs INTEGER, &v BIT STRING, &o Cls OPTIONAL, &Os Cls OPTIONAL }\n"
        "obj Cls ::= { &Vs {1 | 2}, &v '0101'B }\nobj2 Cls ::= { &Vs Ref, &v 'A0'H, &o obj, &Os { obj | obj2 } }\n"
        "obj3 Cls ::= { &Vs Ref, &v '0'B, &o { &Vs {3}, &v '1'B }, &Os { { &Vs {4}, &v '11'B }, ... } }\nEND",
    ),
    (
        "table constraints that are extensible or unions",
        H
        + "Alg ::= CLASS { &id INTEGER UNIQUE }\nAlgs Alg ::= { ... }\nH1 ::= SEQUENCE { id Alg.&id ({ ... }) }\n"
        "H2 ::= SEQUENCE { id Alg.&id ({Algs | ...}) }\nH3 ::= SEQUENCE { id Alg.&id ({Algs UNION Algs, ...}) }\n"
        "H4 ::= SEQUENCE { id Alg.&id ({Algs}{@.id, @a.b}) }\nEND",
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
        + "T ::= OCTET STRING (CONSTRAINED BY { -- anything -- INTEGER })\nU ::= INTEGER (CONSTRAINED BY {})\n"
        "V ::= INTEGER (CONSTRAINED)\nEND",
    ),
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
        "W ::= INTEGER (INCLUDES Other)\nX ::= INTEGER (Other)\nY ::= INTEGER (1 | CONTAINING INTEGER)\nEND",
    ),
    (
        "an EMBEDDED PDV's identification fixed",
        H
        + "T ::= EMBEDDED PDV (WITH COMPONENTS { ..., identification (WITH COMPONENTS { fixed }) })\nEND",
    ),
    (
        "a CHARACTER STRING's under an implicit tag",
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN\nT ::= [1] CHARACTER STRING (WITH COMPONENTS { ... })\nEND",
    ),
    (
        "a tagged one's by reference",
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN\nPdv ::= [1] EMBEDDED PDV\nT ::= SEQUENCE OF Pdv "
        "(WITH COMPONENTS { ..., data-value ABSENT } | WITH COMPONENTS { ... })\nEND",
    ),
    (
        "component lists that say nothing about an encoding",
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN\nA ::= [2] EXTERNAL (WITH COMPONENTS { ... })\n"
        "B Se ::= { WITH COMPONENTS { ... }, ..., WITH COMPONENTS { a (1) } }\nC ::= SEQUENCE { a INTEGER (0..9), "
        "c C (ALL EXCEPT WITH COMPONENTS { ... }) OPTIONAL }\nSe ::= SEQUENCE { a INTEGER, ... }\n"
        "D ::= SEQUENCE SIZE (1..4) (WITH COMPONENTS { ... }) OF Se\nE ::= REAL (WITH COMPONENTS { ..., base (2) })\n"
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
        + "C ::= CLASS { &Type, &value &Type, &Values &Type OPTIONAL } WITH SYNTAX { &Type &value }\nEND",
    ),
    (
        "inline objects in a table constraint, an optional group first",
        H
        + "CLS ::= CLASS { &id INTEGER UNIQUE, &Type OPTIONAL } WITH SYNTAX { [TYPE &Type] ID &id }\n"
        "H ::= SEQUENCE { id CLS.&id ({ { ID 1 } | { TYPE BOOLEAN ID 2 } }), "
        "val CLS.&Type ({ { ID 1 } | { TYPE BOOLEAN ID 2 } }{@id}) }\nEND",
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
        + "Cls ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL, &val INTEGER DEFAULT 5 } "
        "WITH SYNTAX { [TYPE &Type] [[VALUE &val] ID &id] }\no1 Cls ::= { ID { 1 2 } }\n"
        "o2 Cls ::= { TYPE INTEGER VALUE 4 ID { 1 3 } }\no3 Cls ::= { ID {1 4} TYPE BOOLEAN }\n"
        "Set Cls ::= { o1 | o2, ..., o3 }\nEND",
    ),
    (
        "two brackets that are two groups",
        H + "Cls ::= CLASS { &id INTEGER } WITH SYNTAX { ID &id [[ X ]] }\nEND",
    ),
    ("unbalanced syntax groups", H + "Cls ::= CLASS { &id INTEGER } WITH SYNTAX { ID &id ] }\nEND"),
    (
        "a module header of every part",
        "M { iso(1) 2 x } DEFINITIONS AUTOMATIC TAGS EXTENSIBILITY IMPLIED ::= BEGIN\nEXPORTS A, b, C{};\n"
        "IMPORTS A, b FROM X { 1 2 } C{} FROM Y y-oid D FROM Z WITH SUCCESSORS E FROM W WITH DESCENDANTS;\nEND",
    ),
    ("EXPORTS ALL and an empty IMPORTS", "M DEFINITIONS ::= BEGIN EXPORTS ALL; IMPORTS ; END"),
    ("an empty EXPORTS", "M DEFINITIONS ::= BEGIN EXPORTS ; END"),
    ("a universal type restated", H + "UTF8String ::= [UNIVERSAL 12] IMPLICIT OCTET STRING\nEND"),
    ("a universal type misstated", H + "UTF8String ::= [UNIVERSAL 13] IMPLICIT OCTET STRING\nEND"),
    (
        "tags of every class",
        H + "T ::= [APPLICATION 3] IMPLICIT [PRIVATE 4] EXPLICIT [5] SEQUENCE {}\nEND",
    ),
    (
        "extension groups and markers",
        H
        + "T ::= SEQUENCE { a INTEGER, COMPONENTS OF S, ..., [[ 2: b INTEGER ]], [[ c BOOLEAN, d NULL ]], ..., "
        "e REAL }\nEND",
    ),
    ("COMPONENTS OF in a CHOICE", H + "T ::= CHOICE { a INTEGER, COMPONENTS OF S }\nEND"),
    ("an encoding control section", H + "ENCODING-CONTROL PER\nEND"),
    ("encoding control as a type", H + "T ::= ENCODING-CONTROL\nEND"),
    ("CLASS as a type", H + "T ::= CLASS\nEND"),
    (
        "value sets",
        H
        + "VS INTEGER ::= { 1 | 2, ... }\nVT INTEGER ::= { 1, ..., 3 }\nVU INTEGER ::= { ALL EXCEPT 1 }\nEND",
    ),
    (
        "the useful classes by name",
        H
        + "TYPE-IDENTIFIER ::= CLASS { &id INTEGER }\nMy ::= TYPE-IDENTIFIER\nYours ::= ABSTRACT-SYNTAX\n"
        "T ::= My.&id\nEND",
    ),
    (
        "a class alias and its object",
        H + "CLS ::= CLASS { &id INTEGER }\nALIAS ::= CLS\nobj ALIAS ::= { &id 1 }\nEND",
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
        + "T ::= BIT STRING { a(0), b(-1) } (SIZE (2..<3))\nv T ::= { a, b }\nw T ::= '0 1 0'B\nz T ::= ''B\n"
        "y T ::= '0F'H\nu T ::= '1010'B\nEND",
    ),
    (
        "DEFAULT values",
        H
        + "T ::= SET { a [0] INTEGER DEFAULT -5, b [1] BOOLEAN DEFAULT FALSE, c NULL DEFAULT NULL, "
        "d OCTET STRING DEFAULT ''H }\nEND",
    ),
    (
        "parameter lists with governors",
        H + "PT {Type, INTEGER : n} ::= SEQUENCE SIZE (n) OF Type\nT ::= PT { BOOLEAN, 5 }\n"
        "PV {Type, Type : v} Type ::= v\nCLS ::= CLASS { &id INTEGER }\n"
        "PC {CLS : objs} ::= SEQUENCE { id CLS.&id ({objs}) }\npo {INTEGER : x} CLS ::= { &id x }\n"
        "PF {&Kind} ::= SEQUENCE { a INTEGER }\nEND",
    ),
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
    ("a quoted literal with no suffix", H + "v Ty ::= '01' END"),
    ("a leading zero", H + "v Ty ::= 007\nEND"),
    ("a lone ampersand and a field of no name", H + "Cls ::= CLASS { & INTEGER }\nEND"),
    ("text after END", H + "END\nN DEFINITIONS ::= BEGIN END"),
    ("no END", H + "T ::= INTEGER\n"),
    ("the empty text", ""),
    ("white space X.680 does not name", H + "T ::= INTEGER\nEND"),
    ("a digit of another script", H + "v INTEGER ::= ٣\nEND"),
    ("a letter of another script", H + "ét INTEGER ::= 1\nEND"),
    ("an astral character", H + "T ::= INTEGER \U0001f600\nEND"),
    ("white space in a bstring", H + "v Ty ::= '0\t1\v0\f1\r0'B\nw Ty ::= '0 1'B\nEND"),
    (
        "REAL's inner subtype constraint, modelled and not",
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


class Gen:
    def __init__(self, rng: random.Random):
        self.r = rng

    def pick(self, xs):
        return self.r.choice(xs)

    def number(self) -> str:
        n = self.pick(("0", "1", "7", "42", "255", "65536", "18446744073709551616"))
        return ("-" + n) if self.r.random() < 0.25 else n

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
            "\x01",
            "\x85",
        )
        return '"' + self.pick(texts) + '"'

    def real(self) -> str:
        n = self.pick(
            (
                "0",
                "1.5",
                "0.0",
                "2.",
                "1E3",
                "15e-10",
                "3.25E7",
                "00.5",
                "PLUS-INFINITY",
                "NOT-A-NUMBER",
            )
        )
        return ("-" + n) if self.r.random() < 0.25 and n[0].isdigit() else n

    def value(self, depth: int = 0) -> str:
        k = self.r.randrange(14 if depth < 3 else 8)
        if k == 0:
            return self.pick((self.number, self.real))()
        if k == 1:
            return self.cstring()
        if k == 2:
            return "'" + "".join(self.pick("01") for _ in range(self.r.randrange(0, 11))) + "'B"
        if k == 3:
            return (
                "'"
                + "".join(self.pick("0123456789ABCDEFabc") for _ in range(self.r.randrange(0, 6)))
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
                self.pick(("0", "1", "2", "iso", "iso(1)", "member-body(2)", "39"))
                for _ in range(3)
            ]
            return "{ " + " ".join(arcs) + " }"
        if k == 11:
            return f"{self.pick(LOWER)} : {self.value(depth + 1)}"
        if k == 12:
            return f"{self.type(depth + 2)} : {self.value(depth + 1)}"
        return f"{self.pick(LOWER)}.&{self.pick(('id', 'Type', 'val'))}"

    def endpoint(self, lower: bool) -> str:
        return self.pick(
            (("MIN",) if lower else ("MAX",))
            + (self.number(), self.number(), '"a"', self.pick(LOWER), self.cells())
        )

    def cells(self) -> str:
        return self.pick(("{0, 9}", "{4, 1}", "{0, 0, 0, 65}", "{0, 0, 0, 133}", "{0,1,246,0}"))

    def exception(self) -> str:
        if self.r.random() < 0.85:
            return ""
        return " ! " + self.pick(("5", "-5", "err", "Mod.err", 'IA5String : "bad"', "INTEGER : 3"))

    def element(self, depth: int) -> str:
        k = self.r.randrange(16 if depth < 3 else 4)
        if k == 12:
            return self.type(depth + 1)
        if k == 13:
            return self.pick(
                ("'0F'H", "NULL", self.pick(LOWER) + " : 5", "{ 1 2 }", "{Set}{@id}", "1.5")
            )
        if k == 14:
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
            return self.pick(('"x"', "TRUE", self.pick(LOWER)))
        if k == 3:
            return self.pick(UPPER)
        if k == 4:
            return "SIZE " + self.constraint(depth + 1)
        if k == 5:
            return "FROM " + self.constraint(depth + 1)
        if k == 6:
            return self.constraint(depth + 1)
        if k == 7:
            return "ALL EXCEPT " + self.element(depth + 1)
        if k == 8:
            return self.element(depth + 1) + " EXCEPT " + self.element(depth + 1)
        if k == 9:
            return "INCLUDES " + self.pick(UPPER)
        if k == 10:
            return 'PATTERN "[a-z]*"'
        return "WITH COMPONENTS { ..., " + self.pick(LOWER) + " PRESENT }"

    def set_spec(self, depth: int) -> str:
        parts = [self.element(depth) for _ in range(self.r.randrange(1, 4))]
        seps = [self.pick((" | ", " ^ ", " UNION ", " INTERSECTION ")) for _ in parts[1:]]
        root = parts[0] + "".join(s + p for s, p in zip(seps, parts[1:]))
        k = self.r.randrange(4)
        if k == 0:
            return root + ", ..." + self.exception()
        if k == 1:
            return root + ", ..., " + self.element(depth) + self.exception()
        return root + self.exception()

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
            return "SIZE (" + self.set_spec(depth + 1) + ")"
        return "(" + self.set_spec(depth + 1) + ")"

    def components(self, depth: int, choice: bool) -> str:
        items = []
        for _ in range(self.r.randrange(0, 5)):
            k = self.r.randrange(10)
            if k == 0:
                items.append("..." + self.exception())
            elif k == 1:
                inner = ", ".join(
                    self.component(depth, choice) for _ in range(self.r.randrange(1, 3))
                )
                items.append("[[ " + self.pick(("", "2: ", "3:")) + inner + " ]]")
            elif k == 2 and not choice:
                items.append("COMPONENTS OF " + self.pick(UPPER))
            else:
                items.append(self.component(depth, choice))
        return "{ " + ", ".join(items) + " }"

    def component(self, depth: int, choice: bool) -> str:
        text = self.pick(LOWER) + " " + self.type(depth + 1)
        if not choice:
            k = self.r.randrange(4)
            if k == 0:
                text += " OPTIONAL"
            elif k == 1:
                text += " DEFAULT " + self.value(depth + 1)
        return text

    def named(self) -> str:
        names = [f"{self.pick(LOWER)}({self.number()})" for _ in range(self.r.randrange(1, 4))]
        return " { " + ", ".join(names) + " }"

    def enumerated(self) -> str:
        items = []
        for _ in range(self.r.randrange(1, 6)):
            k = self.r.randrange(5)
            if k == 0 and "..." not in items:
                items.append("...")  # an exception after it is `CONSTRUCTS`'
            elif k == 1:
                items.append(f"{self.pick(LOWER)}({self.number()})")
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
            return "BIT STRING" + (self.named() if self.r.random() < 0.5 else "")
        if k == 5:
            return self.enumerated()
        if k in (6, 7):
            return self.pick(("SEQUENCE ", "SET ")) + self.components(depth, False)
        if k == 8:
            return "CHOICE " + self.components(depth, True)
        if k == 9:
            size = self.pick(("", "SIZE (1..8) ", "(SIZE (2)) ", "(SIZE (1..MAX)) (SIZE (3)) "))
            name = self.pick(("", self.pick(LOWER) + " "))
            return self.pick(("SEQUENCE ", "SET ")) + size + "OF " + name + self.type(depth + 1)
        if k == 10:
            cls = self.pick(("", "UNIVERSAL ", "APPLICATION ", "PRIVATE "))
            mode = self.pick(("", " IMPLICIT", " EXPLICIT"))
            return f"[{cls}{self.r.randrange(0, 40)}]{mode} " + self.type(depth + 1)
        if k in (11, 12, 13):
            return (
                self.type(depth + 1)
                + " "
                + " ".join(self.constraint(depth) for _ in range(self.r.randrange(1, 3)))
            )
        if k == 14:
            return self.pick(UPPER) + "." + self.pick(UPPER)
        if k == 15:
            acts = []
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
            table = self.pick(
                ("", " ({Set})", " ({Set}{@id})", " ({Set | ...}{@.a, @..b})", " ({ ... })")
            )
            return "CLS." + self.pick(("&id", "&Type", "&val")) + table
        if k == 19:
            return (
                "INSTANCE OF " + self.pick(("TYPE-IDENTIFIER", "CLS")) + self.pick(("", " ({Set})"))
            )
        return self.pick(SIMPLE)

    def klass(self) -> str:
        fields = ["&id OBJECT IDENTIFIER UNIQUE", "&Type OPTIONAL", "&val INTEGER DEFAULT 5", "&Set CLS OPTIONAL",
                  "&obj CLS OPTIONAL", "&Vs INTEGER OPTIONAL", "&code &Type"]  # fmt: skip
        chosen = [f for f in fields if self.r.random() < 0.6] or fields[:1]
        text = "CLS ::= CLASS { " + ", ".join(chosen) + " }"
        if self.r.random() < 0.7:
            parts = []
            for f in chosen:
                name = f.split()[0]
                word = name[1:].upper().replace("-", "")
                group = f"{word} {name}"
                parts.append(f"[{group}]" if self.r.random() < 0.4 else group)
            if self.r.random() < 0.2 and len(parts) > 1:
                parts = ["[" + " ".join(parts[:2]) + "]"] + parts[2:]
            text += " WITH SYNTAX { " + " ".join(parts) + " }"
        return text

    def obj(self) -> str:
        settings = {
            "&id": "{ 1 2 " + self.pick(("3", "x(4)")) + " }", "&Type": self.type(2), "&val": self.number(),
            "&Set": "{ o1 | o2, ... }", "&obj": self.pick(("o1", "{ ID { 9 } }")), "&Vs": "{ 1 | 2 }", "&code": "1",
        }  # fmt: skip
        chosen = [f for f in settings if self.r.random() < 0.5]
        if self.r.random() < 0.5:
            body = " ".join(
                f"{f[1:].upper()} {settings[f]}" for f in chosen
            )  # the class's syntax, if it has one
        else:
            body = ", ".join(f"{f} {settings[f]}" for f in chosen)
        return "{ " + body + " }"

    def assignment(self) -> str:
        k = self.r.randrange(12)
        if k < 5:
            return f"{self.pick(UPPER)} ::= {self.type()}"
        if k < 8:
            return f"{self.pick(LOWER)} {self.type(1)} ::= {self.value()}"
        if k == 8:
            return f"{self.pick(('o1', 'o2', 'obj'))} CLS ::= {self.obj()}"
        if k == 9:
            return (
                "Set CLS ::= { "
                + self.pick(("o1 | o2", "o1, ...", "{ ID { 1 } }, o2", "..."))
                + " }"
            )
        if k == 10:
            gov = self.pick(("", "INTEGER : ", "CLS : "))
            return f"P {{T, {gov}n}} ::= SEQUENCE {{ a T, b {self.type(2)} }}"
        return f"{self.pick(UPPER)} {self.type(1)} ::= {{ {self.set_spec(1)} }}"

    def module(self) -> str:
        oid = self.pick(("", " { iso(1) 2 3 }", " { 1 2 x }"))
        tags = self.pick(("", "EXPLICIT TAGS ", "IMPLICIT TAGS ", "AUTOMATIC TAGS "))
        ext = self.pick(("", "", "EXTENSIBILITY IMPLIED "))
        head = f"Gen{oid} DEFINITIONS {tags}{ext}::= BEGIN\n"
        if self.r.random() < 0.3:
            head += self.pick(("EXPORTS ALL;\n", "EXPORTS Alpha, id;\n", "EXPORTS ;\n"))
        if self.r.random() < 0.4:
            head += "IMPORTS Beta-Two, rec FROM Other { 1 2 } T1 FROM Third ref WITH SUCCESSORS;\n"
        body = [self.klass()] if self.r.random() < 0.6 else []
        body += [self.assignment() for _ in range(self.r.randrange(1, 7))]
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
            path = os.path.join(sources, source["id"] + ".txt")
            if not source.get("vendored") and os.path.isfile(path):
                with open(path, "rb") as fh:
                    out += [(m.key, m.text) for m in asn1_corpus.extract_source(source, fh.read())]
    paths = glob.glob(os.path.join(_ROOT, "bcir", "asn1", "*.asn1"))
    paths += glob.glob(os.path.join(_ROOT, "bcir", "frontends", "asn1", "testdata", "*.asn1"))
    for path in sorted(paths):
        with open(path, encoding="utf-8") as fh:
            out.append((os.path.relpath(path, _ROOT).replace(os.sep, "/"), fh.read()))
    return out
