"""X.692 (02/2021) rule by rule: what the notation is, what a specification may say, and the bits where a rule fixes
them.

Every module, name and value here is our own. A row begins with the clause that decides it, and what stands last is
either None, for what is taken, or a part of what the refusal says.

`NOTATION` is what the reader decides that knows nothing of what the names stand for: a row's text is the body of an
encoding definition module, or a whole module where it says so itself. `LINK` is what the names decide (10, 12 to 18 and
Annex C), `STRUCTURES` and `CHANGES` what types and renames clauses generate (11, 15), and `SETS` what sets hold.
"""

from __future__ import annotations

from typing import NamedTuple


class Text(NamedTuple):
    clause: str
    text: str
    refused: str | None = None


def edm(body: str) -> str:
    """The module of a row: its text, or the text in a module of its own."""
    if "-DEFINITIONS" in body:
        return body
    return f"Yard ENCODING-DEFINITIONS ::= BEGIN {body} END"


NOTATION = (
    # 7: the characters, and where any other may stand
    Text("7.2", "#Crane ::= #INT -- Größe in Fuß, ° --"),
    Text("7.2", "#Crane_Lift ::= #INT", "'_' is no character of ECN"),
    Text("7.2", "#Crane\u2011Lift ::= #INT", "is no character of ECN"),
    Text("7.2", "#Crane ::= #INT /* a /* nested */ comment */"),
    Text("7.2", "#Crane ::= #INT /* a /* nested */ comment", "unterminated"),
    Text("7.2", "#Crane ::= #INT + 1", "'+' is no character of ECN"),
    Text("7.2", 'c #Crane ::= { USE #CHARS MAPPING VALUES { 1 TO "Größe" } WITH chars }'),
    # 8: the lexical items
    Text("8.1", "Crane #Lift ::= { }", "'#Lift' stands where #ENCODINGS is needed"),
    Text("8.2", "Next-In #ENCODINGS ::= { crane }"),
    Text("8.2", "NEXT #ENCODINGS ::= { crane }"),
    Text("8.2", "MAPPING #ENCODINGS ::= { crane }", "'MAPPING' is a reserved word"),
    Text("8.2", "All #ENCODINGS ::= { crane } COMPLETED BY REMAINDER", "'REMAINDER' is a reserved word"),
    Text("8.3", "#crane ::= #INT", "a class's name begins with a capital letter"),
    Text("8.3", "# Crane ::= #INT", "a class's name begins with a capital letter"),
    Text("8.3", "#INTEGER ::= #INT", "#INTEGER is built in"),
    Text("8.3", "#ENCODINGS ::= #INT", "#ENCODINGS is built in"),
    Text("8.3", "#Integer ::= #INTEGER"),
    Text("8.3", "IMPORTS #INTEGER, #REAL FROM Harbour; #Crane ::= Harbour.#INTEGER"),
    Text("8.4", "END ENCODING-DEFINITIONS ::= BEGIN END", "'END' is a reserved word"),
    Text("8.4", "IMPORTS #Crane FROM UNION;", "'UNION' is a reserved word"),
    Text("8.4", "IMPORTS UNION FROM Harbour;", "'UNION' is a reserved word"),
    Text("8.5", "#Crane ::= #ENCODINGS", "is no class"),
    Text("8.6", "crane #Crane ::= NON-ECN-BEGIN { 2 1 9 } if (a < b) { \"x\" } NON-ECN-END"),
    Text("8.6", "crane #Crane ::= NON-ECN-BEGIN { any } text NON-ECN-END"),
    Text("8.6", "crane #Crane ::= NON-ECN-BEGIN{ 2 1 9 }NON-ECN-END", "nothing stands between"),
    Text("8.6", "crane #Crane ::= NON-ECN-BEGIN { 2 1 9 } text", "without its NON-ECN-END"),
    # 10: names alone, with their module, with parameters
    Text("10.6", "crane Harbour.#Crane ::= Harbour.lift"),
    Text("10.6", "Cranes #ENCODINGS ::= Harbour.Lifts"),
    Text("10.6", "Cranes #ENCODINGS ::= { Harbour.lift | Harbour.Lifts }"),
    Text("10.6", "crane Harbour.other ::= { }", "stands where a class is needed"),
    Text("10.9.1", "#Crane ::= #INTEGER {< 5 >}", "is built in and takes no parameters"),
    Text("10.9.1", "#Crane ::= Harbour.#INTEGER {< 5 >}"),
    # 12: the link module
    Text("12.1.1", "Dock LINK-DEFINITIONS ::= BEGIN IMPORTS #Crane FROM Harbour; ENCODE #Crane WITH BER END"),
    Text("12.1.5", "Dock LINK-DEFINITIONS ::= BEGIN ENCODE #Crane WITH BER IMPORTS #Crane FROM Harbour; END",
         "'IMPORTS' stands where ENCODE is needed"),
    Text("12.1.9", "Dock LINK-DEFINITIONS ::= BEGIN IMPORTS #Crane FROM Harbour; END", "stands where ENCODE is needed"),
    Text("12.2.1", "Dock LINK-DEFINITIONS ::= BEGIN ENCODE #Crane, Harbour.#Lift WITH { crane } COMPLETED BY DER END"),
    Text("12.2.1", "Dock LINK-DEFINITIONS ::= BEGIN ENCODE #Crane END", "stands where WITH is needed"),
    Text("12.2.1", "Dock LINK-DEFINITIONS ::= BEGIN ENCODE #Crane {< #Lift >} WITH DER END", "has parameters"),
    Text("13.1.3", "Dock LINK-DEFINITIONS ::= BEGIN ENCODE #Crane WITH DER COMPLETED BY { a } ENCODE #B WITH CER END"),
    # 14: the definition module
    Text("14.1", "Yard ENCODING-DEFINITIONS ::= BEGIN END"),
    Text("14.1", "Yard { iso standard 8571 } ENCODING-DEFINITIONS ::= BEGIN END"),
    Text("14.1", "Yard ENCODING-DEFINITIONS ::= BEGIN", "stands where"),
    Text("14.1", "Yard ENCODING-DEFINITIONS ::= BEGIN END #Crane ::= #INT", "stands where a module's name is needed"),
    Text("14.1", "Yard ENCODING-DEFINITIONS BEGIN END", "stands where ::= is needed"),
    Text("14.5", "EXPORTS #Crane; RENAMES GENERATES FROM Harbour; IMPORTS lift FROM Lifts; #Crane ::= #INT"),
    Text("14.5", "IMPORTS lift FROM Lifts; EXPORTS #Crane; #Crane ::= #INT", "'EXPORTS' is a reserved word"),
    Text("14.5", "#Crane ::= #INT IMPORTS lift FROM Lifts;", "'IMPORTS' is a reserved word"),
    Text("14.6", "EXPORTS ALL; #Crane ::= #INT"),
    Text("14.6", "EXPORTS ; IMPORTS ; #Crane ::= #INT"),
    Text("14.6", "EXPORTS #Crane, lift, Lifts, Harbour.#Hook; #Crane ::= #INT"),
    Text("14.7", "EXPORTS #INTEGER; #Crane ::= #INT", "#INTEGER is built in"),
    # 15: the renames clause
    Text("15.1.1", "RENAMES GENERATES FROM Harbour #INTEGER AS #Weight IN ALL FROM Pier;"),
    Text("15.1.1", "RENAMES FROM Harbour;", "changes a name, or says GENERATES"),
    Text("15.1.1", "RENAMES GENERATES FROM Harbour IMPORTS lift FROM Lifts;", "stands where a class is needed"),
    Text("15.1.1", "RENAMES ;", "stands where a class is needed"),
    Text("15.2.1", "RENAMES #INTEGER AS #Weight IN ALL #SEQUENCE AS #Load IN #Crane, #Hook.arm.tip FROM Harbour;"),
    Text("15.2.1", "RENAMES #INTEGER AS #INT IN ALL FROM Harbour;", "#INT is built in"),
    Text("15.2.1", "RENAMES #Load {< #X >} AS #Weight IN ALL FROM Harbour;", "is named without parameters"),
    Text("15.2.1", "RENAMES #INTEGER AS #Weight FROM Harbour;", "stands where IN is needed"),
    Text("15.3.1", "RENAMES #INTEGER AS #Weight IN ALL EXCEPT #Crane, Harbour.#SET.arm FROM Harbour;"),
    Text("15.3.1", "RENAMES #INTEGER AS #Weight IN ALL, #Crane FROM Harbour;", "stands where"),
    Text("15.3.1", "RENAMES #INTEGER AS #Weight IN #Crane. FROM Harbour;", "a component's name is needed"),
    # 16: classes and structures
    Text("16.1.1", "#A ::= #OPTIONAL #B ::= #TAG #C ::= #TRANSFORM #D ::= #OUTER #E ::= #SET-OF"),
    Text("16.2.1", "#A ::= [#TAG] #INT #B ::= [#TAG(31)] #SEQUENCE { a [#Mark(0)] #INT }"),
    Text("16.2.1", "#A ::= [#TAG(-1)] #INT", "a tag's number is needed"),
    Text("16.2.1", "#A ::= [#TAG 1] #INT", "stands after a tag"),
    Text("16.2.2", "#A ::= [#TAG(1)] [#TAG(2)] #INT", "right behind another one"),
    Text("16.2.4", "#A ::= [#INT(1)] #INT", "#INT is not of the tag category"),
    Text("16.2.6", "#A ::= #INT (-5..MAX) #B ::= #INTEGER (MIN..7) #C ::= #ENUMERATED (0..3) #D ::= #INT (9)"),
    Text("16.2.6", "#A ::= #BITS (SIZE (4)) #B ::= #OCTET-STRING (SIZE (0..MAX)) #C ::= #IA5String (SIZE (1..8))"),
    Text("16.2.6", "#A ::= #BOOL (0..1)", "#BOOL takes neither bounds nor a size"),
    Text("16.2.6", "#A ::= #UTCTime (SIZE (13))", "#UTCTime takes neither bounds nor a size"),
    Text("16.2.6", "#A ::= #INT (SIZE (4))", "'SIZE' stands where a number is needed"),
    Text("16.2.6", "#A ::= #BITS (4)", "stands where SIZE is needed"),
    Text("16.2.6", "#A ::= #Crane (0..4)", "#Crane takes neither bounds nor a size"),
    Text("16.2.6", "#A ::= #SEQUENCE { a #TAG }", "#TAG is no field of a structure"),
    Text("16.2.6", "#A ::= #SEQUENCE { a #SEQUENCE }", "#SEQUENCE is no field of a structure"),
    Text("16.2.6", "#A ::= [#TAG(1)] #OPTIONAL", "#OPTIONAL is no field of a structure"),
    Text("16.2.10", "#A ::= #BITS (SIZE 4)", "stands where"),
    Text("16.2.10", "#A ::= #INT (MIN)", "MIN stands alone"),
    Text("16.2.10", "#A ::= #INT (1..2..3)", "stands after a range"),
    Text("16.2.11", "#A ::= #BITS (SIZE (MIN..4))", "a size has no MIN"),
    Text("16.2.11", "#A ::= #BITS (SIZE (-4))", "a size is not negative"),
    Text("16.2.11", "#A ::= #INT (5..4)", "no value lies between 5 and 4"),
    Text("16.2.12", "#A ::= #INT { a #INT }", "#INT is no constructor"),
    Text("16.3.1", "#A ::= #ALTERNATIVES { a #INT, b #CHOICE { c #NUL } }"),
    Text("16.3.1", "#A ::= #CHOICE { }", "one alternative or more"),
    Text("16.3.1", "#A ::= #CHOICE { a #INT OPTIONAL-ENCODING #OPTIONAL }", "none of them optional"),
    Text("16.3.1", "#A ::= #CHOICE { #INT }", "has no name"),
    Text("16.4.1", "#A ::= #REPETITION { #INT } #B ::= #SET-OF { item #INT } (SIZE (2..9))"),
    Text("16.4.1", "#A ::= #SEQUENCE-OF { }", "repeats one structure"),
    Text("16.4.1", "#A ::= #SEQUENCE-OF { a #INT, b #INT }", "repeats one structure"),
    Text("16.4.1", "#A ::= #SEQUENCE-OF { a #INT OPTIONAL-ENCODING #OPTIONAL }", "which is not optional"),
    Text("16.4.1", "#A ::= #SEQUENCE { a #INT } (SIZE (4))", "only a repetition has a size"),
    Text("16.5.1", "#A ::= #SEQUENCE { } #B ::= #CONCATENATION { a [#TAG] #INT OPTIONAL-ENCODING #Maybe }"),
    Text("16.5.1", "#A ::= #SEQUENCE { a #INT, }", "has a part without anything in it"),
    Text("16.5.1", "#A ::= #SEQUENCE { #INT }", "has no name"),
    Text("16.5.1", "#A ::= #SEQUENCE { a #INT OPTIONAL-ENCODING }", "stands where a class is needed"),
    Text("16.5.2", "#A ::= #SEQUENCE { a #INT OPTIONAL-ENCODING #NUL }", "is not of the optionality category"),
    Text("16.5.1", "#A ::= #SEQUENCE { a #INT, a #NUL }", "two components are called 'a'"),
    # 17: the objects
    Text("17.1.5", "a #A ::= b c #A ::= Harbour.b d #A ::= b {< 5 >}"),
    Text("17.1.5", "a #A ::= Lifts", "stands where an encoding object is needed"),
    Text("17.2", "a #A ::= { } b #A ::= { ANY WORDS AND, 5 bits:'01'B { x | y } }"),
    Text("17.3.1", "a #A ::= { ENCODE WITH { b | C } COMPLETED BY PER-CANONICAL-UNALIGNED }"),
    Text("17.3.1", "a #A ::= { ENCODE WITH BER COMPLETED BY DER BY }", "stands after an encoding object"),
    Text("17.4.1", "a #A ::= { USE #B MAPPING FIELDS WITH b } c #A ::= { USE #B MAPPING ORDERED VALUES WITH DER }"),
    Text("17.4.1", "a #A ::= { USE #B MAPPING FIELDS WITH { b } }"),
    Text("17.4.1", "a #A ::= { USE #B MAPPING FIELDS }", "stands where WITH is needed"),
    Text("17.4.1", "a #A ::= { USE #B WITH b }", "stands where MAPPING is needed"),
    Text("17.5.1", "a #A ::= { ENCODE STRUCTURE { x b, y [c] USE-SET, z [USE-SET] { } OPTIONAL-ENCODING d }"
         " WITH DER }"),
    Text("17.5.1", "a #A ::= { ENCODE STRUCTURE { STRUCTURED WITH [b] USE-SET } WITH DER }"),
    Text("17.5.1", "a #A ::= { ENCODE STRUCTURE { x b STRUCTURED WITH c } }"),
    Text("17.5.1", "a #A ::= { ENCODE STRUCTURE { b {< x >} STRUCTURED WITH c } }"),
    Text("17.5.1", "a #A ::= { ENCODE STRUCTURE { Harbour.b STRUCTURED WITH Harbour.c } }"),
    Text("17.5.1", "a #A ::= { ENCODE STRUCTURE { x b, STRUCTURED WITH c } }", "a comma stands behind the last"),
    Text("17.5.1", "a #A ::= { ENCODE STRUCTURE { x b y c } }", "stands after the encodings of a structure"),
    Text("17.5.10", "a #A ::= { ENCODE STRUCTURE { b OPTIONAL-ENCODING c } }", "begins with its identifier"),
    Text("17.6.1", "a #A ::= { ENCODE-DECODE b DECODE AS IF { } }"),
    Text("17.6.1", "a #A ::= { ENCODE-DECODE b DECODE IF c }", "stands where AS is needed"),
    Text("17.7.1", "a #A ::= { OPTIONS { b, { ALL }, d {< 1 >} } WITH e }"),
    Text("17.7.1", "a #A ::= { OPTIONS { } WITH e }", "has a part without anything in it"),
    Text("17.7.1", "a #A ::= { OPTIONS { b } }", "stands where WITH is needed"),
    # 18: the sets
    Text("18.1.1", "A #ENCODINGS ::= DER B #ENCODINGS ::= A COMPLETED BY { b } C #ENCODINGS ::= { a | A UNION b }"),
    Text("18.1.5", "A #ENCODINGS ::= { a | DER }", "the built-in set DER is no member"),
    Text("18.1.5", "A #ENCODINGS ::= { a, b }", "stands after a member of a set"),
    Text("18.1.5", "A #ENCODINGS ::= { a | { } }", "stands where"),
    Text("18.1.6", "A #ENCODINGS ::= { }", "has a part without anything in it"),
    Text("18.1.6", "A #ENCODINGS ::= { a | }", "has a part without anything in it"),
    Text("18.2.1", "A #ENCODINGS ::= PER-BASIC-ALIGNED COMPLETED BY PER-CANONICAL-ALIGNED"),
    Text("18.2.1", "A #ENCODINGS ::= CER {< 5 >}", "stands where"),
    # 19: the mappings
    Text("19.1.7", "a #A ::= { USE #B MAPPING SOMEHOW WITH b }", "begins no mapping of values"),
    Text("19.2.5", "a #A ::= { USE #INT MAPPING VALUES { TRUE TO 1, FALSE TO -1, '0F'H TO \"x\" } WITH b }"),
    Text("19.2.5", "a #A ::= { USE #INT MAPPING VALUES { TRUE, FALSE } WITH b }", "a mapped value is"),
    Text("19.2.5", "a #A ::= { USE #INT MAPPING VALUES { } WITH b }", "has a part without anything in it"),
    Text("19.4.3", "a #A ::= { USE #INT MAPPING TRANSFORMS { t, { INT-TO-INT negate:value } } WITH b }"),
    Text("19.4.3", "a #A ::= { USE #INT MAPPING TRANSFORMS { } WITH b }", "has a part without anything in it"),
    Text("19.6.6", "a #A ::= { USE #B MAPPING DISTRIBUTION { -9..-1 TO low, 5 TO mid, REMAINDER TO high } WITH b }"),
    Text("19.6.8", "a #A ::= { USE #B MAPPING DISTRIBUTION { 5..5 TO low } WITH b }", "a range rises"),
    Text("19.6.10", "a #A ::= { USE #B MAPPING DISTRIBUTION { REMAINDER TO b, 5 TO c } WITH b }", "stands last"),
    Text("19.6.11", "a #A ::= { USE #B MAPPING DISTRIBUTION { 1..5 TO b, 5 TO c } WITH b }", "a value is mapped twice"),
    Text("19.6.11", "a #A ::= { USE #B MAPPING DISTRIBUTION { 1..5 TO b, 6 TO b } WITH b }"),
    Text("19.7.5", "a #A ::= { USE #BITS MAPPING TO BITS { 0 TO '0'B, 1..2 TO '07'H..'08'H, 5 TO ''B } WITH b }"),
    Text("19.7.9", "a #A ::= { USE #BITS MAPPING TO BITS { 0 TO '0'B, 0 TO '1'B } WITH b }", "a value is mapped twice"),
    Text("19.7.14", "a #A ::= { USE #BITS MAPPING TO BITS { 1..2 TO '01'B..'110'B } WITH b }", "not equally many"),
    Text("19.7.15", "a #A ::= { USE #BITS MAPPING TO BITS { 2..1 TO '01'B..'10'B } WITH b }", "a range rises"),
    Text("19.7.16", "a #A ::= { USE #BITS MAPPING TO BITS { 1..3 TO '00'B..'01'B } WITH b }", "is not as wide as"),
    Text("19.7.16", "a #A ::= { USE #BITS MAPPING TO BITS { 1..3 TO '11'B..'01'B } WITH b }", "is not as wide as"),
    # A: what is changed in X.680's notation
    Text("A.1", "Yard { 2 1 { 5 } } ENCODING-DEFINITIONS ::= BEGIN END", "an arc of an object identifier is needed"),
    Text("A.1", "Yard { yard(2) one(1) 7 } ENCODING-DEFINITIONS ::= BEGIN END"),
    Text("A.1", "Yard { yard 1 7 } ENCODING-DEFINITIONS ::= BEGIN END", "no arc is called 'yard' here"),
    Text("A.1", "Yard { itu-r(0) recommendation 7 } ENCODING-DEFINITIONS ::= BEGIN END", "written with its number"),
    Text("A.1", "Yard { joint-iso-itu-t country(16) 7 } ENCODING-DEFINITIONS ::= BEGIN END"),
    Text("A.1", "Yard { joint-iso-itu-t country 7 } ENCODING-DEFINITIONS ::= BEGIN END", "'country' is written with its number"),
    Text("A.1", "Yard { 1 40 7 } ENCODING-DEFINITIONS ::= BEGIN END", "is no object identifier"),
    Text("A.1", "Yard { } ENCODING-DEFINITIONS ::= BEGIN END", "is no object identifier"),
    Text("A.1", "IMPORTS #Crane, lift, Lifts FROM Harbour { 2 1 9 } WITH SUCCESSORS #B FROM Pier WITH DESCENDANTS;"),
    Text("A.1", "IMPORTS #Crane, FROM Harbour;", "'FROM' is a reserved word"),
    Text("A.1", "IMPORTS 5 FROM Harbour;", "is no name of a class, an object or a set"),
    # C: parameters
    Text("C.1", "a {< #A, REFERENCE:b, #ENCODINGS:C, #B:d, #B:E, #B.&width:f, INTEGER:g >} #A ::= { }"),
    Text("C.1", "#A {< #X >} ::= #X A {< REFERENCE:x >} #ENCODINGS ::= { a {< x >} }"),
    Text("C.1", "a {< b >} #A ::= { }", "is no dummy parameter of its governor"),
    Text("C.1", "a {< REFERENCE:B >} #A ::= { }", "is no dummy parameter of its governor"),
    Text("C.1", "a {< #ENCODINGS:b >} #A ::= { }", "is no dummy parameter of its governor"),
    Text("C.1", "a {< #B:#C >} #A ::= { }", "is no dummy parameter of its governor"),
    Text("C.1", "a {< #B:MAPPING >} #A ::= { }", "'MAPPING' is a reserved name"),
    Text("C.1", "a {< >} #A ::= { }", "has a part without anything in it"),
    Text("C.2", "a {< #B:c, #B:c >} #A ::= { }", "two parameters are called 'c'"),
    Text("C.3", "EXPORTS #A {< >}, a {< >}, A {< >}; IMPORTS b {< >} FROM Harbour; #A {< #X >} ::= #X"),
    Text("C.3", "IMPORTS b {< 5 >} FROM Harbour;", "and no parameter"),
    Text("C.4", "a #A ::= b {< 5, { 1 | 2 }, #X, { }, x.y, STRUCTURE, OUTER >}"),
    Text("C.4", "a #A ::= b {< 5,, 6 >}", "has a part without anything in it"),
    # the brackets
    Text("17.1.3", "a #A ::= { ( }", "'}' closes nothing"),
    Text("17.1.3", "a #A ::= { ( ", "is not closed"),
    Text("17.1.3", "a #A ::= " + "{" * 101 + "}" * 101, "brackets stand deeper than 100"),
)  # fmt: skip


# --- what the names stand for: clauses 10 to 18 and Annex C ------------------------------------------------------------

#: The ASN.1 modules whose types the rows encode.
HARBOUR = """Harbour { 2 1 9 1 } DEFINITIONS AUTOMATIC TAGS ::= BEGIN
  Crane ::= SEQUENCE { reach INTEGER (0..63), load Load, hook BOOLEAN OPTIONAL, parts Parts }
  Load ::= INTEGER (0..1000)
  Parts ::= SEQUENCE (SIZE (0..31)) OF Part
  Part ::= SEQUENCE { number INTEGER (0..255), at SEQUENCE { x INTEGER, y INTEGER } }
  Lift ::= CHOICE { up BOOLEAN, down [5] Load }
  Sealed ::= OCTET STRING (CONTAINING Part)
  INT ::= BOOLEAN
  Pair {Item} ::= SEQUENCE { one Item, two Item }
  Twin ::= Pair { Load }
END"""
PIER = """Pier { 2 1 9 2 } DEFINITIONS ::= BEGIN IMPORTS Load, Crane, Part FROM Harbour;
  Berth ::= SEQUENCE { load Load, crane Crane, part Harbour.Part }
  Part ::= NULL
END"""


def linked(text: str) -> str:
    """The modules of a row: its text, or the text in a module that imports what Harbour has."""
    if "-DEFINITIONS" in text:
        return text
    if not text.startswith(("IMPORTS", "EXPORTS", "RENAMES")):
        text = f"IMPORTS #Crane, #Load, #Parts, #Part, #Lift, #Sealed, #Twin FROM Harbour; {text}"
    return f"Yard ENCODING-DEFINITIONS ::= BEGIN {text} END"


def also(body: str, name: str = "Shed") -> str:
    """A second definition module beside that of a row."""
    return f" {name} ENCODING-DEFINITIONS ::= BEGIN {body} END"


def dock(body: str) -> str:
    """A link module beside the modules of a row."""
    return f" Dock LINK-DEFINITIONS ::= BEGIN {body} END"


_PER = "{ ENCODE WITH PER-BASIC-UNALIGNED }"
#: The governor of a value: the type of a class's field (C.1 a, 17.2.4).
_SIZE = "#CONDITIONAL-INT.&encoding-space-size"
_SPACE = "{ ENCODING-SPACE SIZE 8 }"
_INT = "{ ENCODING " + _SPACE + " }"
_THERE = "o {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY field-to-be-used USING r }"
_YARD = "#Beam ::= #INT (0..9) beam #Beam ::= " + _PER + " Beams #ENCODINGS ::= { beam }"

LINK = (
    # 10.4: where a name comes from
    Text("10.4.1", "#Beam ::= #INT beam #Beam ::= " + _INT),
    Text("10.4.1", "beam #Beam ::= " + _INT, "#Beam is neither defined nor imported here"),
    Text("10.4.1", "RENAMES GENERATES FROM Harbour; crane #Crane ::= " + _PER),
    Text("10.4.2", linked("EXPORTS beam; " + _YARD) + also("IMPORTS #Beam FROM Yard;"), "Yard does not export #Beam"),
    Text("10.4.2", linked("EXPORTS #Beam; " + _YARD) + also("IMPORTS #Beam FROM Yard; b #Beam ::= " + _PER)),
    Text("10.4.2", linked(_YARD) + also("IMPORTS #Beam FROM Yard; b #Beam ::= " + _PER)),
    Text("10.4.2", linked("EXPORTS ALL; " + _YARD) + also("IMPORTS #Beam FROM Yard; b #Beam ::= " + _PER)),
    Text("10.4.2", linked("EXPORTS ; RENAMES GENERATES FROM Harbour;") + also("IMPORTS #Crane FROM Yard;")),
    Text("10.4.2", linked("IMPORTS #Crane FROM Harbour;") + also("IMPORTS #Crane FROM Yard;"),
         "#Crane is imported from Yard, but only Harbour offers it"),
    Text("10.4.2", linked(_YARD) + also("IMPORTS #Beam FROM Yard;") + also("IMPORTS #Beam FROM Shed;", "Loft")),
    Text("10.4.3", "IMPORTS #Load FROM Pier;", "Pier has no type that generates #Load"),
    Text("10.4.4", "EXPORTS #Crane; RENAMES GENERATES FROM Harbour;", "is exported by the renames clause"),
    Text("10.4.6", linked("EXPORTS #Beam; " + _YARD) + also("IMPORTS beam FROM Yard;"), "Yard does not export beam"),
    Text("10.4.8", linked("EXPORTS #Beam; " + _YARD) + also("IMPORTS Beams FROM Yard;"), "Yard does not export Beams"),
    Text("10.4.8", linked("EXPORTS Beams; " + _YARD) + also("IMPORTS Beams FROM Yard; Mine #ENCODINGS ::= Beams")),
    # 10.6: a name with its module
    Text("10.6.1", "b Pier.#Berth ::= " + _PER, "Pier.#Berth is not imported from Pier"),
    Text("10.6.2", "IMPORTS #INT FROM Harbour; b Harbour.#INT ::= " + _PER),
    Text("10.6.2", "RENAMES GENERATES FROM Harbour; b Yard.#INT ::= " + _PER + " c Harbour.#INT ::= b"),
    Text("10.6.2", "b Harbour.#INT ::= " + _PER, "Harbour.#INT is not imported from Harbour"),
    Text("10.6.3", "b Harbour.#Crane ::= " + _PER, "is written without its module, being the only #Crane here"),
    Text("10.6.3", "IMPORTS #Part FROM Harbour #Part FROM Pier; b #Part ::= " + _PER, "its module is to be named"),
    Text("10.6.3", "IMPORTS #Part FROM Harbour #Part FROM Pier; b Harbour.#Part ::= " + _PER + " c Pier.#Part ::= " + _PER),
    Text("10.6.3", linked(_YARD) + also(_YARD) + also("IMPORTS beam FROM Yard beam FROM Shed; A #ENCODINGS ::= { beam }",
                                                    "Loft"), "its module is to be named"),
    Text("10.6.3", linked(_YARD) + also(_YARD) + also("IMPORTS beam FROM Yard beam FROM Shed; A #ENCODINGS ::= "
                                                    "{ Yard.beam | Shed.beam }", "Loft")),
    Text("10.6.3", linked(_YARD) + also("IMPORTS Beams FROM Yard; A #ENCODINGS ::= Yard.Beams"), "is written without its module"),
    # 12: the link module
    Text("12.1.2", dock("IMPORTS #Crane FROM Harbour; ENCODE #Crane WITH DER") + " Quay" + dock(
        "IMPORTS #Load FROM Harbour; ENCODE #Load WITH DER")[5:], "two link modules are given"),
    Text("12.1.7", dock("ENCODE #Crane WITH DER"), "#Crane is neither defined nor imported here"),
    Text("12.1.7", dock("IMPORTS #Crane FROM Harbour; ENCODE #Crane WITH { crane } COMPLETED BY DER"),
         "crane is neither defined nor imported here"),
    Text("12.1.8", dock("IMPORTS #Crane FROM Harbour; ENCODE #Crane WITH DER")),
    Text("12.1.8", linked("RENAMES GENERATES FROM Harbour;") + dock("IMPORTS #Crane FROM Yard; ENCODE #Crane WITH DER")),
    Text("12.1.8", linked(_YARD) + dock(
        "IMPORTS #Crane FROM Harbour Beams, beam FROM Yard; ENCODE #Crane WITH Beams COMPLETED BY { beam }")),
    Text("12.2.2", linked(_YARD) + dock("IMPORTS #Beam FROM Yard; ENCODE #Beam WITH DER"),
         "Yard.#Beam is no structure that an ASN.1 type generates"),
    Text("12.2.2", dock("ENCODE #INTEGER WITH DER"), "#INTEGER is no structure that an ASN.1 type generates"),
    Text("12.2.2", dock("IMPORTS #INT FROM Harbour; ENCODE Harbour.#INT WITH DER")),
    Text("12.2.5", dock("IMPORTS #Crane, #Load FROM Harbour; ENCODE #Crane, #Load WITH DER ENCODE #Crane WITH BER"),
         "the type Harbour.Crane is encoded twice"),
    Text("12.2.5", linked("RENAMES GENERATES FROM Harbour;") + dock(
        "IMPORTS #Load FROM Yard #Crane FROM Harbour; ENCODE #Crane, #Load WITH DER")),
    Text("12.2.5", linked("RENAMES GENERATES FROM Harbour;") + dock(
        "IMPORTS #Load FROM Yard #Load FROM Harbour; ENCODE Yard.#Load, Harbour.#Load WITH DER"),
         "the type Harbour.Load is encoded twice"),
    # 14: what a module may name, take and give
    Text("14.4", linked("") + also("", "Yard"), "two modules are called Yard"),
    Text("14.4", also("", "Pier"), "two modules are called Pier"),
    Text("14.4", "Yard { 2 1 9 2 } ENCODING-DEFINITIONS ::= BEGIN END", "Yard has the identifier of another module"),
    Text("14.7", "EXPORTS #Crane; IMPORTS #Crane FROM Harbour;", "is the structure of an ASN.1 type"),
    Text("14.7", "EXPORTS #Beam;", "#Beam is exported and neither defined here nor imported once"),
    Text("14.7", linked(_YARD) + also("EXPORTS beam; IMPORTS beam FROM Yard;")),
    Text("14.11", "IMPORTS #Barge FROM Harbour;", "Harbour has no type that generates #Barge"),
    Text("14.11", "IMPORTS #Pair FROM Harbour;", "Harbour has no type that generates #Pair"),
    Text("14.11", "IMPORTS crane FROM Harbour;", "crane is no class, and an ASN.1 module offers nothing else"),
    Text("14.11", "IMPORTS #EXTERNAL, #EMBEDDED-PDV FROM Harbour; #Beam ::= Harbour.#EMBEDDED-PDV"),
    Text("14.12", "#Beam ::= #INT #Beam ::= #BOOL", "#Beam is defined twice"),
    Text("14.12", "#Crane ::= #INT", "#Crane is imported and defined"),
    Text("14.12", "RENAMES GENERATES FROM Harbour; #Crane ::= #INT", "is generated by the renames clause and defined"),
    Text("14.12", "a #INT ::= { ENCODE WITH Beams }", "Beams is neither defined nor imported here"),
    Text("14.12", "a #INT ::= b", "b is neither defined nor imported here"),
    Text("14.13", "a #INT ::= b b #INT ::= " + _INT),
    # 15: the renames clause
    Text("15.1.2", linked(_YARD) + also("RENAMES GENERATES FROM Yard;"), "which is no ASN.1 module at hand"),
    Text("15.1.5", linked("RENAMES GENERATES FROM Harbour GENERATES FROM Pier;") + also("IMPORTS #Part FROM Yard;"),
         "Yard generates #Part from Harbour and from Pier, so it offers neither"),
    Text("15.1.5", linked("RENAMES GENERATES FROM Harbour GENERATES FROM Pier;") + also("IMPORTS #Berth, #Crane FROM Yard;")),
    Text("15.1.7", "RENAMES GENERATES FROM Harbour; IMPORTS #Crane FROM Harbour;", "the renames clause has made another"),
    Text("15.1.7", "RENAMES GENERATES FROM Harbour; IMPORTS #Berth FROM Pier; b #Berth ::= " + _PER),
    Text("15.1.9", "RENAMES GENERATES FROM Harbour GENERATES FROM Pier; b #Part ::= " + _PER, "its module is to be named"),
    Text("15.1.9", "RENAMES GENERATES FROM Harbour GENERATES FROM Pier; b Yard.#Part ::= " + _PER,
         "Yard.#Part is more than one structure"),
    Text("15.1.9", "RENAMES GENERATES FROM Harbour GENERATES FROM Pier; b Pier.#Part ::= " + _PER),
    Text("15.1.10", "IMPORTS Harbour.#Crane FROM Harbour;", "is imported by its name alone"),
    Text("15.2.1", "RENAMES GENERATES FROM Harbour GENERATES FROM Harbour;", "generates from Harbour twice"),
    Text("15.2.2", "RENAMES #INT AS #Mine IN ALL FROM Harbour; #Mine ::= #INT", "is no class of a generated structure"),
    Text("15.2.2", "RENAMES #Load AS #Mine IN ALL #Load AS #Yours IN #Lift FROM Harbour; #Mine ::= #Load #Yours ::= #Load",
         "is renamed at one place as #Mine and as #Yours"),
    Text("15.2.2", "RENAMES #Load AS #Mine IN #Crane, #Twin #Load AS #Yours IN #Lift FROM Harbour; #Mine ::= #Load #Yours ::= #Load"),
    Text("15.2.3", "RENAMES Harbour.#INT AS #Mine IN ALL FROM Harbour; #Mine ::= Harbour.#INT"),
    Text("15.2.3", "RENAMES Harbour.#Load AS #Mine IN ALL FROM Harbour; #Mine ::= #Load", "is written without its module here"),
    Text("15.2.3", "RENAMES #Barge AS #Mine IN ALL FROM Harbour; #Mine ::= #INTEGER", "refers to no type that generates #Barge"),
    Text("15.2.3", "RENAMES #Load AS #Mine IN #Berth FROM Pier; IMPORTS #Load FROM Harbour; #Mine ::= #Load"),
    Text("15.2.3", "RENAMES Harbour.#Part AS #Mine IN #Berth FROM Pier; IMPORTS #Part FROM Harbour; #Mine ::= Harbour.#Part"),
    Text("15.2.5", "RENAMES #Load AS #Mine IN ALL FROM Harbour;", "no assignment here says `#Mine ::=`"),
    Text("15.2.5", "RENAMES #Load AS #Mine IN ALL FROM Harbour; #Mine ::= #INTEGER", "is assigned as something else than"),
    Text("15.2.5", "RENAMES #INTEGER AS #Mine IN ALL FROM Harbour; #Mine ::= #INTEGER (0..5)", "is assigned as something else"),
    Text("15.2.5", "RENAMES #Load AS #Mine IN ALL FROM Harbour; #Mine {< #A >} ::= #Load", "no assignment here says"),
    Text("15.2.5", "RENAMES #Load AS #Mine IN ALL FROM Harbour; #Mine ::= #Load"),
    Text("15.3.2", "RENAMES #Load AS #Mine IN #Berth FROM Harbour; #Mine ::= #Load", "names no structure that Harbour generates"),
    Text("15.3.2", "RENAMES #Load AS #Mine IN Harbour.#Crane FROM Harbour; #Mine ::= #Load", "is written without its module here"),
    Text("15.3.2", "RENAMES #BOOLEAN AS #Mine IN Harbour.#INT FROM Harbour; #Mine ::= #BOOLEAN"),
    Text("15.3.2", "RENAMES #BOOLEAN AS #Mine IN #INT FROM Harbour; #Mine ::= #BOOLEAN", "names no structure that Harbour generates"),
    Text("15.3.4", "RENAMES #Load AS #Mine IN #Crane.lift FROM Harbour; #Mine ::= #Load", "is no component that the structure"),
    Text("15.3.4", "RENAMES #INTEGER AS #Mine IN #Crane.parts.number FROM Harbour; #Mine ::= #INTEGER",
         "#Crane.parts.number is no component that the structure"),
    Text("15.3.4", "RENAMES #INTEGER AS #Mine IN #Part.at.x FROM Harbour; #Mine ::= #INTEGER"),
    Text("15.3.5", "RENAMES #INTEGER AS #Mine IN #Part.at.x, #Part.at FROM Harbour; #Mine ::= #INTEGER", "in common"),
    Text("15.3.5", "RENAMES #INTEGER AS #Mine IN #Part.at.x, #Part.number FROM Harbour; #Mine ::= #INTEGER"),
    Text("15.3.7", "RENAMES #INTEGER AS #Mine IN #Part.at EXCEPT #Part.number FROM Harbour; #Mine ::= #INTEGER",
         "a region is excluded that"),
    Text("15.3.7", "RENAMES #INTEGER AS #Mine IN #Part.at EXCEPT #Part.at FROM Harbour; #Mine ::= #INTEGER",
         "excludes all that it includes"),
    Text("15.3.7", "RENAMES #INTEGER AS #Mine IN #Part EXCEPT #Part.at.y FROM Harbour; #Mine ::= #INTEGER"),
    # 16: what may stand where in a structure
    Text("16.1.1", "#Beam ::= #Bar #Bar ::= #Beam", "is defined by names alone, without an end"),
    Text("16.1.1", "#Beam ::= #CONCATENATION { left #Beam OPTIONAL-ENCODING #OPTIONAL }"),
    Text("16.2.2", "#Beam ::= #CONCATENATION { left #INT } #Bar ::= #Beam { right #INT }", "is no constructor"),
    Text("16.2.3", "#Beam ::= #CONCATENATION #Bar ::= #CONCATENATION { left #Beam }", "is no field of a structure"),
    Text("16.2.3", "#Beam ::= #OPTIONAL #Bar ::= #Beam", "is no field of a structure"),
    Text("16.2.3", "#Beam ::= #CONCATENATION { left #Crane, right #INT (0..9) }"),
    Text("16.2.4", "#Beam ::= #INT #Bar ::= [#Beam] #INT", "is not of the tag category"),
    Text("16.2.4", "#Beam ::= #TAG #Bar ::= [#Beam(5)] #INT"),
    Text("16.2.12", "#Row ::= #SEQUENCE-OF #Beam ::= #Row { #INT } (SIZE (0..9))"),
    Text("16.3.1", "#One ::= #CHOICE #Beam ::= #One { }", "has one alternative or more"),
    Text("16.4.1", "#Row ::= #REPETITION #Beam ::= #Row { a #INT, b #INT }", "repeats one structure"),
    Text("16.5.1", "#Row ::= #SEQUENCE #Beam ::= #Row { a #INT } (SIZE (1..5))", "only a repetition has a size"),
    Text("16.5.2", "#Maybe ::= #INT #Beam ::= #SEQUENCE { a #INT OPTIONAL-ENCODING #Maybe }", "is not of the optionality category"),
    Text("16.5.2", "#Maybe ::= #OPTIONAL #Beam ::= #SEQUENCE { a #INT OPTIONAL-ENCODING #Maybe }"),
    # A.1 and X.680 13.13, 13.16: the modules of the lists
    Text("A.1", "IMPORTS #Crane FROM Quay;", "the module Quay is not at hand"),
    Text("A.1", "IMPORTS #Crane FROM Quay { 2 1 9 1 };"),
    Text("A.1", "IMPORTS #Crane FROM Harbour { 2 1 9 7 };"),
    Text("A.1", "IMPORTS #Crane FROM Harbour { 2 1 9 0 } WITH SUCCESSORS;", "Harbour has no type that generates #Crane"),
    Text("A.1", "IMPORTS #Berth FROM Quay { 2 1 9 0 } WITH SUCCESSORS;"),
    Text("A.1", "IMPORTS #Berth FROM Quay { 2 1 } WITH DESCENDANTS;"),
    Text("A.1", "IMPORTS #Crane FROM Harbour { 2 1 9 7 } WITH SUCCESSORS;", "no module has the identifier that Harbour"),
    Text("A.1", "IMPORTS #Crane FROM Harbour #Load FROM Harbour;", "two modules here are called Harbour"),
    Text("A.1", "IMPORTS #Crane FROM Yard;", "two modules here are called Yard"),
    Text("A.1", "IMPORTS #Crane FROM Harbour { 2 1 9 1 } #Load FROM Quay { 2 1 9 1 };", "two modules here have the identifier of Quay"),
    Text("A.1", "IMPORTS #Crane, #Load, #Crane FROM Harbour;", "#Crane is imported from Harbour twice"),
    Text("A.1", "EXPORTS Pier.#Part; IMPORTS #Part FROM Harbour;", "Pier.#Part is no name here"),
    Text("A.1", linked("IMPORTS #Part FROM Harbour #Part FROM Pier;") + also("IMPORTS #Part FROM Yard;"),
         "Yard neither defines #Part nor imports it once"),
    Text("A.1", linked("IMPORTS a FROM Shed;") + also("IMPORTS a FROM Yard;"), "a is imported in a circle: Yard from Shed from Yard"),
    Text("14.10", linked("IMPORTS a FROM Dock;") + dock("IMPORTS #Crane FROM Harbour; ENCODE #Crane WITH DER"),
         "Dock is a link module, which nothing is imported from"),
    # 11.4.3: the types that X.680 associates others with
    Text("11.4.3", "#Beam ::= #SEQUENCE { a #EXTERNAL, b #EMBEDDED-PDV }"),
    Text("11.4.3", "a #EMBEDDED-PDV ::= { ENCODE STRUCTURE { } WITH DER }"),
    Text("11.4.3", "a #EXTERNAL ::= { ENCODE STRUCTURE { } WITH DER }", "BCIR reads no structure beneath it"),
    # 17: what an object may say
    Text("17.1.2", "a #Load ::= #INT b", "stands where an encoding object is needed"),
    Text("17.1.2", "a #Load ::= B B #ENCODINGS ::= { a }", "'B' stands where an encoding object is needed"),
    Text("17.1.4", "a #Load ::= b b #Load ::= a", "is defined by names alone, without an end"),
    Text("17.1.4", "a #Crane ::= { ENCODE STRUCTURE { load b } WITH A } b #Load ::= c c #INT ::= " + _INT + " A #ENCODINGS ::= { b }"),
    Text("17.1.6", "a #INTEGER ::= " + _INT + " b #Load ::= a"),
    Text("17.1.6", "a #Load ::= " + _INT + " b #INTEGER ::= a", "which #INTEGER does not lead to"),
    Text("17.1.6", "a #BOOLEAN ::= " + _SPACE + " b #Load ::= a", "which Harbour.#Load does not lead to"),
    Text("17.1.6", "#Beam ::= #Load a #Beam ::= " + _PER + " b #Load ::= a", "which Harbour.#Load does not lead to"),
    Text("17.2.2", "a #REAL ::= " + _SPACE, "#REAL has no defined syntax"),
    Text("17.2.2", "a #OBJECT-IDENTIFIER ::= " + _SPACE, "#OBJECT-IDENTIFIER has no defined syntax"),
    Text("17.2.2", "a #DATE ::= " + _SPACE, "#DATE has no defined syntax"),
    Text("17.2.2", "a #Crane ::= " + _SPACE, "Harbour.#Crane has no defined syntax"),
    Text("17.2.2", "#Beam ::= [#TAG(1)] #Load a #Beam ::= " + _INT),
    Text("17.3.1", "a #Crane ::= { ENCODE WITH { b } COMPLETED BY DER } b #INTEGER ::= " + _INT),
    Text("17.4.2", "a #Load ::= { USE #OPTIONAL MAPPING FIELDS WITH b }", "#OPTIONAL has no values to map"),
    Text("17.4.2", "a #Load ::= { USE #Beam MAPPING ORDERED VALUES WITH DER } #Beam ::= #INT (0..9)"),
    Text("17.4.3", "a #TAG ::= { USE #INT MAPPING ORDERED VALUES WITH DER }", "#TAG has no values to map"),
    Text("17.4.4", "a #Load ::= { USE #INT MAPPING ORDERED VALUES WITH b } b #BOOL ::= " + _SPACE, "which #INT does not lead to"),
    Text("17.4.4", "a #Load ::= { USE #INT MAPPING ORDERED VALUES WITH b } b #INT ::= " + _INT),
    Text("17.5.2", "a #Load ::= { ENCODE STRUCTURE { } WITH DER }", "is no structure of alternatives, of components"),
    Text("17.5.2", "a #SEQUENCE ::= { ENCODE STRUCTURE { } WITH DER }", "is no structure of alternatives, of components"),
    Text("17.5.2", "#Beam ::= [#TAG(1)] #Bar #Bar ::= [#TAG(2)] #CONCATENATION { } a #Beam ::= { ENCODE STRUCTURE { } WITH DER }",
         "is no structure of alternatives, of components"),
    Text("17.5.2", "#Beam ::= [#TAG(1)] #Part a #Beam ::= { ENCODE STRUCTURE { STRUCTURED WITH [USE-SET] c } WITH DER } c #SEQUENCE ::= { ENCODING-SPACE }"),
    Text("17.5.3", "a #Part ::= { ENCODE STRUCTURE { number DER-b, at b } }", "stands where an encoding object is needed"),
    Text("17.5.3", "a #Part ::= { ENCODE STRUCTURE { number n, at b } } n #INT ::= " + _INT + " b #SEQUENCE ::= { ENCODING-SPACE }",
         "nothing encodes #SEQUENCE itself"),
    Text("17.5.3", "a #Part ::= { ENCODE STRUCTURE { number n, at b STRUCTURED WITH b } } n #INT ::= " + _INT + " b #SEQUENCE ::= { ENCODING-SPACE }"),
    Text("17.5.3", "#Beam ::= [#TAG(1)] #Part a #Beam ::= { ENCODE STRUCTURE { number n, at b STRUCTURED WITH b } } n #INT ::= "
         + _INT + " b #SEQUENCE ::= { ENCODING-SPACE }", "nothing encodes the tag of"),
    Text("17.5.5", "a #Part ::= { ENCODE STRUCTURE { STRUCTURED WITH b } WITH DER } b #REPETITION ::= "
         "{ REPETITION-ENCODING { REPETITION-SPACE } }", "does not lead to"),
    Text("17.5.6", "a #Part ::= { ENCODE STRUCTURE { number USE-SET, at b STRUCTURED WITH b } } b #SEQUENCE ::= { ENCODING-SPACE }",
         "number has USE-SET, and there is no set"),
    Text("17.5.8", "a #Part ::= { ENCODE STRUCTURE { at USE-SET, number USE-SET } WITH DER }", "number is no component here, or not in its place"),
    Text("17.5.8", "a #Part ::= { ENCODE STRUCTURE { at USE-SET, at USE-SET } WITH DER }", "at is no component here, or not in its place"),
    Text("17.5.9", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET } WITH DER }", "hook has OPTIONAL-ENCODING if, and only if"),
    Text("17.5.9", "a #Crane ::= { ENCODE STRUCTURE { load USE-SET OPTIONAL-ENCODING USE-SET } WITH DER }", "load has OPTIONAL-ENCODING if"),
    Text("17.5.9", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING USE-SET } WITH DER }"),
    Text("17.5.10", "a #Part ::= { ENCODE STRUCTURE { number n } } n #INT ::= " + _INT, "at has no encoding, and there is no set"),
    Text("17.5.11", "a #Parts ::= { ENCODE STRUCTURE { item USE-SET } WITH DER }", "item is no component here"),
    Text("17.5.11", "a #Parts ::= { ENCODE STRUCTURE { USE-SET } WITH DER }"),
    Text("17.5.11", "#Row ::= #REPETITION { item #INT } a #Row ::= { ENCODE STRUCTURE { USE-SET } WITH DER }", "an encoding without a name"),
    Text("17.5.12", "a #Lift ::= { ENCODE STRUCTURE { up [USE-SET] USE-SET } WITH DER }", "up has no tag, and an encoding for one is given"),
    Text("17.5.12", "a #Lift ::= { ENCODE STRUCTURE { down l } WITH DER } l #Load ::= " + _PER, "down has a tag, which nothing encodes"),
    Text("17.5.12", "a #Lift ::= { ENCODE STRUCTURE { down [t] l } WITH DER } l #Load ::= " + _PER + " t #TAG ::= " + _SPACE),
    Text("17.5.12", "a #Lift ::= { ENCODE STRUCTURE { down USE-SET } WITH DER }"),
    Text("17.5.13", "a #Lift ::= { ENCODE STRUCTURE { down [t] l } WITH DER } l #Load ::= " + _PER + " t #INT ::= " + _INT,
         "which #TAG does not lead to"),
    Text("17.5.14", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o } WITH DER } o #BOOL ::= " + _SPACE,
         "which #OPTIONAL does not lead to"),
    Text("17.5.16", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o {< reach >} } WITH DER } " + _THERE),
    Text("17.5.16", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o {< number >} } WITH DER } " + _THERE,
         "no component around this text is called number"),
    Text("17.5.16", "a #Part ::= { ENCODE STRUCTURE { } WITH { o {< x >} } COMPLETED BY DER } " + _THERE),
    Text("17.5.18", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o {< parts.number >} } WITH DER } " + _THERE),
    Text("17.5.18", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o {< parts.at.x >} } WITH DER } " + _THERE),
    Text("17.5.18", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o {< parts.x >} } WITH DER } " + _THERE,
         "parts.x is no component"),
    Text("17.5.18", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o {< load.x >} } WITH DER } " + _THERE,
         "is no structure of alternatives, of components"),
    Text("17.5.17", "#Beam ::= #SEQUENCE { a #SEQUENCE { at #INT }, at #SEQUENCE { x #INT }, b #INT } a #Beam ::= { ENCODE STRUCTURE { "
         "b c {< at.x >} } WITH DER } c {< REFERENCE:r >} #INT ::= " + _INT),
    Text("17.5.19", "a #Parts ::= { ENCODE STRUCTURE { } WITH { o {< number >} } COMPLETED BY DER } " + _THERE, "is called number"),
    Text("17.5.19", "#Row ::= #REPETITION { #CONCATENATION { more #BOOL } } a #Row ::= { ENCODE STRUCTURE { } WITH { o {< more >} } "
         "COMPLETED BY DER } " + _THERE),
    Text("17.5.20", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o {< STRUCTURE >} } WITH DER } " + _THERE),
    Text("17.5.20", "a #Crane ::= { ENCODE STRUCTURE { hook USE-SET OPTIONAL-ENCODING o {< OUTER >} } WITH DER } "
         "o {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY container USING r }"),
    Text("17.5.20", "a #Lift ::= { ENCODE STRUCTURE { } WITH { o {< STRUCTURE >} } COMPLETED BY DER } " + _THERE,
         "STRUCTURE names no structure of alternatives"),
    Text("17.5.20", "a #OPTIONAL ::= o {< STRUCTURE >} " + _THERE, "STRUCTURE stands where no structure is being encoded"),
    Text("17.6.1", "a #Load ::= { ENCODE-DECODE " + _PER + " DECODE AS IF " + _INT + " }"),
    Text("17.6.1", "a #Load ::= { ENCODE-DECODE " + _PER + " DECODE AS IF b } b #BOOL ::= " + _SPACE, "does not lead to"),
    Text("17.7.2", "a #Load ::= { OPTIONS { b, " + _PER + " } WITH c } b #INT ::= " + _INT + " c #CHOICE ::= { ALTERNATIVE DETERMINED BY handle }"),
    Text("17.7.2", "a #Load ::= { OPTIONS { b } WITH c } b #BOOL ::= " + _SPACE + " c #CHOICE ::= { ALTERNATIVE DETERMINED BY handle }", "does not lead to"),
    Text("17.7.3", "a #Load ::= { OPTIONS { b } WITH b } b #INT ::= " + _INT, "is not of the alternatives category"),
    Text("17.7.3", "a {< REFERENCE:r >} #Load ::= { OPTIONS { b } WITH r } b #INT ::= " + _INT, "r is no encoding object"),
    Text("17.8.1", "a #Load ::= NON-ECN-BEGIN { 2 1 9 } as the crane says NON-ECN-END"),
    # 18: sets
    Text("18.1.3", "A #ENCODINGS ::= { a | B } B #ENCODINGS ::= { b | A } a #INT ::= b b #BOOL ::= b", "contains itself"),
    Text("18.1.3", "A #ENCODINGS ::= { a } COMPLETED BY A a #INT ::= " + _INT, "contains itself"),
    Text("18.1.3", "A {< REFERENCE:r >} #ENCODINGS ::= { a | A {< r >} } a #INT ::= " + _INT, "contains itself"),
    # a set whose dummy is not known yet is no set that contains itself when it is asked for again
    Text("18.1.3", "A {< #ENCODINGS:X >} #ENCODINGS ::= { X } a {< #ENCODINGS:X >} #INT ::= { ENCODE WITH A {< X >} } B #ENCODINGS ::= { b } "
         "b #INT ::= " + _INT + " c #INT ::= a {< B >}"),
    Text("18.1.5", "A #ENCODINGS ::= { a | B } B #ENCODINGS ::= { b } a #INT ::= " + _INT + " b #BOOL ::= " + _SPACE),
    Text("18.1.5", "A {< REFERENCE:r >} #ENCODINGS ::= { r }", "r is no encoding object"),
    Text("18.1.7", "A #ENCODINGS ::= { a | b } a #INT ::= " + _INT + " b #INT ::= " + _INT, "two objects of the class #INT"),
    Text("18.1.7", "A #ENCODINGS ::= { a | B } B #ENCODINGS ::= { a } a #INT ::= " + _INT, "two objects of the class #INT"),
    Text("18.1.7", "A #ENCODINGS ::= { a | b } a #INT ::= " + _INT + " b #INTEGER ::= a"),
    Text("18.1.7", "#Beam ::= #INT A #ENCODINGS ::= { a | b } a #INT ::= " + _INT + " b #Beam ::= " + _INT),
    Text("18.1.7", "A #ENCODINGS ::= { a } a #TRANSFORM ::= { INT-TO-INT negate:value }", "which no set has"),
    Text("18.1.7", "A #ENCODINGS ::= { a } a #CONDITIONAL-INT ::= { ELSE ENCODING-SPACE SIZE 8 }", "which no set has"),
    Text("18.1.7", "A #ENCODINGS ::= { a } a #OUTER ::= { ALIGNMENT reset }"),
    # C: parameters and what stands for them
    Text("C.1", "a {< REAL:x >} #Load ::= " + _PER, "the type REAL governs no dummy parameter"),
    Text("C.1", "a {< #Barge:x >} #Load ::= x", "#Barge is neither defined nor imported here"),
    Text("C.1", "a {< #INT:x >} #Load ::= x b #Load ::= a {< " + _INT + " >}"),
    Text("C.1", "a {< #INT:x >} #Crane ::= x", "which Harbour.#Crane does not lead to"),
    Text("C.2", "a {< #Load >} #Load ::= " + _PER + " b #BOOL ::= a {< #BOOL >}"),
    Text("C.2", "a {< #Any >} #Any ::= " + _PER + " b #Load ::= a {< #Load >}"),
    Text("C.2", "a {< #Any >} #Any ::= " + _PER + " b #Load ::= a {< #BOOL >}", "which Harbour.#Load does not lead to"),
    Text("C.3", "a {< #X >} #Load ::= " + _PER + " b #Load ::= a", "a takes 1 parameters, and 0 are given"),
    Text("C.3", "a #Load ::= " + _PER + " b #Load ::= a {< #INT >}", "a takes no parameters, and 1 are given"),
    Text("C.3", "a {< #X >} #Load ::= " + _PER + " b #Load ::= a {< #INT, #INT >}", "a takes 1 parameters, and 2 are given"),
    Text("C.3", "a #Load ::= b a {< #X >} #Load ::= b b #Load ::= " + _PER, "a is defined twice"),
    Text("C.3", "a #Load {< #INT >} ::= " + _PER, "#Load takes no parameters"),
    Text("C.3", "a {< #X >} #X {< #INT >} ::= " + _PER, "is a dummy parameter and takes none itself"),
    Text("C.3", linked("EXPORTS a {< >}; a {< #X >} #X ::= " + _PER) + also("IMPORTS a {< >} FROM Yard; b #INT ::= a {< #INT >}")),
    Text("C.3", linked("a #INT ::= " + _PER) + also("IMPORTS a {< >} FROM Yard; b #INT ::= a"), "where it has no parameters"),
    Text("C.4", "a {< #INT:x >} #Load ::= x b #Load ::= a {< 5 >}", "stands where an encoding object is needed"),
    Text("C.4", "a {< #INT:x >} #Load ::= x b #Load ::= a {< c >} c #BOOL ::= " + _SPACE, "which #INT does not lead to"),
    Text("C.4", "a {< #X >} #X ::= " + _PER + " b #Load ::= a {< b >}", "stands where a class is needed"),
    Text("C.4", "a {< #ENCODINGS:X >} #Load ::= { ENCODE WITH X } b #Load ::= a {< DER >} c #Load ::= a {< { d } >} d #INT ::= " + _INT),
    Text("C.4", "a {< #ENCODINGS:X >} #Load ::= { ENCODE WITH X } b #Load ::= a {< #INT >}", "stands where an encoding object set is needed"),
    Text("C.4", "a {< #INT:B >} #Load ::= { ENCODE WITH B }", "B is no set of encoding objects"),
    Text("C.4", f"a {{< {_SIZE}:n >}} #Crane ::= {{ ENCODE STRUCTURE {{ load b {{< {{ n, n }} >}} }} WITH DER }} "
         f"b {{< {_SIZE}:n >}} #Load ::= {{ USE #INT MAPPING ORDERED VALUES WITH c {{< {{ n, n }} >}} }} "
         f"c {{< {_SIZE}:n >}} #INT ::= " + _INT + " d #Crane ::= a {< 1 >}"),
    Text("C.4", f"a {{< {_SIZE}:n >}} #INT ::= {{ USE #INT MAPPING ORDERED VALUES WITH a {{< {{ n, n }} >}} }} b #INT ::= a {{< 1 >}}",
         "a value of more than 10000 items"),
    Text("C.4", "a {< #INT:o >} #INT ::= { USE #INT MAPPING ORDERED VALUES WITH a {< { ENCODE WITH { o } } >} } b #INT ::= a {< c >} "
         "c #INT ::= " + _INT, "a definition without an end"),
    Text("C.4", "a {< REFERENCE:x >} #OPTIONAL ::= b {< x >} b {< REFERENCE:y >} #OPTIONAL ::= { PRESENCE USING y }"),
    Text("C.4", "a {< REFERENCE:x >} #OPTIONAL ::= b {< x.y >} b {< REFERENCE:y >} #OPTIONAL ::= { PRESENCE USING y }",
         "x.y is no reference to a component"),
    Text("C.4", "a {< #INT:x >} #OPTIONAL ::= b {< x >} b {< REFERENCE:y >} #OPTIONAL ::= { PRESENCE USING y }",
         "x is no reference to a component"),
    Text("C.4", "a {< REFERENCE:x >} #INT ::= x", "is a list of objects or a class, where one object stands"),
    Text("C.4", "a {< REFERENCE:x >} #Load ::= " + _PER + " b #Load ::= a {< OUTER, OUTER >}", "a takes 1 parameters, and 2"),
    Text("C.4", "a {< #TRANSFORM:t >} #Load ::= " + _PER + " b #Load ::= a {< { { INT-TO-INT negate:value }, u } >} u #TRANSFORM ::= { INT-TO-INT negate:value }"),
    Text("C.4", linked("IMPORTS u FROM Shed u FROM Loft; a {< #TRANSFORM:t >} #INT ::= { ENCODING { ENCODING-SPACE SIZE 8 TRANSFORMS t } } "
                       "b #INT ::= a {< { Shed.u } >}")
         + also("u #TRANSFORM ::= { INT-TO-INT negate:value }") + also("u #TRANSFORM ::= { BOOL-TO-BOOL }", "Loft")),
    Text("C.4", "a {< #TRANSFORM:t >} #INT ::= { ENCODING { ENCODING-SPACE SIZE 8 TRANSFORMS t } } "
         "b #INT ::= a {< { NON-ECN-BEGIN { 2 1 9 } twice NON-ECN-END } >}", "is defined outside ECN"),
    Text("C.4", f"a {{< {_SIZE}:n >}} #INT ::= {{ ENCODING {{ ENCODING-SPACE SIZE n }} }} b #INT ::= a {{< 8 >}} "
         f"c {{< {_SIZE}:m >}} #INT ::= a {{< m >}}"),
    Text("C.1", "a {< INTEGER:n >} #INT ::= { ENCODING { ENCODING-SPACE SIZE n } } b #INT ::= a {< 8 >}",
         "the type INTEGER governs no dummy parameter"),
    Text("C.4", "a {< #X >} #X ::= b {< #Wrap {< #X >} >} b {< #X >} #X ::= a {< #X >} #Wrap {< #X >} ::= #SEQUENCE { x #X } c #INT ::= a {< #INT >}",
         "does not lead to"),
    Text("C.4", "a {< #X >} #X ::= { ENCODE STRUCTURE { x b {< #Wrap {< #X >} >} } WITH DER } b {< #X >} #X ::= " + _PER + " #Wrap {< #X >} ::= #SEQUENCE { x #X }"),
    Text("3.2.40", "#Beam {< #X >} ::= #SEQUENCE { x #X, more #Beam {< #Wrap {< #X >} >} OPTIONAL-ENCODING #OPTIONAL } "
         "#Wrap {< #X >} ::= #SEQUENCE { x #X } #Bar ::= #Beam {< #INT >}", "a definition without an end"),
)  # fmt: skip


# --- the structures that types generate: clauses 11 and 15 --------------------------------------------------------------


class Made(NamedTuple):
    """What a type of an ASN.1 module generates: `types` are its assignments, and `text` is the structure of the first of
    them, each class with its module before it (`ecn_structure.shown`), or a part of what the refusal says."""

    clause: str
    types: str
    text: str


#: Table 2 (11.2.2): the notation of each type, its class and the primitive class at the end.
TABLE_2 = (
    ("BIT STRING", "#BIT-STRING", "#BITS"),
    ("BOOLEAN", "#BOOLEAN", "#BOOL"),
    ("CHOICE { a NULL }", "#CHOICE", "#ALTERNATIVES"),
    ("ENUMERATED { a }", "#ENUMERATED", "#INT"),
    ("INTEGER", "#INTEGER", "#INT"),
    ("NULL", "#NULL", "#NUL"),
    ("OBJECT IDENTIFIER", "#OBJECT-IDENTIFIER", "#OBJECT-IDENTIFIER"),
    ("OCTET STRING", "#OCTET-STRING", "#OCTETS"),
    ("REAL", "#REAL", "#REAL"),
    ("RELATIVE-OID", "#RELATIVE-OID", "#OBJECT-IDENTIFIER"),
    ("SEQUENCE { }", "#SEQUENCE", "#CONCATENATION"),
    ("SEQUENCE OF NULL", "#SEQUENCE-OF", "#REPETITION"),
    ("SET { }", "#SET", "#CONCATENATION"),
    ("SET OF NULL", "#SET-OF", "#REPETITION"),
    ("TIME", "#TIME", "#TIME"),
    ("DATE", "#DATE", "#TIME"),
    ("TIME-OF-DAY", "#TIME-OF-DAY", "#TIME"),
    ("DATE-TIME", "#DATE-TIME", "#TIME"),
    ("DURATION", "#DURATION", "#TIME"),
    ("CHARACTER STRING", "#CHARACTER-STRING", "#CONCATENATION"),
    ("EMBEDDED PDV", "#EMBEDDED-PDV", "#CONCATENATION"),
    *(
        (name, f"#{name}", "#CHARS")
        for name in """GeneralizedTime UTCTime ObjectDescriptor BMPString GeneralString GraphicString IA5String
        NumericString PrintableString TeletexString UniversalString UTF8String VideotexString VisibleString""".split()
    ),
    ("T61String", "#TeletexString", "#CHARS"),
    ("ISO646String", "#VisibleString", "#CHARS"),
)


def on(cls: str, syntax: str, more: str = "") -> str:
    """An object of that class by its defined syntax, which may name two dummy references, f and g."""
    return f"a {{< REFERENCE:f, REFERENCE:g >}} {cls} ::= {{ {syntax} }} {more}"


def whole(syntax: str, more: str = "") -> str:
    return on("#INT", f"ENCODING {{ {syntax} }}", more)


def times(syntax: str, more: str = "") -> str:
    return on("#REPETITION", f"REPETITION-ENCODING {{ {syntax} }}", more)


def chars(transforms: str) -> str:
    return on("#CHARS", f"TRANSFORMS {{ {transforms} }} REPETITION-ENCODING {{ REPETITION-SPACE }}")


_VARIES = "SIZE variable-with-determinant"
#: A structure and an object for it, as a replacement names them, and one with a field at its head.
_BOX = ("#Box {< #E >} ::= #CONCATENATION { pad #PAD, e #E } #Head ::= #INT "
        "box {< #E >} #Box {< #E >} ::= { ENCODE STRUCTURE { STRUCTURED WITH c } WITH PER-BASIC-UNALIGNED } "
        "led {< #E, REFERENCE:h, #ENCODINGS:S >} #Box {< #E >} ::= { ENCODE STRUCTURE { STRUCTURED WITH d {< h >} } WITH S } "
        "c #CONCATENATION ::= { ENCODING-SPACE } d {< REFERENCE:h >} #CONCATENATION ::= "
        "{ ENCODING-SPACE SIZE variable-with-determinant DETERMINED BY field-to-be-set USING h }")  # fmt: skip

#: What defined syntax says by its text alone (20 to 25), each row the body of a module.
SYNTAX = (
    # 20: the clauses in their order, each once
    Text("20.1", on("#BOOL", "ENCODING-SPACE ALIGNED TO NEXT octet"), "'ALIGNED' stands after the definition"),
    Text("20.1", on("#BOOL", ""), "the end stands where ENCODING-SPACE is needed"),
    Text("20.1", on("#BOOL", "ENCODING-SPACE SIZE 8 SIZE 8"), "'SIZE' stands after the definition"),
    Text("20.2", "#Beam ::= [#TAG] #BOOL " + on("#Beam", "ENCODING-SPACE")),
    # 21.1 to 21.2: units and sizes
    Text("21.1", on("#BOOL", "ENCODING-SPACE SIZE 2 MULTIPLE OF nibble")),
    Text("21.1", on("#BOOL", "ENCODING-SPACE SIZE 2 MULTIPLE OF 256")),
    Text("21.1", on("#BOOL", "ENCODING-SPACE SIZE 2 MULTIPLE OF 257"), "a unit has 256 bits at most"),
    Text("21.1", on("#BOOL", "ENCODING-SPACE SIZE 2 MULTIPLE OF 0"), "0 is no unit"),
    Text("21.1", on("#BOOL", "ENCODING-SPACE SIZE 2 MULTIPLE OF repetitions"), "0 is no unit"),
    Text("21.1", on("#BOOL", "ENCODING-SPACE SIZE 2 MULTIPLE OF word"), "'word' is no unit"),
    Text("21.1", times("REPETITION-SPACE SIZE 3 MULTIPLE OF repetitions")),
    Text("21.1", times("REPETITION-SPACE SIZE 3 MULTIPLE OF 0")),
    Text("21.1", times("REPETITION-SPACE SIZE 3 MULTIPLE OF octet")),
    Text("21.2", on("#BOOL", "ENCODING-SPACE SIZE -2 DETERMINED BY container USING f")),
    Text("21.2", on("#BOOL", "ENCODING-SPACE SIZE -4"), "-4 is no size of a space"),
    Text("21.2", on("#BOOL", "ENCODING-SPACE SIZE variable"), "'variable' is no size of a space"),
    Text("21.2", on("#BOOL", "ENCODING-SPACE SIZE 16777216")),
    Text("21.2", on("#BOOL", "ENCODING-SPACE SIZE 16777217"), "a bound of BCIR's own"),
    # 21.3 to 21.7 with 22.4.2: what tells a size
    Text("22.4.2.2", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f")),
    Text("22.4.2.2", on("#BOOL", f"ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING f")),
    Text("22.4.2.2", on("#BOOL", f"ENCODING-SPACE {_VARIES} DETERMINED BY container USING OUTER")),
    Text("22.4.2.2", on("#BOOL", "ENCODING-SPACE SIZE encoder-option-with-determinant USING f")),
    Text("22.4.2.2", on("#BOOL", f"ENCODING-SPACE {_VARIES}"), "field-to-be-set has no USING"),
    Text("22.4.2.2", on("#BOOL", "ENCODING-SPACE USING f"), "ENCODING-SPACE has USING only where it varies"),
    Text("22.4.2.2", on("#BOOL", "ENCODING-SPACE SIZE 8 USING f"), "ENCODING-SPACE has USING only where it varies"),
    Text("22.4.2.2", on("#BOOL", "ENCODING-SPACE SIZE 8 DETERMINED BY container"), "is DETERMINED BY container only where it varies"),
    Text("21.3", on("#BOOL", f"ENCODING-SPACE {_VARIES} DETERMINED BY pointer USING f"), "1:216: 'pointer' stands where one of"),
    Text("21.3.6", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING OUTER"), "OUTER is a container and no field"),
    Text("22.4.2.3", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f ENCODER-TRANSFORMS {{ {{ INT-TO-INT increment:1 }} }}")),
    Text("22.4.2.3", on("#BOOL", f"ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING f "
                        "ENCODER-TRANSFORMS { { INT-TO-INT increment:1 } }"), "takes no ENCODER-TRANSFORMS"),
    Text("22.4.2.4", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f ENCODER-TRANSFORMS {{ {{ BOOL-TO-BOOL }} }}"),
         "BOOL-TO-BOOL"),
    Text("22.4.2.5", on("#BOOL", f"ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING f "
                        "DECODER-TRANSFORMS { { INT-TO-INT modulo:8 } }")),
    Text("22.4.2.5", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f DECODER-TRANSFORMS {{ {{ INT-TO-INT modulo:8 }} }}"),
         "takes no DECODER-TRANSFORMS"),
    # 21.8 to 21.10 with 22.8: padding and patterns
    Text("22.8.1", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED left:0 UNUSED BITS DETERMINED BY not-needed")),
    Text("22.8.1", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED right:3 PRE-PADDING one POST-PADDING pattern "
                      "PATTERN bits:'10'B UNUSED BITS DETERMINED BY field-to-be-set USING f")),
    Text("22.8.2.2", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED left:0"), "field-to-be-set has no USING"),
    Text("22.8.2.2", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING UNUSED BITS DETERMINED BY not-needed USING f"),
         "not-needed takes no USING"),
    Text("22.8.2.3", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING UNUSED BITS DETERMINED BY field-to-be-used USING f "
                        "ENCODER-TRANSFORMS { { INT-TO-INT increment:1 } }"), "takes no ENCODER-TRANSFORMS"),
    Text("22.8.2.5", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING UNUSED BITS USING f "
                        "DECODER-TRANSFORMS { { INT-TO-INT increment:1 } }"), "takes no DECODER-TRANSFORMS"),
    Text("21.8", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED middle:3 UNUSED BITS USING f"),
         "'middle' is neither left nor right"),
    Text("21.8", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED left:-1 UNUSED BITS USING f"),
         "-1 stands where a number of 0 or more is needed"),
    Text("21.8", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED left:16777216 UNUSED BITS USING f")),
    Text("21.8", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED left:16777217 UNUSED BITS USING f"),
         "a bound of BCIR's own"),
    Text("21.9", on("#BOOL", "ALIGNED TO octet PADDING encoder-option ENCODING-SPACE")),
    Text("21.9", on("#BOOL", "ALIGNED TO octet PADDING blank ENCODING-SPACE"), "'blank' is no padding"),
    Text("21.10", on("#BOOL", "ENCODING-SPACE SIZE 16 TRUE-PATTERN octets:'FF1'H FALSE-PATTERN char16:\"n\"")),
    Text("21.10", on("#BOOL", "ENCODING-SPACE SIZE 32 TRUE-PATTERN char32:\"y\" FALSE-PATTERN bits:'00000000'H")),
    Text("21.10", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN bit:'1'B"), "'bit' is no kind of a pattern"),
    Text("21.10", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN char8:\"\u00e9\""), "a character is beyond those of the type that char8"),
    Text("21.10", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN char16:\"\U0001f600\""), "a character is beyond those of the type"),
    Text("21.10", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN bits:1"), "stands where a bstring or an hstring is needed"),
    Text("21.10", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f TRUE-PATTERN any-of-length:3")),
    Text("21.10", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN char16:\"\uffff\"")),
    Text("21.10", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN any-of-length:0"), "any-of-length has a length of one bit"),
    Text("21.10", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f TRUE-PATTERN any-of-length:16777216")),
    Text("21.10", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f TRUE-PATTERN any-of-length:16777217"),
         "1:237: any-of-length has a length of one bit"),
    Text("21.10", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN different:one"), "stands where any is needed"),
    Text("21.10.2", on("#BOOL", "ALIGNED TO octet PADDING pattern PATTERN bits:''B ENCODING-SPACE"),
         "a pattern without a bit stands where"),
    Text("21.10.9", on("#BOOL", "ALIGNED TO octet PADDING pattern PATTERN different:any ENCODING-SPACE"),
         "different:any stands where no other pattern is"),
    Text("21.10.9", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING PRE-PADDING pattern PATTERN different:any POST-PADDING "
                       "pattern PATTERN bits:'0'B UNUSED BITS USING f")),
    Text("21.10.9", on("#BOOL", "ENCODING-SPACE SIZE 8 VALUE-PADDING PRE-PADDING pattern PATTERN different:any POST-PADDING "
                       "pattern PATTERN different:any UNUSED BITS USING f"), "different:any stands where no other pattern is"),
    # 21.11 to 21.13 with 23.7.2 and 23.14.2: conditions
    Text("21.11", whole("IF bounded-with-negatives ENCODING-SPACE SIZE fixed-to-max")),
    Text("21.11", whole("IF ub-with-zero-lb ENCODING-SPACE SIZE 8"), "'ub-with-zero-lb' is no condition here"),
    Text("21.11.5", whole("IF test-range less-than 256 ENCODING-SPACE SIZE fixed-to-max")),
    Text("21.11.5", whole("IF test-range ENCODING-SPACE SIZE 8"), "the conditions that compare come first"),
    Text("21.11.5", whole("IF bounded-with-negatives equal-to 3 ENCODING-SPACE SIZE 8"), "the conditions that compare come first"),
    Text("21.12", whole("IF test-range below 256 ENCODING-SPACE SIZE 8"), "'below' is no comparison"),
    Text("21.13", times("IF fixed-size REPETITION-SPACE")),
    Text("21.13", times("IF bounded-with-negatives REPETITION-SPACE"), "'bounded-with-negatives' is no condition here"),
    Text("21.13.5", times("IF test-upper-bound greater-than-or-equal-to 128 REPETITION-SPACE")),
    Text("21.13.5", times("IF test-upper-bound REPETITION-SPACE"), "the conditions that compare come first"),
    Text("23.7.2.2", whole("IF-ALL { test-lower-bound, test-upper-bound, bounded-without-negatives } "
                           "{ greater-than, less-than-or-equal-to } { 0, 255 } ENCODING-SPACE SIZE fixed-to-max")),
    Text("23.7.2.2", whole("IF-ALL { semi-bounded-with-negatives } ENCODING-SPACE SIZE 8")),
    Text("23.7.2.2", whole("IF-ALL { bounded-without-negatives, test-upper-bound } { less-than } { 255 } ENCODING-SPACE SIZE 8"),
         "the conditions that compare come first"),
    Text("23.7.2.2", whole("IF-ALL { test-lower-bound, test-upper-bound } { less-than } { 0, 255 } ENCODING-SPACE SIZE 8"),
         "IF-ALL has as many comparisons as numbers"),
    Text("23.7.2.2", whole("IF-ALL { test-lower-bound, test-upper-bound } { less-than } { 0 } ENCODING-SPACE SIZE 8"),
         "the conditions that compare come first"),
    Text("23.7.2.4", whole("ELSE ENCODING-SPACE SIZE 8")),
    Text("23.7.2.4", whole("IF bounded-with-negatives ELSE ENCODING-SPACE SIZE 8"), "IF, IF-ALL and ELSE exclude one another"),
    Text("23.14.2.2", times("IF-ALL { fixed-size } ELSE REPETITION-SPACE"), "IF, IF-ALL and ELSE exclude one another"),
    # 21.16 with 22.9: handles
    Text("22.9.1", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..2 | 5 } AS number:9")),
    Text("22.9.1", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0 | 1 } AS bits:'10'B")),
    Text("22.9.1", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 } AS octets:'5'H")),
    Text("22.9.1", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 } AS "
                      "ranges:{ { low 0, high 3 }, { low 9, high 9 } }")),
    Text("22.9.1.1", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"\" AT { 0 } AS number:0"), "is a PrintableString"),
    Text("22.9.1.1", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"a_b\" AT { 0 } AS number:0"), "is a PrintableString"),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { -1 } AS number:0"), "a position lies between"),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 3 | -1 } AS number:0"),
         "a position lies between"),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0 | 65536 } AS number:0"),
         "a position lies between"),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 65535 } AS number:0")),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0 1 } AS number:0"),
         "'1' stands after an item of a list"),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 80 EXHIBITS HANDLE \"Kind\" AT { 0..63 } AS number:0")),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 80 EXHIBITS HANDLE \"Kind\" AT { 40..44 } AS number:0")),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 80 EXHIBITS HANDLE \"Kind\" AT { 0..64 } AS number:0"), "a bound of BCIR's own"),
    Text("22.9.1.6", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 5..2 } AS number:0"),
         "no value lies between 5 and 2"),
    Text("22.9.1.7", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..2 } AS number:8"),
         "8 does not fit into the 3 bits"),
    Text("22.9.1.8", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0 | 1 } AS bits:'101'B"),
         "the handle has 2 bits, and its value 3"),
    Text("22.9.1.8", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..3 } AS octets:'5'H"),
         "the handle has 4 bits, and its value 8"),
    Text("22.9.1.9", on("#TAG", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 }")),
    Text("22.9.1.9", on("#TAG", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 } AS tag:any")),
    Text("22.9.1.9", on("#TAG", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 } AS tag:5"), "stands where any is needed"),
    Text("22.9.1.9", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 }"), "only an object for a tag has a handle"),
    Text("21.16.1", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0 } AS value:1"), "is no kind of a handle's values"),
    Text("21.16.6", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 } AS range:{ low 3, high 2 }"),
         "high is 2, and low is 3"),
    Text("21.16.6", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 } AS range:{ low 0, high 1 2 }"),
         "'2' stands after a range"),
    Text("21.16.7", on("#BOOL", "ENCODING-SPACE SIZE 8 EXHIBITS HANDLE \"Kind\" AT { 0..7 } AS "
                       "ranges:{ { low 0, high 3 }, { low 3, high 9 } }"), "two ranges of a handle's values overlap"),
    # 22.1: replacement
    Text("22.1.2.1", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY box", _BOX)),
    Text("22.1.2.1", on("#CONCATENATION", "REPLACE COMPONENT WITH #Box ENCODED BY box ENCODING-SPACE", _BOX)),
    Text("22.1.2.1", on("#CONCATENATION", "REPLACE ALL COMPONENTS WITH #Box ENCODING-SPACE", _BOX)),
    Text("22.1.2.1", on("#CONCATENATION", "REPLACE OPTIONALS WITH #Box ENCODED BY led INSERT AT HEAD #Head ENCODING-SPACE", _BOX)),
    Text("22.1.2.1", on("#CONCATENATION", "REPLACE WITH #Box ENCODING-SPACE", _BOX), "REPLACE says one thing that it replaces"),
    Text("22.1.2.1", on("#CONCATENATION", "REPLACE COMPONENT ALL COMPONENTS WITH #Box ENCODING-SPACE", _BOX),
         "REPLACE says one thing that it replaces"),
    Text("22.1.2.1", times("REPLACE COMPONENT ALL COMPONENTS WITH #Box REPETITION-SPACE", _BOX), "REPLACE says one thing that it replaces"),
    Text("22.1.2.1", on("#CONCATENATION", "REPLACE OPTIONALS NON-OPTIONALS WITH #Box ENCODING-SPACE", _BOX),
         "REPLACE says one thing that it replaces"),
    Text("22.1.2.1", on("#BOOL", "REPLACE COMPONENT WITH #Box ENCODING-SPACE", _BOX), "'COMPONENT' stands where WITH is needed"),
    Text("22.1.1.7", on("#CONCATENATION", "REPLACE NON-OPTIONALS WITH #Box ENCODED BY box AND OPTIONALS WITH #Box ENCODED BY led "
                        "INSERT AT HEAD #Head ENCODING-SPACE", _BOX)),
    Text("22.1.1.7", on("#CONCATENATION", "REPLACE COMPONENT WITH #Box AND OPTIONALS WITH #Box ENCODING-SPACE", _BOX),
         "AND OPTIONALS stands behind NON-OPTIONALS"),
    Text("22.1.2.2", on("#BOOL", "REPLACE STRUCTURE WITH #Head ENCODED BY box", _BOX), "#Head is no structure with one parameter"),
    Text("22.1.2.2", on("#BOOL", "REPLACE STRUCTURE WITH #Two ENCODED BY box", _BOX + " #Two {< #A, #B >} ::= #SEQUENCE { a #A, b #B }"),
         "#Two is no structure with one parameter"),
    Text("22.1.2.2", on("#BOOL", "REPLACE STRUCTURE WITH #Row ENCODED BY box", _BOX + " #Row {< REFERENCE:n >} ::= #INT"),
         "#Row is no structure with one parameter"),
    Text("22.1.2.2", on("#BOOL", "REPLACE STRUCTURE WITH #Box {< #INT >} ENCODED BY box", _BOX), "#Box is named here without parameters"),
    Text("22.1.2.2", on("#BOOL", "REPLACE STRUCTURE WITH #INT ENCODED BY box", _BOX), "#INT is no parameterized definition"),
    Text("22.1.2.4", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY box {< #INT >}", _BOX), "box is named here without parameters"),
    Text("22.1.2.4", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY Box", _BOX), "stands where"),
    Text("22.1.2.4", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY c", _BOX), "c has for its parameters"),
    Text("22.1.2.4", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY led", _BOX), "led has for its parameters"),
    Text("22.1.2.4", on("#CONCATENATION", "REPLACE COMPONENT WITH #Box ENCODED BY box INSERT AT HEAD #Head ENCODING-SPACE", _BOX),
         "box has for its parameters"),
    Text("22.1.2.4", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY e", _BOX + f" e {{< #E, {_SIZE}:n >}} #Box {{< #E >}} ::= box {{< #E >}}"),
         "e has for its parameters"),
    Text("22.1.2.4", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY e", _BOX + " e {< #E >} #Box {< #INT >} ::= box {< #INT >}"),
         "e does not encode #Box {< #E >}"),
    *(Text("22.1.2.4", linked("IMPORTS #Box, e FROM Shed; a #BOOL ::= { REPLACE STRUCTURE WITH #Box ENCODED BY e }")
           + also(f"#Box {{< #E >}} ::= #CONCATENATION {{ e #E }} e {{< #E >}} {box} ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH c }} "
                  "WITH PER-BASIC-UNALIGNED } c #CONCATENATION ::= { ENCODING-SPACE }"), refused)
      for box, refused in (("#Box {< #E >}", None), ("#Box", "e does not encode #Box {< #E >}"),
                           ("#Box {< #E (0..1) >}", "e does not encode"), ("#Box {< { #E } >}", "e does not encode"))),
    Text("22.1.2.4", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY e",
                        _BOX + " e {< #E, #ENCODINGS:S, #ENCODINGS:T >} #Box {< #E >} ::= box {< #E >}"), "e has for its parameters"),
    Text("22.1.2.2", linked("IMPORTS #Box FROM Shed #Box FROM Lock; a {< #Box >} #BOOL ::= { REPLACE STRUCTURE WITH Shed.#Box ENCODED BY "
                            "box } box {< #E >} Shed.#Box {< #E >} ::= { ENCODE STRUCTURE { STRUCTURED WITH c } WITH PER-BASIC-UNALIGNED } "
                            "c #CONCATENATION ::= { ENCODING-SPACE }")
                     + also("#Box {< #E >} ::= #CONCATENATION { e #E }") + also("#Box {< #E >} ::= #CONCATENATION { e #E }", "Lock")),
    Text("22.1.2.4", on("#BOOL", "REPLACE STRUCTURE WITH #Lid ENCODED BY box", _BOX + " #Lid {< #E >} ::= #SEQUENCE { e #E }"),
         "box does not encode #Lid {< #E >}"),
    Text("22.1.2.8", on("#BOOL", "REPLACE STRUCTURE WITH #Box", _BOX), "REPLACE STRUCTURE needs ENCODED BY"),
    Text("22.1.2.8", on("#CONCATENATION", "REPLACE STRUCTURE WITH #Box ENCODED BY led INSERT AT HEAD #Head", _BOX),
         "REPLACE STRUCTURE has no INSERT AT HEAD"),
    Text("23.3.2.2", on("#BOOL", "REPLACE STRUCTURE WITH #Box ENCODED BY box ENCODING-SPACE", _BOX),
         "nothing else is set where the structure is replaced"),
    Text("23.7.2.5", whole("IF bounded-with-negatives REPLACE STRUCTURE WITH #Box ENCODED BY box", _BOX)),
    # 22.2 and 22.3: alignment and pointers
    Text("22.2.2.1", on("#BOOL", "ALIGNED TO NEXT octet ENCODING-SPACE")),
    Text("22.2.2.1", on("#BOOL", "ALIGNED TO NEXT ANY octet START-POINTER f ENCODING-SPACE"), "NEXT or ANY, not both"),
    Text("22.2.2.2", on("#BOOL", "ALIGNED TO ANY octet START-POINTER f ENCODING-SPACE")),
    Text("22.2.2.2", on("#BOOL", "ALIGNED TO ANY octet ENCODING-SPACE"), "needs a START-POINTER"),
    Text("22.3.1", on("#BOOL", "START-POINTER f MULTIPLE OF octet ENCODER-TRANSFORMS { { INT-TO-INT divide:2 } } ENCODING-SPACE")),
    Text("22.3.1", on("#BOOL", "START-POINTER f ENCODER-TRANSFORMS { { INT-TO-INT modulo:2 } } ENCODING-SPACE"),
         "INT-TO-INT is not reversible"),
    # 22.5 and 22.6: presence and alternatives
    Text("22.5.2", on("#OPTIONAL", "PRESENCE USING f ENCODER-TRANSFORMS { { BOOL-TO-INT AS true-zero } }")),
    Text("22.5.2", on("#OPTIONAL", "PRESENCE DETERMINED BY container USING f")),
    Text("22.5.2", on("#OPTIONAL", "PRESENCE DETERMINED BY handle HANDLE \"Kind\"")),
    Text("22.5.2", on("#OPTIONAL", "START-POINTER f PRESENCE DETERMINED BY pointer")),
    Text("22.5.2.2", on("#OPTIONAL", "PRESENCE DETERMINED BY container HANDLE \"Kind\" USING f"), "container takes no HANDLE"),
    Text("22.5.2.3", on("#OPTIONAL", "PRESENCE"), "field-to-be-set has no USING"),
    Text("22.5.2.3", on("#OPTIONAL", "PRESENCE DETERMINED BY handle USING f"), "handle takes no USING"),
    Text("22.5.2.4", on("#OPTIONAL", "PRESENCE DETERMINED BY pointer"), "needs a START-POINTER"),
    Text("22.5.2.7", on("#OPTIONAL", "PRESENCE USING f ENCODER-TRANSFORMS { { INT-TO-INT increment:1 } }"), "INT-TO-INT"),
    Text("22.6.2", on("#ALTERNATIVES", "ALTERNATIVE USING f ORDER tag ENCODER-TRANSFORMS { { INT-TO-INT multiply:2 } }")),
    Text("22.6.2", on("#ALTERNATIVES", "ALTERNATIVE DETERMINED BY handle HANDLE \"Kind\" EXHIBITS HANDLE \"Kind\" AT { 0 } AS number:1")),
    Text("22.6.2", on("#ALTERNATIVES", "ALTERNATIVE DETERMINED BY container USING f"), "'container' stands where one of"),
    Text("22.6.2.2", on("#ALTERNATIVES", "ALTERNATIVE HANDLE \"Kind\" USING f"), "'HANDLE' stands after the definition"),
    Text("22.6.2.2", on("#ALTERNATIVES", "ALTERNATIVE DETERMINED BY field-to-be-set HANDLE \"Kind\" USING f"),
         "field-to-be-set takes no HANDLE"),
    Text("22.6.2.6", on("#ALTERNATIVES", "ALTERNATIVE USING f ENCODER-TRANSFORMS { { BOOL-TO-INT } }"), "BOOL-TO-INT"),
    # 22.7 with 23.14: repetitions
    Text("22.7.2.1", times("REPETITION-SPACE")),
    Text("22.7.2.1", times("REPETITION-SPACE DETERMINED BY not-needed")),
    Text("22.7.2.2", times(f"REPETITION-SPACE {_VARIES} USING f")),
    Text("22.7.2.2", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY container USING f")),
    Text("22.7.2.2", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY pattern PATTERN bits:'0'B")),
    Text("22.7.2.2", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY handle HANDLE \"Last\"")),
    Text("22.7.2.2", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY not-needed")),
    Text("22.7.2.2", times("REPETITION-SPACE SIZE encoder-option-with-determinant USING f")),
    Text("22.7.2.2", times("REPETITION-SPACE USING f"), "REPETITION-SPACE has USING only where it varies"),
    Text("22.7.2.2", times("REPETITION-SPACE SIZE 3 DETERMINED BY pattern PATTERN bits:'0'B"),
         "is DETERMINED BY pattern only where it varies"),
    Text("22.7.2.2", times("REPETITION-SPACE SIZE encoder-option-with-determinant DETERMINED BY pattern"),
         "encoder-option-with-determinant is not told by pattern"),
    Text("22.7.2.9", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY handle HANDLE \"Kind\" "
                           "VALUE-PADDING JUSTIFIED left:0 UNUSED BITS USING f")),
    Text("22.7.2.7", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING f")),
    Text("22.7.2.7", times(f"REPLACE COMPONENT WITH #Link REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING more",
                           "#Link {< #E >} ::= #SEQUENCE { e #E, more #BOOL }")),
    Text("22.7.2.7", times(f"REPLACE COMPONENT WITH #Link REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING less",
                           "#Link {< #E >} ::= #SEQUENCE { e #E, more #BOOL }"), "less"),
    Text("22.7.2.7", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING more"), "more"),
    Text("22.7.2.7", times(f"REPLACE COMPONENT WITH #Link REPETITION-SPACE {_VARIES} DETERMINED BY field-to-be-set USING size",
                           "#Link {< #E >} ::= #SEQUENCE { e #E, size #INT }"), "no component around this text is called size"),
    Text("22.7.2.3", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING f "
                           "ENCODER-TRANSFORMS { { BOOL-TO-BOOL AS logical:not } }")),
    Text("22.7.2.3", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING f "
                           "ENCODER-TRANSFORMS { { INT-TO-INT increment:1 } }"), "INT-TO-INT"),
    Text("22.7.2.5", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-used USING f DECODER-TRANSFORMS {{ {{ BOOL-TO-BOOL }} }}")),
    Text("22.7.2.9", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY pattern HANDLE \"Last\""), "pattern takes no HANDLE"),
    *(Text("22.7.2.9", times(f"REPETITION-SPACE {size} DETERMINED BY not-needed HANDLE \"Last\""), "has a HANDLE only where it varies")
      for size in ("", "SIZE self-delimiting-values", "SIZE 2 MULTIPLE OF repetitions")),
    Text("22.7.2.11", times("REPETITION-SPACE PATTERN bits:'0'B"), "only a repetition that a pattern ends has a PATTERN"),
    Text("22.7.2.11", times(f"REPETITION-SPACE {_VARIES} USING f PATTERN bits:'0'B"),
         "only a repetition that a pattern ends has a PATTERN"),
    *(Text("22.7.1.1", times(f"REPETITION-SPACE {_VARIES} DETERMINED BY pattern PATTERN {pattern}"),
           "is no different:any, and none that its encoder chooses") for pattern in ("different:any", "any-of-length:3")),
    Text("23.14.2.5", times("REPETITION-SPACE SIZE fixed-to-max"), "is not fixed-to-max"),
    Text("23.13.2", on("#REPETITION", "REPETITION-ENCODINGS { { IF fixed-size REPETITION-SPACE }, { REPETITION-SPACE } }")),
    Text("23.13.2", on("#REPETITION", "REPETITION-ENCODINGS { { REPETITION-SPACE }, { IF fixed-size REPETITION-SPACE } }"),
         "an encoding without a condition is the last one"),
    Text("23.13.2", on("#REPETITION", "REPETITION-ENCODINGS { { REPETITION-SPACE } } REPETITION-ENCODING { REPETITION-SPACE }"),
         "one encoding is given, or a list of them"),
    Text("23.13.2", on("#REPETITION", ""), "one encoding is given, or a list of them"),
    # 22.10 with 23.5: concatenations
    Text("22.10.2", on("#CONCATENATION", "ENCODING-SPACE")),
    Text("22.10.2", on("#CONCATENATION", f"ENCODING-SPACE {_VARIES} MULTIPLE OF octet USING f CONCATENATION ORDER tag ALIGNMENT none")),
    Text("22.4.2", on("#CONCATENATION", "ENCODING-SPACE MULTIPLE OF octet"), "'MULTIPLE' stands after the definition"),
    Text("22.10.2", on("#CONCATENATION", "ENCODING-SPACE CONCATENATION ORDER random HANDLE \"Kind\"")),
    *(Text("22.10.2", on("#CONCATENATION", f"ENCODING-SPACE {_VARIES} {end} CONCATENATION ORDER random HANDLE \"Kind\""))
      for end in ("USING f", "DETERMINED BY field-to-be-used USING f", "DETERMINED BY container USING OUTER")),
    Text("23.5.2.3", on("#CONCATENATION", "ENCODING-SPACE SIZE 8"), "the space of a concatenation is self-delimiting-values or"),
    Text("23.5.2.3", on("#CONCATENATION", "ENCODING-SPACE SIZE fixed-to-max"), "the space of a concatenation is self-delimiting-values or"),
    # 22.11 with 23.2 and 23.9: contents
    Text("22.11.2", on("#OCTETS", "REPETITION-ENCODING { REPETITION-SPACE } CONTENTS-ENCODING DER")),
    Text("22.11.2", on("#BITS", "REPETITION-ENCODING { REPETITION-SPACE } CONTENTS-ENCODING { b } COMPLETED BY DER OVERRIDE TRUE",
                       "b #INTEGER ::= " + _INT)),
    Text("22.11.2", on("#CHARS", "TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING { REPETITION-SPACE } "
                       "CONTENTS-ENCODING DER"), "'CONTENTS-ENCODING' stands after the definition"),
    # 22.12: reversal
    Text("22.12.2", on("#BOOL", "ENCODING-SPACE SIZE 1 MULTIPLE OF octet BIT-REVERSAL reverse-bits-in-units")),
    Text("22.12.2", on("#BOOL", "ENCODING-SPACE SIZE 1 MULTIPLE OF octet BIT-REVERSAL reverse-half-units")),
    Text("22.12.2.2", on("#BOOL", "ENCODING-SPACE SIZE 1 MULTIPLE OF 7 BIT-REVERSAL reverse-half-units"), "an even number of bits"),
    Text("22.12.2.2", on("#BOOL", "ENCODING-SPACE SIZE 1 MULTIPLE OF 7 BIT-REVERSAL reverse-bits-in-units")),
    Text("22.12.2.2", times("REPETITION-SPACE SIZE 3 MULTIPLE OF repetitions BIT-REVERSAL reverse-bits-in-half-units"),
         "an even number of bits"),
    Text("22.12.2.3", on("#BOOL", "ENCODING-SPACE SIZE 8 BIT-REVERSAL reverse-bits-in-units"), "a unit of more than one bit"),
    Text("22.12.2.3", times("REPETITION-SPACE SIZE 3 MULTIPLE OF repetitions BIT-REVERSAL reverse-bits-in-units")),
    # 23.2, 23.4 and 23.9: strings
    Text("23.2.3", on("#BITS", "ALIGNED TO octet VALUE-REVERSAL TRUE TRANSFORMS { { BIT-TO-BITS ZERO-PATTERN bits:'01'B ONE-PATTERN "
                      "different:any } } REPETITION-ENCODING { REPETITION-SPACE }")),
    Text("23.2.3.2", on("#BITS", "REPETITION-ENCODING { REPLACE COMPONENT WITH #Box REPETITION-SPACE }", _BOX), "a string is replaced as a whole"),
    Text("23.2.3.3", on("#BITS", "REPETITION-ENCODINGS { { IF fixed-size REPLACE STRUCTURE WITH #Box ENCODED BY box }, { REPETITION-SPACE } }",
                        _BOX), "all encodings of the list have REPLACE STRUCTURE, or none"),
    Text("23.2.3.4", on("#BITS", "REPETITION-ENCODING { REPLACE STRUCTURE WITH #Box ENCODED BY box }", _BOX)),
    Text("23.2.3.4", on("#BITS", "ALIGNED TO octet REPETITION-ENCODING { REPLACE STRUCTURE WITH #Box ENCODED BY box }", _BOX),
         "nothing else is set where the string is replaced"),
    Text("23.2.3.5", on("#BITS", "TRANSFORMS { { BITS-TO-INT } } REPETITION-ENCODING { REPETITION-SPACE }"), "BITS-TO-INT"),
    Text("23.2.3.7", on("#BITS", "ALIGNED TO octet"), "one encoding is given, or a list of them"),
    Text("23.2.3.8", on("#BITS", "REPETITION-ENCODINGS { { REPETITION-SPACE }, { REPETITION-SPACE } }"),
         "an encoding without a condition is the last one"),
    Text("23.2.3.11", on("#BITS", "REPETITION-ENCODING { ALIGNED TO octet REPETITION-SPACE } EXHIBITS HANDLE \"Kind\" AT { 0 } AS number:1"),
         "a repetition is not aligned where the string exhibits a handle"),
    Text("23.4.3.4", on("#CHARS", "REPETITION-ENCODING { REPETITION-SPACE }"), "characters need TRANSFORMS to become bits"),
    Text("23.4.3.4", on("#CHARS", "REPETITION-ENCODING { REPLACE STRUCTURE WITH #Box ENCODED BY box }", _BOX)),
    Text("23.4.3.5", chars("{ CHAR-TO-BITS AS iso10646 SIZE 8 }")),
    Text("23.4.3.5", chars("{ CHAR-TO-BITS AS iso10646 }"), "no bitstring whose end can be told"),
    Text("23.4.3.5", chars("{ CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\" } BITS-LIST { '0'B, '10'B } }")),
    Text("23.4.3.5", chars("{ CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\" } BITS-LIST { '0'B, '01'B } }"),
         "no bitstring whose end can be told"),
    Text("23.9.3.5", on("#OCTETS", "TRANSFORMS { { BITS-TO-BITS SOURCE-LIST { '00'H, 'FF'H } RESULT-LIST { '0'B, '1'B } } } "
                        "REPETITION-ENCODING { REPETITION-SPACE }")),
    # 24.18.5: bits that are put together do not tell their end, also where they are always as many
    *(Text(clause, on(cls, f"TRANSFORMS {{ {first} {{ BITS-TO-COMPOSITE-BITS UNIT nibble }}, {{ COMPOSITE-BITS-TO-BITS }} }} "
                           "REPETITION-ENCODING { REPETITION-SPACE }"), "no bitstring whose end can be told")
      for clause, cls, first in (("23.2.3.5", "#BITS", "{ BIT-TO-BITS ZERO-PATTERN bits:'0000'B ONE-PATTERN bits:'1111'B },"),
                                 ("23.4.3.5", "#CHARS", "{ CHAR-TO-BITS AS iso10646 SIZE 8 },"), ("23.9.3.5", "#OCTETS", ""))),
    Text("23.9.3.5", on("#OCTETS", "TRANSFORMS { { BITS-TO-COMPOSITE-BITS UNIT nibble } } REPETITION-ENCODING { REPETITION-SPACE }"),
         "the transforms give a composite of bitstrings"),
    Text("23.9.3.5", on("#OCTETS", "TRANSFORMS { { BITS-TO-COMPOSITE-BITS UNIT nibble }, { COMPOSITE-BITS-TO-BITS }, { BITS-TO-BITS "
                        "SOURCE-LIST { '00'H, 'FF'H } RESULT-LIST { '0'B, '1'B } } } REPETITION-ENCODING { REPETITION-SPACE }")),
    Text("17.8", on("#CHARS", "TRANSFORMS { t } REPETITION-ENCODING { REPETITION-SPACE }",
                    "t #TRANSFORM ::= NON-ECN-BEGIN { 2 1 9 } case NON-ECN-END"), "Yard.t is defined outside ECN"),
    # 23.3: booleans
    Text("23.3.2.3", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN different:any FALSE-PATTERN bits:'101'B")),
    Text("23.3.2.3", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN different:any FALSE-PATTERN different:any"), "one of the two patterns at most"),
    Text("21.10.9", on("#BOOL", "ENCODING-SPACE SIZE 1 TRUE-PATTERN different:any FALSE-PATTERN bits:''B"), "no pattern of no bits is another one"),
    Text("21.2.7", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN bits:'0'B"), "TRUE and FALSE have the same pattern"),
    *(Text("23.3.2.4", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f TRUE-PATTERN {one} FALSE-PATTERN {other}"),
           "a pattern of any bits has another length than the one beside it")
      for one, other in (("any-of-length:3", "different:any"), ("different:any", "any-of-length:3"))),
    Text("23.3.2.4", on("#BOOL", f"ENCODING-SPACE {_VARIES} USING f TRUE-PATTERN any-of-length:3 FALSE-PATTERN bits:'101'B"),
         "a pattern of any bits has another length"),
    Text("23.3.2.5", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN bits:'10'B FALSE-PATTERN bits:'1'B"), "one of the two patterns begins the other"),
    Text("23.3.2.5", on("#BOOL", "ENCODING-SPACE TRUE-PATTERN bits:'10'B FALSE-PATTERN bits:'0'B")),
    *(Text("23.3.2.5", on("#BOOL", f"ENCODING-SPACE TRUE-PATTERN {one} FALSE-PATTERN {other}"), "one of the two patterns begins the other")
      for one, other in (("any-of-length:3", "bits:'10'B"), ("bits:'10'B", "any-of-length:3"))),
    Text("23.3.2.6", on("#BOOL", "ENCODING-SPACE SIZE 8 TRUE-PATTERN bits:'10'B FALSE-PATTERN bits:'1'B VALUE-PADDING JUSTIFIED left:0 "
                        "UNUSED BITS DETERMINED BY not-needed"), "the patterns do not tell how many there are"),
    Text("23.3.2.6", on("#BOOL", "ENCODING-SPACE SIZE 8 TRUE-PATTERN bits:'10'B FALSE-PATTERN bits:'1'B VALUE-PADDING JUSTIFIED right:0 "
                        "UNUSED BITS DETERMINED BY not-needed")),
    Text("23.3.2.6", on("#BOOL", "ENCODING-SPACE SIZE 8 TRUE-PATTERN bits:'01'B FALSE-PATTERN bits:'1'B VALUE-PADDING JUSTIFIED right:0 "
                        "UNUSED BITS DETERMINED BY not-needed"), "the patterns do not tell how many there are"),
    *(Text("23.3.2.6", on("#BOOL", f"ENCODING-SPACE {_VARIES} MULTIPLE OF {unit} USING f TRUE-PATTERN bits:{one} FALSE-PATTERN "
                          f"bits:{other} VALUE-PADDING JUSTIFIED left:0 UNUSED BITS DETERMINED BY not-needed"), refused)
      for unit, one, other, refused in (
          ("bit", "'1'B", "'10'B", None), ("2", "'10'B", "'1000'B", None), ("2", "'1'B", "'10'B", "the patterns do not tell"),
          ("2", "'10'B", "'1'B", "the patterns do not tell"), ("nibble", "'1'B", "'10'B", "the patterns do not tell"))),
    Text("23.3.2.6", on("#BOOL", "ENCODING-SPACE SIZE encoder-option-with-determinant USING f TRUE-PATTERN bits:'1'B FALSE-PATTERN "
                        "bits:'10'B VALUE-PADDING JUSTIFIED left:0 UNUSED BITS DETERMINED BY not-needed"), "the patterns do not tell"),
    Text("23.3.2.6", on("#BOOL", "ENCODING-SPACE SIZE encoder-option-with-determinant USING f TRUE-PATTERN bits:'11'B FALSE-PATTERN "
                        "bits:'10'B VALUE-PADDING JUSTIFIED left:0 UNUSED BITS DETERMINED BY not-needed")),
    # 23.6 and 23.7: integers
    Text("23.6.2.2", on("#INT", "ENCODINGS { { IF bounded-with-negatives ENCODING-SPACE SIZE fixed-to-max }, { ENCODING-SPACE SIZE 64 } }")),
    Text("23.6.2.3", on("#INT", "ENCODINGS { { ELSE ENCODING-SPACE SIZE 64 }, { ENCODING-SPACE SIZE 32 } }"),
         "an encoding without a condition is the last one"),
    Text("23.6.2.2", on("#INT", "ENCODINGS o", "o #CONDITIONAL-INT ::= { ENCODING-SPACE SIZE 8 }"), "a list of encoding objects is needed"),
    Text("23.6.2.2", "a {< #CONDITIONAL-INT:o >} #INT ::= { ENCODINGS o } b #INT ::= a {< { { IF bounded-with-negatives ENCODING-SPACE SIZE "
         "fixed-to-max }, c } >} c #CONDITIONAL-INT ::= { ENCODING-SPACE SIZE 16 }"),
    Text("23.6.2.2", "a {< #CONDITIONAL-INT:o >} #INT ::= { ENCODING o } b #INT ::= a {< { c, c } >} c #CONDITIONAL-INT ::= "
         "{ ENCODING-SPACE SIZE 16 }", "o"),
    Text("23.6.2.2", "a {< #CONDITIONAL-INT:o >} #INT ::= { ENCODINGS o } b #INT ::= a {< c >} c #CONDITIONAL-INT ::= "
         "{ ENCODING-SPACE SIZE 16 }", "a list of encoding objects is needed"),
    Text("23.7.2.7", whole("IF semi-bounded-without-negatives ENCODING-SPACE SIZE 8 TRANSFORMS { { INT-TO-INT subtract:lower-bound } }")),
    Text("23.7.2.7", whole("ENCODING-SPACE SIZE 8 TRANSFORMS { { INT-TO-INT subtract:lower-bound } }"), "subtract:lower-bound is the first transform"),
    Text("23.7.2.7", whole("IF semi-bounded-without-negatives ENCODING-SPACE SIZE 8 TRANSFORMS { { INT-TO-INT increment:1 }, "
                           "{ INT-TO-INT subtract:lower-bound } }"), "subtract:lower-bound is the first transform"),
    Text("23.7.2.6", whole("ENCODING-SPACE SIZE 8 TRANSFORMS { { INT-TO-BITS SIZE 8 } }"), "where an integer is needed"),
    Text("23.7.2.8", whole("IF semi-bounded-with-negatives ENCODING-SPACE SIZE fixed-to-max"), "both bounds only"),
    Text("23.7.2.8", whole("IF-ALL { test-lower-bound, test-upper-bound } { greater-than, less-than } { 0, 9 } ENCODING-SPACE SIZE fixed-to-max")),
    Text("23.7.2.8", whole("IF test-upper-bound less-than 9 ENCODING-SPACE SIZE fixed-to-max"), "both bounds only"),
    Text("23.7.2.9", whole("ENCODING-SPACE"), "an integer needs a SIZE"),
    Text("23.7.3.1", whole("ENCODING-SPACE SIZE 8 ENCODING reverse-positive-int")),
    Text("23.7.3.1", whole("ENCODING-SPACE SIZE 8 ENCODING ones-complement"), "'ones-complement' stands where one of"),
    # 23.8 and 23.12: nulls and pads
    Text("23.8.1", on("#NUL", "ENCODING-SPACE")),
    Text("23.8.1", on("#NUL", "ENCODING-SPACE SIZE 8 NULL-PATTERN any-of-length:8")),
    Text("23.8.1", on("#NUL", "ENCODING-SPACE NULL-PATTERN different:any"), "the only pattern here is no different:any"),
    Text("23.12.1", on("#PAD", "ENCODING-SPACE SIZE 8 PAD-PATTERN bits:'10'B")),
    Text("23.12.1", on("#PAD", "ENCODING-SPACE SIZE 8 PAD-PATTERN different:any"), "the only pattern here is no different:any"),
    Text("23.12.2.2", on("#PAD", "ENCODING-SPACE SIZE 8"), "a pad of a given size has a pattern with a bit in it"),
    Text("23.12.2.2", on("#PAD", "ENCODING-SPACE")),
    Text("23.12.2.2", on("#PAD", "ENCODING-SPACE SIZE fixed-to-max")),
    # 23.10 and 23.15: open types and tags
    Text("23.10.3", on("#OPEN-TYPE", f"ENCODING-SPACE {_VARIES} USING f ENCODED WITH DER UNKNOWN IS #OCTETS ENCODED WITH DER")),
    Text("23.10.3", on("#OPEN-TYPE", "ENCODING-SPACE UNKNOWN IS #OCTETS")),
    Text("23.10.3.3", on("#OPEN-TYPE", "ENCODING-SPACE"), "needs UNKNOWN IS"),
    Text("23.15.2.3", on("#TAG", "ENCODING-SPACE SIZE 8")),
    Text("23.15.2.3", on("#TAG", "ENCODING-SPACE"), "a tag needs a SIZE"),
    Text("23.15.2.3", on("#TAG", "ENCODING-SPACE SIZE fixed-to-max"), "a tag needs a SIZE"),
    # 24: transforms
    Text("24.1.1", on("#TRANSFORM", "INT-TO-INT increment:1 INT-TO-INT increment:1"), "a transform, which has one operation"),
    Text("24.1.2", on("#TRANSFORM", "INT-TO-OCTETS"), "INT-TO-OCTETS is no transform"),
    Text("24.3.1", on("#TRANSFORM", "INT-TO-INT negate:value")),
    Text("24.3.1", on("#TRANSFORM", "INT-TO-INT multiply:2")),
    Text("24.3.1", on("#TRANSFORM", "INT-TO-INT increment:0"), "increment has a number of 1 or more"),
    Text("24.3.1", on("#TRANSFORM", "INT-TO-INT multiply:1"), "multiply has a number of 2 or more"),
    Text("24.3.1", on("#TRANSFORM", "INT-TO-INT increment:" + "9" * 4000)),
    Text("24.3.1", on("#TRANSFORM", "INT-TO-INT increment:" + "9" * 4001), "a number has 4000 digits at most"),
    Text("24.3.1", on("#TRANSFORM", "INT-TO-INT square:2"), "'square' is no operation of INT-TO-INT"),
    Text("24.3.10", on("#TRANSFORM", "INT-TO-INT mapping:{ { source { 1, 2 }, result 9 }, { source { 3 }, result -1 } }")),
    Text("24.3.10", on("#TRANSFORM", "INT-TO-INT mapping:{ { source { 1 }, result 5 6 } }"), "'6' stands after a pair of the mapping"),
    Text("24.3.10", on("#TRANSFORM", "INT-TO-INT mapping:{ { source { 1, 2 }, result 9 }, { source { 2 }, result 8 } }"),
         "a number is in two sources of the mapping"),
    Text("24.4.1", on("#TRANSFORM", "BOOL-TO-BOOL")),
    Text("24.4.1", on("#TRANSFORM", "BOOL-TO-BOOL AS logical:and"), "stands where not is needed"),
    Text("24.6.4", on("#TRANSFORM", "INT-TO-BOOL TRUE-IS { 1 | 5..9 } FALSE-IS { 0 }")),
    Text("24.6.4", on("#TRANSFORM", "INT-TO-BOOL AS zero-true TRUE-IS { 0 }"), "AS excludes TRUE-IS and FALSE-IS"),
    Text("24.6.4", on("#TRANSFORM", "INT-TO-BOOL AS zero-true FALSE-IS { 1 }"), "AS excludes TRUE-IS and FALSE-IS"),
    Text("24.6.8", on("#TRANSFORM", "INT-TO-BOOL TRUE-IS { 1..5 } FALSE-IS { 5 }"), "a number is in TRUE-IS and in FALSE-IS"),
    Text("24.7.1", on("#TRANSFORM", "INT-TO-CHARS SIZE fixed-to-max PLUS-SIGN TRUE PADDING spaces")),
    Text("24.7.1", on("#TRANSFORM", "INT-TO-CHARS SIZE -2"), "-2 is no size of a result"),
    Text("24.7.1", on("#TRANSFORM", "INT-TO-CHARS PLUS-SIGN true"), "FALSE is needed"),
    Text("24.8.1", on("#TRANSFORM", "INT-TO-BITS AS positive-int SIZE 4 MULTIPLE OF octet")),
    Text("24.10.1", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", {0, 0, 1, 0}, {4, 1} } BITS-LIST { '0'B, '10'B, '11'B }")),
    Text("24.10.1", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { \"ab\" } BITS-LIST { '0'B }"), "a character stands alone in its string"),
    Text("24.10.1", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { {1, 2, 3} } BITS-LIST { '0'B }"), "is a tuple or a quadruple"),
    Text("24.10.1", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { {8, 0} } BITS-LIST { '0'B }"), "is a tuple or a quadruple"),
    Text("24.10.1", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { {0, 0, 216, 0} } BITS-LIST { '0'B }"), "there is no character at this place"),
    Text("24.10.1", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { {0, 0, 223, 255} } BITS-LIST { '0'B }"), "there is no character at this place"),
    Text("24.10.1", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { {0, 17, 0, 0} } BITS-LIST { '0'B }"), "there is no character at this place"),
    Text("24.10.1", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { {7, 15}, {0, 0, 215, 255}, {0, 0, 224, 0}, {0, 16, 255, 255} } "
                       "BITS-LIST { '00'B, '01'B, '10'B, '11'B }")),
    Text("24.10.10", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\" } BITS-LIST { '0'B }"), "as many characters as bitstrings"),
    Text("24.10.10", on("#TRANSFORM", "CHAR-TO-BITS AS mapped"), "as many characters as bitstrings"),
    Text("24.10.10", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { \"a\" }"), "as many characters as bitstrings"),
    Text("24.11.6", on("#TRANSFORM", "BITS-TO-CHAR AS mapped BITS-LIST { '0'B }"), "as many characters as bitstrings"),
    Text("24.10.10", on("#TRANSFORM", "CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"a\" } BITS-LIST { '0'B, '1'B }"), "an item stands twice in a list"),
    Text("24.11.6", on("#TRANSFORM", "BITS-TO-CHAR AS mapped BITS-LIST { '0'B, '1'B } CHAR-LIST { \"a\", \"b\" }")),
    Text("24.11.6", on("#TRANSFORM", "BITS-TO-CHAR AS mapped BITS-LIST { '0'B, '0'B } CHAR-LIST { \"a\", \"b\" }"), "an item stands twice in a list"),
    Text("24.12.6", on("#TRANSFORM", "BIT-TO-BITS ZERO-PATTERN different:any ONE-PATTERN different:any"), "one of the two patterns at most"),
    *(Text("24.12.7", on("#TRANSFORM", f"BIT-TO-BITS {patterns}"), "a bit does not become any-of-length")
      for patterns in ("ZERO-PATTERN any-of-length:2", "ONE-PATTERN any-of-length:2",
                       "ZERO-PATTERN different:any ONE-PATTERN any-of-length:2", "ZERO-PATTERN any-of-length:2 ONE-PATTERN different:any")),
    Text("24.12.9", on("#TRANSFORM", "BIT-TO-BITS ZERO-PATTERN bits:'1'B"), "one of the two patterns begins the other one"),
    Text("24.12.9", on("#TRANSFORM", "BIT-TO-BITS ZERO-PATTERN bits:'0'B ONE-PATTERN bits:'01'B"), "one of the two patterns begins the other one"),
    Text("24.13.7", on("#TRANSFORM", "BITS-TO-BITS SOURCE-LIST { '0'B, '1'B } RESULT-LIST { '1'B, '1'B }")),
    Text("24.13.7", on("#TRANSFORM", "BITS-TO-BITS SOURCE-LIST { '0'B, '1'B } RESULT-LIST { '1'B }"), "each bitstring of SOURCE-LIST is another one"),
    Text("24.13.7", on("#TRANSFORM", "BITS-TO-BITS SOURCE-LIST { '0'B, '0'B } RESULT-LIST { '1'B, '0'B }"),
         "each bitstring of SOURCE-LIST is another one"),
    Text("24.15.1", on("#TRANSFORM", "BITS-TO-COMPOSITE-BITS UNIT nibble")),
    # 25: the outermost encoding
    Text("25.1.1", on("#OUTER", "")),
    Text("25.1.1", on("#OUTER", "ALIGNMENT unchanged PADDING MULTIPLE OF word16 POST-PADDING pattern PATTERN bits:'10'B BIT-REVERSAL "
                      "reverse-bits-in-units ADDED BITS DECODING next-value")),
    Text("25.1.1", on("#OUTER", "ADDED BITS DECODING ignore"), "'ignore' stands where one of"),
    Text("25.1.1", on("#OUTER", "PADDING POST-PADDING pattern PATTERN different:any"), "the only pattern here is no different:any"),
    Text("25.1.1", on("#OUTER", "PADDING MULTIPLE OF bit BIT-REVERSAL reverse-bits-in-units"), "a unit of more than one bit"),
)  # fmt: skip


STRUCTURES = (
    # 11.3.4.1: what is done once
    Made("11.3.4.1 a", "A INTEGER ::= { 2 | 7 }", "#INTEGER (2..7)"),
    Made("11.3.4.1 b", "A ::= INSTANCE OF TYPE-IDENTIFIER",
         "#SEQUENCE { type-id #OBJECT-IDENTIFIER, value [#TAG(0)] #OPEN-TYPE }"),
    Made("11.3.4.1 c", "A ::= SEQUENCE { a o.&Of } C ::= CLASS { &Of } o C ::= { &Of INTEGER (0..3) }",
         "#SEQUENCE { a #INTEGER (0..3) }"),
    Made("11.3.4.1 c", "A ::= SEQUENCE { a o.&Of, b C.&fix, c C.&n } C ::= CLASS { &Of, &fix B OPTIONAL, &n [3] INTEGER OPTIONAL } o C ::= { &Of B } "
         "B ::= NULL", "#SEQUENCE { a M.#B, b M.#B, c [#TAG(3)] #INTEGER }"),
    Made("11.3.4.1 e", "A ::= [1] [2] [3] INTEGER", "[#TAG(1)] #INTEGER"),
    Made("11.3.4.1 e", "A ::= [1] B B ::= [2] INTEGER", "[#TAG(1)] M.#B"),
    # an encoding prefix is for its own rules, and says nothing here (X.680 31.3)
    Made("11.3.4.1 e", 'A ::= SEQUENCE { a [JER:NAME AS "x"] [5] B (0..5), b [6] [JER:BASE64] OCTET STRING } B ::= INTEGER',
         "#SEQUENCE { a [#TAG(5)] M.#B (0..5), b [#TAG(6)] #OCTET-STRING }"),
    # 11.3.4.2: what is done until nothing is left of it
    Made("11.3.4.2 a", "A ::= SEQUENCE { a P { B } } B ::= NULL P {X} ::= [4] SEQUENCE { x X }",
         "#SEQUENCE { a [#TAG(4)] #SEQUENCE { x M.#B } }"),
    Made("11.3.4.2 a", "A ::= SEQUENCE { a [7] P { B }, b P { B }, c P { NULL }, d Q { 5 } } B ::= NULL P {X} ::= [4] X "
         "Q {INTEGER:n} ::= D (0..n) D ::= INTEGER",
         "#SEQUENCE { a [#TAG(7)] M.#B, b [#TAG(4)] M.#B, c [#TAG(4)] #NULL, d M.#D (0..5) }"),
    Made("11.3.4.2 a", "A ::= P { B } B ::= NULL P {X} ::= [4] SEQUENCE { x X }", "[#TAG(4)] #SEQUENCE { x M.#B }"),
    Made("11.3.4.2 b", "A ::= SEQUENCE { a NULL, COMPONENTS OF B, c NULL } B ::= SEQUENCE { b [2] D, ..., e D } D ::= NULL",
         "#SEQUENCE { a #NULL, b [#TAG(2)] M.#D, c #NULL }"),
    Made("11.3.4.2 c", "A ::= SEQUENCE { a b < B } B ::= CHOICE { a NULL, b [2] D } D ::= NULL",
         "#SEQUENCE { a [#TAG(2)] M.#D }"),
    # 11.3.4.3: named numbers, constraints, tags, OPTIONAL and DEFAULT
    Made("11.3.4.3 a", "A ::= INTEGER { one(1), two(2) }", "#INTEGER"),
    Made("11.3.4.3 b", "A ::= BIT STRING { one(1), two(2) }", "#BIT-STRING"),
    Made("11.3.4.3 c", "A ::= INTEGER (3..MAX)", "#INTEGER (3..MAX)"),
    Made("11.3.4.3 c", "A ::= INTEGER (MIN..3)", "#INTEGER (MIN..3)"),
    Made("11.3.4.3 c", "A ::= INTEGER (0 | 3 | 5) (0 | 3)", "#INTEGER (0..3)"),
    Made("11.3.4.3 c", "A ::= INTEGER (CONSTRAINED BY { })", "#INTEGER"),
    Made("11.3.4.3 c", "A ::= B (3..4) B ::= INTEGER (2..9)", "M.#B (3..4)"),
    Made("11.3.4.3 c", "A ::= OCTET STRING (SIZE (1..5))", "#OCTET-STRING (SIZE (1..5))"),
    Made("11.3.4.3 c", 'A ::= IA5String (FROM ("a".."f")) (SIZE (4))', "#IA5String (SIZE (4))"),
    Made("11.3.4.3 c", "A ::= UTF8String (SIZE (4))", "#UTF8String"),
    Made("11.3.4.3 c", "A ::= SEQUENCE (SIZE (0..4)) OF b B B ::= NULL", "#SEQUENCE-OF { b M.#B } (SIZE (0..4))"),
    Made("11.3.4.3 c", "A ::= SEQUENCE { a SET OF B (SIZE (2)) } B ::= OCTET STRING",
         "#SEQUENCE { a #SET-OF { M.#B (SIZE (2)) } }"),
    Made("11.3.4.3 d", "A ::= OCTET STRING (CONTAINING B) B ::= SEQUENCE { b NULL }", "#OCTET-STRING CONTAINING M.#B"),
    Made("11.3.4.3 d", "A ::= OCTET STRING (ENCODED BY { 2 1 1 })", "#OCTET-STRING"),
    Made("11.3.4.3 d", "A ::= C C ::= BIT STRING (CONTAINING SEQUENCE { b [3] NULL })",
         "M.#C CONTAINING #SEQUENCE { b [#TAG(3)] #NULL }"),
    Made("11.3.4.3 e", "A ::= SEQUENCE { a NULL, b B } B ::= CHOICE { a NULL, b NULL }", "#SEQUENCE { a #NULL, b M.#B }"),
    Made("11.3.4.3 f", "A ::= [APPLICATION 9] NULL", "[#TAG(9)] #NULL"),
    Made("11.3.4.3 g", "A ::= SEQUENCE { a INTEGER DEFAULT 5, b NULL OPTIONAL }",
         "#SEQUENCE { a #INTEGER OPTIONAL-ENCODING #OPTIONAL, b #NULL OPTIONAL-ENCODING #OPTIONAL }"),
    # 11.3.4.4: enumerations, open types, extensions
    Made("11.3.4.4 a", "A ::= ENUMERATED { a, b(7), c, ..., d }", "#ENUMERATED (0..7)"),
    Made("11.3.4.4 a", "A ::= ENUMERATED { a, b, ..., c(12) }", "#ENUMERATED (0..12)"),
    Made("11.3.4.4 b", "A ::= SEQUENCE { a C.&id, b C.&Type } C ::= CLASS { &id INTEGER, &Type }",
         "#SEQUENCE { a #INTEGER, b #OPEN-TYPE }"),
    Made("11.3.4.4 c", "A ::= SEQUENCE { a NULL, ..., [[ b NULL, c NULL ]], d NULL, ..., e NULL }",
         "#SEQUENCE { a #NULL, b #NULL, c #NULL, d #NULL, e #NULL }"),
    Made("11.3.4.4 c", "A ::= CHOICE { a NULL, ..., [[ b NULL ]] }", "#CHOICE { a #NULL, b #NULL }"),
    Made("11.3.4.4 d", "A ::= INTEGER (0..7, ..., 8..99)", "#INTEGER (0..7)"),
    # 11.4: names
    Made("11.4.2 c", "A ::= SEQUENCE { b B, c SEQUENCE OF A } B ::= BOOLEAN", "#SEQUENCE { b M.#B, c #SEQUENCE-OF { M.#A } }"),
    Made("11.4.3", "A ::= SEQUENCE { a EMBEDDED PDV, b EXTERNAL }", "#SEQUENCE { a #EMBEDDED-PDV, b #EXTERNAL }"),
    # 1: what the Recommendation does not encode
    Made("1", "A ::= OID-IRI", "has no encoding class"),
    Made("1", "A ::= SEQUENCE { a RELATIVE-OID-IRI }", "has no encoding class"),
)  # fmt: skip


#: What each alternative of T in M generates, of the two modules `asn1_x693_rows.APART`: a type that is written in the other
#: module has the structure that is generated there (11.3.4.1 c, 11.3.4.2, 11.4.2 c).
ELSEWHERE = {
    "a": "#SEQUENCE-OF { N.#Foo }",
    "b": "#SEQUENCE-OF { N.#Foo }",
    "c": "#SEQUENCE-OF { [#TAG(1)] M.#Bar }",
    "d": "#SEQUENCE-OF { N.#Fob }",
    "e": "#SEQUENCE-OF { M.#Bar }",
    "f": "#SEQUENCE-OF { N.#Foo }",
    "g": "#SEQUENCE-OF { M.#Foo }",
    "h": "#OCTET-STRING CONTAINING M.#Bar",
    "i": "#SEQUENCE-OF { N.#Fob }",
    "j": "#SEQUENCE { i #INTEGER, v #OPEN-TYPE }",
    "k": "#OCTET-STRING CONTAINING N.#Fob",
    "l": "#SEQUENCE { i #INTEGER, v #OPEN-TYPE }",
}


class Changed(NamedTuple):
    """The structure called `name` that the renames clause of `text` generates, or what a name of the module leads to."""

    clause: str
    text: str
    name: str
    shown: str


CHANGES = (
    Changed("15.1.12", "RENAMES GENERATES FROM Harbour;", "#Parts", "#SEQUENCE-OF { Yard(Harbour).#Part } (SIZE (0..31))"),
    Changed("15.1.14", "RENAMES GENERATES FROM Pier;", "#Berth",
            "#SEQUENCE { load Harbour.#Load (0..1000), crane Harbour.#Crane, part Harbour.#Part }"),
    Changed("15.1.14", "RENAMES GENERATES FROM Pier GENERATES FROM Harbour;", "#Berth",
            "#SEQUENCE { load Yard(Harbour).#Load (0..1000), crane Yard(Harbour).#Crane, part Yard(Harbour).#Part }"),
    Changed("15.2.2", "RENAMES #Load AS #Mine IN ALL FROM Harbour; #Mine ::= #Load", "#Crane",
            "#SEQUENCE { reach #INTEGER (0..63), load Yard.#Mine (0..1000), hook #BOOLEAN OPTIONAL-ENCODING #OPTIONAL, "
            "parts Yard(Harbour).#Parts (SIZE (0..31)) }"),
    Changed("15.2.2", "RENAMES #Load AS #Mine IN ALL FROM Harbour; #Mine ::= #Load", "#Lift",
            "#CHOICE { up #BOOLEAN, down [#TAG(5)] Yard.#Mine (0..1000) }"),
    Changed("15.2.2", "RENAMES #TAG AS #Mark IN ALL FROM Harbour; #Mark ::= #TAG", "#Lift",
            "#CHOICE { up #BOOLEAN, down [Yard.#Mark(5)] Yard(Harbour).#Load (0..1000) }"),
    Changed("15.2.2", "RENAMES #OPTIONAL AS #Maybe IN #Crane FROM Harbour; #Maybe ::= #OPTIONAL", "#Crane",
            "#SEQUENCE { reach #INTEGER (0..63), load Yard(Harbour).#Load (0..1000), hook #BOOLEAN OPTIONAL-ENCODING "
            "Yard.#Maybe, parts Yard(Harbour).#Parts (SIZE (0..31)) }"),
    Changed("15.2.2", "RENAMES #Part AS #Mine IN #Sealed FROM Harbour; #Mine ::= #Part", "#Sealed",
            "#OCTET-STRING CONTAINING Yard.#Mine"),
    Changed("15.3.2", "RENAMES #Load AS #Mine IN #Twin FROM Harbour; #Mine ::= #Load", "#Lift",
            "#CHOICE { up #BOOLEAN, down [#TAG(5)] Yard(Harbour).#Load (0..1000) }"),
    Changed("15.3.2", "RENAMES #Load AS #Mine IN #Twin FROM Harbour; #Mine ::= #Load", "#Twin",
            "#SEQUENCE { one Yard.#Mine (0..1000), two Yard.#Mine (0..1000) }"),
    Changed("15.3.3", "RENAMES #INTEGER AS #Mine IN #Part.at FROM Harbour; #Mine ::= #INTEGER", "#Part",
            "#SEQUENCE { number #INTEGER (0..255), at #SEQUENCE { x Yard.#Mine, y Yard.#Mine } }"),
    Changed("15.3.3", "RENAMES #OPTIONAL AS #Maybe IN #Crane.hook FROM Harbour; #Maybe ::= #OPTIONAL", "#Crane",
            "#SEQUENCE { reach #INTEGER (0..63), load Yard(Harbour).#Load (0..1000), hook #BOOLEAN OPTIONAL-ENCODING "
            "Yard.#Maybe, parts Yard(Harbour).#Parts (SIZE (0..31)) }"),
    Changed("15.3.7", "RENAMES #INTEGER AS #Mine IN #Part EXCEPT #Part.at.y FROM Harbour; #Mine ::= #INTEGER", "#Part",
            "#SEQUENCE { number Yard.#Mine (0..255), at #SEQUENCE { x Yard.#Mine, y #INTEGER } }"),
    Changed("15.3.7", "RENAMES #INTEGER AS #Mine IN ALL EXCEPT #Part FROM Harbour; #Mine ::= #INTEGER", "#Part",
            "#SEQUENCE { number #INTEGER (0..255), at #SEQUENCE { x #INTEGER, y #INTEGER } }"),
    Changed("15.3.7", "RENAMES #INTEGER AS #Mine IN ALL EXCEPT #Part FROM Harbour; #Mine ::= #INTEGER", "#Load",
            "Yard.#Mine (0..1000)"),
    Changed("16.1.2", "#Beam ::= #CONCATENATION { a [#TAG(3)] #Bar, b #Row OPTIONAL-ENCODING #OPTIONAL } #Bar ::= #INT (0..5) "
            "#Row ::= #REPETITION { #BITS (SIZE (3)) } (SIZE (1..4))", "#Beam",
            "#CONCATENATION { a [#TAG(3)] Yard.#Bar, b Yard.#Row OPTIONAL-ENCODING #OPTIONAL }"),
    Changed("C.2", "#Beam {< #X >} ::= #SEQUENCE { x #X, y #REPETITION { #X } } #Bar ::= #Beam {< #Load >}", "#Bar",
            "Yard.#Beam {< Harbour.#Load >}"),
)  # fmt: skip

#: What a set of a module holds: the object of each class that it lists, or the rule whose object it has.
SETS = (
    ("13.2.3", "A #ENCODINGS ::= { a } COMPLETED BY { b | c } a #INT ::= " + _INT + " b #INT ::= " + _INT
     + " c #BOOL ::= " + _SPACE, {"#INT": "Yard.a", "#BOOL": "Yard.c"}),
    ("13.2.3", "A #ENCODINGS ::= DER COMPLETED BY { b } b #BOOLEAN ::= " + _SPACE,
     {"#BOOLEAN": "DER #BOOLEAN", "#INT": "built-in #INT", "#PAD": None}),
    ("13.2.3", "A #ENCODINGS ::= { b } COMPLETED BY CER b #PAD ::= { ENCODING-SPACE }", {"#PAD": "Yard.b", "#TAG": "CER #TAG"}),
    ("18.1.5", "A #ENCODINGS ::= { a | B } B #ENCODINGS ::= { b } a #INT ::= " + _INT + " b #BOOL ::= " + _SPACE,
     {"#INT": "Yard.a", "#BOOL": "Yard.b"}),
    ("18.1.7", "#Beam ::= #INT A #ENCODINGS ::= { a | b } a #INT ::= " + _INT + " b #Beam ::= " + _INT,
     {"#INT": "Yard.a", "#Beam": "Yard.b"}),
    ("18.2.4", "A #ENCODINGS ::= PER-BASIC-ALIGNED", {
        "#INTEGER": "PER-BASIC-ALIGNED #INTEGER", "#INT": "built-in #INT", "#BOOL": "built-in #BOOL",
        "#NUL": "built-in #NUL", "#CHARS": "built-in #CHARS", "#OCTETS": "built-in #OCTETS", "#BITS": "built-in #BITS",
        "#CONCATENATION": "built-in #CONCATENATION", "#ALTERNATIVES": None, "#REPETITION": None, "#PAD": None,
        "#TAG": "PER-BASIC-ALIGNED #TAG", "#OPTIONAL": "PER-BASIC-ALIGNED #OPTIONAL",
        "#OPEN-TYPE": "PER-BASIC-ALIGNED #OPEN-TYPE", "#EXTERNAL": "PER-BASIC-ALIGNED #EXTERNAL", "#OUTER": None}),
    ("C.4", "A #ENCODINGS ::= B {< DER, a >} B {< #ENCODINGS:X, #INT:y >} #ENCODINGS ::= { y } COMPLETED BY X a #INT ::= "
     + _INT, {"#INT": "Yard.a", "#BOOL": "built-in #BOOL", "#NULL": "DER #NULL"}),
)  # fmt: skip


# --- the transforms: clause 24 ----------------------------------------------------------------------------------------


class Turn(NamedTuple):
    """A list of transforms, `source` being what its first one gets: what it makes of each value of `pairs`, which comes
    back from it, the values that it refuses, and the results that no value gives. A list that never comes back is asked
    for as one that decoders alone use."""

    clause: str
    text: str
    source: str
    pairs: tuple[tuple, ...]
    known: dict = {}
    refused: tuple[tuple[object, str], ...] = ()
    none: tuple = ()
    reversible: bool = True


_BYTES = "{ CHARS-TO-COMPOSITE-CHAR }, { CHAR-TO-BITS AS iso10646 SIZE 8 }, "
#: A number of more digits than Python writes, which a refusal shows by its bits.
_LONG = 1 << 20000

TRANSFORMS = (
    Turn("24.3.6", "{ INT-TO-INT increment:3 }", "integer", ((4, 7), (-5, -2))),
    Turn("24.3.6", "{ INT-TO-INT decrement:3 }", "integer", ((4, 1), (0, -3))),
    Turn("24.3.6", "{ INT-TO-INT multiply:4 }", "integer", ((3, 12), (-3, -12), (0, 0)),
         none=(13, -2, _LONG + 1)),
    Turn("24.3.6", "{ INT-TO-INT negate:value }", "integer", ((5, -5), (0, 0))),
    Turn("24.3.7", "{ INT-TO-INT divide:4 }", "integer", ((8, 2), (-8, -2), (0, 0)),
         refused=((7, "does not come back"), (-1, "does not come back"), (_LONG + 1, "of 20001 bits does not come back"))),
    Turn("24.3.7", "{ INT-TO-INT divide:2 }", "integer", ((-1, 0), (7, 3), (-7, -3)), reversible=False),
    Turn("24.3.8", "{ INT-TO-INT modulo:8 }", "integer", ((13, 5), (-13, -5), (16, 0)), reversible=False),
    Turn("24.3.9", "{ INT-TO-INT subtract:lower-bound }", "integer", ((12, 2), (10, 0)), {"bounds": (10, None)}),
    Turn("24.3.10", "{ INT-TO-INT mapping:{ { source { 1 }, result 5 }, { source { -2 }, result 1 } } }", "integer",
         ((1, 5), (-2, 1)), refused=((3, "in no source of the mapping"), (_LONG, "of 20001 bits is in no source of the mapping")),
         none=(2, _LONG)),
    Turn("24.3.10", "{ INT-TO-INT mapping:{ { source { 1, 4 }, result 5 }, { source { 2 }, result 6 } } }", "integer",
         ((1, 5), (4, 5), (2, 6)), reversible=False),
    Turn("24.4.5", "{ BOOL-TO-BOOL }", "boolean", ((True, False), (False, True))),
    Turn("24.4.5", "{ BOOL-TO-BOOL AS logical:not }", "boolean", ((True, False),)),
    Turn("24.5.5", "{ BOOL-TO-INT AS true-zero }", "boolean", ((True, 0), (False, 1)), none=(2,)),
    Turn("24.5.5", "{ BOOL-TO-INT }", "boolean", ((True, 1), (False, 0)), none=(-1,)),
    Turn("24.6.5", "{ INT-TO-BOOL AS zero-true }", "integer", ((0, True), (5, False)), reversible=False),
    Turn("24.6.5", "{ INT-TO-BOOL }", "integer", ((0, False), (5, True), (-1, True)), reversible=False),
    Turn("24.6.6", "{ INT-TO-BOOL TRUE-IS { 1 | 3..5 } }", "integer", ((1, True), (4, True), (2, False)),
         reversible=False),
    Turn("24.6.7", "{ INT-TO-BOOL FALSE-IS { 2 } }", "integer", ((2, False), (9, True)), reversible=False),
    Turn("24.6.8", "{ INT-TO-BOOL TRUE-IS { 1 } FALSE-IS { 4 } }", "integer", ((1, True), (4, False)),
         refused=((7, "neither true nor false"), (_LONG, "of 20001 bits is neither true nor false"))),
    Turn("24.7.9", "{ INT-TO-CHARS }", "integer", ((42, "42"), (0, "0"), (-7, "-7"), (-(10**4299), "-1" + "0" * 4299)),
         refused=((10**4300, "of 14285 bits has more than 4300 digits"),),
         none=("007", "+7", "-0", "", "4a", " 4", "\N{SUPERSCRIPT TWO}", "\N{ARABIC-INDIC DIGIT TWO}", "1" * 4301)),
    Turn("24.7.9", "{ INT-TO-CHARS PLUS-SIGN TRUE }", "integer", ((42, "+42"), (0, "0"), (-7, "-7")), none=("42",)),
    Turn("24.7.13", "{ INT-TO-CHARS SIZE 4 }", "integer", ((42, "0042"), (-7, "00-7"), (0, "0000"), (1234, "1234")),
         refused=((12345, "does not fit into 4 characters"), (10**4299, "'100000")), none=("42", "  42")),
    Turn("24.7.13", "{ INT-TO-CHARS SIZE 4 PADDING spaces }", "integer", ((42, "  42"), (0, "   0")), none=("0042",)),
    Turn("24.7.8", "{ INT-TO-CHARS SIZE fixed-to-max }", "integer", ((7, "0007"), (-5, "00-5")), {"bounds": (-100, 9)}),
    Turn("24.8.11", "{ INT-TO-BITS }", "integer",
         ((0, "0"), (1, "01"), (5, "0101"), (-1, "1"), (-4, "100"), (-5, "1011")), none=("00", "0001", "11", "1100", "")),
    Turn("24.8.12", "{ INT-TO-BITS AS positive-int }", "integer", ((0, "0"), (5, "101")),
         refused=((-1, "is negative"), (-_LONG, "of 20001 bits is negative")), none=("0101", "")),
    Turn("24.8.17", "{ INT-TO-BITS SIZE 8 }", "integer", ((5, "00000101"), (-5, "11111011"), (-128, "10000000")),
         refused=((128, "does not fit into 8 bits"), (_LONG, "of 20001 bits does not fit into 8 bits")), none=("0101",)),
    Turn("24.8.14", "{ INT-TO-BITS AS positive-int SIZE 2 MULTIPLE OF nibble }", "integer", ((5, "00000101"),),
         refused=((256, "does not fit into 8 bits"),)),
    Turn("24.8.15", "{ INT-TO-BITS AS positive-int SIZE fixed-to-max MULTIPLE OF nibble }", "integer",
         ((3, "000000000011"),), {"bounds": (0, 1000), "mapping": True}),
    Turn("24.8.15", "{ INT-TO-BITS SIZE fixed-to-max }", "integer", ((3, "0011"), (-8, "1000")),
         {"bounds": (-8, 3), "mapping": True}),
    Turn("24.9.5", "{ BITS-TO-INT }", "bitstring", (("101", -3), ("0101", 5)), refused=(("", "no bits are no number"),),
         reversible=False),
    Turn("24.9.5", "{ BITS-TO-INT AS positive-int }", "bitstring", (("101", 5), ("0101", 5)), reversible=False),
    Turn("24.10.11", "{ CHAR-TO-BITS AS iso10646 }", "character", (("A", "1000001"), ("\0", "0"))),
    Turn("24.10.11", "{ CHAR-TO-BITS AS iso10646 SIZE fixed-to-max }", "character", (("A", "000000001000001"),),
         refused=(("\u8000", "not among the characters"),)),
    Turn("24.10.11", "{ CHAR-TO-BITS AS iso10646 SIZE fixed-to-max }", "character", (("A", "1000001"),),
         {"alphabet": "ABC"}, none=("1111111",)),
    Turn("24.10.12", "{ CHAR-TO-BITS SIZE fixed-to-max }", "character", (("A", "00"), ("C", "10")), {"alphabet": "CAB"},
         refused=(("D", "is not in the list"),), none=("11",)),
    Turn("24.10.12", "{ CHAR-TO-BITS SIZE fixed-to-max MULTIPLE OF nibble }", "character", (("B", "0001"),),
         {"alphabet": "ABC"}),
    Turn("24.10.10", "{ CHAR-TO-BITS AS mapped CHAR-LIST { \"x\", \"y\" } BITS-LIST { '0'B, '10'B } }", "character",
         (("x", "0"), ("y", "10")), refused=(("z", "is not in the list"),), none=("11",)),
    Turn("24.11.5", "{ INT-TO-BITS SIZE 8 }, { BITS-TO-CHAR }", "integer", ((65, "A"),)),
    Turn("24.11.5", "{ BITS-TO-CHAR AS iso10646 }", "bitstring", (("1000001", "A"),),
         refused=(("1" * 16, "no number of a character"), ("01000001", "does not come back"))),
    Turn("24.11.6", "{ BITS-TO-CHAR AS mapped BITS-LIST { '0'B, '1'B } CHAR-LIST { \"n\", \"y\" } }", "bitstring",
         (("0", "n"), ("1", "y")), refused=(("00", "is not in the list"),)),
    Turn("24.12.8", "{ BIT-TO-BITS ZERO-PATTERN bits:'01'B ONE-PATTERN bits:'10'B }", "bit", (("0", "01"), ("1", "10")),
         none=("11",)),
    Turn("24.12.6", "{ BIT-TO-BITS ZERO-PATTERN different:any ONE-PATTERN bits:'110'B }", "bit", (("0", "001"), ("1", "110"))),
    Turn("24.12.6", "{ BIT-TO-BITS ZERO-PATTERN bits:'110'B ONE-PATTERN different:any }", "bit",
         (("0", "110"), ("1", "001"))),
    Turn("24.13.8", "{ BITS-TO-BITS SOURCE-LIST { '0'B, '1'B, '00'B } RESULT-LIST { '1'B, '01'B, '00'B } }", "bitstring",
         (("0", "1"), ("1", "01"), ("00", "00")), refused=(("11", "is not in the list"),)),
    Turn("24.10.6", "{ CHARS-TO-COMPOSITE-CHAR }, { CHAR-TO-BITS AS mapped CHAR-LIST { \"x\", \"y\" } BITS-LIST { '01'B, '10'B } }, "
         "{ COMPOSITE-BITS-TO-BITS }", "characterstring", (("xyx", "011001"), ("", "")), none=("0111", "011")),
    Turn("24.18", "{ INT-TO-BITS SIZE 8 }, { BITS-TO-COMPOSITE-BITS UNIT nibble }, { COMPOSITE-BITS-TO-BITS }, { BITS-TO-CHAR }", "integer",
         ((65, "A"),)),
    Turn("24.14 to 24.18", _BYTES + "{ COMPOSITE-BITS-TO-BITS }", "characterstring",
         (("AB", "0100000101000010"), ("", "")), none=("0100000",)),
    Turn("24.19", _BYTES + "{ COMPOSITE-BITS-TO-OCTETS }", "characterstring", (("AB", b"AB"), ("", b""))),
    Turn("24.17", "{ OCTETS-TO-COMPOSITE-BITS }, { BITS-TO-CHAR }, { COMPOSITE-CHAR-TO-CHARS }", "octetstring",
         ((b"AB", "AB"), (b"", ""))),
    Turn("24.15.6", "{ BITS-TO-COMPOSITE-BITS UNIT nibble }, { COMPOSITE-BITS-TO-BITS }", "bitstring",
         (("01011010", "01011010"),), refused=(("010110", "no multiple of 4"),)),
    Turn("24.2.5", "{ BITS-TO-COMPOSITE-BITS UNIT nibble }, { BITS-TO-INT AS positive-int }, { INT-TO-INT increment:1 }, "
         "{ INT-TO-BITS AS positive-int SIZE 8 }, { COMPOSITE-BITS-TO-OCTETS }", "bitstring", (("01011111", b"\x06\x10"),),
         reversible=False),
    Turn("24.2.4.1", "{ BOOL-TO-INT }, { INT-TO-INT increment:1 }, { INT-TO-CHARS }", "boolean",
         ((True, "2"), (False, "1")), none=("3",)),
)  # fmt: skip

#: Lists of transforms that no source of the kind may have, each with what the refusal says.
NO_TURNS = (
    ("24.3.9", "{ INT-TO-INT subtract:lower-bound }", "integer", {}, "with a lower bound"),
    ("24.3.9", "{ INT-TO-INT increment:1 }, { INT-TO-INT subtract:lower-bound }", "integer", {"bounds": (0, 1)},
     "is the first transform"),
    ("24.3.11", "{ INT-TO-INT modulo:2 }", "integer", {}, "is not reversible"),
    ("24.3.11", "{ INT-TO-INT mapping:{ { source { 1, 2 }, result 5 } } }", "integer", {}, "is not reversible"),
    ("24.3.11", "{ INT-TO-INT mapping:{ { source { 1 }, result 5 }, { source { 2 }, result 5 } } }", "integer", {},
     "is not reversible"),
    ("24.6.9", "{ INT-TO-BOOL TRUE-IS { 1 } }", "integer", {}, "is not reversible"),
    ("24.6.9", "{ INT-TO-BOOL TRUE-IS { 1..2 } FALSE-IS { 0 } }", "integer", {}, "is not reversible"),
    ("24.6.9", "{ INT-TO-BOOL TRUE-IS { 1 | 3 } FALSE-IS { 0 } }", "integer", {}, "is not reversible"),
    ("24.7.8", "{ INT-TO-CHARS SIZE fixed-to-max }", "integer", {"bounds": (0, None)}, "fixed-to-max"),
    ("24.7.8", "{ INT-TO-CHARS SIZE fixed-to-max }", "integer", {"bounds": (None, 9)}, "fixed-to-max"),
    ("24.7.8", "{ INT-TO-INT increment:1 }, { INT-TO-CHARS SIZE fixed-to-max }", "integer", {"bounds": (0, 9)},
     "fixed-to-max"),
    ("24.8.8", "{ INT-TO-BITS SIZE fixed-to-max }", "integer", {"bounds": (0, 9)}, "fixed-to-max"),
    ("24.8.8", "{ INT-TO-INT increment:1 }, { INT-TO-BITS SIZE fixed-to-max }", "integer", {"bounds": (0, 9), "mapping": True},
     "fixed-to-max"),
    ("24.9.6", "{ BITS-TO-INT }", "bitstring", {}, "is not reversible"),
    ("24.10.6", "{ CHARS-TO-COMPOSITE-CHAR }, { CHAR-TO-BITS AS mapped CHAR-LIST { \"x\", \"y\" } "
     "BITS-LIST { '0'B, '10'B } }", "characterstring", {}, "has bitstrings of one size"),
    ("24.8.7", "{ CHARS-TO-COMPOSITE-CHAR }, { CHAR-TO-BITS AS iso10646 }", "characterstring", {}, "needs a SIZE"),
    ("24.8.7", "{ BITS-TO-COMPOSITE-BITS UNIT 8 }, { BITS-TO-INT }, { INT-TO-BITS }", "bitstring", {"reversible": False},
     "needs a SIZE"),
    ("24.8.7", "{ BITS-TO-COMPOSITE-BITS UNIT 8 }, { BITS-TO-INT }, { INT-TO-BITS SIZE fixed-to-max }", "bitstring",
     {"reversible": False}, "needs a SIZE"),
    ("24.9.6", "{ BITS-TO-COMPOSITE-BITS UNIT 8 }, { BITS-TO-INT }, { INT-TO-INT divide:2 }", "bitstring", {}, "BITS-TO-INT is not reversible"),
    ("24.10.10.5", "{ CHAR-TO-BITS AS mapped CHAR-LIST { \"x\", \"y\" } BITS-LIST { '0'B, '0'B } }", "character", {},
     "is not reversible"),
    ("24.10.12", "{ CHAR-TO-BITS }", "character", {}, "needs an effective permitted alphabet"),
    ("24.10.12", "{ CHAR-TO-BITS AS iso10646 SIZE 8 }, { BITS-TO-CHAR }, { CHAR-TO-BITS AS compact }", "character", {"alphabet": "ABC"},
     "needs an effective permitted alphabet"),
    ("24.12.4", "{ BITS-TO-COMPOSITE-BITS UNIT 4 }, { BIT-TO-BITS ZERO-PATTERN bits:'0'B ONE-PATTERN bits:'1'B }", "bitstring", {},
     "BIT-TO-BITS does not take a composite of bitstrings"),
    ("24.12.4", "{ INT-TO-BITS SIZE 1 }, { BIT-TO-BITS ZERO-PATTERN bits:'0'B ONE-PATTERN bits:'1'B }", "integer", {},
     "BIT-TO-BITS does not take a bitstring"),
    ("24.12.5", "{ BITS-TO-COMPOSITE-BITS UNIT 1 }, { BIT-TO-BITS ZERO-PATTERN bits:'0'B ONE-PATTERN bits:'10'B }",
     "bitstring", {}, "patterns of one size"),
    ("24.13.9", "{ BITS-TO-COMPOSITE-BITS UNIT 1 }, { BITS-TO-BITS SOURCE-LIST { '0'B, '1'B } RESULT-LIST { '0'B, '10'B } }",
     "bitstring", {}, "results of one size"),
    ("24.13.11", "{ BITS-TO-BITS SOURCE-LIST { '0'B, '1'B } RESULT-LIST { '0'B, '0'B } }", "bitstring", {},
     "is not reversible"),
    ("24.19.1", "{ BITS-TO-COMPOSITE-BITS UNIT 4 }, { COMPOSITE-BITS-TO-OCTETS }", "bitstring", {}, "elements of eight bits"),
    ("24.2.4.1", "{ INT-TO-BITS }, { BOOL-TO-BOOL }", "integer", {}, "BOOL-TO-BOOL does not take a bitstring"),
    ("24.2.4.1", "{ COMPOSITE-BITS-TO-BITS }", "bitstring", {}, "does not take a bitstring"),
    ("24.2.4.1", "{ CHARS-TO-COMPOSITE-CHAR }, { COMPOSITE-BITS-TO-BITS }", "characterstring", {}, "does not take a composite of characters"),
    ("24.18", "{ CHARS-TO-COMPOSITE-CHAR }, { CHAR-TO-BITS AS mapped CHAR-LIST { \"x\" } BITS-LIST { ''B } }, { COMPOSITE-BITS-TO-BITS }",
     "characterstring", {}, "does not tell how many elements of no bits there are"),
    ("24.2.4.1", "{ CHARS-TO-COMPOSITE-CHAR }, { CHARS-TO-COMPOSITE-CHAR }", "characterstring", {},
     "does not take a composite of characters"),
)  # fmt: skip
