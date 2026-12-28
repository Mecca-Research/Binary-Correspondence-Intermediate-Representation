"""X.692 (02/2021) rule by rule: what the notation is, what a specification may say, and the bits where a rule fixes
them.

Every module, name and value here is our own. A row begins with the clause that decides it, and what stands last is
either None, for what is taken, or a part of what the refusal says.

`NOTATION` is what the reader decides that knows nothing of what the names stand for: a row's text is the body of an
encoding definition module, or a whole module where it says so itself.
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
