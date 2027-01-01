"""IF-13: CSN.1, the Concrete Syntax Notation One of 3GPP TS 24.007 Annex B, as a bit-layout front end.

* `notation` -- the reader: CSN.1 text to definitions, with the rules TS 24.007 Annex B states and
  the constructions TS 44.060's descriptions use beside them;
* `codec` -- the reference decoder and encoder: a definition's bit strings to labelled values and
  back, padding relative to the GSM pattern, and the received and sent sets kept apart.

CSN.1 is its own notation: nothing here is an ASN.1 encoding, and no equivalence to ECN is claimed.
The interface roadmap's IF-13 row is the plan this follows.
"""
