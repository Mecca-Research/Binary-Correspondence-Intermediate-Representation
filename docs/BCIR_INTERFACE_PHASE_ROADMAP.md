# BCIR interface phase: the ASN.1 compiler backend, peer notations and formats, cryptographic standards and networking

> **Status: IF-1 to IF-7 landed (2026-12-04 to 2026-12-12); IF-12 (ABNF-0 to ABNF-9), IF-14
> (XDR), IF-15 (CBOR, CDDL), IF-16 (Protocol Buffers), IF-17 (XML 1.0) and IF-18 (MessagePack, SDXF)
> landed (2026-12-12 to 2026-12-19), and IF-11 (the contract registry and the native BCIR
> JSON frontend); IF-13 (CSN.1, a bit-layout front end over TS 44.060 and TS 24.008, 2026-12-20)
> completes Stage D. Stage E has begun: IF-19 (the provider
> contract, its policy and the vector and constant-time gates), IF-20 (X.509 and PKIX path
> validation), IF-21 (CMS and the PKCS formats), IF-22 (S/MIME 4.0) and IF-23 (TLS 1.3, sans-I/O,
> research-grade) landed 2026-12-19: Stage E is complete. Stage F's IF-24 (packet and name
> codecs) and IF-25 (hosted transports and HTTP/1.1) landed 2026-12-19: Stage F is complete. The
> comparator harness and its measurements (IF-8 to IF-10) have landed, asn1scc included. The audit of
> the ASN.1 rails against the ITU-T Recommendations themselves has gone through all of them: X.680 to X.683, X.690
> with its Erratum 1, X.691, X.693 (clauses 8 to 10), X.695 to X.697 (02/2021) and X.660, and X.692 has a codec
> made of its text, with generated C that encodes and decodes by its plan (2027-01-01).** BCIR-GEN's
> first milestone, Stage G's GEN-0 to GEN-5, landed beside them (2026-12-05). IF-12 (ABNF) is expanded below into ten
> slices with GSER as its ASN.1 bridge (Stage D's IF-12 row and §3.1). By the owner's direction this phase
> runs **first**, before the foundation phase ([`BCIR_MASTER_ROADMAP.md`](BCIR_MASTER_ROADMAP.md)
> §3.1) for consumers that require a new codec or transport.
> **The open points of 2026-12-29, and what became of each.** RFC 5280, and the RFCs that update or replace what
> `bcir/pkix`, `bcir/cms` and `bcir/smime` cite, were read against the code.
>
> - *Certificates, CMS, mail and HTTP.* Repaired on 2026-12-31 (the development history has each point). Declared and not
>   built: indirect and delta CRLs, header protection (RFC 9788), U-labels in a name.
> - *TLS 1.3.* Five independent readings of the engine that RFC 9846 rewrote found 27 points, repaired on 2027-01-01
>   (the development history has them). A sixth pass by another method followed on the same day: each sentence of
>   sections 4 to 9 and appendices C to E with a word of BCP 14 was traced to its line and to its test. Two were not
>   held and are repaired (an alert in the clear was read under a read key; the server's groups were the caller's
>   before the handshake was complete), and what was held without a test has one (`test_tls_traced`). The result is
>   [`security/TLS13_REVIEW_PACKET.md`](security/TLS13_REVIEW_PACKET.md), a packet for a reviewer from outside. The
>   engine stays research-grade: it has had no review from outside, and nothing done here is one.
> - *Fault tables.* Settled on 2027-01-01. Each of the ten rows of the Python tables that no test caught has a witness, or
>   went out with a guard that held nothing. The tables of the C were swept whole after that: three more rows got a witness
>   or the test that catches them, and every row is caught.
> - *ECN in C.* Landed on 2027-01-01: `cgen_ecn_codec.py` writes the plan of a specification as tables, and
>   `runtime/c/bcir_ecn_codec.c` encodes and decodes by them. The four sets of PER have tables: the ALIGNED variant,
>   and CANONICAL-PER with the order of a SET OF and no DEFAULT that is written. BER, DER and CER are refused by name,
>   and so are contents by the rules after `ENCODED BY`. R25 and the frame header stand on X.692's codec since the
>   follow-up of 2027-01-01. The law's oracle twin is `ecn_defined.py` with `ecn_spec.py` and `ecn_plan.py`: the
>   enumerations have the codec's words in its order, and each rule has the fixture that trips it and a text that the
>   codec refuses for the same reason (`test_asn1_ecn_law_parity`). `BCIR-FrameHeader.ecn` is X.692's notation, written
>   and read by `ecn_plan.frame_header_codec`, every value of it as the layout gives it by hand (`test_asn1_ecn_frame`),
>   and by the codec's compiled tables in C (`test_cgen_ecn_frame`).
>   The five points where the codec and the rail before it read X.692 otherwise are settled against the text.
>   `test-range` compares the upper bound less the lower one (E.12, the only word that X.692 has for a range).
>   Nothing else is set beside `REPLACE STRUCTURE`; beside a replacement of
>   components a structure keeps its own groups (23.1.2.2 and its kin in each category), and the law no longer refuses
>   that. One object of a class is of a set (9.5.2, 18.1.7), which one `bcir.ecn.module` is. A value dummy has the
>   type of a class's field for its governor (C.1 a, 17.2.4): C.1's production has a type alone as well, no rule gives
>   it a use, and the codec, which read `INTEGER` there, refuses it now as the law does. A reversal may be over the
>   repetitions of a repetition space, and not by halves (22.12.2.2, 22.12.2.3), which the law can now say.
>   The rail before the codec, which wrote only, is retired (2027-01-02, the owner's decision): its modules, its
>   generated C with the runtime under it, its tests and its section of the C gate are out of the tree. For every
>   value of the frame header it gave the octets that the codec gives. Four forms of its text of the header are not
>   X.692's, and the codec refuses each (`test_asn1_ecn_frame`), which also holds the gate by which such encodings
>   were taken up: no rule of the standards writes the header.
>   The C codec tells ahead how much scratch memory is enough: the generator counts it into the tables, and
>   `bcir_ecn_decode_scratch` and `bcir_ecn_encode_scratch` add it up for a message or a value of a size
>   (2027-01-01). A caller that lets a message have fewer elements without bits than the 2^20 of every message
>   says so, and is told what is enough for those messages (`bcir_ecn_decode_within`,
>   `bcir_ecn_decode_scratch_within`, the oracle's `ecn_codec.Bounds`; 2027-01-02).
>
> **Where each rule fits (2027-01-01).** [`research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md`](research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md)
> places each encoding rule on the boundaries of BCIR's own system, by what a boundary requires and then by octets: ECN
> where the octets are given from outside, COER on fixed records and control records, UPER on numbers in bulk that are
> stored or sent, DER on what is signed, canonical JER on what a person writes. `bcir/asn1/views.py` reads a field where it
> lies, for the shapes that have fixed places.
>
> **2026-12-20 clarification.** The [offline sequence](BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#database-delivery-tracker)
> runs concurrently. #838 owns interface implementation. Recheck merged
> capability gates before enabling BCIR-JSON or web ingestion.
>
> It sequences and sizes work that is partly owned elsewhere:
> - ASN.1 itself: [`BCIR_ASN1_BUILDOUT_ROADMAP.md`](BCIR_ASN1_BUILDOUT_ROADMAP.md), measured
>   against other compilers in [`BCIR_ASN1_COMPILER_COMPARISON.md`](BCIR_ASN1_COMPILER_COMPARISON.md).
> - JER: [`BCIR_ASN1_JSON_ROADMAP.md`](BCIR_ASN1_JSON_ROADMAP.md).
> - Peer notations, foreign formats and cryptographic syntax: the UDSI milestones of
>   [`BCIR_UNIVERSAL_INTERFACE_ROADMAP.md`](BCIR_UNIVERSAL_INTERFACE_ROADMAP.md).
> - Network devices: [`kernel/BCIR_DRIVER_KERNEL_ROADMAP.md`](kernel/BCIR_DRIVER_KERNEL_ROADMAP.md).
> - The grammar compiler, BCIR-GEN: [`languages/BCIR_GENERATOR_ROADMAP.md`](languages/BCIR_GENERATOR_ROADMAP.md).
>
> This document owns what none of them owns: the phase's order and exit, the qualification
> needed before claiming that ASN.1 beats other encodings, the investigation of a minimal
> compiled JSON format, the cryptographic standards beyond syntax (PKIX, CMS, PKCS, S/MIME,
> TLS) and the networking protocols. It changes no law, no frozen ABI and no landed slice.

## 1. The answer in brief

**What is strong.** Every ASN.1 encoding-rule family is built, with its canonical variant out and
its permissive variant in:
- BER/DER;
- aligned and unaligned PER;
- OER and canonical OER;
- XER and CXER;
- JER, with a scalar C twin and a SIMD structural index.

X.681–X.683 are built, and so is X.692 ECN in all three parts, which none of asn1c, asn1scc and
FFASN1 has. Laws R24/R25 put the schema and ECN on the law rail, and K_BCIR selects among
encodings under a certificate.

**What was missing when the phase began, against the list the owner named, and what was built for it:**

| Gap | What was built | Slices |
|---|---|---|
| **The compiler backend.** | `bcir.asn1.cgen` compiles a module to straight-line C for canonical OER and both variants of PER, with the basic rules of PER on request, and `cgen_der.py` for X.690, DER out and BER in. It has every type of X.680 but `TIME`, with DEFAULTs, extension additions, `SET` and `SET OF`, and fragments of any length. `cgen_ecn_codec.py` does it for encodings that ECN defines, as tables for a codec that writes and reads. Each generated codec is held to the oracle over the values that IF-3 draws, for every type of the corpus that compiles. A selection certificate can name the codec that realizes it. | IF-4 to IF-6 |
| **The front end.** | Since IF-2, no X.680 or X.681 construct the corpus uses is refused. The grammar corpus (`bcir/frontends/asn1/testdata/corpus/`) holds the IETF's PKIX, CMS, S/MIME, PKCS, OCSP, CRMF, CMP, SNMP, LDAP, Kerberos and TSP modules, and pins 3GPP's radio, core network and Lawful Interception protocols. Its census (`CENSUS.json`, `tools/asn1/corpus.py --report`) names what still stops a module: X.208's withdrawn `MACRO` notation and unnamed components, defects in the documents' own text, and the ITU-T and ETSI modules no source of the corpus carries. Beside it are values drawn from a schema, a corpus of security regressions, a bit-layout report, a CLI and a checksum extension. | IF-1 to IF-3, IF-7 |
| **CSN.1 and ABNF.** | ABNF as IF-12 (`bcir/frontends/abnf/`), CSN.1 as IF-13 (`bcir/frontends/csn1/`). BCIR-GEN, the grammar compiler that IF-12 reads its grammars into, has its first milestone (Stage G): streaming, budgeted C scanners and LR push parsers from one canonical grammar, with Python/C parity. | IF-12, IF-13 |
| **SDXF, XDR, XML, Protocol Buffers and peers.** | XDR, CBOR with CDDL, Protocol Buffers, XML 1.0 and MessagePack with SDXF, in `bcir/formats/`, and the contract registry with the native BCIR JSON frontend in `bcir/contract/`. XER remains XML as an ASN.1 encoding; `xml10.py` is the general bounded reader and writer beside it. | IF-11, IF-14 to IF-18 |
| **The "smaller than binary" result.** | The ITS study ([`research/BCIR_ITS_ASN1_BINARY_STUDY.md`](research/BCIR_ITS_ASN1_BINARY_STUDY.md)) had found canonical OER on a tuned schema smaller and faster than BCIR's own reconstruction of a binary format, on one family of envelopes. The October assessment ([`research/BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md`](research/BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md) §2) said why that shows nothing in general. A harness now runs BCIR beside independent codecs on both host classes, and IF-9's records under `docs/research/` say what holds, workload by workload. | §4; IF-8, IF-9 |
| **A minimal compiled JSON format.** | Every hypothesis was measured and decided. A canonical identity for JSON values is a GO; a schemaless compiled format, a schema-bound one and inferred constraints are a STOP. | §5; IF-10 |
| **Cryptographic standards.** | A provider contract with its policy and its vector and constant-time gates; X.509 with path validation, CMS and the PKCS formats, S/MIME 4.0, and TLS 1.3 as a research-grade engine without I/O. Beside BCIR's own SHA-256, HMAC-SHA256 and Ed25519, every primitive is that of a library which a provider wraps. | IF-19 to IF-23 |
| **Networking.** | Packet and name codecs as ECN modules, HTTP/1.1 on IF-12's grammar, and transports over sockets, TLS and io_uring on a hosted system. virtio-net stays with the driver order (§6). | IF-24, IF-25; virtio-net in driver row 3 |

**The phase's exit is twenty-five slices (§3), in six stages:**
- A: the ASN.1 compiler, front to back;
- B: the qualification that decides what may be claimed;
- C: the JSON investigation;
- D: notations and formats;
- E: cryptographic standards;
- F: networking over hosted transports.

Beside them, Stage G holds the grammar compiler's foundation, GEN-0 to GEN-5, which the owner
placed in this phase. It is owned by its own roadmap and has landed. It adds no IF slice and
changes none.

Native networking (virtio-net and a native stack) needs DMA and the virtqueue proof, so it joins
the driver order rather than this phase (§6).

## 2. Why this order, and how it meets Unicode

**No IF slice needs the database or the laboratory.** UC-1 through UC-8b
landed in #846 with native parity work in #850. Each consumer keeps its
ASCII limits until it qualifies the relevant Unicode operations.

| Slice | What it needs | Before protocol qualification | Inputs to qualify |
|---|---|---|---|
| IF-20 PKIX names | RFC 5280 §7.1 compares internationalized names after RFC 4518 string preparation: NFKC, case folding and prohibited characters | Until 2026-12-31 non-ASCII directory strings compared by exact octets only. Since then they are prepared: RFC 4518 is defined over Unicode 3.2 by RFC 3454's tables, so its inputs are those fixed tables (`stringprep`, `unicodedata.ucd_3_2_0`: the same on every host), and a code point that they do not know makes a value match its own text alone | RFC 3454's tables. UC-4's normalization is Unicode 17.0's, which RFC 4518 is not defined over |
| IF-20, IF-24, IF-25 domain names | IDNA2008 (RFC 5891) and UTS #46 | A-labels (`xn--…`) pass as ASCII; U-labels are refused | UC-6's UTS #46 and Punycode |
| IF-17 XML names | XML 1.0 (Fifth Edition) §2.3 defines `NameStartChar` and `NameChar` by explicit code-point ranges | Needs no Unicode database: the ranges are the specification's own | — |
| IF-12, IF-22 headers | RFC 6532 UTF-8 headers in MIME | UTF-8 validation by the one UTF-8 rail; no normalization | — |

One consequence for the Unicode roadmap: UC-6's UTS #46 and Punycode algorithm is needed by
IR-side protocol code. It therefore lives IR-side beside UC-4's UAX #15 implementation, for the
same reason UC-4's does. Only its catalog columns stay corpus-side. The Unicode roadmap's UC-6
carries this note.

## 3. The slices

Each is one PR, with the slice id in the title and RED before GREEN. Each new check gets a fault
entry, and each PR body records the exact gate output. Where a row names a UDSI milestone, that
roadmap's design rules and SI tests apply unchanged.

### Stage A — the ASN.1 compiler, front to back

| Slice | What | Gate |
|---|---|---|
| **IF-1** | **The real-world grammar corpus.** *Landed 2026-12-04.* Public protocol modules become front-end conformance input:<br>• the IETF's 2002/2008-syntax PKIX and CMS modules (RFC 5911, RFC 5912, RFC 6268);<br>• the PKCS modules (RFC 2985, 2986, 7292, 8017, 8018, 5958);<br>• LDAP (RFC 4511); SNMP (RFC 1155, 1157, 2578, 3412, 3416); Kerberos (RFC 4120); OCSP and TSP (RFC 6960, 3161); the 1988 PKIX, CMS, attribute-certificate, CRMF and CMP modules (RFC 5280, 5652, 3281, 3370, 4211, 4210);<br>• 3GPP's protocols, out of the specifications' own archives (**IF-1S** below): RRC, S1AP, NGAP and their kin, LPP, RANAP, RNSAP, NBAP, MAP, CAP and Lawful Interception;<br>• asn1c's own compiler tests as an exam: read in the checkout that IF-8 builds asn1c from, and each verdict that is not asn1c's beside the clause that decides it (`exam.py`, `EXAM.json`, `tools/asn1/corpus.py --exam DIR`);<br>• still to fetch, each with what stands in its way (`MANIFEST.json`'s `pending`): ITU-T's modules (X.500's, which PKCS #9, #10 and #12 import, and X.880's, Q.773's and Q.775's, which MAP and CAP do), ETSI's of the intelligent network and of Lawful Interception, which CAP and TS 33.108 import, ETSI ITS (CAM, DENM, ITS-Container), and asn1scc's test grammars. The ITU-T's are what is deferred of **IF-1S**. IEEE 1609.2 is out of scope, at the owner's direction.<br>Each source is reviewed for its license first. RFCs carrying the IETF Trust's Code Component license (TLP 4.e) are vendored with that license text in every file. An older RFC, whose extracted modules' redistribution is unclear, and a 3GPP specification, whose reproduction 3GPP reserves, are fetched at check time by pinned URL, length and SHA-256 (`tools/asn1/corpus.py --sources DIR --fetch --check`), the way UC-1 fetches the UCD. | Every module either compiles to a stable type-inventory digest or is refused naming the construct. The refusal census is recorded and becomes IF-2's list. *RED:* an unpinned or digest-mismatched module is refused. Held by `bcir/tests/test_asn1_corpus.py` and `tools/testing/faults/asn1-corpus.json`. |
| **IF-2** | **Close the front-end refusals.** *Landed 2026-12-04.* `COMPONENTS OF` (X.680 25.4: the referenced type's extension root, automatic tagging decided on the list as written), selection types (X.680 30) and `WITH SUCCESSORS`/`WITH DESCENDANTS`, plus every construct IF-1's census found in more than one module:<br>• X.681's useful classes `TYPE-IDENTIFIER` and `ABSTRACT-SYNTAX`, class aliases, and `INSTANCE OF` (Annex C);<br>• every X.681 FieldSpec kind (object, object set and value set fields) and DefinedSyntax's nested optional groups;<br>• SEQUENCE, SET and CHOICE value notation, open-type values (`Type : value`) and values from objects (`obj.&field`), with BIT STRING named-bit values, an INTEGER's named numbers in its constraint and an object identifier component that names a value;<br>• `IMPORTS … FROM Module definedValue`, an import resolved by its object identifier, re-exports, and modules that import one another;<br>• the 1988 PKIX modules' restatements of universal types, read only as X.680 states them.<br>X.208's `MACRO` notation and unnamed components, withdrawn from X.680, stay refused by name, and so do the RFCs' own source defects. Every construct lowers to schema-IR forms R24 and the parity gates already hold. | Every IF-1 module that failed only on these now compiles: 45 of the 62. Each construct's expansion equals the hand-expanded module, in its AST, its type inventory and its DER octets (`bcir/tests/test_asn1_if2.py`, `tools/testing/faults/asn1-if2.json`). *RED:* inline `COMPONENTS OF` without its extension-marker rules. |
| **IF-3** | **Schema-driven random values.** *Landed 2026-12-11.* `bcir.asn1.generate.random_value(type, seed)` produces only values the schema admits -- boundary-biased, bounded by a `Budget`, deterministic, open types generated as the type their table's row selects -- and `bcir.asn1.admit.violations` is the constraint checker it is held to, an independent reading of X.680-X.683 that checks THIS version's value set (an extensible constraint's root and additions, never the relay's everything). Over every compiled IF-1 type the values feed an encode → decode → compare differential on nine oracle rules (DER, aligned and unaligned PER, canonical and basic OER, XER and JER), the plan rail and its C twin, and the codecs cgen compiles; they seed the X.690 libFuzzer target (`tools/asn1/seeds.py`). What it found, each fixed with its own witness: the typed BER/DER rail refused every time value and accepted a trailing newline as DER; the front end dropped `Module.Set` and `obj.&field` set elements and an imported class's DefinedSyntax sets (lowered as empty, inextensible tables) and left an open type behind CONTAINING unbound -- fixed on both rails, its C++ twin (PORT-9) included, and the census inventory now writes the contents constraint it could not see; PER, XER and JER decoded an OBJECT IDENTIFIER as a tuple; DER, PER and OER refused a decoder's `.resolved` enrichment and compared a DEFAULT with it present (non-canonical DER); JER wrote TeletexString in UTF-8 and lost the siblings at CONTAINING; the plan rail wrote negative powers of two one octet long and a CONTAINING octet string's JER as hex (plan version 7 now refuses it); the C twin wrapped an OID's first subidentifier at 32 bits and refused COER's unsigned top bit; cgen generated uncompilable C for every primitive root. | Every generated value is admitted by the constraint checker; every rule round-trips it on every rail, or refuses a construct its census names (`bcir/tests/test_asn1_random_values.py`: `ORACLE_CENSUS`, `PLAN_CENSUS`, `C_TWIN_CENSUS`, each held in both directions; cgen refuses no type of the corpus). *RED:* a generator that ignores a size constraint is caught by the checker (`tools/testing/faults/if3.json`, with `if3-c.json` for the C twin). |
| **IF-4** | **The backend's constructs.** *IF-4a (the oracle's half), IF-4b (cgen's OBJECT IDENTIFIER, RELATIVE-OID and open types) IF-4c (cgen's SET and SET OF), IF-4d (cgen's DEFAULT), IF-4e (cgen's restricted strings, times and BIT STRING), IF-4f (cgen's primitive roots, extension additions and alternatives, long enumerators and UPER fragmentation) and IF-4g (open types resolved through their table on every rule) landed 2026-12-11; what the audit of the Recommendations found since is in the [history](DEVELOPMENT_HISTORY.md), by its dates. What a later version added to a CHOICE or an ENUMERATED is a value on the oracle, and in C where it is asked for (`cgen.generate(..., later=True)`), since 2026-12-29.* IF-3's census was the work list, and cgen compiles every IF-1 type under every rule it has. Its `REAL` is a C `float` or `double` where the constraint fits an IEEE 754 format (X.696 12.2, 12.3), and otherwise the octets of X.690 8.5 in 11.3's one spelling, held to the constraint. What it does not build it refuses by name when the C is generated: a `TIME` of X.680 38; an INTEGER whose bounds need more than 64 bits, unless `wide` is asked for, and one whose extensible root has a bound outside them; a DEFAULT of a recursive type, and one with an open type that nothing tells the type of, that a component without a key in C tells it of, or that a later version may add to; an open type that is all of an untagged CHOICE, under COER (X.680 29.3); a SEQUENCE or SET of so many OPTIONAL components or additions that PER sends their presence in fragments (X.691 19.3, 19.8); a SIZE of named bits past 2^24; and two names that are one in C. The oracle's own PER and OER rails, which cgen's parity is defined against, carry BIT STRING (X.691 §16, X.696 §13), REAL (§15, §12), RELATIVE-OID and UTCTime and GeneralizedTime (as VisibleString, DER's spelling on the canonical rules) since IF-4a (`bcir/tests/test_asn1_if4.py`, `if4.json`); an untagged CHOICE nested as an alternative has the spelling X.696 (02/2021) §20.1 NOTE 3 gives it, on the oracle, cgen and the write plan. IF-4a also found, on rails that had shipped: the DER rail read a REAL's second spelling; `encode_real` wrote 2^-128's exponent one octet too wide, which DER then refused; `decode_real` raised OverflowError past 2^1024 and rounded below 2^-1074; every PER decoder of an extensible SIZE or INTEGER read the extension bit set over a root value (a second spelling of every root value), and §11.9's range, which forgets a bound at or past 64K, wrote and read counts outside the SIZE (in cgen's generated C too). CANONICAL-PER read a SET OF in any order, where CANONICAL-OER held it to the one it writes; one comparison holds both now (IF-4c). PER held a string to its type's code range, not its effective alphabet, and raised KeyError on an unused renumbered code; the rails disagreed on what VisibleString, BMPString and UniversalString hold; and every codec, the C DER checker among them, took a time's spelling for a time (`991331235959Z`, month 13), where the constraint checker refused it: one alphabet, one repertoire (`values.char_admitted`) and one calendar (`values.time_violation`) hold every rail now (IF-4e). The DER decoder refused the decimal REAL X.690 11.3.2.5 spells (`1.E+1`, what its own decimal encoder writes) and read ones it does not, and the C DER checker held a REAL to no clause-11 rule: one spelling predicate, `values.real_der_violation`, holds the decoder and both checkers. A BIT STRING with a padding bit set was two values: DER and PER cleared it, OER refused it, JER wrote it into its hex and CANONICAL-JER read it back; one predicate, `values.padding_set`, refuses it on every encoder now. OER's encoder wrote 21 as `INTEGER (10..20)` and its decoders read it back, where PER refuses it and cgen's C refused the octets; every OER rail (the oracle, the plan rail and its C twin) holds an INTEGER and a non-extensible ENUMERATED to the constraint that shapes its encoding now (IF-4f). CANONICAL-PER read a set extension bit over an empty addition bitmap, which CANONICAL-OER refused, and read a length fragmented in more fragments than X.691 11.9.3.8.1 takes; both refuse them now (IF-4f). IF-4b carries an OBJECT IDENTIFIER and a RELATIVE-OID in cgen's C as their checked X.690 contents octets, no arc narrowed to a C integer, and an open type as the octets the oracle passes through, under COER and UPER, with a sanitized campaign (ASan and UBSan, libFuzzer on the thorough tier) any construct can reuse. cgen still gains:<br>• `DEFAULT` (*IF-4d*);<br>• extension additions, with the canonical rules for each encoding (*IF-4f*);<br>• `SET` (*IF-4c*);<br>• the restricted character string types, UTF8String validated by the one UTF-8 rail (*IF-4e*);<br>• `BIT STRING` (*IF-4e*), `SET OF` (*IF-4c*), `REAL` and the time types (`UTCTime` and `GeneralizedTime`, *IF-4e*; `DATE`, `TIME-OF-DAY`, `DATE-TIME` and `DURATION`);<br>• open types resolved through table constraints (carried as their octets since IF-4b; *IF-4g*: a `Contained` value every rule resolves through the table and writes with its own rules, PER and OER decoders resolving under theirs, and `as_contained` for a transcoder; cgen's C carries the rule's own octets, which a caller fills with the contained type's generated codec);<br>• unaligned-PER fragmentation (*IF-4f*: OCTET STRING, BIT STRING and open types; *IF-4h*: everything that a length counts). | Octet parity with the oracle over IF-3's values for every construct, and every canonicality refusal the oracle makes; the ASan/UBSan differential and a libFuzzer campaign per new construct. *RED:* a decoder that accepts a non-minimal length. |
| **IF-5** | **The backend's rules.** *IF-5a (cgen's aligned PER) landed 2026-12-12: CANONICAL-PER ALIGNED, held to the oracle over IF-3's values for every compiled corpus type, a sanitized campaign and `if5.json`. IF-5b (DER out, BER in) landed 2026-12-12: `bcir/asn1/cgen_der.py`, cgen's `der` rule over runtime/c's X.690 walker, with a DER-in entry point, held to the oracle over IF-3's values and their BER respellings for every compiled corpus type, a mutation differential, a sanitized campaign and `if5-der.json`. IF-5c (the decode work below) landed 2026-12-12: grouped fixed-width integer runs under UPER, APER and COER, one bounds test for each run of fixed COER and byte-rule fields, and typed sinks (`<rule>_decode_<T>_into`), each only where the schema proves it.* DER out and BER in; aligned PER (the ITS study's next step: octet-aligned key and signature runs); and **ECN-defined encodings**, so an X.692 encoding-definition module compiles to C (*landed 2026-12-05* as the N3 slice, an encoder alone over a runtime of its own, retired 2027-01-02 with the rail that it compiled; *2027-01-01*: `cgen_ecn_codec.py` over `runtime/c/bcir_ecn_codec.c`, which encodes and decodes, from the plan of X.692's codec), which IF-24's packet codecs, being ECN modules, needed ([`research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`](research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md) N3). The October assessment's decode work also lands here:<br>• grouped fixed-width integer decode;<br>• decode into a typed sink;<br>• bounds checks hoisted where schema-derived bounds prove every access safe. | Parity as IF-4. For ECN, the compiled tables answer as the oracle's codec does, writing and reading, over the codec's rows and the frame header (`test_cgen_ecn_codec`, `test_cgen_ecn_frame`). The hoisted checks are refused wherever the proof is missing; truncation, padding and range refusals are unchanged. |
| **IF-6** | **The backend in the artifact path.** *Landed 2026-12-12: `bcir/asn1/realization.py` records a generated codec (source digest; object digest with its toolchain) and `certified.select_certified(realizations=...)` names it in the certificate, which `realization.replay` checks; IF-3's cgen differential compares `bcir_emit.c` with the generated codecs directly; `if6.json`.* A generated codec becomes a candidate K_BCIR's encoding selection (phase H) can choose. Its source and object digests are bound into the selection certificate. The plan interpreters (`bcir_oer.c`, `bcir_per_plan.c`, `bcir_emit.c`) stay the reference it is differentialed against. | For every corpus module and rule, generated and interpreted codecs agree byte for byte. A certificate naming a generated codec replays. |
| **IF-7** | **Tooling:** *IF-7a landed 2026-12-12: `tools/asn1/cli.py` over `bcir/asn1/tool.py` (transcode, validate, layout over twelve rules), the bit-layout report `bcir/asn1/layout.py` (UPER, APER, COER; sound bounds, exact where fixed) carried by a certificate with `select_certified(layout=True)`, every rule pair transcoded over the corpus; `if7.json`. IF-7b landed 2026-12-12: `runtime/c/security-regression/`, the four defects of `7cbfc5cc`, each passing on today's code and failing on its pre-fix code (`tools/c/security_regression.py`). IF-7c landed 2026-12-12: `#BCIR-CHECKSUM` (`bcir/asn1/ecn_bcir.py`), RFC 1071's checksum and CRC-32 over the whole encoding or the octets before the field, refused by the ECN reader unless `extensions={"checksum"}`; held to the IPv4 header's `b861` and CRC-32's check value (on X.692's codec since the first rail was retired: `test_asn1_ecn_checksum`). IF-7 is complete.*<br>• `tools/asn1` with `transcode`, `validate` and `layout`;<br>• the bit-layout report, emitted as part of the selection certificate (asn1scc's interface control document in intent);<br>• the security-regression corpus `runtime/c/security-regression/<case>/`, back-filled with the four defects the earlier sweep fixed;<br>• ACN's checksum construct (`post-encoding-function` with `save-position`) as a BCIR ECN extension in its own namespace, outside the X.692 conformance claim and refused unless enabled. The 8-bit sum-to-zero form that ACPI's table checksums need ([`kernel/BCIR_ACPI_AML_ROADMAP.md`](kernel/BCIR_ACPI_AML_ROADMAP.md) §2.2) landed 2026-12-29, on X.692's codec. | The CLI transcodes every built rule pair over the corpus. Each regression case fails on its pre-fix code. The ECN checker refuses the extension by default. |

#### IF-1S — the standards bodies' corpus

*Deferred 2026-12-04, at the owner's direction:* too many documents to weigh inside one port, so this
gets a session of its own. PORT-9 needs none of it, since its parity target is the oracle. The objective is
to take IF-1's corpus from the IETF's modules to the ITU-T's and 3GPP's, one source per PR, under IF-1's
rules unchanged. *3GPP's half landed 2026-12-28. ITU-T's X.880, Q.773 and Q.775 and ETSI's TS 101 671 and
ITS modules landed 2027-01-01, at the owner's word, with the RFCs in force for OCSP's nonce and for CMP (RFC
9654, RFC 9810). What is left is in the manifest's `pending`, each with its reason.*

- **What landed of the bodies' own files (2027-01-01).**
  - **A source in parts.** ITU-T publishes a Recommendation's modules as files, and ETSI's forge has a
    project's at a commit: such a source is its `parts`, each with a URL, a length and a SHA-256 of its
    own. ETSI's archive of a deliverable holds the files and no document (`document` false). A source whose
    files are not UTF-8 says what they are (`encoding`; ETSI's are Windows-1252), and no file is read by a
    guess. Nothing of either body is vendored. `test_asn1_bodies` holds the kinds to files made up in the
    tests, and CI's `asn1-corpus` job fetches each part by its pin.
  - **One form of an earlier edition, read only where it is named.** X.880's module of 1994 writes a
    user-defined constraint in one side of a union of inner type constraints, which X.680 (02/2021) 51.8.3
    refuses, and both front ends refuse it as before. A caller that names the form has the module read with
    it: `parser.EARLIER` on the Python front end, `BCIR_AL_READ_USER_DEFINED_BESIDE` on the C++ one, and
    `--earlier "X.680 51.8.3"` on both command lines. The corpus names it for that one module, in its
    manifest entry. Under the name a contents or a table constraint beside other elements stays refused,
    since a model would read it of values that it does not constrain, and so does any of the three in what
    an EXCEPT leaves out. It is a deviation from the edition in force, declared and off unless asked for
    (LangRef §17.2).
  - **What it moved.** MAP's operations, the supplementary services and two modules of CAP compile, since
    X.880's, Q.773's and Q.775's do; ETSI's ITS modules compile whole.
  - **Their generated C.** `tools/asn1/codecs.py` holds the C of X.880's and Q.773's types, in BER, and of
    the ITS modules, in unaligned PER, to the oracle as it holds 3GPP's. A source of theirs with a module that
    compiles and no protocol there is named in the tool's `NOT_HELD`, with the reason: Q.775 has no type, and
    TS 101 671 holds an OBJECT IDENTIFIER to one value, which no rule sees and the checker alone holds a value
    to (LangRef §17), where the check expects every violation refused.
  - **What it did not close.** The PKCS rows, and with them the CMP of RFC 4210 and of RFC 9810. The X.500
    family of 1997 does not compile out of what is published: X.520's `SelectedAttributeTypes` imports
    X.411's `MTSAbstractService`, and what that needs runs through X.413, X.419, X.420 and T.415 to
    `ISO8571-FTAM` of ISO/IEC 8571-4, which ISO sells. Lawful Interception stays refused for `TS101909201`,
    and CAP for its CS1 and CS2 data types: ETSI prints all three in PDFs alone, and the corpus takes a
    module from a file of modules or from a document whose marks are known, never from the layout of a page.

- **What it closes first.** Three census rows of the RFCs fail only because an import has no source:
  `rfc2985/PKCS-9`, `rfc2986/PKCS-10` and `rfc7292/PKCS-12` import X.501's `UsefulDefinitions`.
  Through it they reach the X.500 family: `InformationFramework`, `AuthenticationFramework` (X.509),
  `CertificateExtensions`, `SelectedAttributeTypes` (X.520) and their imports, from one edition.
  3GPP's half waited for X.880's `Remote-Operations-Information-Objects`, Q.773's `TCAPMessages` and
  `DialoguePDUs` and Q.775's `TC-Notation-Extensions`, which the operations of MAP, CAP and the
  supplementary services import; they are in the corpus since 2027-01-01.
- **The ITU-T candidates**, each weighed before it is taken:
  - the X.500 directory (X.501, X.509, X.511, X.518, X.519, X.520, X.521);
  - the OSI upper layers (X.227's ACSE, X.226's presentation, X.880's remote operations);
  - X.400 messaging;
  - CMIP and GDMO (X.711, X.721);
  - the H-series multimedia control modules (H.225.0, H.245, H.235, H.450), a large aligned-PER
    corpus IF-5's rules can be measured on.

  The G-series transport and access Recommendations (G.992, G.989, G.9804, G.959.1 and their
  kin) are hardware interfaces, outside this corpus.
- **3GPP.** `MANIFEST.json` pins the archives of these specifications, each in its newest version:
  - RRC (TS 36.331, 38.331) and LPP (37.355), in unaligned PER;
  - the interfaces of the radio network and to the core, in aligned PER: S1AP (36.413), X2AP (36.423),
    M2AP (36.443), M3AP (36.444), LPPa (36.455), SLmAP (36.459), NGAP (38.413), XnAP (38.423), NRPPa
    (38.455), F1AP (38.473), W1AP (37.473), E1AP (37.483), RANAP (25.413), RNSAP (25.423), NBAP
    (25.433), PCAP (25.453) and HNBAP (25.469);
  - MAP (29.002), CAP (29.078), the supplementary services (24.080) and Lawful Interception (33.108,
    33.128), in BER.

  `bcir/frontends/asn1/spec.py` takes the modules out, over the reader of 3GPP's archives that IF-13's
  corpus shares (`bcir/frontends/threegpp.py`). A specification marks them in one of three ways, or puts
  them into files beside the document, and the manifest says which; a mark that is not known is refused.
  What is left: the modules of ITU-T and ETSI that the operations of MAP and CAP and the interfaces of
  Lawful Interception import (`pending`), and the RRC of UMTS (TS 25.331), whose archive holds a binary
  Word document alone. The archive of charging (TS 32.298) holds none of its modules. The 28-series
  (telecom management) is YANG, JSON and XML rather than ASN.1. It belongs to a later peer-notation
  slice, not this corpus.
- **Licensing.** ITU-T Recommendations and their module files are reference only and are never
  vendored. Every one is fetched at check time by pinned URL, length and SHA-256, like the pre-TLP
  RFCs. 3GPP reserves the reproduction of its specifications, so they follow the same rule: their URLs
  and digests, the names of their modules and the census's rows are all that the tree holds.
- **Access.** The cloud environment's proxy refuses `www.itu.int`. Either the exact host is allowed for
  the session that does this work, or the owner supplies the files.
- **Gate.** Unchanged from IF-1:
  - `tools/asn1/corpus.py --sources DIR --fetch --update`, and `--check` holds;
  - every new module compiles to a pinned type-inventory digest or is refused by a census rule.

  Of 3GPP's protocols the generated C is held to the oracle as well (`tools/asn1/codecs.py --sources
  DIR`): every type of every module that compiles, for the rule that its specification names, which is
  BASIC-PER, aligned or unaligned, or BER. The C writes that rule's canonical form, CANONICAL-PER or DER.
  It has a decoder of the rule itself, for what a peer sends, and beside it one of the canonical form
  alone. Each value is written, read, read in other spellings, and read damaged, by both. CI's job
  `asn1-corpus` runs both checks.

  A front-end refusal the new sources reveal is an IF-2-style slice. It lands on the oracle and on
  its C++ twins (`runtime/cpp/bcir_asn1_front.cpp`, the parser and printer, and `bcir_asn1_lower.cpp`, the
  lowering and the census) together, held to parity by `bcir/tests/test_cpp_asn1_front.py` and
  `bcir/tests/test_cpp_asn1_lower.py`.

### Stage B — qualification: what ASN.1 may claim

| Slice | What | Gate |
|---|---|---|
| **IF-8** | **The comparator harness** (§4). It builds independent implementations from pinned revisions in a CI job: asn1c and asn1scc, Protocol Buffers, FlatBuffers, Cap'n Proto, a CBOR library, msgpack-c, XDR (libtirpc), and simdjson and yyjson for JSON. It measures them against BCIR on the same abstract values. Comparators are built and run beside BCIR, never linked into it. *Landed first (IF-8a), since three of the four general-serialization datasets are mostly floats: a REAL within IEEE 754 bounds on every rail. The oracle sends it as X.696 12.2 and 12.3's binary32 or binary64 octets, and cgen translates it as a C float or double on COER, UPER, APER and DER. The parser had dropped the WITH COMPONENTS constraint that selects that form. Landed (IF-8b): `tools/compare/compare.py` over `bcir/compare/`. The four datasets of the Rust serialization benchmark are made by its own generator at a pinned commit and pinned by digest. Each comparator's schema and driver are emitted from one neutral schema: BCIR's four rules, Protocol Buffers, FlatBuffers, Cap'n Proto, msgpack-c, tinycbor, XDR (rpcgen, libtirpc), yyjson and simdjson, each built from its pinned revision (`tools/compare/pins.json`). Every row's decode is folded field by field and written back as a tape, held to the dataset's: 46 of 46 rows, with mesh under UPER and APER refused by census (no PER fragmentation in cgen). Timed rows are paired with an A/A control (`bcir/compare/stats.py`). CI's `compare-harness` runs it on x86-64 and aarch64. Landed (IF-8c): asn1c on the four rules. Its canonical octets equal BCIR's on every row where both encode (10 rows), and its own PER limits are pinned in the census. Landed (2026-12-22): asn1scc 4.9.235.0, on x86-64 alone, which is all its release is built for. It allocates statically, so it needs SIZE bounds on every list and string: it runs a bounded twin of each schema, and BCIR runs the same twin beside it. It does the same work as BCIR on five datasets, is refused by name on twitter and citm_catalog (no UTF8String), and carries no claim, since a claim needs both host classes.* | Every comparator's output decodes to the same abstract value BCIR's does, or the row is refused. An A/A control runs beside every ratio. |
| **IF-9** | **The workloads and the claim** (§4.2). *Landed 2026-12-20.* Five workloads are measured as whole processes on x86-64 and aarch64 runners. The results table records a verdict per (workload, comparator, metric, host class). *Landed (IF-9a): the general-serialization record, [`research/BCIR_IF9_GENERAL_SERIALIZATION_2026-12-20.md`](research/BCIR_IF9_GENERAL_SERIALIZATION_2026-12-20.md), written by `tools/compare/claims.py` from both `compare-harness` jobs. Its claims are only those §4.3 allows, each naming the BCIR rule and the metric as measured, and its losses are stated beside them. Also landed are the telecom workload's prerequisites: class field types resolved in the module that writes the class, on both front-end rails; table-constrained open types decoded into typed C values by cgen; and PER's extensible SIZE in cgen. With them cgen generates S1AP 14.4.0 (TS 36.413, read from asn1c's pinned checkout) for APER, and the nine real captures decode and re-encode octet for octet. Landed (IF-9b): the S1AP workload against asn1c's decoders. It needed X.691 14.3, ENUMERATED additions, on the oracle and in cgen. The tape is pinned: the nine captures and 2,000 generated messages. Both handlers resolve every procedure and IE, their folds equal the oracle's, and asn1c's octets equal BCIR's. Measured (IF-9c, [`research/BCIR_IF9_TELECOM_S1AP_2026-12-20.md`](research/BCIR_IF9_TELECOM_S1AP_2026-12-20.md)): asn1c takes 4.33x BCIR's time on x86-64 and 6.13x on aarch64, A/A in band on both. Landed (IF-9c): the ITS workload. Its messages are signed with ECDSA P-256 over each codec's own encoding: BCIR's canonical OER on the TMSAO schema against the study's V1.1.1 binary control. One OpenSSL verifier serves both decoders. Measured ([`research/BCIR_IF9_ITS_SIGNED_2026-12-20.md`](research/BCIR_IF9_ITS_SIGNED_2026-12-20.md)): BCIR's canonical OER is 2.76% smaller than the binary control, and the control takes 1.003x BCIR's time with each signature's verification inside it, resolved on both hosts. As written down in advance, the signature dominates. Every claim in the three records now states its magnitude from the record's own rows. The JSON workload runs too: the three JSON corpora under their IF-10 contracts, bytes in to typed values out, against simdjson and yyjson among the eleven comparators. The certificate workload runs too (`bcir/compare/certs.py`): Mozilla's 113 CA roots as certifi's pinned sdist bundles them, each parsed whole and validated as far as a root is -- its two signature algorithms held equal, its signature verified under its own key, its validity judged at one instant -- by cgen's DER decoder of RFC 5912's `Certificate` against OpenSSL's `d2i_X509` and `X509_verify`, both folds equal to one the oracle and pyca/cryptography compute, so the verdicts are identical. It needed cgen's `wide` INTEGER: an unconstrained INTEGER as its minimal two's complement octets on every rule, held to the oracle, where 93 of a CA bundle's serial numbers were past 64 bits. Measured ([`research/BCIR_IF9_CERTIFICATES_2026-12-20.md`](research/BCIR_IF9_CERTIFICATES_2026-12-20.md)): OpenSSL takes 1.022x BCIR's time on x86-64 and 1.028x on aarch64, signature verification and validity included, the crypto dominating as expected. The JSON workload's record is [`research/BCIR_IF9_JSON_DOCUMENTS_2026-12-20.md`](research/BCIR_IF9_JSON_DOCUMENTS_2026-12-20.md), its losses beside its 46 claims. Selected-field access runs too, as its own metric: each benchmark dataset names one field of every element (`schema.SELECT`), and BCIR's rules, which decode first, are paired against FlatBuffers and Cap'n Proto, which read in place, and Protocol Buffers, which parses; each selection is held to the schema's fold, and the losses written down in advance are recorded beside the rest. IF-9's work is complete; selected-field access's record comes from the next CI run's jobs.* | A claim appears in prose only where the claim rule of §4.3 holds. Everything else is recorded as measured, with its verdict. |

### Stage C — the JSON investigation

| Slice | What | Gate |
|---|---|---|
| **IF-10** | **A minimal compiled JSON format: the investigation** (§5). The four hypotheses are measured against CBOR, MessagePack, Protocol Buffers and JSON text (simdjson) on three public corpora of different shape: a social-media API dump, a ticketing catalog and a GeoJSON file of mostly numbers (`twitter.json`, `citm_catalog.json` and `canada.json` from the JSON parser benchmark sets, license reviewed first). The result is a written GO or STOP. *Landed (IF-10a): H1 and H4, [`research/BCIR_IF10_COMPILED_JSON_2026-12-20.md`](research/BCIR_IF10_COMPILED_JSON_2026-12-20.md), written by `tools/compare/jsonfmt.py` over `bcir/compare/jsonfmt.py` from simdjson-data's corpora at a pinned commit, each held to its SHA-256. H1 is a **STOP**, as expected: the schemaless `JsonValue` is smaller than both CBOR and MessagePack on one corpus of three (twitter, by 22 octets under unaligned PER), and larger on citm_catalog (+3.59%) and canada (+10.70%). H4 is a **GO**: 20,000 generated values respelled six ways each reach one canonical-OER digest apiece, and the digests partition the values exactly as JCS's serializations do. Landed (IF-10b): H2's contracts, `bcir/compare/jsondocs.py`, a BCIR JSON contract per corpus. Each says which members an object has, which may be absent and which null, each value's documented type, and each closed set of strings. Each compiles to the harness's neutral schema and carries its whole document back, and the three corpora run as harness datasets against every comparator on both host classes. H3 is a **STOP**, [`research/BCIR_IF10_INFERRED_CONSTRAINTS_2026-12-20.md`](research/BCIR_IF10_INFERRED_CONSTRAINTS_2026-12-20.md): ranges and sizes are inferred from one half of each corpus, each behind an extension marker, and measured on the held-out half by the oracle with zero lossy cases. The 10% margin, stated in advance, is met on citm_catalog alone (-64.21%), not on twitter (-2.67%) or canada (+0.00%). H2 is a **STOP**, [`research/BCIR_IF10_SCHEMA_BOUND_JSON_2026-12-20.md`](research/BCIR_IF10_SCHEMA_BOUND_JSON_2026-12-20.md), from CI's two `compare-harness` jobs. On size, JSON text with zstd at level 19 is smaller than every uncompressed encoding on all three corpora, though BCIR's best rule is the smallest uncompressed encoding on twitter and canada. On time, Protocol Buffers decodes faster on twitter (0.89x and 0.93x BCIR's time) and canada (0.53x and 0.63x), and slower on citm_catalog (2.06x and 2.89x). All four hypotheses are decided -- H1, H2 and H3 STOP, H4 GO -- so no named BCIR profile follows; H4's canonical identity stands on its own.* | GO only under §5's rule. STOP records the numbers and why, and changes nothing. |

### Stage D — notations and formats

| Slice | What | UDSI | Gate |
|---|---|---|---|
| **IF-11** *(landed 2026-12-19)* | The contract registry and the native BCIR JSON contract/value frontend, with its ASN.1/JER bridge: the base every provider maps through. *Landed: `bcir/contract/` (the typed model, strict JSON, the documents, the registry with its mapping ledger, the providers, the ASN.1 bridge both ways, the cgen C binding, service loopback); `contract.json`.* | UDSI-0, UDSI-1 | SI-01/02/04/05: a contract loaded without the ASN.1 frontend, then encoded by two providers. *Landed: read in a fresh interpreter that loads no ASN.1 module; equal to its hand-authored ASN.1 equivalent; encoded through seven providers (BCIR JSON, DER, canonical JER, UPER, COER, XDR, Protocol Buffers), what one cannot map refused whole; the generated C binding octet for octet with DER; compatibility as value-set inclusion with a witness per incompatibility; direct and loopback service traces alike on every provider* |
| **IF-12** | **ABNF** (RFC 5234 with RFC 7405) as a **peer front end to ASN.1** -- not a replacement for it and not an isolated parser: its own reader, normalized grammar and bounded reference recognizer, realized **through BCIR-GEN** (Stage G) wherever the grammar's class admits (the ABNF importer is GEN-18's first format; GEN-6's captures carry the bindings), with source positions and exact octet consumption. Typed semantic bindings to ASN.1 values sit beside the grammar, never inside it, and **GSER** (RFC 3641 with RFC 3642's ABNF) is the first standardized ASN.1-to-text bridge. Ten slices, ABNF-0 to ABNF-9, in §3.1. First corpus: a BCIR control profile, GSER, LDAP distinguished names (RFC 4514), URI (RFC 3986), JSON (RFC 8259), HTTP/1.1 messages (RFC 9112), Internet Message Format (RFC 5322), MIME (RFC 2045) and textual PKIX/CMS envelopes (RFC 7468). | UDSI-6 | SI-08/11: independent accept/reject agreement; split and truncated input; incomplete distinguished from invalid; never silently reread as ordered PEG choice |
| **IF-13** | **CSN.1** (3GPP TS 24.007 Annex B), a separate bit-layout frontend. First messages: GPRS RLC/MAC (3GPP TS 44.060). | UDSI-6 | SI-11: bit-exact fixtures derived from the specifications. Equivalence to ECN is claimed only where proved; CSN.1 is never labeled an ASN.1 encoding. **Landed 2026-12-20** ([record](research/BCIR_IF13_CSN1_2026-12-20.md)): the reader, the extraction from 3GPP's archives, the reference codec and a census of 44.060 and 24.008 (447 of 535 and 25 of 26 definitions read; 14 of 20 uplink and 24 of 48 downlink messages resolved), bit-exact fixtures from the descriptions, and osmo-pcu's published results matched field for field (375 fields, none differing; 24 of 26 verdicts). A live differential, run by hand on 760 of BCIR's random blocks (2026-12-22), traced every difference to how osmo-pcu reports a field or to seven places its tables leave 44.060 V19, and found no BCIR defect. |
| **IF-14** *(landed 2026-12-12)* | **XDR** (RFC 4506), a bounded control-message profile. *Landed: `bcir/formats/xdr.py`, the language (§6, with §6.2's tokens and §6.4's syntax notes) read into a schema and a bounded codec; `xdr.json`; libtirpc and rpcgen installed in CI's oracle job and required there (`BCIR_REQUIRE_TIRPC`).* | UDSI-2 | Interoperability with libtirpc both ways; golden bytes; refusal of every unsupported type. *Landed: §7's 48 octets both ways; random values round-trip through rpcgen's C octet for octet; over mutated octets this reader accepts only what libtirpc accepts and writes back unchanged, and where libtirpc accepts what it refuses, the reason is one of six declared laxities of libtirpc's* |
| **IF-15** *(landed 2026-12-12)* | **CBOR** (RFC 8949) with **CDDL** (RFC 8610, its syntax RFC 9682's). *Landed: `bcir/formats/cbor.py`, `cddl.py` and `xsd_regex.py`; since 2026-12-28 the reader has RFC 9682's grammar and matching is Appendix A's, first match and greedy, held to a reader of the vendored ABNF as a grammar of first matches; `.regexp` is XML Schema's; `cbor.json`, `cddl.json`, `xsd-regex.json`.* | UDSI-3 | Tag, map-key, duplicate and numeric policies declared; RFC 8949 Appendix A's examples; a deterministic profile where one is selected. *Landed: all 81 Appendix A examples both ways, all 94 Appendix F.1 items refused, every second spelling refused by the deterministic profile* |
| **IF-16** *(landed 2026-12-12)* | **Protocol Buffers**: proto3 and a declared editions subset, encode and decode. *Landed: `bcir/formats/protobuf.py`, the `.proto` language (proto2, proto3, editions 2023 and 2024) and the binary wire format; `tools/formats/protobuf_conformance.py` builds protobuf v37.0's runner from a pinned commit (CI job `protobuf-conformance`); the writer holds a value to its field's type (2026-12-28); `protobuf.json`.* | UDSI-3 | The official conformance test suite passes over the declared subset; presence, unknown-field, enum and `oneof` corpus (SI-03). *Landed: the suite passes, 1428 binary tests and none skipped (JSON and text format are outside the subset); a differential against upb agrees on every verdict over 3000 random and mutated encodings, and on every value outside three declared corners where C++ and upb differ (the codec follows C++)* |
| **IF-17** *(landed 2026-12-19)* | **XML 1.0** (Fifth Edition) with Namespaces in XML 1.0, as a general bounded reader and writer beside XER. *Landed: `bcir/formats/xml10.py`; `tools/formats/xml_conformance.py` fetches the W3C suite from Qt's copy by commit and digest (CI job `xml-conformance`); `xml10.json`.* External entities are refused, as is any entity expansion beyond the five predefined entities and character references. XSD import through X.694 is a separate, later decision. | — | The W3C XML Conformance Test Suite over the declared subset; billion-laughs and XXE inputs refused; byte and depth bounds. *Landed: 1650 tests of the subset run (no external entity; XML 1.0 and Namespaces 1.0): no not-well-formed document accepted, 837 refused; no valid or invalid document refused; all 228 expected outputs given octet for octet; every refusal outside the profile names its declared reason; Appendix B's Fourth Edition tests counted apart* |
| **IF-18** *(landed 2026-12-12)* | **SDXF** (RFC 3072) and **MessagePack**, both small, pulled forward from UDSI-9 at the owner's request. *Landed: `bcir/formats/msgpack.py` and `sdxf.py`; `msgpack-sdxf.json`.* | UDSI-9 | RFC 3072's examples; MessagePack's specification examples; extension-type registry per profile. *Landed: every format of the specification's table, the "smallest number of bytes" rule (Floats included) with every longer spelling refused strictly; RFC 3072's header, flag, short, array and Run Length 1 layouts, §2.10's forbidden combinations refused, one decompression budget per read* |

Deferred out of the exit, each still a UDSI row: FlatBuffers and the Arrow C Data bridge
(UDSI-5), EXI, Avro, Thrift, Parquet and OGDL Binary (UDSI-8/9), and X.694.

### 3.1 IF-12 in ten slices: ABNF as a peer front end

*Owner's blueprint, 2026-12-11. All ten slices landed 2026-12-12 (`bcir/frontends/abnf/`,
`bcir/asn1/gser.py`, `tools/abnf/corpus.py` and `qualify.py`, `bcir/tests/test_abnf*.py`,
`tools/testing/faults/abnf*.json`).*

**The division of labour.** ASN.1 defines the information and the values it permits; ABNF defines
a permissible message syntax; JSON is one structured representation of the information; BCIR
establishes the correspondence between them. RFC 5234 separates a grammar from the external
representation of its terminals, so ABNF is not limited to human-readable text, though ASCII and
octet protocols are its principal use here. A message is accepted only when every independent
check holds -- V_accept = V_framing ∧ V_grammar ∧ V_type ∧ V_state ∧ V_authority -- and a grammar
match establishes the second of the five and nothing else: `READ 99999 999` satisfies
`request-id = 1*5DIGIT` and `channel = 1*3DIGIT` and is still refused by the ASN.1 constraints
`INTEGER (0..65535)` and `INTEGER (0..255)` the binding maps it onto.

| Slice | Deliverable | Gate |
|---|---|---|
| **ABNF-0** *(landed)* | RFC 5234/7405 research, the normalized grammar contract, the pinned RFC grammar corpus (by URL, length and SHA-256, as IF-1's) | RFC 5234 Section 4's own grammar and Appendix B's core rules read by the reader; every corpus grammar pinned. *Landed: thirteen RFCs pinned, five TLP grammars vendored with their BSD text, the census per root; `reader.ABNF_OF_ABNF` states §4 with RFC 7405's char-val* |
| **ABNF-1** *(landed)* | The grammar-source reader: rules, `=/`, literals with `%s`/`%i` (RFC 7405), numeric terminals and ranges (`%x30-39`, `%d13.10`), repetitions, groups, options, prose values, comments, continuation lines, case-insensitive rule names | Total on mutated grammars (every exit a verdict); each construct's refusal named; the printer round-trips. *Landed: refusals classed syntax/meaning/limit; read strictly, the reader accepts exactly what the recognizer derives from `ABNF_OF_ABNF`, on the corpus and its mutations* |
| **ABNF-2** *(landed)* | Core rules, reference resolution, grammar validation: undefined and duplicate rules, unreachable rules, prose values requiring an explicit binding | RFC grammars resolve; a dangling reference and an unbound prose value are refused by name. *Landed: names resolve per grammar (imports, export-scoped aliases), and a rule deriving itself without input is refused, so counts stay finite* |
| **ABNF-3** *(landed)* | Bounded reference recognition: every alternative explored (never PEG's first match), ambiguity detected and counted, step and depth budgets | Agreement with an independent recognizer (regex-derivative over the regular subset, a second chart parser otherwise); `AMBIGUOUS` reported, never resolved silently. *Landed: an Earley chart over counted repetitions, held to a span recursion and to Brzozowski derivatives (`bcir/tests/abnf_oracles.py`); a `utf-8` encoding profile for grammars over scalar values (RFC 8259)* |
| **ABNF-4** *(landed)* | Streaming and incremental recognition over BCIR-GEN's window protocol | Identical verdicts across every split; CRLF across a chunk boundary; incomplete (`NEED_INPUT`) distinguished from invalid; exact octet consumption. *Landed: `retain_from` is the cursor (Earley keeps no octet behind it); every split of the test inputs gives one verdict* |
| **ABNF-5** *(landed)* | Typed semantic bindings to existing ASN.1 values (A1 below) | `READ 42 7` → `Request {requestId 42, channel 7}`, admitted by IF-3's checker; `READ 99999 999` refused by the ASN.1 constraint after a grammar match. *Landed: `bcir/frontends/abnf/binding.py`; V_grammar then V_type; an ambiguous match and a scalar matched twice refused* |
| **ABNF-6** *(landed)* | `ABNFBindingV1`, a versioned JSON sidecar (proposed, not a standard), compiled once into a bounded descriptor; typed sinks | The descriptor, not the JSON, is what executes; a rule bound twice or a field unbound refused at compile time. *Landed: `bcir.abnf.binding/1` pins the grammar's SHA-256; eight compile-time refusals by name; a formatting profile held to its grammar; typed sinks see only admitted messages* |
| **ABNF-7** *(landed)* | GSER (RFC 3641) over IF-3's generated values, for the types RFC 3642 gives ABNF for | ASN.1 → GSER → ASN.1 preserves the abstract value; GSER never used where a canonical encoding is required (RFC 3641 §1 says it has none). *Landed: `bcir/asn1/gser.py` over every IF-1 corpus type, open types by their specific type, an ABNF grammar derived from each type (A2) recognizing every encoding; refusals a subset of canonical JER's* |
| **ABNF-8** *(landed)* | Generated C recognition and formatting through BCIR-GEN's C rail | C equals Python on every verdict, capture and offset over the corpus and IF-3's values. *Landed for regular roots: `bcir/frontends/abnf/native.py` imports a root as BCIR-GEN token rules (its language and its viable prefixes), and the generated C equals the Python plan and ABNF-3 on every verdict and offset across splits. Captures wait for GEN-6, and a recursive root is refused by name* |
| **ABNF-9** *(landed)* | URI, HTTP/1.1, IMF and MIME corpus qualification; K_BCIR calibration of the realizations | Independent parser agreement; framing consistency (RFC 9112's request smuggling cases). *Landed: `framing.py` refuses every smuggling case of its corpus by name; `http.client`, `urllib.parse` and `email` agree on every accepted word (`QUALIFICATION.json`); calibration recorded INDICATIVE* |

**Interoperability levels.** A0 shared octet buffers, cursor and validation utilities (immediate);
A1 ABNF captures converted into ASN.1 abstract values (immediate, ABNF-5); A2 ASN.1 schemas
generating eligible ABNF grammars and formatting plans (next); A3 existing protocol grammars mapped
into typed schemas (progressive); A4 bidirectional adapters and optimized transcoding (after
qualification). ABNF text emission needs an explicit formatting profile, and representation
selection is legal only where the destination protocol permits it: an HTTP endpoint keeps HTTP's
wire semantics whatever K_BCIR would prefer.

**Recognition strategies.** Fixed literals by direct comparison; numeric terminals by range or
bitset; a regular grammar by a BCIR-GEN DFA; predictable alternatives by deterministic selection
(an LALR(1) table where GEN-9 admits one); bounded nesting by an explicit stack; overlapping
alternatives by the bounded reference recognizer; unresolved ambiguity and external prose by a
named refusal. Outcomes map onto BCIR-GEN's ABI v1 statuses: `COMPLETE`, `NEED_INPUT`,
`SYNTAX` (invalid), `LIMIT`, and `AMBIGUOUS` (already reserved); an unsupported construct is a
generation-time refusal, never a run-time verdict.

**The worked example**, one abstract value in five representations (`Request ::= SEQUENCE {
requestId INTEGER (0..65535), channel INTEGER (0..255) }`, value `{42, 7}`), checked against the
oracle on 2026-12-11 where BCIR has the rule:

| Representation | Octets | Bytes |
|---|---|---|
| ABNF-bound text | `READ 42 7` CRLF | 11 |
| JER (oracle) | `{"requestId":42,"channel":7}` | 28 |
| GSER (RFC 3641, by hand until ABNF-7) | `{ requestId 42, channel 7 }` | 27 |
| DER (oracle) | `30 06 80 01 2A 81 01 07` under AUTOMATIC TAGS; `30 06 02 01 2A 02 01 07` without | 8 |
| COER and UPER (oracle) | `00 2A 07` | 3 |

COER is 72.7% smaller than the text message and 89.3% smaller than the JSON -- calculated sizes of
this one schema, excluding framing and transport, not a measured benchmark.

**GSER's place.** RFC 3641 defines no canonical encoding and must not be used where one is
required, and some character string values cannot be reconstructed octet for octet after
transcoding; GSER is therefore an optional textual interoperability provider, never a substitute
for DER or COER in a BCIR artifact. RFC 4514's distinguished names are the second integration
experiment: a standardized mapping between ASN.1-structured names and text.

**Sources.** RFC 5234 (ABNF), RFC 7405 (case-sensitive strings), RFC 3641 (GSER), RFC 3642 (GSER
ABNF), RFC 4514 (LDAP DNs), RFC 3986 (URI), RFC 8259 (JSON), RFC 9112 (HTTP/1.1), RFC 5322
(IMF), RFC 2045 (MIME), RFC 7468 (textual PKIX/CMS encodings).

### Stage E — cryptographic standards

| Slice | What | Gate |
|---|---|---|
| **IF-19** *(landed 2026-12-19; HACL\*'s full build 2027-01-01)* | **The provider contract and the primitives.** An algorithm and key policy, with the provider's identity recorded in every certificate that uses it. Two providers:<br>• OpenSSL as the hosted reference provider;<br>• a formally verified C provider (HACL* or libcrux, both Apache-2.0) for freestanding and production use.<br>Primitives: SHA-2 and SHA-3; HMAC and HKDF (RFC 5869); AES-GCM and ChaCha20-Poly1305 (RFC 8439); X25519 (RFC 7748); ECDSA P-256/P-384 and RSA-PSS/PKCS #1 v1.5 (FIPS 186-5, RFC 8017); ML-KEM and ML-DSA (FIPS 203, FIPS 204). BCIR's own SHA-256, HMAC-SHA256 and Ed25519 stay, held to both providers. No new in-tree primitive unless no verified provider covers the target. *Landed: `bcir/crypto/` (the registry with OIDs, the key policy and its digest, the contract that fails closed around every backend, strict ECDSA DER, `Verified` records naming the provider and policy); providers: OpenSSL through pyca/cryptography (hosted, `bcir.hosted.crypto.openssl`), HACL\* as CPython builds it in (SHA-2, SHA-3 and, from 3.14, HMAC and HKDF over it), and BCIR's own units on both rails. For TLS 1.3 the contract gained HKDF-Extract and HKDF-Expand apart and ECDH over P-256 and P-384, under the same gate (27,232 vectors); for CMS (2026-12-29) X9.63's key derivation, a key pair for one use, the shorter tags of AES-GCM, and RSAES-PKCS1-v1_5, which no policy has unless it names it and which says nothing of a key that does not open (28,393 vectors). HACL\*'s ChaCha20-Poly1305, AES-GCM, X25519, Ed25519, ECDSA and ECDH over P-256 and RSA-PSS, with its HMAC, SHA-2 and SHA-3, come from a full build of its pinned `dist/gcc-compatible` (hosted, `bcir.hosted.crypto.evercrypt`; `BCIR_HACL_LIBRARY` names the library, which is never in the tree, and without it the provider is unavailable). AES-GCM is declared only where EverCrypt serves the CPU, with keys of 128 and 256 bits. libcrux's ML-KEM and ML-DSA wait on the owner's approval to build it. `crypto.json`, `crypto-evercrypt.json`.* | Wycheproof and NIST CAVP vectors on every provider. The in-tree units equal both providers on those vectors. A constant-time check (a dudect-style statistical test, plus Valgrind secret-taint runs) on every in-tree secret-dependent path. *RED:* a provider that accepts a Wycheproof invalid case. *Landed: `tools/crypto/vectors.py` over Wycheproof and ACVP fetched by commit and digest (15,957 vectors; OpenSSL 11,161 pass, 117 refused by the declared policy, none failed); every declared algorithm exercised; the in-tree units equal every reference on seeded inputs; `tools/crypto/constant_time.py`: valgrind secret taint over every in-tree secret path (required where valgrind is installed) and dudect below |t| 10, gcc and clang 23. HACL\*'s full build is under the same gate, its sources fetched by commit and digest and built in the CI job. RED: a malleable C verifier accepts five Wycheproof invalid cases and the run fails; an early-exit compare is a memcheck error* |
| **IF-20** *(landed 2026-12-19)* | **X.509 and PKIX** (RFC 5280): certificates, CRLs and the standard extensions, parsed by the compiled backend; path validation per §6, names by RFC 4518 (§2). *Landed: `bcir/pkix/` — RFC 5912's modules from IF-1's corpus, compiled under its pins, read every certificate and CRL; §6.1 whole (the policies with their mappings and the inhibit counters, since 2026-12-28 as RFC 9618's graph, name constraints over every name form, refusing a constrained form it cannot compare, OpenSSL's bound on their work); CRLs (§6.3) with distribution-point scope and signers' own paths, delta and indirect CRLs refused fail closed; path building inside a work budget; the server and client checks (RFC 9525 names, EKU nesting); since 2026-12-29 a key for RSASSA-PSS held to its own algorithm and parameters (RFC 4055); since 2026-12-31 held to RFC 5280's requirement sentences and to the RFCs that update it (RFC 6818, 9549, 9598, 9608, 10007, 8813, 9295): names beyond ASCII prepared, mail constraints over both forms of address, URIs by RFC 3986, the extensions it calls processed all read, CRLs of some reasons as a mask of reasons, a CRL signer that has cRLSign; signatures through IF-19's providers, each a `Verified` in the result. `pkix.json`.* | x509-limbo and NIST PKITS over the declared subset; every expected rejection rejected; DER strictness (a BER-only spelling is refused in a certificate). *Landed: `tools/pkix/conformance.py`, every suite by pin and digest: limbo 9,779 of 9,779 (8,844 rejections), PKITS 234 of 234 (137 rejections) as of 2026-12-31; outside the subset by name with its reason, 15 limbo divergences (two contradicted by PKITS or by another limbo case, twelve resting on the CA/Browser Forum's rules, one on RFC 5280's text before RFC 10007) and 13 PKITS tests refused as unsupported (DSA, indirect and delta CRLs)* |
| **IF-21** *(landed 2026-12-19)* | **CMS** (RFC 5652) SignedData, verify and sign, with the signed-attributes DER rule; then EnvelopedData and AuthEnvelopedData. **PKCS #8 / RFC 5958** key packages, **PKCS #1** encodings and **PKCS #10** (RFC 2986) requests. PKCS #12 stays workload-gated. This is UDSI-7. *Landed: `bcir/cms/` over RFC 5911/5958/5912's modules from IF-1's corpus (and an attributed excerpt for the key formats it lacks): SignedData (RSA PKCS #1 and PSS, ECDSA, Ed25519, ML-DSA; signers by issuer and serial or key identifier, the second found valid only since 2026-12-28; the signer's path through IF-20), EnvelopedData (AES-CBC) and AuthEnvelopedData (AES-GCM and ChaCha20-Poly1305, its attributes under the same DER rule) to recipients by RSAES-OAEP, by key agreement on P-256, P-384 and X25519, by a key-encryption key, and by RSAES-PKCS1-v1_5 where the policy names it, one uniform refusal for every failure to open; CompressedData (RFC 3274); key packages for every key family IF-19 registers, PKCS #1 RSA keys, PKCS #10 requests with their proof of possession. IF-19 gained AES-CBC, AES key wrap and RSAES-OAEP under its vector gate (25,835 vectors). Since 2026-12-29 a signer is held to what its certificate is for, to signing-certificate attributes and to the CRLs of a message, and key agreement, ChaCha20-Poly1305 and CompressedData are there. Since 2026-12-31 a signer writes the CMSAlgorithmProtection attribute and is held to it (RFC 6211, RFC 8933). Password recipients are refused by name. `cms.json`, `cms-recipients.json`.* | SI-09: provider-backed positive and negative fixtures. Content, attribute and parameter changes are detected; wrong keys and unsupported algorithms refused. Syntax-only results and verified results are reported separately. *Landed: `tools/cms/interop.py`, both ways against OpenSSL's `cms`, `genpkey` and `req`: 27 fixtures verified, 21 envelopes opened, 84 negatives refused by their codes, 47 of this implementation's outputs accepted by OpenSSL 3.0; what a version of OpenSSL's `cms` has not (EdDSA before 3.2, a sender's own key before 3.6, zlib as it is built) is a declared skip there* |
| **IF-22** *(landed 2026-12-19)* | **S/MIME 4.0** (RFC 8551) over MIME (IF-12's grammars) and CMS. *Landed: `bcir/smime/` — a MIME reader and writer (`mime.py`: RFC 5322 header fields unfolded, the 998-octet line limit, field names and values held to their sets, a field or parameter twice refused; RFC 2045 parameters as tokens or quoted strings; RFC 2046 multiparts split at their delimiters, the CRLF before one its own, the close delimiter required, a boundary of at most 70 characters; base64 and quoted-printable held to their alphabets) and the message forms (`smime.py`): multipart/signed with the first part signed as it stands between the delimiters and `micalg` held to the signers' digests, the opaque `signed-data` form, `enveloped-data` and `authEnveloped-data` through IF-21, and since 2026-12-29 `compressed-data` and `certs-only`; the CMS content type decides the kind where `smime-type` is absent or unknown, and refuses it where it disagrees. A message's layers are read one within the other, its From and Sender are held to the signer's certificate (RFC 8550 §3), and bodies in `binary` stay as they are. Since 2026-12-31 a group in From or Sender is read (RFC 6854), a parameter in sections is one value (RFC 2231), and an address beyond ASCII is itself alone (RFC 9598); header protection (RFC 9788) is not implemented, by declaration. IF-20 reads X25519 keys (RFC 8410), held to keyAgreement. `smime.json`.* | RFC 9216's example keys and certificates and RFC 4134's example messages; signed and enveloped round trips against OpenSSL's `cms` command. *Landed: `tools/smime/interop.py`, every RFC by pin and digest: RFC 9216's 8 end-entity paths validated to their example CAs and its 10 private keys read; RFC 4134's 19 example messages extracted and read, their 2005 algorithms (DSA, SHA-1, RC2, 3DES) refused as unsupported rather than counted verified; 51 Content-Type and Content-Transfer-Encoding values held to RFC 2045's own grammar through IF-12's recognizer, the reader refusing what it refuses; 8 exchanges with OpenSSL's `cms` in S/MIME form both ways (detached and opaque signatures with their paths, envelopes to Bob's certificate); 10 negatives refused by their codes* |
| **IF-23** *(landed 2026-12-19; research-grade)* | **TLS 1.3** (RFC 9846, which replaced RFC 8446 in July 2026) as a sans-I/O engine: record layer, handshake codecs, key schedule, state machine. It is research-grade until an external review. Until then the production path is the hosted provider's TLS. *Landed: `bcir/tls/` — the codecs, every vector held to its presentation-language bounds by one reader and every extension to the messages §4.3 allows (`wire.py`); the key schedule over IF-19's contract, which gained HKDF-Extract and HKDF-Expand apart and ECDH over P-256 and P-384 for it (`schedule.py`); the record layer, bounds checked before a body is buffered (`record.py`); the client and server (`engine.py`): the full handshake, HelloRetryRequest with or without a cookie, PSK resumption with (EC)DHE, 0-RTT accepted (single use, its age checked) or rejected and skipped up to a bound, client authentication, middlebox compatibility mode, KeyUpdate, ALPN, SNI, record_size_limit (RFC 8449) and the exporter, with certificates through IF-20. Every refusal sends RFC 9846's alert and closes. Since 2026-12-29 it is held to RFC 9846 sentence by sentence: a key protects no more records than §5.5 allows; each direction closes by itself, and a failed connection keeps no secret and no ticket; a ticket goes to the name that it came from, and resumptions end seven days after a certificate; the certificate sent is the one that the peer asks for, by name, scheme, authority and filter; both sides keep to the record size that they were told. On 2027-01-01 five independent readings of it were repaired, 27 points: a chain over SHA-1 is sent only where no other can be, `record_size_limit` is said by a side that has none of its own, a hello costs its server what its octets cost and one PSK is asked about, the peer's close within the handshake ends it, a client's alert goes under its handshake key, and a refusal keeps no frame that holds a key. The same day every sentence of sections 4 to 9 and appendices C to E with a word of BCP 14 was traced to its line and its test (`docs/security/TLS13_REVIEW_PACKET.md`, a packet for an outside review): an alert in the clear is read only by a server that a client may have no key for yet, the server's groups are the caller's once the handshake is complete, and what was held without a test has one (`test_tls_traced`, `tls-traced.json`). Not implemented, refused or never offered: psk_ke without (EC)DHE, external PSKs, post-handshake client authentication, the FFDHE groups, X448 and Ed448, the CCM suites. `tls.json`.* | RFC 8448's example handshakes reproduced byte for byte; interoperability with OpenSSL's `s_server` and `s_client` over loopback; malformed-record and downgrade refusals. *Landed: `tools/tls/interop.py`, RFC 8448 by pin and digest: all five traces replayed in both roles, 41 records octet for octet and 124 secrets derived (the randomized signatures through a signer that first verifies the RFC's signature over the content the engine computed; the RFC's 1024-bit RSA key under a policy that differs from the production one only in that floor); 29 refusals, each RFC 9846's alert, made from the traces (a TLS 1.2 ServerHello with and without the downgrade sentinel among them); OpenSSL in both roles, 20 cases each (every suite with every key kind, a key for RSASSA-PSS alone, a retry, resumption and 0-RTT, client authentication, KeyUpdate, a TLS 1.2-only peer refused)* |

### Stage F — networking over hosted transports

| Slice | What | Gate |
|---|---|---|
| **IF-24** *(landed 2026-12-19)* | **Packet and name codecs**, sans-I/O, as ECN modules: Ethernet, IPv4 (RFC 791), IPv6 (RFC 8200), UDP (RFC 768), TCP (RFC 9293) and ICMP headers, with the Internet checksum (RFC 1071) through IF-7's checksum extension; DNS messages (RFC 1035) with name compression, bounded. Names are ASCII-first (§2). *Landed: `bcir/net/` — nine ECN encoding definition modules (`bcir/net/ecn/`: Ethernet II, IPv4 with options, IPv6, UDP, TCP and ICMPv6 behind their pseudo-headers for the checksum, which the writer strips, and ICMP) that write every header and its checksum through `#BCIR-CHECKSUM` (in X.692's own notation and run by its codec, since 2026-12-29); bounded readers held to them (`packets.py`: VLAN tags, IPv6 extension headers, fragments, each length checked before it is believed; a checksum reported, refused only when read strictly); capture files (`pcap.py`: libpcap and pcapng, Ethernet, Linux cooked, loopback and raw IP); DNS (`dns.py`, by hand, since compression pointers are not an ECN construct): every pointer must point before the run it ends (a loop or forward pointer is refused), 255-octet names, extended label types refused, RDATA names expanded for RFC 1035's types and SRV and compressed only for RFC 1035's (RFC 3597 §4), EDNS's OPT placement checked. IPv6 jumbograms are refused as unsupported. `net.json`.* | Bit-exact against the RFCs' layouts and independent captures; checksum vectors; compression loops and over-long names refused. *Landed: `tools/net/captures.py` over tcpdump 4.99.5's 696 test captures (by commit and digest; BSD): every one of 9,571 frames decoded or refused by a code, never a crash; 2,317 written again octet for octet by the ECN modules with their checksums; 4,561 agreeing field for field with dpkt, and 70 DNS messages with dnspython (both pinned), each written again, compressed, reading back equal; RFC 1071's vectors; 23 refusals (loops, forward pointers, over-long names and labels, contradictory headers, capture records that do not fit). The frames refused that dpkt reads are counted by reason (225 cut by the capture's snap length, 33 whose headers contradict the packet)* |
| **IF-25** *(landed 2026-12-19)* | **Hosted transports**: a POSIX-socket adapter for UDP and TCP, and io_uring for batched submission (the IPC program's rung-I3 comparator). HTTP/1.1 (RFC 9110, RFC 9112) client and server on IF-12's grammar, with TLS through IF-19's provider and IF-23's engine. *Landed: `bcir/net/http.py`, HTTP/1.1 sans I/O: the status line, every field line, chunk size and extension recognized by RFC 9112's and RFC 9110's own ABNF, since 2026-12-28 through the automata that ABNF-8 makes of these rules; the request target checked against RFC 3986's grammar transcribed rule for rule (RFC 3986 is not vendored); §6.3's framing (Transfer-Encoding with Content-Length refused, one decimal Content-Length, HEAD/1xx/204/304 without a body, a response read until close); CRLF only, no obsolete folding, exactly one Host; every bound checked where the octets arrive. Since 2026-12-31 the reader is held to RFC 9112's requirements of a recipient: a Host that is a host and a port, a fold in a response read as a space, no transfer coding in HTTP/1.0, a 2xx to CONNECT as the start of a tunnel, 414 and 501 for a request line past its bound, and a CONNECT's port that is one (RFC 9931). `bcir/hosted/net/`: `transport.py` (TCP and UDP with a deadline on every operation, a stall a `Timeout`, a reset a `PeerReset`, a TLS stream that is cut off a `Truncated`, an error alert a `PeerAlert`; HTTP served and asked for, pipelined; TLS 1.3 through IF-23's engine) and `uring.py` (io_uring through its system calls and mapped rings, no liburing: a batch of sends or receives in one `io_uring_enter`). `http.json`.* | Loopback interoperability with curl and OpenSSL; split reads and writes, timeouts and peer resets; every bound enforced at entry. *Landed: `tools/net/transports.py`: 3,000 request targets held to RFC 9112's `request-target` over RFC 3986 (fetched by pin), every one agreeing; curl against the server plain and over IF-23's TLS 1.3 (keep-alive, POST, a chunked upload, HEAD, HTTP/1.0, PUT, a header block past the bound answered 431); the client against Python's `http.server` (pipelined GET and HEAD, a 404) and over TLS 1.3 against OpenSSL's `s_server -WWW`; a request and a response one octet at a time; a stall and a reset on each side; ten bounds each answered with its status; 64 datagrams in one `io_uring_enter` each way, equal to the POSIX path's* |

### Stage G — the grammar compiler (BCIR-GEN)

Owned by [`languages/BCIR_GENERATOR_ROADMAP.md`](languages/BCIR_GENERATOR_ROADMAP.md). The
language is [`languages/BCIR_GRAMMAR_LANGREF.md`](languages/BCIR_GRAMMAR_LANGREF.md), and the
generated C's contract is [`languages/BCIR_GRAMMAR_ABI.md`](languages/BCIR_GRAMMAR_ABI.md).

| Slice | What | Gate |
|---|---|---|
| **GEN-0–GEN-5** | **The grammar compiler's foundation.** *Landed 2026-12-05.* The `.bgr` notation read into a canonical Grammar IR whose digest covers semantics, not spelling. A regular-expression core with one normal form. The octet partition, Thompson NFA, subset construction, Moore minimization and exact DFA equivalence. The computed backup bound. A resumable scanner with modes, budgets and generations. Freestanding C11/C23 emitted in table or switch dispatch. The parser rungs landed with it: GEN-7, GEN-9 and GEN-12, LALR(1) with Yacc precedence, typed linear actions, and the C push parser over a caller-owned arena. | C equals Python on every token, status, offset and tree, at every budget and over IF-1's corpus; every split equals the batch scan (GL11); an independent derivative oracle; ASan/UBSan; libFuzzer; X.680's lexical items (M4) tokenized as the hand lexer does over every corpus module. *RED:* `tools/testing/faults/gen.json` and `gen-c.json` |
| **GEN-6** | **Tagged captures** (TDFA), the next rung | before IF-12 |
| **GEN-18 (ABNF)** | **The ABNF importer**, the first external format | with IF-12 |

The rest of the generator's ladder (GEN-7 to GEN-19, migration rungs M0 to M10) follows its own
roadmap and the driver-order alternation of §7.

## 4. Qualification: what it takes to claim ASN.1 is faster or smaller

### 4.1 Where the evidence stands

The ITS result is real and reproducible: smaller in every profile, 0.55–0.74 of the binary
rule's time under three compilers, no heap. Its scope is narrow in three ways:
- **The control is BCIR's own.** It is a reconstruction of the 2015 binary rule, emitted by the
  same generator, not an independently built and deployed codec.
- **The workload is one envelope family** with a schema tuned for it.
- **It times the codec, not a process.** No signature check, transport or consumer conversion
  is included, and the October assessment found that a different workload (fixed-size token
  arrays) reaches a different ranking.

By the GEM+ measurement discipline these are `ratio` rows on one host class. They support "on
this workload, against this control". They do not support a general superiority claim.

### 4.2 The five workloads (IF-9)

| Workload | BCIR side | Comparators | What decides it |
|---|---|---|---|
| **General serialization**: four public datasets of a published Rust serialization benchmark (log, mesh, save data, game state), reviewed for license before use, their schemas written in ASN.1 | the IF-5 generated codecs, best rule per dataset | Protocol Buffers, FlatBuffers, Cap'n Proto, CBOR, MessagePack | size; encode; decode plus full consumption; selected-field access measured as a separate task |
| **Certificates**: a public certificate corpus parsed and path-validated | IF-20 on the generated DER backend | OpenSSL's X.509 parser and verifier | certificates per second, parse and validate, with identical verdicts |
| **Telecom control plane**: 3GPP RRC and NGAP messages, from IF-3's generator and from licensable public captures | IF-5's aligned and unaligned PER | asn1c's generated decoders | decode plus dispatch to a typed handler |
| **ITS secured messages, with signatures**: the study's envelopes plus ECDSA P-256 verification | canonical OER from IF-5 plus IF-19's provider | the study's binary control, signing and verifying with the same provider; IEEE 1609.2 is out of scope, so no 1609.2 encoder is a comparator | messages per second, verified; crypto is expected to dominate, and the claim must say so |
| **JSON documents**: public JSON corpora | schema-bound JER (J-series) and IF-10's candidates | simdjson, yyjson | bytes in to typed values out |

### 4.3 The claim rule

A sentence of the form "BCIR's ASN.1 is faster or smaller than X" may appear outside a
measurement record only when all four of these hold:
1. **Same work.** The comparator is independent and pinned, and both sides do the same work:
   the same abstract values, validation and consumer.
2. **Resolved.** The paired ratio's interval excludes 1 on x86-64 and on aarch64, with the A/A
   control inside its band.
3. **Whole process.** The workload is timed as a whole process (§4.2's last column), not only as
   a codec call.
4. **Scoped.** The sentence names the workload, the comparator and the metric.

"Superior" in general is claimed only if one encoding wins three of the five workloads on size
and on time, and the losses are stated beside the wins.

Expected losses, written down in advance so they are not explained away afterwards:
- FlatBuffers and Cap'n Proto win selected-field access, because they do not decode.
- Unaligned PER loses time to any octet-aligned rule wherever 32-octet keys sit at bit offsets
  (ITS study §4.3).
- On the ITS workload, signature verification dominates.

## 5. The minimal compiled JSON format (IF-10)

**The question.** The ITS result came from moving the schema's knowledge out of the bytes. A JSON
document carries that knowledge in every message: keys, quotes, decimal digits and delimiters.
Can JSON data with a schema be compiled to an encoding that is minimal, fast and still has a
canonical identity? And is that encoding anything other than ASN.1 with an inferred schema?

There is no ITU-T Recommendation that maps JSON Schema into ASN.1 the way X.694 maps W3C XML
Schema. X.697 goes the other way, from ASN.1 to JSON.

| Hypothesis | Construction | Comparators | GO if |
|---|---|---|---|
| **H1. Schemaless** | A JSON value type (`CHOICE` of null, boolean, number, string, array, object) under canonical OER and unaligned PER. | CBOR, MessagePack | Expected **STOP**: without a schema there is little to remove. It is measured so the expectation is a number. |
| **H2. Schema-bound** | JSON Schema, JSON Type Definition or a BCIR JSON contract mapped to ASN.1 with the tightest constraints the schema states, then encoded by IF-5's codecs. | Protocol Buffers; JSON text + zstd; CBOR | It is smaller than every comparator on two of three public corpora, and decode plus consumption is no slower than Protocol Buffers on either ISA. |
| **H3. Inferred constraints** | Ranges, sizes and enumerations inferred from a corpus. Every inferred constraint goes behind an **extension marker**, so a value outside it still encodes: X.691's extensibility is the sound fallback. The inferer only proposes; the checker decides. | H2's result | It improves on H2 by a stated margin with zero lossy cases over held-out data. |
| **H4. Canonical identity** | The canonical binary form's digest as the document's content address. | JCS (RFC 8785) | Two documents with equal JSON values get one digest, and unequal values never share one, over a generated corpus with an adversarial key-order and number-spelling set. |

A GO yields a **named BCIR profile**: versioned, with no standards OID, and its own identity
beside JER rather than a replacement for it. Its first users are IF-11's contract registry and
AIS's control records (`BCIR_AI_SYSTEM_ROADMAP.md` §5.2). A STOP records the numbers in the
measurement tree and closes the question until a workload reopens it.

## 6. Native networking, in the driver order

Native networking needs a network device driver, DMA leases and a stack that owns its buffers.
None of that belongs to this phase:
- **virtio-net** joins the driver roadmap's §5.6 row 3, after virtio-blk, on the same virtqueue
  proof. Its first gate is QEMU packet loopback with backpressure and multi-queue.
- **A native user-space network stack** follows over virtio-net with the DMA ownership engine's
  leases. Its codecs are IF-24's, and its socket-free API is IF-25's sans-I/O engines.
- **QUIC and HTTP/2 and /3** wait for a workload.

IF-24 and IF-25 make every protocol above the device run and interoperate on hosted transports
first. That is the platform-neutral rule (master roadmap invariant 5): the direct contract first,
then adapters around it.

## 7. Order, relative to everything else

The sequence below records the original dependencies. Only consumers
of new interface capabilities wait for this phase. Use the joint
tracker for offline builds.

1. **Now: this phase**, IF-1 to IF-25 in order. Stages A and B come first because they decide
   what the rest measures against. IF-19 and IF-20 can move ahead of stages C and D once IF-6
   lands, if certificates are wanted sooner: path validation needs the generated DER backend and
   a provider to verify signatures. Stage G's GEN-0 to GEN-5 have landed; GEN-6 and the ABNF
   importer ride ahead of IF-12, which compiles through them.
2. **Then the foundation phase** (master roadmap §3.1), starting at UC-1. UC-4 and UC-6 lift
   §2's ASCII-first refusals only after protocol qualification.
3. **Then the driver order** (driver roadmap §5.6), alternating one slice at a time with the
   deferred work:
   - the deferred UDSI rows;
   - IF-1S, the standards bodies' corpus;
   - PKCS #12;
   - QUIC and HTTP/2 and /3;
   - SLM-8 to SLM-13;
   - the AI system's AIS-5 to AIS-9.

   virtio-net and the native stack come with driver row 3 and DMA.

## 8. What this roadmap does not claim

- **No superiority is claimed today.** §4.3 says when one may be.
- **No in-tree cryptographic implementation is called secure** without an external review. The
  verified and reference providers carry the production path.
- **No format or protocol is "supported" beyond its declared subset** and its conformance suite.
- **No corpus, test suite or comparator enters the tree without its license reviewed.** Where
  redistribution is unclear, the test fetches by pinned digest. Nothing from material under
  confidentiality terms enters the tree, a commit or a PR.
- **This phase's backend comes before the proposed language and systems programs.** Program
  transformation, reflection, the network layers, the virtual environment and the whole-workload
  benchmark program ([`BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md`](BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md),
  proposed 2026-12-11) consume IF-4 to IF-6's output and change no slice here. Its benchmarks extend
  IF-8, IF-9 and §4.3's claim rule; its NET-n rows map onto IF-24, IF-25 and §6.
