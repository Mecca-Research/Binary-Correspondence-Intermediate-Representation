"""IF-12: ABNF (RFC 5234 with RFC 7405) as a peer front end to ASN.1.

* `reader` -- ABNF-1: the grammar-source reader and its canonical printer;
* `grammar` -- ABNF-2: core rules, resolution, prose bindings and validation;
* `recognize` -- ABNF-3/4: the bounded, streamed, all-alternatives reference recognizer;
* `corpus` -- ABNF-0: the pinned RFC grammar corpus and its census.

docs/BCIR_INTERFACE_PHASE_ROADMAP.md §3.1 is the plan these slices follow.
"""
