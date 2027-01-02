# TLS 1.3 engine (IF-23): a packet for an outside review

Written 2027-01-01 against commit `8f891ed2`. Every line number below is a line of that commit.

What section 7 found was repaired on the same day, and every check that section 6 had as HELD BUT UNTESTED has a
test since then; one condition that no test missed decided nothing and is removed (section 7.4). Sections 6 and 7 say so where it applies: a status that changed names the
state at `8f891ed2` beside the present one. The repairs moved lines of `engine.py`; the numbers stay those of
`8f891ed2`.

This packet is for a reviewer who has not seen this repository. It says what is asked, what the
code is, how to run what holds it, what it has and has not been held to, and where each
requirement of RFC 9846 is held and tested.

## 1. What is asked, and what a verdict would change

The engine in [`bcir/tls/`](../../bcir/tls/) implements TLS 1.3 as RFC 9846 (July 2026) specifies
it. RFC 9846 replaced RFC 8446; the wire protocol is the same, version 0x0304.

The engine is declared **research-grade**. The roadmap row that owns it
([`docs/BCIR_INTERFACE_PHASE_ROADMAP.md`](../BCIR_INTERFACE_PHASE_ROADMAP.md), row IF-23) says why:
nobody outside the project has reviewed it. Until an external review, a production path uses the
hosted provider's TLS and not this engine.

The reviewer is asked for a verdict on four questions.

1. Does the engine do what RFC 9846 requires of the features it implements? Section 6 is the
   project's own answer, sentence by sentence; a reviewer is asked to test that answer, and not to
   take it.
2. Does it refuse, or never offer, what it says it does not implement (section 2.3)?
3. Are the deliberate choices of section 8 acceptable? Each is a place where the RFC leaves room,
   or where two of its sentences pull apart.
4. What is missing from section 5, the list of what has not been done, that a production use
   would need?

A verdict changes one thing: the words "research-grade" in the roadmap row, in `AGENTS.md` and in
the docstring at the top of [`bcir/tls/engine.py`](../../bcir/tls/engine.py). They stay until a
review has been made and its findings are repaired. A review that finds the engine unfit leaves
them, with its reasons recorded.

## 2. Scope and entry points

### 2.1 Files

| File | What it is |
|---|---|
| [`bcir/tls/wire.py`](../../bcir/tls/wire.py) | The handshake messages and extensions, read and written. One reader holds every vector to the bounds of the presentation language. |
| [`bcir/tls/schedule.py`](../../bcir/tls/schedule.py) | The cipher suites, the transcript and the key schedule, over the provider contract. |
| [`bcir/tls/record.py`](../../bcir/tls/record.py) | The record layer: framing, the nonce, the additional data, padding. |
| [`bcir/tls/engine.py`](../../bcir/tls/engine.py) | The client and server state machines. |
| [`bcir/crypto/`](../../bcir/crypto/) | The provider contract (IF-19). Every primitive is a provider's; the engine has none of its own. |
| [`bcir/pkix/`](../../bcir/pkix/) | X.509 and path validation (IF-20), which `PkixVerifier` calls. |
| [`bcir/hosted/net/transport.py`](../../bcir/hosted/net/transport.py) | `TlsStream`: the engine over a socket (IF-25). The engine itself owns no socket and no clock. |

The packet covers the four files of `bcir/tls/`. The providers and the path validation have gates
of their own and are outside it, except where a requirement of RFC 9846 lands in them.

### 2.2 The public interface

All of it is in `bcir.tls.engine`.

- `Client(ClientConfig)` and `Server(ServerConfig)`, both a `Connection`.
- `Client.start(early_data=None)` sends the ClientHello, with 0-RTT data if a ticket allows it.
- `Connection.receive(octets)` takes what the peer sent and returns events.
- `Connection.data_to_send()` returns what must go to the peer.
- `Connection.send(data)`, `close()`, `key_update(request_peer=True)` and
  `exporter(label, context, length)`.
- Events: `HandshakeComplete`, `ApplicationData` (with `early`), `TicketReceived`, `KeyUpdated`,
  `AlertReceived`, `Closed`.
- `Credential` (a chain and its private key), `PkixVerifier` and `PinnedVerifier` (the two ways a
  peer's chain is judged), `Ticket` (what a client keeps to resume with).
- Every refusal is a `TlsError` that names the alert. The connection sends that alert, forgets its
  secrets and raises the error. Any other failure inside the engine becomes `internal_error`.

Randomness and time come from the configuration (`random`, `clock`), so a run can be repeated to
the octet.

### 2.3 What is implemented, and what is refused or never offered

Implemented: the full handshake; HelloRetryRequest with or without a cookie; PSK resumption with
(EC)DHE; 0-RTT data, accepted or rejected and skipped; client authentication in the handshake; the
choice of a certificate by the peer's names, schemes, authorities and filters; middlebox
compatibility mode; KeyUpdate; closing one direction at a time; ALPN; server_name;
record_size_limit (RFC 8449); the exporter. Suites: the two AES-GCM suites and
ChaCha20-Poly1305. Groups: X25519, secp256r1, secp384r1. Signatures in CertificateVerify: ECDSA
over P-256 and P-384, Ed25519, and RSASSA-PSS with either kind of RSA key.

Not implemented. The last column says what was checked on 2027-01-01.

| Feature | What the engine does | How that was checked |
|---|---|---|
| `psk_ke` (a PSK without (EC)DHE) | Lists `psk_dhe_ke` alone. Takes no PSK from a client that does not list it. Refuses a ServerHello that takes a PSK without a key share. | The ClientHello read back; TL-110, TL-147. |
| External PSKs | No interface takes one. The binder key is always the resumption one. | `engine.py:1384`, `1853`. |
| Post-handshake client authentication | Never sends `post_handshake_auth`. Refuses a CertificateRequest after the handshake with `unexpected_message`. | The ClientHello read back; shown by hand (no test sends one). |
| FFDHE groups, X448, secp521r1 | Never listed. A ClientHello of ffdhe2048 alone, or of X448 alone, ends in `handshake_failure`. | The ClientHello read back; shown by hand. |
| Ed448, ecdsa_secp521r1_sha512 | Never listed. | The ClientHello read back. |
| RSASSA-PKCS1-v1_5 in CertificateVerify | Refused with `illegal_parameter`. It is accepted only as a signature inside a certificate. | `test_every_client_refusal_names_its_alert`. |
| CCM suites | Never listed. A ClientHello of them alone ends in `handshake_failure`; a ServerHello that picks one, in `illegal_parameter`. | The two refusal tests. |
| OCSP stapling, certificate types other than X.509, certificate compression, delegated credentials, ECH | Never offered, so a server that answers with one is refused with `unsupported_extension`. In a ClientHello they are passed over. | `engine.py:1407`, `1484`, `1536`. |
| Any version before 1.3 | Never negotiated. A hello of an earlier version is answered with `protocol_version`. | TL-8, TL-15, TL-55, TL-56, TL-146, TL-245. |

## 3. How to run every gate that holds it

Python 3.11 or later. The tests need nothing beyond the standard library: they run on a test
double (section 4.1). The runs over OpenSSL need pyca/cryptography, which CI pins, and an
`openssl` binary.

```sh
# 1. The engine's tests alone (seconds). The list of test names is the fault table's own.
python3 tools/testing/check_tests.py \
  $(python3 -c "import json; print(' '.join(c for c in json.load(open('tools/testing/faults/tls.json'))['command'] if c.startswith('bcir.tests.')))")

# 2. The interop gate, as CI's job `tls-interop` runs it.
python3 -m venv build/tls-venv
build/tls-venv/bin/python -m pip install --disable-pip-version-check cryptography==50.0.1
build/tls-venv/bin/python tools/tls/interop.py --fetch build/tls-sources
build/tls-venv/bin/python tools/tls/interop.py --run build/tls-sources --require-openssl \
  --json-out build/tls-report.json

# 3. The fault table: every row injects one defect and names the test that must notice.
#    The whole table takes tens of minutes.
python3 tools/testing/red_sweep.py --faults tools/testing/faults/tls.json
#    one row: add  --only "TL-261 "

# 4. The engine under the hosted transport and HTTP/1.1, as CI's job `net-transports` runs it.
python3 tools/net/transports.py --fetch build/transport-sources
python3 tools/net/transports.py --run build/transport-sources --require-peers \
  --json-out build/transport-report.json

# 5. The whole quick tier of the Python suite, which includes the above tests.
python3 -m bcir.tests.run_all --tier quick -j 2

# 6. The tests that were written for what this trace found, and their fault table (section 7.4).
python3 tools/testing/check_tests.py \
  $(python3 -c "import json; print(' '.join(c for c in json.load(open('tools/testing/faults/tls-traced.json'))['command'] if c.startswith('bcir.tests.')))")
python3 tools/testing/red_sweep.py --faults tools/testing/faults/tls-traced.json
```

`--fetch` downloads RFC 8448 from rfc-editor.org and refuses it unless its SHA-256 is the pinned
one. The RFC is never stored in the repository. Step 3 edits files of `bcir/tls/` in place, one
defect at a time, and restores them; run it in a clean checkout.

The CI definitions are in [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml): jobs
`tls-interop` and `net-transports`, and the `oracle` jobs that run the Python suite.

## 4. What it has been held to so far

### 4.1 Its own tests

[`bcir/tests/test_tls.py`](../../bcir/tests/test_tls.py). The state machine, the transcript, the
key schedule and the record framing are the real ones. The provider is a labelled test double:
SHA-2 and HMAC from the standard library, the project's Ed25519, the Montgomery ladder of RFC 7748
held to that RFC's known answers, and a keystream with an HMAC tag in the place of the AEAD. Where
pyca/cryptography is installed the same handshakes run over OpenSSL as well.

A reviewer should know what the double means: a test that passes on it says nothing about an AEAD
or about a curve other than X25519.

### 4.2 RFC 8448

[`tools/tls/interop.py`](../../tools/tls/interop.py) replays every trace of RFC 8448 in both
roles. The engine is given the trace's randomness and the peer's records, and each record it sends
must be the trace's, octet for octet. Each secret that the trace prints must be one that the
engine derived. The signatures in the traces are randomized, so the replay signs through a signer
that first verifies the trace's signature over the content that the engine computed.

The traces were made with NSS under RFC 8446. They cover a full handshake, resumption with 0-RTT,
a HelloRetryRequest, client authentication and compatibility mode. They do not cover a peer that
breaks a rule.

### 4.3 OpenSSL in both roles

The same gate runs `openssl s_server` and `openssl s_client` over loopback against the engine:
each suite with each kind of key, a key for RSASSA-PSS alone, a HelloRetryRequest, a P-384 share,
resumption and 0-RTT, client authentication, KeyUpdate, and a peer that speaks TLS 1.2 alone. It
also makes refusals out of the traces and asks for the alert that RFC 9846 names.

OpenSSL is the one live peer. The version is whatever the runner has.

### 4.4 The fault table

[`tools/testing/faults/tls.json`](../../tools/testing/faults/tls.json). Each row is one defect, as
a replacement of text in one of the four files, and the name of the test that must fail when the
defect is there. The sweep applies each row and fails unless that test fails. A row shows that a
check is tested; the absence of a row shows nothing. Section 6 uses the rows as its evidence and
names them `TL-n`.

### 4.5 Two readings against RFC 9846

[`docs/DEVELOPMENT_HISTORY.md`](../DEVELOPMENT_HISTORY.md) has both entries.

- 2026-12-29: each sentence of RFC 9846 with a requirement was read against the code by the
  project, with RFC 8449, RFC 6066 and RFC 4055 beside it.
- 2027-01-01: five readers who did not know each other's work each read one part (the server, the
  client, keys and tickets, records and streams, certificates). Each finding came with a program
  that shows it. The entry lists them; all were repaired.

Both were made by the project. Neither is an outside review.

### 4.6 This trace

Section 6 is a third pass, made by a different method on 2027-01-01: every sentence of sections 4
to 9 and appendices C, D and E that carries a BCP 14 keyword was taken from the RFC's text by a
script, and each was traced to a line and to a test. Where no fault row names a check, the check
was taken out of a copy of the tree and the tests and the interop gate were run; a check that
nothing missed is marked HELD BUT UNTESTED. Section 7 says what this pass found, and 7.4 what was done
about it on the same day.

## 5. What has not been done

- **No outside review.** Everything in section 4 is the project's own work.
- **No side-channel analysis.** The engine is Python. Python is not constant time, and nothing
  here claims that it is. Binders and Finished values are compared with `hmac.compare_digest`;
  that is the whole of it. The provider contract has a constant-time gate for the primitives of
  its providers, which says nothing about this engine.
- **Secrets are dropped, not erased.** Python cannot overwrite octets. Where the RFC asks that a
  secret be erased, the engine makes it unreachable and no more.
- **No formal model.** There is no symbolic or computational model of the handshake, and no
  model checking or state-machine learning of the implementation.
- **No second implementation's test suite.** tlsfuzzer, BoringSSL's BoGo, TLS-Attacker and
  TLS-Anvil have not been run against it.
- **No fuzzing of the engine.** No campaign feeds random or mutated records and messages to the
  state machines or to the readers of `wire.py`.
- **One live peer.** OpenSSL. Not NSS, BoringSSL, GnuTLS, Go or rustls. The replay of RFC 8448 is
  a replay and not a live exchange.
- **No run across a real network.** Loopback only. Middlebox compatibility mode is held to its
  octets and not to any middlebox.
- **No analysis of denial of service** beyond the bounds that the code names (the size of a
  handshake message, the number of dummy change_cipher_spec records, the store of tickets, the
  skipped early data).
- **The trace of section 6 has limits.** It covers sentences with a BCP 14 keyword in sections 4
  to 9 and appendices C, D and E. It does not cover sections 1 to 3, 10 and 11, or appendices A,
  B and F. A requirement written without a keyword, such as a formula of the key schedule, is
  held by RFC 8448's traces or not at all. RFC 8449, RFC 6066, RFC 7301 and RFC 7685 were not
  traced here. What lands in `bcir/crypto/` and `bcir/pkix/` was followed to the call and not
  into those packages.
- **"Untested" was asked of two gates only:** the tests of `test_tls.py` and the interop gate.
  The transport's tests and gate were not asked.
- **Deterministic ECDSA** (Appendix C.3 recommends it) is the provider's matter and was not looked
  at.

## 6. The requirement table

How to read it.

- **Clause** is the section of RFC 9846. Sentences of one paragraph that are held at one place
  share a row.
- **Where** gives a file, a function where it helps, and lines. `E` is `bcir/tls/engine.py`, `W`
  is `wire.py`, `R` is `record.py`, `S` is `schedule.py`, `P` is `bcir/crypto/provider.py`.
- **Tests**: `TL-n` is a row of the fault table, which names its test. `TT-n` is a row of
  [`tools/testing/faults/tls-traced.json`](../../tools/testing/faults/tls-traced.json), whose tests are in
  [`bcir/tests/test_tls_traced.py`](../../bcir/tests/test_tls_traced.py): they were written after this trace, for
  what it found (section 7.4). `gate` is
  `tools/tls/interop.py`. A test is named where no row exists: `T-client` and `T-server` are
  `test_every_client_refusal_names_its_alert` and `test_every_server_refusal_names_its_alert`,
  `T-hello` is `test_a_client_hello_has_what_it_needs_before_it_is_answered`, `T-record` is
  `test_the_record_layer_refuses_before_it_buffers_and_strips_padding`, `T-keys` is
  `test_a_failed_connection_keeps_no_secret_and_no_ticket`, `T-update` is
  `test_a_key_update_is_asked_for_once_and_answered_once`, `T-auth` is
  `test_client_authentication_key_update_and_compatibility_mode`, `T-retry` is
  `test_a_retry_then_resumption_with_early_data_accepted_rejected_and_used_once`, `T-early` is
  `test_early_data_go_by_the_ticket_they_came_under`, `T-full` is
  `test_a_full_handshake_carries_data_both_ways_on_every_suite`. "removed" means that the check was
  taken out of a copy of the tree and that test, or the gate, failed. "added" means the reverse: a
  refusal that the clause forbids was put in, and the test failed.
- **Status**: HELD AND TESTED; HELD BUT UNTESTED (the engine does it, and no test of the two gates
  would fail if it did not); NOT HELD; NOT IMPLEMENTED (the feature is refused or never offered,
  section 2.3); NOT BINDING (the sentence is about another version, a middlebox, a future
  specification or a stateless server); CALLER (the sentence binds the application).

### 6.1 Section 4 and 4.2: order, negotiation, the hellos

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| 4 | Messages go out in the order of the handshake. | `E:1192`, `E:1653` (the tables of states), `E:1913-2013`, `E:1550-1596` | `T-full`; gate (traces) | HELD AND TESTED |
| 4 | A message out of order ends the handshake with `unexpected_message`. | `E:1018-1026` `_message` | TL-54 | HELD AND TESTED |
| 4.2.1 | No group in common ends in `handshake_failure` or `insufficient_security`. | `E:1736-1738` | `T-hello` (removed) | HELD AND TESTED |
| 4.2.1 | A server that takes a PSK takes a mode that the client listed. | `E:1732` | TL-110 | HELD AND TESTED |
| 4.2.1 | A group chosen without a usable share is answered with a HelloRetryRequest. | `E:1736-1749`, `E:1778-1780` | TL-137, TL-138; `T-retry` | HELD AND TESTED |
| 4.2.1 | No set of parameters in common ends in `handshake_failure`. | `E:1723-1724`, `E:1766-1767` | `T-server` ("no suite in common"); `T-hello` (removed) | HELD AND TESTED |
| 4.2.2 | The ClientHello is the client's first message. | `E:1222-1267`; the server starts in `wait_ch` (`E:1643`) | TL-54 | HELD AND TESTED |
| 4.2.2 | After a retry the ClientHello is the first one again, but for the listed changes. | `E:1446-1479`, `E:1296-1355`; the server holds random, session id and suites (`E:1818-1823`) | gate (the retry trace, client role); TL-59 | HELD AND TESTED; see 8.5 |
| 4.2.2 | A ClientHello at any other time ends in `unexpected_message`. | `E:1018-1035` (no state takes one again) | `test_a_message_out_of_its_place_is_unexpected` | HELD AND TESTED |
| 4.2.2 | Renegotiation begun under an earlier version keeps that version. | | | NOT BINDING |
| 4.2.2 | `legacy_version` is 0x0303; a server refuses any other with `protocol_version`. | sent `E:1371-1372`; refused `E:1678-1681` | gate; TL-144 | HELD AND TESTED |
| 4.2.2 | In compatibility mode the session id is 32 fresh octets; otherwise it is empty. | `E:1240` | `T-auth` | HELD AND TESTED |
| 4.2.2 | A session id cached from an earlier version is sent again. | | | NOT BINDING |
| 4.2.2 | Suites that the server does not know are passed over. | `E:1720` | `T-hello`, `T-server` (a refusal added for them is noticed) | HELD AND TESTED |
| 4.2.2 | A client that tries a PSK lists a suite of the PSK's hash. | `E:1274-1275` `_usable` | TL-155 | HELD AND TESTED |
| 4.2.2 | The compression list is one octet, zero; a server refuses another with `illegal_parameter`. | sent `E:1376`; refused `E:1682-1683` | TL-57 | HELD AND TESTED |
| 4.2.2 | Extensions that the server does not know are passed over. | `W:255` (only known kinds are judged) | `test_extensions_are_held_to_the_messages_the_standard_allows` (removed); gate (a refusal added for them is noticed) | HELD AND TESTED |
| 4.2.2 | A hello of an earlier version is checked for its form. | `W:479-491` answers with `protocol_version` | TL-15, TL-55, TL-245 | NOT IMPLEMENTED |
| 4.2.3 | The ServerHello's `legacy_version` is 0x0303; a client refuses another with `protocol_version`. | sent `E:1945-1946`; refused `E:1395-1398` | TL-35 | HELD AND TESTED |
| 4.2.3 | The server's random is 32 fresh octets, made apart from the client's. | `E:1938` | gate (removed) | HELD AND TESTED |
| 4.2.3 | A server that negotiates 1.2 or below writes the downgrade sentinel. | never negotiates them | | NOT IMPLEMENTED |
| 4.2.3 | A session id that is not echoed ends in `illegal_parameter`. | `E:1399-1400`; echoed `E:1948`, `E:1892` | TL-32 | HELD AND TESTED |
| 4.2.3 | A suite that was not offered ends in `illegal_parameter`. | `E:1403-1406` | TL-33 | HELD AND TESTED |
| 4.2.3 | The compression method is 0; another ends in `illegal_parameter`. | `E:1401-1402`; sent `E:1950` | TL-34 | HELD AND TESTED |
| 4.2.3 | A ServerHello carries only what sets up the keys and the version, and always `supported_versions`. | sent `E:1940-1944`; read `W:552-554`, `W:255`, `E:1407-1409` | TL-8, TL-7, TL-37 | HELD AND TESTED |
| 4.2.3 | The random is looked at first, to tell a HelloRetryRequest. | `E:1389`, `W:508-509`, `E:1410` | TL-40, TL-262 | HELD AND TESTED |
| 4.2.3 | A client that is answered with 1.2 or below checks the last eight octets of the random. | `W:526-531`, `W:541-554` | TL-9, TL-146 | HELD AND TESTED |
| 4.2.3 | What binds a client of TLS 1.2, or a legacy client in renegotiation. | | | NOT BINDING |
| 4.2.4 | A HelloRetryRequest carries `supported_versions`, and nothing that was not offered but a cookie. | sent `E:1885-1888`; read `W:554`, `E:1407-1409` | TL-8, TL-37; `T-retry` (removed) | HELD AND TESTED |
| 4.2.4 | The client checks its fields as a ServerHello's, the version first. | `E:1391-1409` | TL-32 to TL-36 | HELD AND TESTED |
| 4.2.4 | A retry that would change nothing ends in `illegal_parameter`. | `E:1449-1450` | TL-41 | HELD AND TESTED |
| 4.2.4 | A second retry ends in `unexpected_message`. | `E:1389-1390` | TL-40, TL-262 | HELD AND TESTED |
| 4.2.4 | The client acts on every extension of the retry and sends a second ClientHello. | `E:1446-1479` | `T-retry`; gate | HELD AND TESTED |
| 4.2.4 | The server keeps the suite of its retry. | `E:1721-1722` | TL-139 | HELD AND TESTED |
| 4.2.4 | The client holds the ServerHello to the suite of the retry, with `illegal_parameter`. | `E:1413-1414` | TL-140 | HELD AND TESTED |
| 4.2.4 | After a retry no PSK of another hash is offered. | `E:1470-1474` | TL-143 | HELD AND TESTED |
| 4.2.4 | The version of the retry stays; a change ends in `illegal_parameter`. | `E:1392-1394` (one version is ever taken); sent `E:1885`, `E:1944` | TL-36 | HELD AND TESTED |

### 6.2 Section 4.3: extensions

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| 4.3 | Nothing follows an extension's structure; what does ends in `decode_error`. | `W:121-123` `Reader.done`, called at `E:1146`, `E:1459`, `E:1605`, `E:1675`, `E:1716`, `E:1830`, `W:325`, `W:339`, `W:350`, `W:356` | TL-4 for the reader; TT-9 to TT-18 for the calls | HELD AND TESTED |
| 4.3 | No answer to an extension that was not sent; one that comes ends in `unsupported_extension`. | sent `E:1940-1944`, `E:1961-1978`; read `E:1407-1409`, `E:1484-1485`, `E:1536-1538`, `E:2033-2035` | TL-37, TL-45, TL-201, TL-202 | HELD AND TESTED |
| 4.3 | A known extension in a message that does not allow it ends in `illegal_parameter`. | `W:193-217`, `W:255-256` | TL-7, TL-230 | HELD AND TESTED |
| 4.3 | `pre_shared_key` is the last extension of a ClientHello. | sent `E:1369-1370`; checked `E:1685-1686` | TL-75, TL-58 | HELD AND TESTED |
| 4.3 | No extension twice in one block. | `W:252-253`; written from a mapping (`E:1298`) | TL-6 | HELD AND TESTED |
| 4.3.1 | A ClientHello lists every version that the client will take. | `E:1309` (0x0304 alone) | gate | HELD AND TESTED |
| 4.3.1 | Without the extension a server that has 1.2 negotiates it. | answered with `protocol_version`, `W:490-491` | TL-55 | NOT IMPLEMENTED |
| 4.3.1 | With the extension the server goes by it alone, and passes over versions it does not know. | `E:1673-1677` | TL-56 for a list without 1.3; TT-21 for a list with other versions beside it | HELD AND TESTED |
| 4.3.1 | A server that negotiates an earlier version sets the old field and sends no extension. | | | NOT IMPLEMENTED |
| 4.3.1 | A server that negotiates 1.3 says 0x0304 in the extension and 0x0303 in the old field. | `E:1944-1946` | gate | HELD AND TESTED |
| 4.3.1 | The client reads the extension before the rest and goes by it alone. | `W:552-554`, `E:1392` | TL-8, TL-36 | HELD AND TESTED |
| 4.3.1 | A version that was not offered, or one before 1.3, ends in `illegal_parameter`. | `E:1392-1394` | TL-36 | HELD AND TESTED |
| 4.3.2 | The client copies the cookie of a retry into its second ClientHello. | `E:1456-1459`, `E:1316-1317` | `T-server` (a cookie retry); TL-61 | HELD AND TESTED |
| 4.3.2 | No cookie in the first ClientHello of a later connection. | the cookie is the connection's own (`E:1181`); a server refuses one it did not ask for (`E:1814-1815`) | TL-62 | HELD AND TESTED |
| 4.3.2 | A stateless server passes over a change_cipher_spec before the second hello. | the server keeps state (`E:1904`) | | NOT BINDING |
| 4.3.3 | The key of a certificate is of the kind that the scheme signs with. | `E:191-203` `_fits` | TL-31, TL-191 | HELD AND TESTED |
| 4.3.3 | A client that wants a certificate sends `signature_algorithms`. | `E:1310` (always) | gate | HELD AND TESTED |
| 4.3.3 | A server that would show a certificate to a client without it answers `missing_extension`. | `E:1690-1694`, `E:1753-1756` | TL-132, TL-133; `T-hello` (removed) | HELD AND TESTED |
| 4.3.3 | RSASSA-PSS: the salt is as long as the digest; the key is of the kind that the scheme names; a key's own parameters are the signature's. (How a certificate encodes them is IF-20's.) | `E:57-67`, `E:199-202`, `E:1089-1090`, `E:1098-1100` | TL-191; gate (OpenSSL, both kinds of RSA key) | HELD AND TESTED |
| 4.3.3 | Schemes over SHA-1 are listed last, and are not negotiated for a handshake. | `E:845`; absent from `E:57-67` and `E:80-90` | TL-254 | HELD AND TESTED |
| 4.3.3 | A server sends a chain signed over SHA-1 only where it can send no other. | `E:305-318` `_select` | TL-216, TL-243 | HELD AND TESTED |
| 4.3.3 | The unallocated pairs of 1.2, MD5, SHA-224 and DSA are never offered. | `E:57-79`; a list is held to what runs (`E:809-823`) | TL-203 | HELD AND TESTED |
| 4.3.3 | The rules for a peer that negotiates 1.2. | | | NOT BINDING |
| 4.3.4 | The authorities that a peer names guide the choice of a certificate. | `E:321-331`, `E:312` | TL-219, TL-225, TL-234 | HELD AND TESTED |
| 4.3.5 | `oid_filters` comes in a CertificateRequest alone. | `W:213`, `W:255`; the server never sends it (`E:2015-2020`) | TL-7 | HELD AND TESTED |
| 4.3.5 | The client's certificate has every extension and value that is asked for and known; unknown ones are passed over. | `E:334-353`, `E:282-288`, `E:303` | TL-215, TL-222, TL-224 | HELD AND TESTED |
| 4.3.5 | No OID twice; never anyExtendedKeyUsage. | `W:427-428`; `E:351-352` | TL-226, TL-223 | HELD AND TESTED |
| 4.3.6 | Post-handshake authentication. | section 2.3 | | NOT IMPLEMENTED |
| 4.3.7 | No group twice in the list. | sent `E:821`; read `W:317-318` | TL-206, TL-145 | HELD AND TESTED |
| 4.3.7 | A client does not act on the server's list before the handshake is complete. | the engine never acts on it; since the repair it is the caller's in `peer_groups` once `Connection._complete` has run, and never after a failure | TT-32, TT-33 | HELD AND TESTED since the repair; NOT HELD at `8f891ed2` for a caller that read it (7.2) |
| 4.3.7 | A server that prefers another group than the share's says which groups it has. | `E:1962-1967` | TL-148 | HELD AND TESTED |
| 4.3.8 | Each share is for a listed group, in the list's order; none twice; each drawn by itself. | sent `E:1231-1238`, `E:1061-1068`; checked `E:1700-1709`, `W:330-331` | TL-208, TL-209, TL-136, TL-135, TL-241, TL-242, TL-77 | HELD AND TESTED |
| 4.3.8 | A share is used on one connection; a peer's reuse is tolerated. | drawn per connection (`E:1238`, `E:1937`), dropped after use (`E:1436`); nothing of a peer's share is remembered | `T-keys` (removed) | HELD AND TESTED |
| 4.3.8 | A retry's group is one that was listed and had no share; else `illegal_parameter`. | `E:1452-1455` | TL-42 for the second half; TT-19 for the first | HELD AND TESTED |
| 4.3.8 | The second ClientHello has one share, for the group of the retry. | `E:1465-1466`; checked `E:1740-1745` | TL-138 | HELD AND TESTED |
| 4.3.8 | The server's share is of a group that the client listed and shared; the client checks it, also against the retry. | sent `E:1736-1749`, `E:1943`; checked `E:1432-1434` | TL-38 | HELD AND TESTED |
| 4.3.8 | No key share with `psk_ke`. | | | NOT IMPLEMENTED |
| 4.3.8.1 | A finite-field share is within its range. | | | NOT IMPLEMENTED |
| 4.3.8.2 | A point of a NIST curve is checked to be on the curve. | `P:484-490`, `P:195-200`; mapped to `illegal_parameter` at `E:1070-1083` | the provider's own tests (`test_crypto.py`); `T-client` for the mapping | HELD AND TESTED |
| 4.3.9 | A client that offers a PSK sends its modes; a server aborts without them. | sent `E:1318`; refused `E:1729-1730` | TL-64 | HELD AND TESTED |
| 4.3.9 | No mode is taken that was not listed; no ticket is given that the listed modes cannot use. | `E:1732`; `E:2064` | TL-110, TL-111 | HELD AND TESTED |
| 4.3.9 | The server never sends the extension. | not written (`E:1940-1978`); refused on receipt `W:211`, `W:255` | TL-7 | HELD AND TESTED |
| 4.3.9 | With `psk_dhe_ke` both sides send key shares. | `E:1302`, `E:1943`; a PSK answered without one is refused (`E:1426-1431`) | TL-147 | HELD AND TESTED |
| 4.3.10 | Early data come with both `pre_shared_key` and `early_data`, under the first PSK. | `E:1244-1252`, `E:1307-1308`, `E:1330-1337` | TL-130, TL-257 | HELD AND TESTED |
| 4.3.10 | The server checks the ticket's age; outside the window it goes on without 0-RTT. | `E:1863-1865`, `E:1786` | TL-67 | HELD AND TESTED |
| 4.3.10 | Early data that are not taken are skipped, by trial decryption or up to the second hello, within a bound. | `E:947-953`, `E:967-973`, `E:1905-1912`, `E:2011-2012` | TL-68, TL-123 to TL-127 | HELD AND TESTED |
| 4.3.10 | No `early_data` in a ClientHello after a retry. | `E:1307`, `E:1467-1469`; refused `E:1824-1825` | `T-early` (removed); TL-60 | HELD AND TESTED |
| 4.3.10 | Early data are taken only under the first PSK, with its version, suite and protocol. | `E:1782-1795` | TL-118 to TL-122 | HELD AND TESTED |
| 4.3.10 | A record of accepted early data that does not open ends in `bad_record_mac`. | `R:125-128` (one line for every key) | `T-record` for the line; no test has a server in that state | HELD AND TESTED for the line |
| 4.3.10 | Early data are not sent again by the implementation. | nothing is resent; they are dropped at `E:1595` | `T-retry` | HELD AND TESTED |
| 4.3.11 | External PSKs. | | | NOT IMPLEMENTED |
| 4.3.11 | The PSK taken and the suite agree in their hash. | `E:1846-1849` | `test_the_suite_of_a_retry_stays_and_a_psk_goes_with_its_hash` (removed) | HELD AND TESTED |
| 4.3.11 | The client keeps the server's name with the PSK. | `E:1608-1620`, `E:1276` | TL-156 | HELD AND TESTED |
| 4.3.11 | Identities that are not known are passed over; with none, the handshake is a full one. | `E:1838-1849`, `E:1866`, `E:1752` | TL-161, TL-162; `test_a_clients_alert_goes_under_the_key_that_the_server_reads` (a server that knows no ticket) | HELD AND TESTED |
| 4.3.11 | The binder of the PSK taken is checked; a bad one aborts. One binder is checked. | `E:1850-1865` | TL-65, TL-263 | HELD AND TESTED |
| 4.3.11 | The client checks the identity taken, the suite's hash and the key share, with `illegal_parameter`. | `E:1417-1431` | TL-142, TL-141, TL-147 | HELD AND TESTED |
| 4.3.11 | Early data accepted means identity 0. | one identity is offered; `E:1504-1509` | TL-112 | HELD AND TESTED |
| 4.3.11.1 | A ticket is not used past its lifetime. | `E:1287-1294`, `E:1470-1474` | TL-157, TL-260 | HELD AND TESTED |
| 4.3.11.3 | A server that takes early data sends its flight at once. | `E:1913-2013` (the flight is written before any early data is read) | `T-retry`, `T-early` | HELD AND TESTED |

### 6.3 Sections 4.4 to 4.6: server parameters, authentication, EndOfEarlyData

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| 4.4.1 | EncryptedExtensions follows the ServerHello at once. | `E:1979`; the client waits for it (`E:1444`, `E:1195`) | TL-54; gate | HELD AND TESTED |
| 4.4.1 | An extension that is not allowed there ends in `illegal_parameter`. | `W:561-565`, `W:255-256` | TL-7 | HELD AND TESTED |
| 4.4.2 | A CertificateRequest follows EncryptedExtensions. | `E:1981-1986`; `E:1196` | `T-auth` | HELD AND TESTED |
| 4.4.2 | Its context is empty in the handshake. | sent `E:2020`; a filled one refused `E:1515-1516` | TT-1 | HELD AND TESTED |
| 4.4.2 | It carries `signature_algorithms`. | sent `E:2016`; one without it refused with `missing_extension` `E:1517-1519` | TT-2 | HELD AND TESTED |
| 4.4.2 | The client passes over extensions that it does not know. | `W:255` | `test_extensions_are_held_to_the_messages_the_standard_allows` (removed); no test sends one through the engine | HELD AND TESTED at the reader |
| 4.4.2 | No CertificateRequest where a PSK authenticates. | `E:1981-1986`; the client does not wait for one (`E:1511`) | `test_a_session_is_resumed_as_the_server_would_authenticate_its_client_now` (removed) | HELD AND TESTED |
| 4.5.1 | The server sends a Certificate unless a PSK authenticates. | `E:1981-1990` | `T-full` | HELD AND TESTED |
| 4.5.1 | The client sends one exactly when asked, empty if it has none that fits, and a Finished in any case. | `E:1564-1586` | `T-auth` (removed) | HELD AND TESTED |
| 4.5.1 | The server's context is empty. | sent `E:1988`; checked `E:1532-1533` | TL-44 | HELD AND TESTED |
| 4.5.1 | The client's context is the request's. | sent `E:1575`; checked `E:2031-2032` | TT-3 | HELD AND TESTED |
| 4.5.1 | Extensions of a Certificate answer ones of the ClientHello, or of the request. | `E:1536-1538`; `E:2033-2035` | TL-201, TL-202 | HELD AND TESTED |
| 4.5.1 | The sender's certificate is first; the rest may be in any order or be more than a path needs. | `E:246-257`; `E:154-168`, `E:425-427` | TL-248 to TL-250 | HELD AND TESTED |
| 4.5.1 | Raw public keys and OpenPGP certificates. | section 2.3 | | NOT IMPLEMENTED |
| 4.5.1 | The server's list is never empty. | `E:254-255`; checked `E:1534-1535` | TL-192, TL-43 | HELD AND TESTED |
| 4.5.1.1 | OCSP status in a Certificate. | section 2.3 | | NOT IMPLEMENTED |
| 4.5.1.1 | `status_request_v2` in a ClientHello is tolerated and not acted on. | an unknown extension, `W:255` | as 4.2.2 | HELD AND TESTED |
| 4.5.1.2 | The certificate is X.509v3. | `E:174-175` | TL-188 | HELD AND TESTED |
| 4.5.1.2 | The end-entity key may sign: digitalSignature where key usage is present, and a key that a scheme takes. | `E:176-183`, `E:191-203` | TL-189, TL-190, TL-31 | HELD AND TESTED |
| 4.5.1.2 | A chain issued by a listed authority is preferred; `oid_filters` is met. | `E:312`; `E:303` | TL-219; TL-215, TL-222 | HELD AND TESTED |
| 4.5.1.2 | A client that knows the server by name sends `server_name`. | `E:1299-1300` | TL-180, TL-181 | HELD AND TESTED |
| 4.5.1.2 | Every certificate sent is signed by a scheme that the peer lists, where such a chain exists; a fallback chain has no SHA-1 unless the peer lists it. | `E:305-311`, `E:210-237` | TL-216, TL-218, TL-221, TL-227, TL-228 | HELD AND TESTED |
| 4.5.1.2 | A chain that cannot be accepted ends in an alert about certificates. | `E:359-366`, `E:433-441` | TL-193 to TL-199 | HELD AND TESTED |
| 4.5.1.3 | An empty server Certificate ends in `decode_error`. | `E:1534-1535` | TL-43 | HELD AND TESTED |
| 4.5.1.3 | An empty client Certificate is accepted or answered with `certificate_required`. | `E:2037-2041` | TL-69 | HELD AND TESTED |
| 4.5.1.3 | A certificate that would be validated over MD5 ends in `bad_certificate`; so, here, does one over SHA-1. | `E:435-438` | TL-199 | HELD AND TESTED |
| 4.5.2 | CertificateVerify follows a Certificate that is not empty, and precedes the Finished. | `E:1991-1993`, `E:1578-1582`; states `E:1199`, `E:1542`, `E:1659`, `E:2046` | TL-54; `T-auth` | HELD AND TESTED |
| 4.5.2 | Its scheme is one that the peer listed and that fits the key. | chosen `E:302`; checked `E:1093-1096` | TL-30, TL-31 | HELD AND TESTED |
| 4.5.2 | No SHA-1 and no RSASSA-PKCS1-v1_5 in it. | `E:57-67`, `E:1093` | `T-client` ("RSASSA-PKCS1-v1_5 in a CertificateVerify") | HELD AND TESTED |
| 4.5.2 | The signature is verified; a bad one ends in `decrypt_error`. | `E:1097-1106` | TL-29 | HELD AND TESTED |
| 4.5.3 | The Finished is verified; a bad one ends in `decrypt_error`. | `E:1111-1114` | TL-28 | HELD AND TESTED |
| 4.5.3 | What follows a Finished goes under the application key. | `E:1999`, `E:1587` | `T-full`; gate | HELD AND TESTED |
| 4.6 | The client sends EndOfEarlyData exactly when the server took early data. | `E:1556-1559` | `T-retry`, `T-early` (removed) | HELD AND TESTED |
| 4.6 | A server never sends it; a client that gets it answers `unexpected_message`. | no state of the client takes it (`E:1192-1201`, `E:1018-1026`) | `test_a_message_out_of_its_place_is_unexpected` | HELD AND TESTED |

### 6.4 Section 4.7: after the handshake

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| 4.7.1 | A client that does not resume passes over a NewSessionTicket. | the engine resumes | | NOT BINDING |
| 4.7.1 | A ticket is resumed under a suite of the same hash. | `E:1274-1275`, `E:1421-1422`, `E:1846-1849` | TL-155, TL-141 | HELD AND TESTED |
| 4.7.1 | A client resumes only where the name is valid for the certificate of the first handshake, and under the same name. | `E:1276`, `E:1281-1285` | TL-156, TL-160 | HELD AND TESTED |
| 4.7.1 | The name told of a resumption is the one of its own ClientHello. | `E:2001` | `test_a_resumption_is_told_under_the_name_of_its_own_hello` | HELD AND TESTED |
| 4.7.1 | A server gives no lifetime past seven days. | `E:2062-2063` | TL-169 | HELD AND TESTED |
| 4.7.1 | A client uses no ticket past seven days, whatever its lifetime says. | `E:1287-1294`; a lifetime past seven days is refused at `W:666-667` | TL-158, TL-10 | HELD AND TESTED; see 8.1 |
| 4.7.1 | `ticket_age_add` is fresh for each ticket. | `E:2071` | gate (removed) | HELD AND TESTED |
| 4.7.1 | Each ticket of a connection has its own nonce. | `E:2072-2073` | TT-6 | HELD AND TESTED |
| 4.7.1 | The client passes over extensions of a ticket that it does not know. | `W:255`, `E:1601-1605` | `test_extensions_are_held_to_the_messages_the_standard_allows` (removed); no test sends one through the engine | HELD AND TESTED at the reader |
| 4.7.1 | More early data than the ticket allows end in `unexpected_message`. | `E:995-999` | TL-115, TL-116 | HELD AND TESTED |
| 4.7.1 | What a certificate once authenticated has a limited life (recommended). | seven days from the certificate: `E:1287-1294`, `E:1843`, `E:2062` | TL-158, TL-162, TL-167 to TL-170 | HELD AND TESTED |
| 4.7.2 | Post-handshake authentication. | section 2.3 | | NOT IMPLEMENTED |
| 4.7.2 | A CertificateRequest after the handshake, to a client that did not offer it, ends in `unexpected_message`. | `E:1030-1035`, `E:1018-1026` | `test_a_message_out_of_its_place_is_unexpected` | HELD AND TESTED |
| 4.7.3 | A KeyUpdate before the Finished ends in `unexpected_message`. | `E:1021-1025` | `T-update` (removed) | HELD AND TESTED |
| 4.7.3 | After a KeyUpdate the sender uses the next key; it goes under the old one. | `E:1049-1057` | `T-update`; gate (OpenSSL) | HELD AND TESTED |
| 4.7.3 | The receiver moves its key; no record under the new key is taken before the KeyUpdate. | `E:1037-1042`, `E:907-915` | `T-update`; TL-51 | HELD AND TESTED |
| 4.7.3 | A request field other than 0 or 1 ends in `illegal_parameter`. | `W:671-677` | TL-11 | HELD AND TESTED |
| 4.7.3 | A request is answered once, before the next application data. | `E:880-882`, `E:1041`, `E:1044-1047` | TL-72, TL-88, TL-89, TL-91 | HELD AND TESTED |
| 4.7.3 | No second request before the peer has answered. | `E:1047`, `E:1040` | TL-87, TL-92 | HELD AND TESTED |
| 4.7.3 | A sender stops at 2^48-1 updates and then leaves a request unanswered; a receiver does not count. | `E:718-719`, `E:873`, `E:880`; nothing counts the peer's (`E:1037-1042`) | TL-84, TL-85, TL-86, TL-90; `T-update` (a count added for the peer's is noticed) | HELD AND TESTED |

### 6.5 Section 5: records

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| 5 | An unprotected change_cipher_spec of one octet 0x01, between the first ClientHello and the peer's Finished, is dropped. | `E:924-936` | `T-auth`; gate (the compatibility trace); TL-48 | HELD AND TESTED, to a declared bound; see 7.3 |
| 5 | Another value, or a protected one, ends in `unexpected_message`. | `E:929`; `R:139-140` | TL-47, TL-21 | HELD AND TESTED |
| 5 | One before the first ClientHello is an unexpected record. | `E:930` | TL-49 | HELD AND TESTED |
| 5 | One after the peer's Finished is an unexpected record. | `E:931` | TT-4 | HELD AND TESTED |
| 5 | No record type is sent that the document does not define; an unexpected one ends in `unexpected_message`. | `E:862-866`; `R:57-58` | TL-17 | HELD AND TESTED |
| 5.1, 5.2, 6 | Once protection has started, a record is a protected one, and an alert goes as the state of the connection says. | `Connection._alert_in_the_clear` since the repair: an alert in the clear is read by a server that reads under the client's handshake key and has opened nothing under it, and by nobody else once a read key is in use. At `8f891ed2`, `E:937` took one for as long as the handshake was not complete | TT-28 to TT-31 | HELD AND TESTED since the repair; NOT HELD at `8f891ed2` (7.1) |
| 5.1 | No other record between the fragments of a handshake message. | `E:956-957` | TL-52 | HELD AND TESTED; a change_cipher_spec is excepted, see 8.2 |
| 5.1 | No handshake message spans a change of key; the receiver checks it, with `unexpected_message`. | `E:907-910` | TL-51 | HELD AND TESTED |
| 5.1 | The messages before a change of key end their record. | each is a flight of its own: `E:1256`, `E:1479`, `E:1558`, `E:1900`, `E:1954`, `E:1051`; a Finished ends its flight (`E:1585-1586`, `E:1996-1997`) | gate (traces) | HELD AND TESTED |
| 5.1 | No handshake fragment of no octets. | sent `E:888-895`; refused `E:959-960` | TL-50 | HELD AND TESTED |
| 5.1 | An alert record holds one alert. | sent `E:858-860`; read `E:975-979` | TL-99; `T-client` ("an alert of three octets") | HELD AND TESTED |
| 5.1 | The record version is 0x0303, and 0x0301 for a first ClientHello; it is not judged on receipt. | `E:1256`, `E:862`, `R:114`; `R:53-61` | gate (removed) | HELD AND TESTED |
| 5.1 | A fragment is at most 2^14 octets; a longer one ends in `record_overflow`. | sent `E:892`; refused `E:943-944` | `T-client` ("a plaintext record past 2^14") | HELD AND TESTED |
| 5.1 | Application data are never written without protection. | `E:741-745`, `E:1257-1266` | `T-update` (removed) | HELD AND TESTED |
| 5.2 | A protected record is at most 2^14 + 256 octets; a longer one ends in `record_overflow`. | sent `R:107-108`; refused `R:59-60` | TL-16 | HELD AND TESTED |
| 5.2 | A record that does not open ends in `bad_record_mac`. | `R:125-128` | `T-record`; TL-19 | HELD AND TESTED |
| 5.2, 5.3 | The AEAD adds at most 255 octets, and its nonce is at least 8 octets long. | a tag of 16 octets (`R:26`), a nonce of 12 (`S:47`), for each suite of `S:39-46` | by construction; gate | HELD AND TESTED |
| 5.3 | The sequence number starts at zero with each key and never wraps. | `R:84`, `E:903-905`; `R:97-103`, `E:868-877` | TL-18, TL-78; `test_a_key_protects_the_records_that_its_cipher_allows_and_no_more` (removed) | HELD AND TESTED |
| 5.4 | Padding is zero octets. | `R:106` (the engine sends none) | `T-record` | HELD AND TESTED |
| 5.4 | A handshake or alert record without content ends in `unexpected_message`. | `E:959-960`, `E:976-977` | TL-50, TL-99 | HELD AND TESTED |
| 5.4 | The scan for the content type stays inside the opened text; a text of zeros alone ends in `unexpected_message`. | `R:132-137` | TL-20; `T-record` | HELD AND TESTED |
| 5.4 | The inner plaintext is at most 2^14 + 1 octets. | sent `R:107-108`, `E:883-886`; refused `R:130-131` | TL-22 | HELD AND TESTED |
| 5.5 | A key is updated, or the connection closed, before its limit; early data stay under it. | `E:868-877`, `R:109-112`, `S:35-46` | TL-78 to TL-84 | HELD AND TESTED |
| 5.5 | A receiver does not hold its peer to the limit. | `R:91-95` (no check) | `test_a_key_protects_the_records_that_its_cipher_allows_and_no_more` (a check added for it is noticed) | HELD AND TESTED |

### 6.6 Section 6: alerts

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| 6 | A closure alert is told to the application as the end of the data. | `E:981-990` | TL-95, TL-261 | HELD AND TESTED |
| 6 | After an error alert nothing more is sent or read. | `E:991-993`, `E:689-691`, `E:741-745` | TL-101, TL-74 | HELD AND TESTED |
| 6 | A failed connection forgets its secrets and keys, and the PSKs of its tickets where it can. | `E:770-780`, `E:1203-1206`, `E:1663-1665` | TL-102 to TL-108, TL-268, TL-269 | HELD AND TESTED |
| 6 | Error alerts are sent as fatal, and taken as errors whatever their level; so are unknown ones. | `E:858-860`; `E:980-993` | `T-client` (removed); TL-100, TL-101 | HELD AND TESTED |
| 6 | What does not parse ends in `decode_error`; what parses and means nothing, in `illegal_parameter`. | `W:71-123` and each reader | TL-1 to TL-4; the two refusal tests | HELD AND TESTED |
| 6.1 | What comes after a closure alert is not read. | `E:689-691`, `E:852` | TL-74; `T-full` (removed) | HELD AND TESTED |
| 6.1 | `user_canceled` is a warning and is followed by `close_notify`. | the engine never sends it; on receipt it is no end (`E:992`) | TL-100 | NOT BINDING |
| 6.1 | After its own close a side still reads until the peer's. | `E:701-712` | TL-93 | HELD AND TESTED |
| 6.1 | A side says `close_notify` before it stops writing, unless it has sent an error alert. | `E:701-712`, `E:754` | TL-96, TL-97 | HELD AND TESTED |
| 6.1 | The end of the data is told only after a `close_notify`. | `E:981-983` | TL-95 | HELD AND TESTED, but see 7.1 |
| 6.2 | A fatal alert, sent or received, closes the connection at once; the alert named is the one sent. | `E:747-760`, `E:991-993` | TL-73, TL-101 | HELD AND TESTED |
| 6.2 | Alerts can be logged. | `AlertReceived` (`E:991`), `Connection.error` (`E:751`) | TL-255 | HELD AND TESTED |

### 6.7 Sections 7 and 8: keys and 0-RTT

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| 7.1 | A secret is erased when nothing more is derived from it. | `S:133`, `S:148`, `S:156`; `E:1119`, `E:1436` | `T-keys` (removed); TL-105 | HELD AND TESTED, as dropping and not as erasing (section 5) |
| 7.2 | The traffic secret before an update is deleted. | replaced at `E:907-920`, `E:1039`, `E:1053` | `T-update` | HELD AND TESTED |
| 7.4.2 | The shared secret of a NIST curve keeps its leading zeros. | `P:490` (the contract fixes the length) | not traced into the provider | HELD; its tests were not traced |
| 7.4.2 | X25519 is computed as RFC 7748 says, with its further checks where another method is used. | the provider's | not traced into the provider | not traced |
| 7.4.2 | An all-zero X25519 result aborts. | `P:473-475`; `E:1079-1081` | `T-client` ("a low-order X25519 share") | HELD AND TESTED |
| 7.5 | The exporter uses the exporter secret. | `E:722-725`, `S:182-189` | TL-109; `test_the_exporter_gives_what_hkdf_can` | HELD AND TESTED |
| 7.5 | The early exporter has an interface of its own (recommended). | the early exporter secret is derived (`E:1264`, `E:1936`) and no interface gives it | | NOT IMPLEMENTED |
| 8 | A server takes the 0-RTT data of one handshake at most once. | single use of a ticket: `E:1789`, `E:1794` | TL-66 | HELD AND TESTED |
| 8 | A client sends as early data only what may be replayed. | | | CALLER |
| 8.2 | ClientHello recording. | not implemented; 8.1's single-use tickets are the mechanism | | NOT IMPLEMENTED |
| 8.3 | The age that a client claims is compared with the server's clock (no keyword). | `E:1863-1864`, window `E:123` | TL-67 | HELD AND TESTED |

### 6.8 Section 9: compliance

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| 9.1 | The mandatory suite, signature schemes and group are implemented. | `S:39-46`, `E:57-73`, `E:52-53`; each runs where the provider runs it | gate (OpenSSL, each suite and kind of key) | HELD AND TESTED with the OpenSSL provider |
| 9.2 | The mandatory extensions are implemented and sent where they apply. | `E:1296-1320` | gate | HELD AND TESTED |
| 9.2 | A ClientHello without a PSK has `signature_algorithms` and `supported_groups`; groups and shares come together; else `missing_extension`. | `E:1690-1696` | TL-132, TL-133, TL-134, TL-63 | HELD AND TESTED |
| 9.2 | `server_name` is supported. | `E:1299-1300`, `E:1710-1711`, `W:282-303` | TL-180 to TL-187 | HELD AND TESTED |
| 9.2 | A server that requires the name answers `missing_extension`. | the engine has no such requirement | | NOT BINDING |
| 9.3 | A client runs everything that it offers. | `E:809-823`, `E:825-846` | TL-203 to TL-207, TL-252, TL-253 | HELD AND TESTED |
| 9.3 | A server passes over suites, extensions and other values that it does not know. | `E:1720`, `E:1736`, `E:302`, `E:1732`, `W:255`, `W:296` | `T-hello`, `test_only_what_the_engine_and_its_provider_run_is_offered`, TL-110, TL-184; gate | HELD AND TESTED |
| 9.3 | The rules for middleboxes. | | | NOT BINDING |

### 6.9 Appendix C: implementation notes

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| C.1 | An existing generator of random numbers is used (recommended). | `os.urandom` by default (`E:532`, `E:576`) | TL-77 | HELD AND TESTED |
| C.2 | Key sizes have a floor and a ceiling. | the provider's policy; a refused key is told at `E:1101-1105` | TL-271 | HELD AND TESTED |
| C.3 | Deterministic ECDSA (recommended). | the provider's; not looked at | | not traced |
| C.4 | A client does not use one ticket on two connections. | the engine keeps no store of a client's tickets and says so (`E:461-466`) | | CALLER; see 8.4 |
| C.4 | A server gives new tickets on each connection, as many as a client may need. | `E:2064-2066`; the number is configuration | `T-retry` | HELD AND TESTED |
| C.5 | No use without authentication, unless the configuration says so. | a verifier is required; a server without a name is refused unless `any_name` (`E:383-409`, `E:1234-1235`) | TL-182, TL-183 | HELD AND TESTED |

### 6.10 Appendix D: updates to TLS 1.2

Appendix D renames terms of TLS 1.2 and has no sentence with a keyword. The engine implements no
TLS 1.2. Nothing binds.

### 6.11 Appendix E: backward compatibility

| Clause | What it asks | Where | Tests | Status |
|---|---|---|---|---|
| E | The version of a record is not judged. | `R:53-61`; it enters the additional data as it came (`R:123`) | TL-19 | HELD AND TESTED |
| E | What concerns an implementation that also negotiates TLS 1.0 to 1.2. | | | NOT BINDING |
| E.1 | No 0-RTT data to a server that is not known to speak 1.3. | early data go only under a ticket, which a 1.3 server gave (`E:1244-1252`) | TL-129, TL-130 | HELD AND TESTED |
| E.1 | A version that the client does not take ends in `protocol_version`. | `W:526-531`, `W:541-554` | TL-8, TL-146 | HELD AND TESTED |
| E.2 | With `supported_versions` the server goes by it; without it, and with nothing but 1.3 to offer, it answers `protocol_version`. | `E:1673-1677`; `W:479-491` | TL-56, TL-55, TL-245 | HELD AND TESTED |
| E.3 | A client that sent 0-RTT data fails on a ServerHello of 1.2 or below. | every such ServerHello is refused (E.1) | TL-8, TL-146 | HELD AND TESTED |
| E.4 | A client in compatibility mode sends one dummy change_cipher_spec at the place named. | `E:1258-1259`, `E:1476-1477`, `E:1560-1561` | `T-auth`; gate (the compatibility trace) | HELD AND TESTED |
| E.4 | A server whose client sent a session id sends one after its first message. | after a ServerHello `E:1955-1956`; after a HelloRetryRequest `E:1901-1902` | `T-auth` (removed) for the first; TT-7 for the second | HELD AND TESTED |
| E.5 | No RC4, no cipher under 112 bits, no version before 1.2, no SSL 2.0 hello, no truncated HMAC. | none is written; an SSL 2.0 hello is no record type (`R:57-58`) | TL-17 | HELD AND TESTED |
| E.5 | The old version fields are 0x0303 and others are refused. | as 4.2.2 and 4.2.3 | TL-144, TL-35 | HELD AND TESTED |
| E.5 | No record is sent with a version under 0x0300. | `E:862`, `R:114` | gate | HELD AND TESTED |
| E.5 | A record with a version under 0x0300 is not accepted (unless the version is not looked at). | the version is not looked at (`R:53-61`) | | as the sentence allows |

## 7. What this trace found

These were found on 2027-01-01 and are as the code stood at commit `8f891ed2`. Each was shown by a
program that drives two `Connection` objects in memory.

### 7.1 An alert that is not protected is taken under a read key

`engine.py:937` treats an alert record as plaintext for as long as the handshake is not complete,
whether or not a read key is in use. Appendix A.1 gives a reason for one window: a client may send
an alert about what followed the ServerHello in the clear, so a server that reads under the
client's handshake key and has opened no record yet must take one. The engine takes it in every
window.

- A server that has accepted 0-RTT data and reads them under the early key takes an unprotected
  `close_notify`. It reports `Closed()`, with no error, after the early data that came. Whoever
  sits between the two can so cut the early data short and have the end reported as an orderly
  one. The client in that state writes under the early key and has no need of plaintext.
- A client that has read the ServerHello takes an unprotected alert of any description and
  reports it as the server's. A server never has a reason to send one after its ServerHello.

`test_the_peers_close_within_the_handshake_ends_it` asserted the second case for `close_notify`.
Through `TlsStream` the first case ends as an error of the handshake and no early data reach the
caller; the exposure was to a direct user of the engine.

**Repaired on 2027-01-01.** `Connection._alert_in_the_clear` keeps the one window that Appendix A.1
gives a reason for: a server that reads under the client's handshake key, and has opened nothing
under it, reads an alert in the clear. A client that reads under a key, a server that reads early
data which it accepted, and a server that has opened a record under the client's handshake key
refuse one with `unexpected_message`, as any unprotected record. The test named above now has the
server's close under the server's handshake key. TT-28 to TT-31 hold the four conditions.

### 7.2 The server's groups are readable before the handshake is complete

`Connection.peer_groups` is set when EncryptedExtensions is read (`engine.py:1503`), before the
server has authenticated itself, and is not cleared when the handshake fails. The engine never
acts on it. A caller that reads it after a failure would act on what §4.3.7 says not to.

**Repaired on 2027-01-01.** The list is kept apart until `Connection._complete` has run, and
`peer_groups` is empty before that and after a handshake that fails (TT-32, TT-33).

### 7.3 Dummy change_cipher_spec records have a bound

§5 says that such a record is dropped "at any time" in its window. The engine drops a fixed number
of them on a connection (`MAX_DUMMY_CCS`, `engine.py:126`) and refuses the next with
`unexpected_message`. The bound is declared and tested (TL-48). It is against the letter of the
sentence and is listed here for that reason.

### 7.4 What has a test since the trace

`bcir/tests/test_tls_traced.py` was written on 2027-01-01 from the programs of this trace. It has a
test for each of the two repairs and for each check that section 6 had as HELD BUT UNTESTED, and
`tools/testing/faults/tls-traced.json` has each of those checks as a fault that its test catches.
The checks are the ones that were taken out of a copy of the tree without any test failing:
messages out of their place (a ClientHello or a CertificateRequest after the handshake,
EndOfEarlyData where none is due, a change_cipher_spec behind the peer's Finished); the form of a
CertificateRequest and of a client's Certificate; the nonce and the `ticket_age_add` of each ticket;
the version on the records of the hellos, and the change_cipher_spec behind a HelloRetryRequest; an
octet behind the structure of an extension, at each place where one is read; the group of a retry;
what is not known being passed over; the name of a resumption; a record that does not open among
accepted early data; the server's own random; and the exporter before the handshake is complete.

One of the conditions that were taken out without a test failing was no check of its own: where
early data are accepted, a second ClientHello was left out (§4.3.10; `E:1802` at `8f891ed2`). A
second ClientHello that carries `early_data` is refused before that line is reached (§4.2.2;
TL-60 has its test), so the condition decided nothing. It is removed, and a comment says where the
rule is held.

A share that is no point of its curve (§4.3.8.2) is refused by the provider and is asked of
OpenSSL's, so that test runs where pyca/cryptography is installed.

## 8. Open questions for a reviewer

1. **A ticket lifetime past seven days.** §4.7.1 forbids a server to send one and tells a client
   not to use a ticket past seven days "regardless of" its lifetime. The engine ends the
   connection with `illegal_parameter` (`wire.py:666`). The other reading keeps the connection
   and caps the lifetime. Which is wanted?
2. **A change_cipher_spec between the fragments of one handshake message.** §5 says to drop it
   at any time; §5.1 says that no other record comes between fragments. A client drops one that
   comes between the fragments of a ServerHello (`engine.py:924-936` runs before
   `engine.py:956`). A server refuses one between the fragments of the first ClientHello, since
   no whole ClientHello has come yet. Should the client refuse too?
3. **The bound of 7.3.** Is a bound right, and is this one?
4. **One ticket on two connections.** Appendix C.4 says that a client should not. The engine
   leaves it to the caller and says so. The server side of 0-RTT is single use whatever the
   client does. Should the engine mark a ticket as used?
5. **The second ClientHello.** §4.2.2 lists the changes that a second ClientHello may have. The
   engine also leaves out a ticket that has outlived its lifetime while the server took its time
   (§4.3.11.1), and one that the cookie left no room for. Neither is on the list.
6. **The window for plaintext alerts (7.1).** Appendix A.1 gives a server a reason to take one
   while it reads under the client's handshake key. Since the repair the window ends with the
   first record that opens under that key. Should there be a window at all, and should a server
   that reads accepted early data take a client's alert in the clear, which the engine now refuses?
7. **The test double.** Is a keystream with an HMAC tag an acceptable stand-in for the AEAD in the
   state-machine tests, given that OpenSSL is the provider in the interop gate?
8. **Alerts for local bounds.** A handshake message past the configured bound ends in
   `decode_error` (`engine.py:1010`), and a Finished of the wrong length in `decrypt_error`
   (`engine.py:1113`). Are these the alerts a peer should see?

## 9. How section 6 was made

RFC 9846 was fetched from rfc-editor.org on 2027-01-01 (SHA-256
`b1bee06a814f92ca4677c85b97519be53869b2bf8edc79ade955fb51c0402b17`) and read as data. It is not
in the repository. A script split sections 4 to 9 and appendices C, D and E into sentences and
kept those with a BCP 14 keyword. Each was read against the four files. The fault table was
indexed by the line that each row changes, which gave the test for most rows of section 6. For a
check without a row, the check was removed in a copy of the tree and both gates of section 3
(steps 1 and 2) were run. What section 7 reports was shown by programs that are not part of the
repository; the project verifies and repairs such findings itself, and records them in the
development history.
