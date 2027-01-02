"""IF-23: what a trace of RFC 9846's requirements found without a witness, and what it found not held.

On 2027-01-01 every sentence of RFC 9846 sections 4 to 9 and appendices C to E that has a word of BCP 14 was traced to
the line of `bcir/tls` that holds it and to the test that would fail without that line
(`docs/security/TLS13_REVIEW_PACKET.md`). Two sentences were not held, and both are repaired:

* An alert that came without protection was read although a read key was in use, until the handshake was complete.
  A.1 gives one reason for such an alert: a client that fails on what follows the ServerHello may have no key yet. So a
  server that reads under the client's handshake key and has opened nothing under it takes one, and nobody else
  does. Before, whoever was on the path could end accepted early data with a close_notify in the clear, and the
  engine said that the peer had closed (§5, §5.2, §6.1).
* The groups that a server says it supports were there for the caller before the server was authenticated, and stayed
  after a handshake that failed (§4.3.7: nothing is to be done with them "prior to successful completion").

The rest of this file gives a witness to what the engine held already and no test would have missed: each check here
was taken out of a copy of the tree, and every test and the interoperability gate still passed. `tls-traced.json` has
those changes as faults, each caught by the test here that names it.
"""

from __future__ import annotations

import dataclasses

from bcir.tests import test_tls as T
from bcir.tls import engine, wire
from bcir.tls.record import Protection, Record

_CCS = Record(wire.CHANGE_CIPHER_SPEC, 0x0303, b"\x01").encode()
_BYE = Record(wire.ALERT, 0x0303, b"\x01\x00").encode()  # close_notify, unprotected
_FAILED = Record(wire.ALERT, 0x0303, b"\x02\x28").encode()  # a fatal handshake_failure, unprotected
_alert = T._alert


def _hello_with(fragment: bytes, change, version: int = 0x0301) -> bytes:
    """The record of a ClientHello whose extensions are changed."""
    ch = wire.read_client_hello(fragment[4:])
    made = wire.ClientHello(
        ch.legacy_version,
        ch.random,
        ch.session_id,
        ch.cipher_suites,
        ch.compression,
        change(list(ch.extensions)),
    )
    return Record(wire.HANDSHAKE, version, made.encode()).encode()


def _server_hello_with(fragment: bytes, change) -> bytes:
    sh = wire.read_server_hello(fragment[4:])
    made = wire.ServerHello(
        sh.legacy_version,
        sh.random,
        sh.session_id,
        sh.cipher_suite,
        sh.compression,
        change(list(sh.extensions)),
    )
    return Record(wire.HANDSHAKE, 0x0303, made.encode()).encode()


def _tail(kind: int):
    """One octet behind the structure of an extension."""
    return lambda exts: [(k, v + b"\x00" if k == kind else v) for k, v in exts]


def _first_hello(p, **kw):
    c = T._client(p, **kw)
    c.start()
    return c, T._records(c.data_to_send())[0].fragment


def _early(p):
    """A server that reads early data which it accepted, and the client that sent them."""
    store: dict = {}
    _, _, ce, _ = T._joined(p, server={"ticket_store": store, "max_early_data": 1000})
    c = T._client(p, ticket=T._tickets(ce)[0])
    s = engine.Server(T._server_config(p, ticket_store=store, max_early_data=1000))
    c.start(early_data=b"half of a request, ")
    events = s.receive(c.data_to_send())
    assert (
        events == [engine.ApplicationData(b"half of a request, ", early=True)]
        and s.read_epoch == "early"
    )
    return c, s


# --- what was not held ------------------------------------------------------------------------------------------------


def test_an_alert_in_the_clear_is_read_only_where_a_client_may_have_no_key():
    p = T._Double()
    # a client reads under its server's handshake key: the server has keys, and says nothing in the clear
    for alert in (_BYE, _FAILED):
        c, s, _, records = T._flight(p)
        c.receive(records[0].encode())
        assert c.read is not None and c.read_epoch == "handshake"
        assert _alert(lambda c=c, alert=alert: c.receive(alert)) == "unexpected_message", alert
        assert c.closed and c.error is not None and not c.peer_closed and not c.handshake_done
    # a server reads early data under the early key, which their client has: nobody ends them in the clear
    for alert in (_BYE, _FAILED):
        c, s = _early(p)
        assert _alert(lambda s=s, alert=alert: s.receive(alert)) == "unexpected_message", alert
        assert s.closed and s.error is not None and not s.peer_closed
    # the same client's own close comes under the early key, and is its close
    c, s = _early(p)
    key, iv = s.schedule.traffic_keys(s.read_secret)
    under_early = Protection(p, s.suite, key, iv)
    under_early.sequence = s.read.sequence
    assert (
        s.receive(under_early.seal(wire.ALERT, b"\x01\x00")) == [engine.Closed()]
        and s.error is None
    )
    # a server that has answered reads under the client's handshake key, which the client may not have yet (A.1)
    c, s, _, _ = T._flight(p)
    assert s.read_epoch == "handshake" and s.read.sequence == 0
    assert (
        s.receive(_FAILED) == [engine.AlertReceived("handshake_failure")]
        and s.closed
        and s.error is None
    )
    c, s, _, _ = T._flight(p)
    assert s.receive(_BYE) == [engine.Closed()] and s.closed and s.error is None
    # so does one that passes over early data which it did not accept: nothing has opened under its key
    store: dict = {}
    _, _, ce, _ = T._joined(p, server={"ticket_store": store, "max_early_data": 1000})
    c = T._client(p, ticket=T._tickets(ce)[0])
    s = engine.Server(T._server_config(p, ticket_store=store, max_early_data=0))
    c.start(early_data=b"not taken")
    assert (
        s.receive(c.data_to_send()) == []
        and s.read_epoch == "handshake"
        and s.skip_early is not None
    )
    assert s.read.sequence == 0 and s.receive(_FAILED) == [
        engine.AlertReceived("handshake_failure")
    ]
    # once a record has opened under the client's handshake key, the client has it
    c = T._client(p)
    s = engine.Server(T._server_config(p, request_client_certificate=True))
    c.start()
    s.receive(c.data_to_send())
    c.receive(s.data_to_send())
    key, iv = s.schedule.traffic_keys(s.secrets["c hs traffic"])
    kind, content = Protection(p, s.suite, key, iv).open(T._records(c.data_to_send())[0])
    messages = T._messages(content)
    assert (
        len(messages) == 2
        and messages[0][0] == wire.CERTIFICATE
        and messages[1][0] == wire.FINISHED
    )
    assert s.receive(Protection(p, s.suite, key, iv).seal(kind, messages[0])) == []
    assert s.read.sequence == 1 and s.read_epoch == "handshake" and not s.handshake_done
    assert _alert(lambda: s.receive(_FAILED)) == "unexpected_message"
    # and after the handshake nothing comes in the clear, to either side
    for alert in (_BYE, _FAILED):
        c, s, _, _ = T._joined(p)
        assert _alert(lambda s=s, alert=alert: s.receive(alert)) == "unexpected_message"
        c, s, _, _ = T._joined(p)
        assert _alert(lambda c=c, alert=alert: c.receive(alert)) == "unexpected_message"


def test_the_servers_groups_are_there_once_the_handshake_is_complete():
    p, x, p256 = T._Double(), wire.X25519, wire.SECP256R1
    client, server = {"groups": (x, p256)}, {"groups": (p256, x)}

    def told():
        """A client that has read its server's EncryptedExtensions, which name the groups, and nothing behind them."""
        c = T._client(p, **client)
        s = engine.Server(T._server_config(p, **server))
        c.start()
        s.receive(c.data_to_send())
        records = T._records(s.data_to_send())
        c.receive(records[0].encode())
        key, iv = c.schedule.traffic_keys(c.secrets["s hs traffic"])
        kind, content = Protection(p, c.suite, key, iv).open(records[1])
        first = T._messages(content)[0]
        assert first[0] == wire.ENCRYPTED_EXTENSIONS and wire.u16(p256) + wire.u16(x) in first
        assert c.receive(Protection(p, c.suite, key, iv).seal(kind, first)) == []
        return c

    c = told()
    assert c.state != "wait_ee" and not c.handshake_done and c.peer_groups == ()
    # a handshake that fails behind them leaves nothing of them
    noise = Record(wire.APPLICATION_DATA, 0x0303, bytes(40)).encode()
    assert _alert(lambda: c.receive(noise)) == "bad_record_mac"
    assert c.closed and not c.handshake_done and c.peer_groups == ()
    # and one that is complete has them
    c, s, _, _ = T._joined(p, client, server)
    assert c.handshake_done and c.peer_groups == (p256, x)


# --- what was held without a witness ----------------------------------------------------------------------------------


def test_a_message_out_of_its_place_is_unexpected():
    """§4.2.2, §4.7.2, §4.6, §5: a ClientHello or a CertificateRequest once the handshake is complete, EndOfEarlyData
    to a client or to a server that took no early data, a change_cipher_spec behind the peer's Finished."""
    p = T._Double()
    c, s, _, _ = T._joined(p)
    _, again = _first_hello(p)
    assert _alert(lambda: s.receive(c.write.seal(wire.HANDSHAKE, again))) == "unexpected_message"
    c, s, _, _ = T._joined(p)
    request = wire.CertificateRequest(
        b"\x01", [(wire.SIGNATURE_ALGORITHMS, engine._write_schemes([wire.ED25519]))]
    ).encode()
    assert _alert(lambda: c.receive(s.write.seal(wire.HANDSHAKE, request))) == "unexpected_message"

    eoed = wire.handshake(wire.END_OF_EARLY_DATA, b"")
    c, s, _, records = T._flight(p)
    c.receive(records[0].encode())
    in_its_place = T._reseal(
        c, records[1], lambda m: eoed if m[0] == wire.ENCRYPTED_EXTENSIONS else m
    )
    assert _alert(lambda: c.receive(in_its_place)) == "unexpected_message"
    c, s, _, _ = T._joined(p)
    assert _alert(lambda: c.receive(s.write.seal(wire.HANDSHAKE, eoed))) == "unexpected_message"
    c, s, _, _ = T._flight(p)
    key, iv = s.schedule.traffic_keys(s.secrets["c hs traffic"])
    sealed = Protection(p, s.suite, key, iv).seal(wire.HANDSHAKE, eoed)
    assert _alert(lambda: s.receive(sealed)) == "unexpected_message"

    for side in (0, 1):
        pair = T._joined(p)[:2]
        assert (
            _alert(lambda pair=pair, side=side: pair[side].receive(_CCS)) == "unexpected_message"
        ), side


def test_a_certificate_request_and_a_clients_certificate_have_their_form():
    """§4.4.2: within the handshake a request has no context, and it has signature_algorithms. §4.5.1: a client's
    Certificate has the context of its request, which is none."""
    p = T._Double()

    def with_context(m):
        if m[0] != wire.CERTIFICATE_REQUEST:
            return m
        return wire.CertificateRequest(
            b"\x01", wire.read_certificate_request(m[4:]).extensions
        ).encode()

    def without_algorithms(m):
        return (
            wire.CertificateRequest(b"", [(0xFFAA, b"")]).encode()
            if m[0] == wire.CERTIFICATE_REQUEST
            else m
        )

    for change, refused in (
        (with_context, "illegal_parameter"),
        (without_algorithms, "missing_extension"),
    ):
        c, s, _, records = T._flight(p, request_client_certificate=True)
        c.receive(records[0].encode())
        changed = T._reseal(c, records[1], change)
        assert _alert(lambda c=c, changed=changed: c.receive(changed)) == refused, refused

    c = T._client(p)
    s = engine.Server(T._server_config(p, request_client_certificate=True))
    c.start()
    s.receive(c.data_to_send())
    c.receive(s.data_to_send())
    key, iv = s.schedule.traffic_keys(s.secrets["c hs traffic"])
    kind, content = Protection(p, s.suite, key, iv).open(T._records(c.data_to_send())[0])
    messages = T._messages(content)
    assert messages[0][0] == wire.CERTIFICATE
    messages[0] = wire.Certificate(b"\x01", []).encode()
    sealed = Protection(p, s.suite, key, iv).seal(kind, b"".join(messages))
    assert _alert(lambda: s.receive(sealed)) == "illegal_parameter"


def test_the_tickets_of_a_connection_differ_in_what_they_hide():
    """§4.7.1: each ticket has a nonce of its own, so a PSK of its own, and an age_add that is drawn for it."""
    c, s, ce, _ = T._joined(T._Double(), server={"tickets": 3})
    tickets = T._tickets(ce)
    assert len(tickets) == 3 and len({t.psk for t in tickets}) == 3
    assert len({t.age_add for t in tickets}) == 3 and all(t.age_add for t in tickets)


def test_records_say_the_version_that_their_place_asks_and_a_retry_is_followed_by_a_change_cipher_spec():
    """§5.1: 0x0301 on the record of a first ClientHello, 0x0303 on every other. §E.4: a server that retries a client
    with a session id sends a change_cipher_spec behind its HelloRetryRequest."""
    p = T._Double()
    c = T._client(p, compatibility_mode=True, key_share_groups=())
    s = engine.Server(T._server_config(p))
    c.start()
    first = T._records(c.data_to_send())
    assert [one.version for one in first] == [0x0301]
    s.receive(b"".join(one.encode() for one in first))
    retry = T._records(s.data_to_send())
    assert [(one.content_type, one.version) for one in retry] == [
        (wire.HANDSHAKE, 0x0303),
        (20, 0x0303),
    ]
    c.receive(b"".join(one.encode() for one in retry))
    second = T._records(c.data_to_send())
    assert second[-1].content_type == wire.HANDSHAKE and {one.version for one in second} == {0x0303}
    s.receive(b"".join(one.encode() for one in second))
    answer = T._records(s.data_to_send())
    assert answer[0].content_type == wire.HANDSHAKE and answer[0].version == 0x0303
    # a first ClientHello is answered by a record of 0x0303 too
    _, _, _, records = T._flight(p)
    assert records[0].version == 0x0303


def test_an_octet_behind_the_structure_of_an_extension_is_a_decode_error():
    """§4.3: every place where an extension is read is at the extension's end when it has read it."""
    p = T._Double()
    _, hello = _first_hello(p)
    for kind in (
        wire.SUPPORTED_VERSIONS,
        wire.PSK_KEY_EXCHANGE_MODES,
        wire.KEY_SHARE,
        wire.SIGNATURE_ALGORITHMS,
        wire.SUPPORTED_GROUPS,
        wire.SERVER_NAME,
        wire.RECORD_SIZE_LIMIT,
    ):
        data = _hello_with(hello, _tail(kind))
        assert any(k == kind for k, _ in wire.read_client_hello(hello[4:]).extensions), kind
        server = engine.Server(T._server_config(p))
        assert _alert(lambda server=server, data=data: server.receive(data)) == "decode_error", kind
    data = _hello_with(hello, lambda exts: [*exts, (wire.EARLY_DATA, b"\x00")])
    assert _alert(lambda: engine.Server(T._server_config(p)).receive(data)) == "decode_error"

    # the cookie of a second ClientHello and of a HelloRetryRequest, and the group that a retry names
    c = T._client(p, key_share_groups=())
    s = engine.Server(T._server_config(p, cookie=lambda h: b"cookie"))
    c.start()
    s.receive(c.data_to_send())
    retry = T._records(s.data_to_send())[0]
    c.receive(retry.encode())
    second = T._records(c.data_to_send())[-1].fragment
    changed = _hello_with(second, _tail(wire.COOKIE), 0x0303)
    assert _alert(lambda: s.receive(changed)) == "decode_error"
    for kind in (wire.COOKIE, wire.KEY_SHARE):
        fresh = T._client(p, key_share_groups=())
        fresh.start()
        changed = _server_hello_with(retry.fragment, _tail(kind))
        assert (
            _alert(lambda fresh=fresh, changed=changed: fresh.receive(changed)) == "decode_error"
        ), kind

    for kind in (wire.SUPPORTED_VERSIONS, wire.KEY_SHARE):
        c, s, _, records = T._flight(p)
        data = _server_hello_with(records[0].fragment, _tail(kind))
        assert _alert(lambda c=c, data=data: c.receive(data)) == "decode_error", kind
    c, s, _, records = T._flight(p)
    c.receive(records[0].encode())
    named = wire.encrypted_extensions([(wire.SERVER_NAME, b"\x00")])
    changed = T._reseal(c, records[1], lambda m: named if m[0] == wire.ENCRYPTED_EXTENSIONS else m)
    assert _alert(lambda: c.receive(changed)) == "decode_error"
    c, s, _, _ = T._joined(p)
    ticket = wire.NewSessionTicket(
        60, 0, b"\x09", b"t", [(wire.EARLY_DATA, wire.u32(5) + b"\x00")]
    ).encode()
    assert _alert(lambda: c.receive(s.write.seal(wire.HANDSHAKE, ticket))) == "decode_error"


def test_a_retry_names_a_group_that_the_client_listed():
    """§4.3.8: a HelloRetryRequest for a group that is not among the client's supported_groups is refused."""
    p = T._Double()
    c = T._client(p, key_share_groups=())
    s = engine.Server(T._server_config(p))
    c.start()
    s.receive(c.data_to_send())
    retry = T._records(s.data_to_send())[0]
    assert wire.SECP256R1 not in c.groups

    def other(exts):
        return [(k, wire.u16(wire.SECP256R1) if k == wire.KEY_SHARE else v) for k, v in exts]

    assert (
        _alert(lambda: c.receive(_server_hello_with(retry.fragment, other))) == "illegal_parameter"
    )


def test_what_is_not_known_is_passed_over():
    """§4.3.1: versions beside 0x0304 that a server does not know. §4.2.2, §4.4.2, §4.7.1, §9.3: an extension that
    is not known, in a ClientHello, a CertificateRequest and a NewSessionTicket."""
    p = T._Double()
    _, hello = _first_hello(p)
    versions = wire.uints([0x0305, 0x7F1C, wire.TLS13, wire.TLS12], 2, 2, 254)

    def listed(exts):
        return [(k, versions if k == wire.SUPPORTED_VERSIONS else v) for k, v in exts]

    server = engine.Server(T._server_config(p))
    assert server.receive(_hello_with(hello, listed)) == []
    answer = wire.read_server_hello(T._records(server.data_to_send())[0].fragment[4:])
    assert wire.single_u16(answer.ext(wire.SUPPORTED_VERSIONS), "the version") == wire.TLS13

    server = engine.Server(T._server_config(p))
    assert server.receive(_hello_with(hello, lambda exts: [*exts, (0xFFAA, b"\x01\x02")])) == []
    assert T._records(server.data_to_send())[0].content_type == wire.HANDSHAKE

    def with_unknown(m):
        if m[0] != wire.CERTIFICATE_REQUEST:
            return m
        request = wire.read_certificate_request(m[4:])
        return wire.CertificateRequest(b"", [*request.extensions, (0xFFAA, b"\x01\x02")]).encode()

    c, s, _, records = T._flight(p, request_client_certificate=True)
    c.receive(records[0].encode())
    # read and passed over: what is refused is the Finished, whose transcript the change has moved
    assert _alert(lambda: c.receive(T._reseal(c, records[1], with_unknown))) == "decrypt_error"

    c, s, _, _ = T._joined(p)
    ticket = wire.NewSessionTicket(60, 0, b"\x09", b"t", [(0xFFAA, b"\x01\x02")]).encode()
    got = c.receive(s.write.seal(wire.HANDSHAKE, ticket))
    assert [type(event) for event in got] == [engine.TicketReceived]


def test_a_resumption_is_told_under_the_name_of_its_own_hello():
    """§4.7.1: the name that a server reports is the one in the ClientHello that it answers."""
    p = T._Double()
    store: dict = {}
    c, s, ce, _ = T._joined(p, server={"ticket_store": store})
    first = T._tickets(ce)[0]
    moved = dataclasses.replace(first, server_name="other.example")
    verifier = engine.PinnedVerifier(first.peer_chain)
    c2 = T._client(p, ticket=moved, server_name="other.example", verifier=verifier)
    s2 = engine.Server(T._server_config(p, ticket_store=store))
    c2.start()
    _, se = T._pump(c2, s2)
    done = T._done(se)
    assert (done.resumed, done.server_name) == (True, "other.example")


def test_a_record_that_does_not_open_among_accepted_early_data_is_refused():
    """§4.3.10: early data that a server accepted are held to their key as every record is."""
    c, s = _early(T._Double())
    noise = Record(wire.APPLICATION_DATA, 0x0303, bytes(40)).encode()
    assert s.state == "wait_eoed" and _alert(lambda: s.receive(noise)) == "bad_record_mac"


def test_a_server_draws_its_own_random():
    """§4.2.3: the ServerHello's 32 octets are the server's, not the client's over again."""
    c, s, hello, records = T._flight(T._Double())
    mine = wire.read_client_hello(T._records(hello)[0].fragment[4:]).random
    assert len(mine) == 32 and wire.read_server_hello(records[0].fragment[4:]).random != mine


def test_the_exporter_waits_for_the_handshake():
    """§7.5: exported keying material is of a handshake that is complete."""
    p = T._Double()
    c, s, _, records = T._flight(p)
    c.receive(records[0].encode())
    for side in (c, s):
        assert side.schedule is not None and not side.handshake_done
        assert _alert(lambda side=side: side.exporter(b"label", b"", 32)) == "internal_error"
    c, s, _, _ = T._joined(p)
    assert c.exporter(b"label", b"", 32) == s.exporter(b"label", b"", 32)


def test_a_share_that_is_no_point_of_its_curve_is_refused():
    """§4.3.8.2: a P-256 share is a point of the curve in the uncompressed form. This is the provider's to tell, so
    it is asked of OpenSSL's where pyca/cryptography is at hand; the tests' double does not know a point."""
    o = T._openssl()
    if o is None:
        return
    c = T._client(o, groups=(wire.SECP256R1,), key_share_groups=(wire.SECP256R1,))
    c.start()
    hello = T._records(c.data_to_send())[0].fragment
    for point in (
        b"\x04" + bytes(31) + b"\x01" + bytes(31) + b"\x01",
        b"\x02" + bytes(31) + b"\x01",
        b"\x00",
    ):
        share = wire.opaque(wire.write_key_share_entry(wire.SECP256R1, point), 0, 65535)

        def given(exts, share=share):
            return [(k, share if k == wire.KEY_SHARE else v) for k, v in exts]

        server = engine.Server(T._server_config(o, groups=(wire.SECP256R1,)))
        data = _hello_with(hello, given)
        assert (
            _alert(lambda server=server, data=data: server.receive(data)) == "illegal_parameter"
        ), point
