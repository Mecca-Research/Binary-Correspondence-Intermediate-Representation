"""Methods over a contract, called directly and through a serialized loopback (IF-11; SI-05's
direct and loopback columns -- Linux and native adapters are IF-25's and the IPC program's).

A contract's `methods` name request and response types. `Service(contract, handlers)` dispatches a
call `(seq, method, request)` and answers `(status, response)`:

* `ok` -- the handler's response, checked against the response type;
* `unknown-method` -- no method of that name (or, on the wire, that ID);
* `bad-request` -- a request its type refuses (on the wire: octets the provider refuses);
* `handler-error` -- the handler raised;
* `bad-response` -- the handler returned a value its response type refuses;
* a repeated `seq` is a retry: the first answer, replayed, and the handler not run again.

`Loopback(service, provider)` carries the same calls as octets: each request and response is a
`Frame` -- itself a contract (`FRAME`), encoded by the same provider -- holding the sequence
number, the method's ID, a status and the body the provider encoded. SI-05 holds that the two
answer every call sequence alike, for every provider.
"""

from __future__ import annotations

from .model import Bytes, Contract, ContractError, Enum, Field, Int, Record, check, validate

STATUSES = ("ok", "unknown-method", "bad-request", "handler-error", "bad-response")

FRAME = validate(
    Contract(
        "bcir.service.frame",
        1,
        "Frame",
        {
            "Frame": Record(
                (
                    Field(1, "seq", Int(0, (1 << 64) - 1)),
                    Field(2, "method", Int(0, (1 << 31) - 1)),
                    Field(3, "status", Enum(tuple((s, k) for k, s in enumerate(STATUSES)))),
                    Field(4, "body", Bytes(0, 1 << 24)),
                )
            )
        },
    )
)


class Service:
    def __init__(self, contract: Contract, handlers: dict):
        for m in contract.methods:
            for t in (m.request, m.response):
                if t.__class__.__name__ != "Ref":
                    raise ContractError(
                        f"method {m.name}: request and response name types of the contract"
                    )
        missing = [m.name for m in contract.methods if m.name not in handlers]
        if missing:
            raise ContractError(f"no handler for method {missing[0]}")
        self.c = contract
        self.handlers = handlers
        self.answered: dict = {}

    def call(self, seq: int, method: str, request) -> tuple:
        if seq in self.answered:
            return self.answered[seq]
        answer = self._dispatch(method, request)
        self.answered[seq] = answer
        return answer

    def _dispatch(self, method: str, request) -> tuple:
        m = next((x for x in self.c.methods if x.name == method), None)
        if m is None:
            return ("unknown-method", None)
        try:
            check(self.c, m.request, request)
        except ContractError:
            return ("bad-request", None)
        return self._run(m, request)

    def _run(self, m, request) -> tuple:
        try:
            response = self.handlers[m.name](request)
        except Exception:  # noqa: BLE001 - a handler's failure is a status, never a crash
            return ("handler-error", None)
        try:
            check(self.c, m.response, response)
        except ContractError:
            return ("bad-response", None)
        return ("ok", response)


class Loopback:
    """The service behind octets: requests and responses as `FRAME`s through one provider."""

    def __init__(self, service: Service, provider):
        self.server = Service(service.c, service.handlers)
        self.provider = provider
        self.c = service.c
        self.replies: dict = {}

    # the client side
    def call(self, seq: int, method: str, request, *, raw_body: bytes | None = None) -> tuple:
        m = next((x for x in self.c.methods if x.name == method), None)
        if raw_body is not None:
            body = raw_body
        elif m is None:
            body = b""
        else:
            body = self.provider.encode(self.c, request, m.request.name)
        frame = {"seq": seq, "method": m.id if m else 0, "status": "ok", "body": body}
        reply = self.provider.decode(FRAME, self.serve(self.provider.encode(FRAME, frame)))
        status = reply["status"]
        if status != "ok":
            return (status, None)
        answered = next(
            x for x in self.c.methods if x.id == reply["method"]
        )  # a retry's first answer
        return ("ok", self.provider.decode(self.c, reply["body"], answered.response.name))

    # the server side: octets in, octets out
    def serve(self, octets: bytes) -> bytes:
        frame = self.provider.decode(FRAME, octets)
        seq = frame["seq"]
        if seq in self.replies:
            return self.replies[seq]
        m = next((x for x in self.c.methods if x.id == frame["method"]), None)
        if m is None:
            status, body = "unknown-method", b""
        else:
            try:
                request = self.provider.decode(self.c, frame["body"], m.request.name)
            except ContractError:
                status, body = "bad-request", b""
            else:
                status, response = self.server._run(m, request)
                body = (
                    self.provider.encode(self.c, response, m.response.name)
                    if status == "ok"
                    else b""
                )
        reply = self.provider.encode(
            FRAME, {"seq": seq, "method": frame["method"], "status": status, "body": body}
        )
        self.replies[seq] = reply
        return reply
