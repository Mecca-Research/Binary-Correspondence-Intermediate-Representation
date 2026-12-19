"""IF-23: TLS 1.3 (RFC 8446) as a sans-I/O engine.

`wire` reads and writes the handshake messages and extensions, `schedule` is the key schedule
over IF-19's provider contract, `record` the record layer, and `engine` the client and server
state machines. Research-grade until an external review (see `engine`).
"""

__all__: list[str] = []
