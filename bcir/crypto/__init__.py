"""IF-19: the cryptographic provider contract.

`policy` names every algorithm a provider may run and the key policy that admits it;
`provider` is the contract every provider implements, failing closed; `intree` holds BCIR's own
SHA-256, HMAC-SHA256 and Ed25519 as providers; `hacl` reaches HACL* as CPython builds it in;
`vectors` reads Wycheproof and ACVP vector files and runs them on any provider. The OpenSSL
reference provider is hosted (`bcir.hosted.crypto.openssl`), since it needs the `cryptography`
package, and so is HACL* from a full build (`bcir.hosted.crypto.evercrypt`), since it loads a library
that the caller names; the core stays dependency-free.
"""

__all__: list[str] = []
