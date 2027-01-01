"""Messages that other implementations of CMS made, for keys that exist nowhere else: known answers for the tests of
`bcir.cms`.

Bouncy Castle 1.87 (bcpkix-jdk18on) and OpenSSL 3.0.13 made them on 2026-12-29, each with its own derivation of the
key-encryption key, its own key wrap and its own content encryption. The keys were made for this and hold nothing else.
"""

from __future__ import annotations

import base64

#: A recipient's certificate, and its private key as the provider contract takes one.
KEYS = {
    "p256": (
        "MIIBKjCB3aADAgECAgEBMAUGAytlcDANMQswCQYDVQQDDAJjYTAeFw0yNjAxMDEwMDAwMDBaFw0yODA2MTkwMDAw"
        "MDBaMA8xDTALBgNVBAMMBHAyNTYwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAAQxe0Ls06+4LeY9/a/hY0RBdEKz"
        "MBhnfI+yzgoNakR0MIHI0oP/AbLoFJrmbkTP9IxyurQk0Z+H4DTrp7EP/y+9ozEwLzAdBgNVHQ4EFgQUltlN4gVe"
        "N1YedLg/9nB6kajHu4owDgYDVR0PAQH/BAQDAgMIMAUGAytlcANBALDJplNbX5LEjf8BqG1Yfj3k4vhdJUgWcIoW"
        "DrI47RXLYs9zRyvOMfso9ZEJ6PMmdph9mygVEDxH8QLHm1GShgc=",
        "dde16f5c3b7cfac6be9488f3008a8038a1c1facb3ecfeafb9eef2e1cb859e42a",
    ),
    "p384": (
        "MIIBRzCB+qADAgECAgECMAUGAytlcDANMQswCQYDVQQDDAJjYTAeFw0yNjAxMDEwMDAwMDBaFw0yODA2MTkwMDAw"
        "MDBaMA8xDTALBgNVBAMMBHAzODQwdjAQBgcqhkjOPQIBBgUrgQQAIgNiAASg2ZzEJ9Op3S4CGfd9c4rxLris7UBP"
        "1bq2LA35FdQYfcnfx1Tx8PVWg2pO1lmuHpTJKH1PRjiZ/VMqYS3wa63XL+QVEUnPMU/IkHNXtOrzYaF3UCas6Z5c"
        "m5HEQQEh1q+jMTAvMB0GA1UdDgQWBBSelnmnMNcaXjuUB1lcBc+Gb1iweDAOBgNVHQ8BAf8EBAMCAwgwBQYDK2Vw"
        "A0EArDwVoB1Kp3S4NRrahsaWE6vfOEPMEoDtGdjmpIkI0i081BRLGRU56wvpoi1Nog9TdAOmJWp26B1/ON9PFr+2"
        "Aw==",
        "a232bc26aa8113dd6bca32bd01c548c161aee0f9360ceaaaef24e733319d88520ceec9d3dee2ea77240297b4f5aad343",
    ),
    "x25519": (
        "MIH9MIGwoAMCAQICAQMwBQYDK2VwMA0xCzAJBgNVBAMMAmNhMB4XDTI2MDEwMTAwMDAwMFoXDTI4MDYxOTAwMDAw"
        "MFowETEPMA0GA1UEAwwGeDI1NTE5MCowBQYDK2VuAyEA7DUHfzlrDzvMKHwym/hYYYFiNrmKy91jgnC19mP9hzCj"
        "MTAvMB0GA1UdDgQWBBTEwAs9S9IEDRrkMZN59PUDGSgYuzAOBgNVHQ8BAf8EBAMCAwgwBQYDK2VwA0EA0s7QG5Vm"
        "AfDbndY0OfQjKTKogOB1RUTFPcq3jiGjsCnbDSQinfMy4GLlLFSp/bYqpwizQsk/UVd1fhNY7XBgAg==",
        "7013eae59c4e16a3b77a45ea8549965a475e9d192376642cc851fee040128154",
    ),
}
#: A key-encryption key that was given out before, and its identifier.
KEK = (b"k", bytes(range(32)))

#: (who made it, what is in it, whom it is for, its content, the message).
ENVELOPES = [
    (
        "Bouncy Castle",
        "X25519, HKDF with SHA-256, user keying material, AES-192 key wrap; AES-128-GCM",
        "x25519",
        b"hello from bc",
        "MIAGCyqGSIb3DQEJEAEXoIAwgAIBADGBmqGBlwIBA6AsoSowBQYDK2VuAyEA+yXQ/IQby4YW5yaf2qgrA2nizQRR"
        "gms61z+cEAQgNHWhFgQUdXNlciBrZXlpbmcgbWF0ZXJpYWwwGgYLKoZIhvcNAQkQAxMwCwYJYIZIAWUDBAEZMDAw"
        "LjASMA0xCzAJBgNVBAMMAmNhAgEDBBg/8Pt09doTUUuqidRroWLUo8oAsVEBMT4wgAYJKoZIhvcNAQcBMB4GCWCG"
        "SAFlAwQBBjARBAx/wNKdcbIqNXZoyGQCARCggAQN8fh3CUiUvCl8sovEcAAAAAAEEM8m92El5ppqSaxB268fFVwA"
        "AAAAAAA=",
    ),
    (
        "Bouncy Castle",
        "X25519, HKDF with SHA-512, by key identifier, AES-256 key wrap; AES-128-GCM",
        "x25519",
        b"hello from bc",
        "MIAGCyqGSIb3DQEJEAEXoIAwgAIBADGBhqGBgwIBA6AsoSowBQYDK2VuAyEAYrSdAGXK1P7Ga1N68Ng9GHqSNxj4"
        "xH8R3bm0NZwRxncwGgYLKoZIhvcNAQkQAxUwCwYJYIZIAWUDBAEtMDQwMqAWBBTEwAs9S9IEDRrkMZN59PUDGSgY"
        "uwQYreRBiWjn/L3Dyomm9U9JGzqwgK469vKIMIAGCSqGSIb3DQEHATAeBglghkgBZQMEAQYwEQQMo9X7vphkiOwq"
        "ZJ75AgEQoIAEDc4gMNiKFCuA77WnQmwAAAAABBCqQqfsXSly7tVgkEXjO3xBAAAAAAAA",
    ),
    (
        "Bouncy Castle",
        "P-384, X9.63 with SHA-384, by key identifier, AES-256 key wrap; AES-128-CBC",
        "p384",
        b"hello from bc",
        "MIAGCSqGSIb3DQEHA6CAMIACAQIxgc2hgcoCAQOgeKF2MBAGByqGSM49AgEGBSuBBAAiA2IABFeBE5s5xQfzNoVH"
        "V08R34EojEW24OsACuyGyvTSSyv7A31Z1gNwrXuw6jwQRBYynCOMWQZ7pHsXv5aZndj5tlqsllFqSoHGjAdbXl+s"
        "1CHP2yMiJ6C1LACqWMImAT7PDjAVBgYrgQQBCwIwCwYJYIZIAWUDBAEtMDQwMqAWBBSelnmnMNcaXjuUB1lcBc+G"
        "b1iweAQYkVt3TB0zBp2Ut6tytBfpHJxn4vp3YIpsMIAGCSqGSIb3DQEHATAdBglghkgBZQMEAQIEENcutToMWgXj"
        "9U7Iyco27lmggAQQ8FHioyt/KeYRkhbaMlL+/wAAAAAAAAAAAAA=",
    ),
    (
        "Bouncy Castle",
        "P-256, cofactor agreement, X9.63 with SHA-512, AES-128 key wrap; AES-256-GCM",
        "p256",
        b"hello from bc",
        "MIAGCyqGSIb3DQEJEAEXoIAwgAIBADGBvKGBuQIBA6BboVkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEXTXgYon4"
        "M7/Ugdxz/MXxA2fq9iyOq0DWjVksXrd6JIFgjIUi1oJzOKv3En77uWpyZFBLWwuOoXvPkeAf/rLw0TAVBgYrgQQB"
        "DgMwCwYJYIZIAWUDBAEFMEAwPjASMA0xCzAJBgNVBAMMAmNhAgEBBCiwrNyOZ+OmM8quFsj+JhvynePv+T2j2Ga8"
        "/xQeL+T59tuaF/jVNRCYMIAGCSqGSIb3DQEHATAeBglghkgBZQMEAS4wEQQM2rVy5SS3kvGmmzAsAgEQoIAEDRl9"
        "rhQT2HDim13GYnQAAAAABBCpV2Lbs1EyZ3Me1YYyJ08uAAAAAAAA",
    ),
    (
        "OpenSSL",
        "P-256, X9.63 with SHA-256, AES-256 key wrap; AES-256-CBC",
        "p256",
        b"hello from openssl",
        "MIIBGQYJKoZIhvcNAQcDoIIBCjCCAQYCAQIxgbKhga8CAQOgUaFPMAkGByqGSM49AgEDQgAE2G4zYpPKRLejWoBS"
        "f9h+2vID2MVZQmZPDZelHZ+L1r7tzQocvZfXdojUAdvmFPomMSrDJxMHM9znymrIoaJTdTAVBgYrgQQBCwEwCwYJ"
        "YIZIAWUDBAEtMEAwPjASMA0xCzAJBgNVBAMMAmNhAgEBBCiDWe2+v5R0BpweReju7ZfXpe1wR+zYQF1y7WSKl0Bd"
        "4iVPOf20fqNnMEwGCSqGSIb3DQEHATAdBglghkgBZQMEASoEEFJdeXf02EGt1CLPwshrgBWAIA70ui/RqExUfm6l"
        "+Q96e0JEtefthEK0XeaMCQUM3F4d",
    ),
    (
        "Bouncy Castle",
        "P-256; AES-128-GCM with a tag of 12 octets",
        "p256",
        b"hello from bc",
        "MIAGCyqGSIb3DQEJEAEXoIAwgAIBADGBrKGBqQIBA6BboVkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE+MVt2oGh"
        "RSEFJUjAJyC3TKgN/c/7983nwOVoeo75vgb7Uc7eH/tKjshhL02UbsLaHShCcaStxCHzjjyT6lm97zAVBgYrgQQB"
        "CwEwCwYJYIZIAWUDBAEFMDAwLjASMA0xCzAJBgNVBAMMAmNhAgEBBBjE+sNTUXTvPVgkS3PXB4xAVAqIYR+4XaEw"
        "gAYJKoZIhvcNAQcBMBsGCWCGSAFlAwQBBjAOBAxNC90tmqQXdl3tS0eggAQN+0qZAkIAYhWooJtMXQAAAAAEDH4n"
        "rrKdRQsRUhPvaAAAAAAAAA==",
    ),
    (
        "Bouncy Castle",
        "P-256; ChaCha20-Poly1305 over a SignedData, its type authenticated",
        "p256",
        b"hello from bc",
        "MIAGCyqGSIb3DQEJEAEXoIAwgAIBADGBvKGBuQIBA6BboVkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEuenv6F0V"
        "yG0kDiZbmhKp8E0beoP8DncZXgQn4rggU7R0LYafZ+W5vnP1F9KEk1G8Y2OUjEF5R6Gpk/JKuCn3AjAVBgYrgQQB"
        "CwEwCwYJYIZIAWUDBAEFMEAwPjASMA0xCzAJBgNVBAMMAmNhAgEBBCgvsgIyl0zxQ0tjn02j8pvFl6ZLSBGNkhws"
        "HDhNZou7cogi1HNIkhhgMIAGCSqGSIb3DQEHAjAbBgsqhkiG9w0BCRADEgQM1wBiqr91N7hQnK4uoIAEDR74gGAc"
        "/P6tDrNVF1UAAAAAoRowGAYJKoZIhvcNAQkDMQsGCSqGSIb3DQEHAgQQfXcJQs/bpHrffJnZTEFDRgAAAAAAAA==",
    ),
    (
        "Bouncy Castle",
        "a key given out before; ChaCha20-Poly1305",
        "kek",
        b"hello from bc",
        "MIAGCyqGSIb3DQEJEAEXoIAwgAIBADFBoj8CAQQwAwQBazALBglghkgBZQMEAS0EKAQtZc4l8G2KaaDcxLBPUjU8"
        "O6etJPPvezC4G67akWPn/UZikUAwIugwgAYJKoZIhvcNAQcBMBsGCyqGSIb3DQEJEAMSBAzUhRPC3fSrtk2zZACg"
        "gAQNsD2GmUxyy9P2lInIEwAAAAAEEE7mTGb8FaSMX4O+xrzY/dQAAAAAAAA=",
    ),
]

#: Bouncy Castle's CompressedData of `hello from bc`.
COMPRESSED = (
    "MIAGCyqGSIb3DQEJEAEJoIAwgAIBADANBgsqhkiG9w0BCRADCDCABgkqhkiG9w0BBwGggCSABBV4nMtIzcnJV0grys9V"
    "SEoGACKwBM4AAAAAAAAAAAAAAAA="
)


def octets(text: str) -> bytes:
    return base64.b64decode(text)
