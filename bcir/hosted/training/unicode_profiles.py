"""Independent pins for full character catalogs using the same Unicode 17 engines."""

from typing import NamedTuple

from . import unicode_tables


class Repertoire(NamedTuple):
    profile: str
    generation: str
    records: str
    rows: str
    count: int


LATIN = Repertoire(
    "latin-v5",
    unicode_tables.GENERATION_SHA256,
    "f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a",
    "0691414678da3cb6705cafcc2d305530f535103037b7a3205519ee42813efb6d",
    2285,
)
GREEK = Repertoire(
    "latin-greek-v1",
    "9a20845889b9087c407572c4b12cc9a293f36b301bceeaa0901cb681f0ef2f9b",
    "c52e26462f7d5ce9d873d0f79863e02fe413faa30a0c6b6b85ee4ab4bc06fe57",
    "92c60a1523cea91b34cb2697edf7d8930a36dba568db7427f848566040f791a2",
    2802,
)

CYRILLIC = Repertoire(
    "latin-greek-cyrillic-v1",
    "e6f863f6a208ef3c6007ffa3f4ef784ff11d874f2eec05847300127a137114ea",
    "c0b97f52df8ee0b0a80d7d700c3a22b97097eaff80ba9d0d98a6ea924db2f224",
    "2f31e098638e9da5245ed0a203896e8711915a1a68b877bbed72442315e4aebd",
    3308,
)

ARMENIAN = Repertoire(
    "latin-greek-cyrillic-armenian-v1",
    "f3880c5e664f9ec5d890fead7332e5cf8ffe8058ecc4cfe61ddf3cc7036c66b6",
    "d65422b100f3ad9deb367284e83bf7b0ad69f6bad50d54a83dfc6d3183d99c21",
    "49af83479ec9fff5813b03a1a80e1c48c671ff25f2ba712a9f89470aa2bde5df",
    3399,
)

GEORGIAN = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-v1",
    "a8643511088e25a6509467dc96690cfc6897a49cb81a2222041be2108c81641f",
    "8518582e00d27c747638346fe29a2129a04d7ea48845cbbcd54826820d53ca57",
    "bac1e857e6b226a32227c64ae684f3f975548289cd72eb3171aac76958260345",
    3573,
)

HEBREW = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-v1",
    "6482ad0a3923ee75f388362f04688013d29c50f656f3ffabec79919584a14b36",
    "c44dd4692cb5efea07479ac51964d7b953ea5151d693644a61ea96a745550e1c",
    "699dcbd81a007a251779d24a64001379f004954e74f5a4fc6bc771ce768f7944",
    3661,
)

ARABIC = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-v1",
    "4872df60e3e109657ee8acfe71770ad0a3c50666a4f334c5c3b19a271e5acb68",
    "57ab284716d207fb5c3b88bb3389a1f4ba4f70a679021a18516ae87c083e0274",
    "1e5451f52dc93231679f882f7d994603556a7800d6798a7255ce2396f3f4ec7c",
    5065,
)

SYRIAC = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-v1",
    "196fe5442220e7fd19b2199fc2c28d0e1d90c42992239c6d18cbf861e22ef8a7",
    "8afa8f2f5588796825b84380b85f97d8cd83b6fdf10ba6a9660433b91bf94ca0",
    "45ac821d3710437d6b90b450d779e0db99b2b9c6eddb9fe7ea585cb4cecec699",
    5153,
)

THAANA = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-v1",
    "d8a3d1194d92af725bdbe28f78f59db20336c62dc5c8d8a7e2794788811c35ce",
    "da024cc2866095dec046045d742dd1c86e7533b6f7e13509104d8aba1664f147",
    "a7e4e6f8d99b1495b4cb58e036c519094ff207d344cbd6180145343a620b87ea",
    5203,
)

NKO = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-v1",
    "9b746060ac783b17291b117b9e6423c44f75a51f25b6e7001f95c25ec2fd67e7",
    "a7b1990009e2b3477857155280aa5e06b36da924f7cfe510eff48e3ad4d0b4f6",
    "fd80b45511dcf5c4277caca3be29bf4622068b68fd3d934e71f960c3c5945d83",
    5265,
)

DEVANAGARI = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-v1",
    "d7b86563b65f0362bfa13649bbc042006cb7ca4687fd63ad7963ce810cae2a09",
    "54b1a7c56c542ce981cc99d61bd9fb28b098a908808605cd414ab1093c765b0b",
    "77ac999128e992f062815e32c677f2f2bd9c76507900a0f88d667fea9f50b5d0",
    5435,
)

BENGALI = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-v1",
    "cf3a5733856174bbbf41474f5a9fcac645dc81262e254b23c176f79213dbd29a",
    "9c1d568e46965b4927f66d3cd9e0c9cebe3a181e39ad3d0a3dd105fc90778776",
    "cd04bacc7cc5870cd713ff8d20b2efa46df133fb3c14b89f320f74bc260a270e",
    5531,
)

GURMUKHI = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-v1",
    "6a211f73bf90c6f286a0efccbcb02e23959383c51dac17278d3766944c6e86a7",
    "0aabe1658eaa83723eaaf8bf3f928ecfbf421f6e88059f7218cd6e05b0f598ef",
    "a83a130ab06466d0a5fc6e2e024c488b99e313dbb478c09c7c0d058c856a4b57",
    5611,
)

GUJARATI = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-v1",
    "e9bf337888172a18e8f47062277a273485495c5bc7d24ba713ba88b1fc71a6b5",
    "679112f860bdb3adc57df5506e506271524a91389ff2bad9edd1e3d9e3b8d20d",
    "e0cd8f4b14cd6e6a86bf5e4f19bc83ce937a8062f260de829c7afd43ef3d698f",
    5702,
)

ODIA = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-v1",
    "14e09a7a713b5634a3b10ea55c993e60d049a3fca62058e45b45b2fc75e00067",
    "1b6eb0e53040853df7c72f53fc06a0979cf5c8d9f1fedea21a5716ab6751058c",
    "e368bef4fffc061eed7e5ac11f9d572c0259153332e76ce87cb053f71305ecf4",
    5793,
)

TAMIL = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-v1",
    "c3538254d94841347ae52e33800979136441f350a54a6539f0c084e1f8f96c05",
    "8356c828c329d89d97692e98ff3a0206d4ee2ad2a1f1a2f01ea1726d589237ef",
    "a224279f34020a73d29b0e019c9b4c419fd56200b7598110f3ffa8ffd49e9797",
    5865,
)

TELUGU = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-v1",
    "2a6dad3b16be859b07e99aa99de8a2c0f891d9572575fbc484c30660086df53d",
    "35372288ee17e2f146c70839f69badff24bfe837637aa01b3f8595ac4472b657",
    "2c646dafc1179ec04fe4a3eca0f249b542e8a365d25c9f062bd61c435141600c",
    5966,
)

KANNADA = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-v1",
    "41ba48395f3e75231552ff0addb7b5988aaa10267fec5a1c490cc6742bca9401",
    "98168bc5c5478aced2db60ca1157dd68af36dddb8ec6dc158484313307f93ef6",
    "6f122181c3759379392b233ea119e654688a44b3f53ed5c90eabb7da653b6aa0",
    6058,
)

MALAYALAM = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-v1",
    "e3cfb13698cbb68044c09ec5ca6e0195ed2e1e160ef0e757610ef12807e1e1ef",
    "eb0dfb90d5d23b06242e0ed8b32cdb8e0461d8d293405ee6b84a280e826e7f30",
    "4c17c27ed733629c9fb01b380922c24557424c3cfacc1526a38a02fedd98962c",
    6176,
)

SINHALA = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-v1",
    "a5bd0b5916e233e13f9f3a8ab9279eb357a8b4f52082c7910af113c3ca5234db",
    "7403703d5235ad6f0082cab76296c889886e19e7b1e31d4ea29b90f982b0b2ed",
    "ea41a6c3a7e256cd1846255af41534c606027d6aa9b26ecf14fc10603fc805f0",
    6287,
)

THAI = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-v1",
    "3c205ee96e659ad4bee8c4ecc698d941d24522bf0414c3aa6c659dff6f07250b",
    "841cce8a568e0cf168b86dad33a0251e9b2e8a3fb53c9bc7360ef17557ce0453",
    "31e366c3aad8c2e79c0aa69811d3e18f8a6cf1e05b5af508fc7cdd4e32d145d8",
    6374,
)

LAO = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-lao-v1",
    "47dac33bad4a7b4dde4ff8a29266c8410e670310537f9fe927f756ecf4a983cb",
    "81c735fbe0fa0e70c6a2674b9a2a0e6e8886c5b58807e5e0118ef145fa8522de",
    "8f013c9ed1e2c1662bdd42e820905403c10352fd7ab3a5d73554058ba38c9728",
    6457,
)

TIBETAN = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-lao-tibetan-v1",
    "4c184f4e4ba3051f2c80e427a655aa608f528bed7adc26554093bfa9ef3245d4",
    "1aba2da2924d13c6486b981cba7b958555af10548f8d5369d08f0e67211097a9",
    "de7105e94546eff569ac1fcfb8e3f83f53a796f58fbb767ae4e776861b8208c5",
    6668,
)

REPERTOIRES = (
    LATIN,
    GREEK,
    CYRILLIC,
    ARMENIAN,
    GEORGIAN,
    HEBREW,
    ARABIC,
    SYRIAC,
    THAANA,
    NKO,
    DEVANAGARI,
    BENGALI,
    GURMUKHI,
    GUJARATI,
    ODIA,
    TAMIL,
    TELUGU,
    KANNADA,
    MALAYALAM,
    SINHALA,
    THAI,
    LAO,
    TIBETAN,
)


def pinned(digest: str) -> Repertoire:
    for item in REPERTOIRES:
        if digest == item.generation:
            return item
    raise ValueError("unsupported Unicode generation")


# Read-only storage qualification. Keep the 23 language experiments frozen.
HANGUL_STORAGE = Repertoire(
    "hangul-storage-v1",
    "a1a79305c214b9dd09c8b4c4adc7619921706cee7becd1f2f878dbf1f2e9efc0",
    "03cb848abc1f861a4794941de2c15c8fe21a38fd09310c1b68c56980f717530e",
    "fc81f454d2a9e377af6f272659a4f7029a45327a00063b161a99faf034f020d0",
    18291,
)


def catalog_pin(digest: str) -> Repertoire:
    return HANGUL_STORAGE if digest == HANGUL_STORAGE.generation else pinned(digest)
