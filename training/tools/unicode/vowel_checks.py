"""Thai and Lao preposed-vowel contractions and canonical ordering at UTF-8 splits."""

from slm import record_profile as rp
from unicode.lookup_checks import require


def splits(segmenter, text, grapheme, word):
    raw = text.encode()
    for kind, stops in (("grapheme", grapheme), ("word", word)):
        expected = [(i, 3 * i) for i in stops]
        for i in range(len(raw) + 1):
            require(
                list(segmenter.utf8_boundaries((raw[:i], raw[i:]), kind=kind)) == expected,
                f"{kind} at byte {i} in {text!r}",
            )


def check_mark_orders(collator, segmenter, letters, vowels, lower, tones, *, expansions=None):
    engine = collator.normalizer
    for cp in letters:
        letter = chr(cp)
        expanded = (expansions or {}).get(letter, letter)
        for vowel in vowels:
            # DUCET contracts a preposed vowel with the following consonant.
            require(
                collator.elements(vowel + letter)
                == collator.elements(letter) + collator.elements(vowel),
                "contextual collation",
            )
            splits(segmenter, vowel + letter, (0, 1, 2), (0, 1, 2))
        for low in lower:
            for tone in tones:
                raw = letter + tone + low
                canon = letter + low + tone
                require(
                    all(
                        engine.normalize(f, raw, quick=q)
                        == ((expanded if "K" in f else letter) + low + tone)
                        for f in ("NFD", "NFC", "NFKD", "NFKC")
                        for q in (False, True)
                    )
                    and rp.nfc_lf(raw) == canon
                    and tuple(rp.raw_alignment(raw)) == (((0, 3),), ((6, 9),), ((3, 6),))
                    and collator.sort_key(raw) == collator.sort_key(canon),
                    f"mark order and exact origins for {raw!r}",
                )
                splits(segmenter, raw, (0, 3), (0, 3))
                splits(segmenter, canon, (0, 3), (0, 3))
