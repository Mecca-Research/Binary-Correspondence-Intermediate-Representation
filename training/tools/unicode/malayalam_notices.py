"""Malayalam notices with canonical vowel searches and byte-exact citations."""

from bcir.hosted.training.unicode_profiles import MALAYALAM
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def malayalam(epoch):
    opening, flight, train, fare = (
        ("൦൯:൦൦", "൦൮:൩൦", "൧൦:൨൦", "൧൨"),
        ("൧൧:൦൦", "൦൯:൪൫", "൧൨:൫൦", "൧൫"),
    )[epoch]
    return _captures(
        "malayalam",
        (
            f"# അറിയിപ്പ്\r\nകൊച്ചി മലയാളം ലൈബ്രറി ഹാൾ ൧൨ രാവിലെ {opening} മണിക്ക് തുറക്കും. വിമാനം (BC17) {flight} മണിക്ക് പുറപ്പെടും.\r\nആലപ്പുഴ റൂട്ട് വടക്കേ കവാടം ബസ് ൧.",
            f"സമയക്രമം\n\nകോട്ടയം ട്രെയിൻ {train} മണിക്ക് പുറപ്പെടും. വിദ്യാർത്ഥി ടിക്കറ്റ് നിരക്ക് {fare} രൂപ.\nസംഘം നീല പൂവ് രാവിലെ.",
            "ആലപ്പുഴ റൂട്ട് തെക്കേ കവാടം ബസ് ൨.\nസംഘം പൂവ് നീല വൈകുന്നേരം.",
        ),
    )


QUESTIONS = (
    ("കൊച്ചി മലയാളം ലൈബ്രറി ഹാൾ ൧൨", None, 0, "കൊച്ചി മലയാളം"),
    ("വിമാനം BC17", None, 0, "(BC17)"),
    ("കോട്ടയം ട്രെയിൻ", None, 1, "കോട്ടയം"),
    ("വിദ്യാർത്ഥി ടിക്കറ്റ് നിരക്ക്", None, 1, "രൂപ"),
    ("ആലപ്പുഴ റൂട്ട്", None, None, "ambiguous"),
    ("ആലപ്പുഴ റൂട്ട്", "വടക്കേ കവാടം", 0, "ബസ് ൧"),
    ("ആലപ്പുഴ റൂട്ട്", "തെക്കേ കവാടം", 2, "ബസ് ൨"),
    ("സംഘം നീല പൂവ്", None, None, "ambiguous"),
    ('സംഘം "നീല പൂവ്"', None, 1, "രാവിലെ"),
    ('സംഘം "പൂവ് നീല"', None, 2, "വൈകുന്നേരം"),
    ("ആലപ്പുഴ റൂട്ട്", "കിഴക്കേ കവാടം", None, "abstain"),
    ("വിമാനം B\u042117", None, None, "abstain"),
    ("കൊചചി മലയാളം ലൈബ്രറി ഹാൾ ൧൨", None, None, "abstain"),
    ("കോട്ടയം ട്രെയിന\u0d4d\u200d", None, None, "abstain"),
    ("കൊച്ചി മലയാളം ലൈബ്രറി ഹാൾ 12", None, None, "abstain"),
)
PANELS = ((MALAYALAM, malayalam, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, MALAYALAM.generation, malayalam, QUESTIONS)
    raw = "കൊച്ചി കോട്ടയം. കൌതുകം കൗതുകം. ട്രെയിൻ ട്രെയിന്.".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)]
        == ["കൊച്ചി കോട്ടയം.", "കൌതുകം കൗതുകം.", "ട്രെയിൻ ട്രെയിന്."]
        and tuple(documents.words(raw.decode()))
        == ("കൊച്ചി", "കോട്ടയം", "കൌതുകം", "കൗതുകം", "ട്രെയിൻ", "ട്രെയിന്"),
        "Malayalam vowels, chillu or source boundaries",
    )
