"""Cyrillic prose and literal mixed-script controls, in two revisions."""

from unicode import offline_rag as rag
from unicode.rag_checks import KINDS

# The four changed targets are followed by clarification and refusal controls.
QUESTIONS = (
    ("Библиотека Оре\u0308л открывается?", None, 0, "Орёл» открывается"),
    ("Паром Волна отправляется?", None, 0, "Волна» отправляется"),
    ("Киі\u0308вський потяг прибуває?", None, 1, "Київський потяг прибуває"),
    ("Вартість квитка?", None, 1, "Вартість квитка"),
    ("Экспресс Ветер", None, None, "ambiguous"),
    ("Экспресс Ветер", "северный", 0, "с первого пути"),
    ("Экспресс Ветер", "южный", 2, "со второго пути"),
    ("Бюро Парк Мира", None, None, "ambiguous"),
    ('Бюро "Парк Мира"', None, 1, "работает утром"),
    ('Бюро "Мира Парк"', None, 2, "работает вечером"),
    ("Экспресс Ветер", "западный", None, "abstain"),
    ("Паром В\u006fлна", None, None, "abstain"),  # Latin o
    ("Библиотека \u039fрёл", None, None, "abstain"),  # Greek Omicron
    ("Паром Волна не отправляется", None, None, "abstain"),
    ("Київський літак", None, None, "abstain"),
)


def sample(epoch):
    opening, ferry, train, fare = (
        ("09:00", "08:30", "10:20", "120"),
        ("11:00", "09:45", "12:50", "150"),
    )[epoch]
    texts = (
        f"# Объявления\r\nБиблиотека «Орёл» открывается в {opening}. "
        f"Паром «Волна» отправляется в {ferry}.\r\nСеверный экспресс «Ветер» уходит с первого пути.",
        f"Розклад\n\nКиївський потяг прибуває о {train}. Вартість квитка — {fare} гривень.\n"
        "Бюро «Парк Мира» работает утром.",
        "Южный экспресс «Ветер» уходит со второго пути.\nБюро «Мира Парк» работает вечером.",
    )
    return tuple(
        rag.Capture(kind, f"timetable-{i}", text.encode())
        for i, (kind, text) in enumerate(zip(KINDS, texts, strict=True))
    )


def check(directory):
    from bcir.hosted.training.unicode_profiles import CYRILLIC
    from db import sources
    from unicode import document_checks as fixtures, documents
    from unicode.lookup_checks import require
    from unicode.rag_checks import ingest

    reg = sources.Registry(directory)
    now = [1]
    for epoch in (0, 1):
        now[0] = epoch + 1
        caps = sample(epoch)
        pub = ingest(
            reg, caps, now[0], CYRILLIC.generation, publish=documents.publish, first=epoch == 0
        )
        reader = fixtures.service(reg, pub, lambda: now[0])
        for query, qualifier, source, anchor in QUESTIONS:
            result = reader.ask(query, qualifier=qualifier, k=1 if anchor == "ambiguous" else 3)
            if source is None:
                require(
                    result.status == anchor and result.value is None and result.citation is None,
                    "unsafe Cyrillic release",
                )
                continue
            c = result.citation
            cap = caps[source]
            require(
                result.status == "passage"
                and c is not None
                and c.source == cap.source
                and c.sha256 == rag.digest(cap.raw)
                and cap.raw[c.begin : c.end] == result.value.encode()
                and anchor in result.value,
                "Cyrillic source citation",
            )
        other = fixtures.service(reg, pub, lambda: now[0], "other")
        for query in ("Экспресс Ветер", "Библиотека Орёл"):
            denied = other.ask(query)
            require(
                denied.status == "abstain" and denied.value is None and denied.citation is None,
                "hidden timetable",
            )
