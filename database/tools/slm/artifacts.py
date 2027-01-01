"""Canonical experiment receipts."""

import json


def save(path, data):
    path.write_text(
        json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
