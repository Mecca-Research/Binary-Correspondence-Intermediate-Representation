"""Small contract helpers used by the database and alignment runtime."""


def require(ok, why):
    if not ok:
        raise ValueError(why)


def refuse(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except ValueError:
        return
    raise ValueError(f"unexpected acceptance by {call.__name__}")
