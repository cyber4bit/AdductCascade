"""Input and numerical checks."""


def require(condition, reason):
    if not condition:
        raise ValueError(reason)
