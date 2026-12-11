"""Binary session labels in model score order (negative = 0, positive = 1)."""

LABELS = ("negative", "positive")
LEGACY_TLS_LABELS = {"valid": "negative", "invalid": "positive"}


def session_label(value, *, legacy_tls=True):
    if legacy_tls and isinstance(value, str):
        value = LEGACY_TLS_LABELS.get(value, value)
    if value not in LABELS:
        raise ValueError(f"expected a 'negative' or 'positive' session label, got {value!r}")
    return value
