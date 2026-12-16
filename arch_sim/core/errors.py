"""Shared failure type when the supplied profile lacks required evidence."""


class MissingEvidence(ValueError):
    pass


class Unsupported(ValueError):
    """No supported implementation or the requested device cannot execute it."""
