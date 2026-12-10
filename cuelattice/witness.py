"""Keyword witness tracking primitives (alias module)."""
from .ruleqc.witness import (  # noqa: F401
    KeywordWindow,
    coerce_window,
    coerce_windows,
    extend_mask,
    iter_keyword_runs,
    segment_is_witness,
    start_mask,
)
