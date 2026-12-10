"""Keyword category and half-open witness window primitives."""
from .ruleqc.witness import (  # noqa: F401
    KeywordSpan,
    KeywordWindow,
    TimeWindow,
    WitnessWindow,
    coerce_window,
    coerce_windows,
    iter_keyword_runs,
    keyword_index,
    segment_is_witness,
)
from .ruleqc.recording import RuleRecording  # noqa: F401
