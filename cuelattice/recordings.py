"""Alias module for :mod:`cuelattice.recording` (recording-identity joint loss)."""
from .recording import *  # noqa: F401,F403
from .recording import (  # noqa: F401
    AFTER,
    BEFORE,
    NoCommonExplanation,
    Recording,
    RecordingAnalysis,
    RecordingBatchResult,
    RecordingItem,
    RecordingSegment,
    SegmentGradient,
    analyze_recording,
    coerce_recording,
    coerce_segment,
    evaluate_recordings,
    evaluate_recording_batch,
    evaluate_recording_segments,
    evaluate_segments,
    joint_overlap_loss,
    joint_recording,
    joint_recording_loss,
    recording_loss,
)
