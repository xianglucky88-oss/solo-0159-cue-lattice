"""Speaker-aware batch entry point compatibility module."""

from .speaker_prior import *  # noqa: F401,F403
from .speaker_prior import (  # noqa: F401
    SpeakerPriorBatch,
    SpeakerPriorBatchBuilder,
    SpeakerPriorBatchResult,
    SpeakerRecording,
    StationScoreBundle,
    evaluate_declared_speaker_batch,
    evaluate_speaker_prior_batch,
)

run_speaker_batch = evaluate_speaker_prior_batch
evaluate_speaker_batch = evaluate_speaker_prior_batch
