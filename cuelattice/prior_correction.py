"""Compatibility module for leave-one-speaker-out prior correction."""

from .speaker_prior import *  # noqa: F401,F403
from .speaker_prior import (  # noqa: F401
    SpeakerPriorBatch,
    SpeakerPriorBatchResult,
    SpeakerRecording,
    evaluate_speaker_prior_batch,
    reference_statistics,
)

correct_prior = evaluate_speaker_prior_batch
prior_correction = evaluate_speaker_prior_batch
