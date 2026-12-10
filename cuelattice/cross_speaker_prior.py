"""Cross-speaker reference-prior gradient compatibility module."""

from .speaker_prior import *  # noqa: F401,F403
from .speaker_prior import (  # noqa: F401
    SpeakerPriorBatchResult,
    SpeakerRecording,
    evaluate_speaker_prior_batch,
    reference_statistics,
)

evaluate_cross_speaker_prior = evaluate_speaker_prior_batch
cross_speaker_prior_batch = evaluate_speaker_prior_batch
