"""Compatibility module for the speaker-prior correction feature."""

from .speaker_prior import *  # noqa: F401,F403
from .speaker_prior import (  # noqa: F401
    BatchRecordingDeclaration,
    IncompleteSpeakerBatch,
    SpeakerBatchDeclaration,
    SpeakerPriorBatch,
    SpeakerPriorBatchBuilder,
    SpeakerPriorBatchItem,
    SpeakerPriorBatchResult,
    SpeakerPriorError,
    SpeakerPriorNotEstimable,
    SpeakerPriorStationReport,
    SpeakerReferenceStatistics,
    SpeakerRecording,
    StationScoreBundle,
    evaluate_declared_speaker_batch,
    evaluate_speaker_prior_batch,
    reference_statistics,
)

evaluate_speaker_correction = evaluate_speaker_prior_batch
correct_speaker_priors = evaluate_speaker_prior_batch
