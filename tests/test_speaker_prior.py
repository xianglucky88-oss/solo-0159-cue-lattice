"""Behavioral and numerical checks for leave-one-speaker-out prior correction."""

import random
import unittest
from math import exp, fsum, isfinite, log

from cuelattice import (
    BatchRecordingDeclaration,
    IncompleteSpeakerBatch,
    NoAlignment,
    SpeakerBatchDeclaration,
    SpeakerPriorBatchBuilder,
    SpeakerPriorNotEstimable,
    SpeakerRecording,
    StationScoreBundle,
    Utterance,
    Vocabulary,
    Window,
    analyze,
    evaluate_declared_speaker_batch,
    evaluate_speaker_prior_batch,
    reference_statistics,
)

VOCAB = Vocabulary(("blank", "x", "y", "z"))
CLASSES = VOCAB.size


def softmax(row):
    peak = max(row)
    shifted = [value - peak for value in row]
    weights = [exp(value) for value in shifted]
    total = fsum(weights)
    return tuple(weight / total for weight in weights)


def make_scores(seed, rows, width=CLASSES):
    rng = random.Random(seed)
    return tuple(
        tuple(rng.uniform(-1.0, 1.0) for _ in range(width))
        for _ in range(rows)
    )


def logical_specs():
    """A fixed logical batch with three speakers and three stations."""
    return [
        {
            "id": "a1", "speaker": "A", "station": "S1", "target": (1, 2),
            "windows": (Window(0, 0, 2),), "scores": make_scores(11, 3),
        },
        {
            "id": "a2", "speaker": "A", "station": "S2", "target": (3,),
            "windows": (), "scores": make_scores(22, 2),
        },
        {
            "id": "b1", "speaker": "B", "station": "S1", "target": (1, 3),
            "windows": (Window(1, 2, 4),), "scores": make_scores(33, 4),
        },
        {
            "id": "b2", "speaker": "B", "station": "S3", "target": (2,),
            "windows": (), "scores": make_scores(44, 1),
        },
        {
            "id": "c1", "speaker": "C", "station": "S2", "target": (2, 3),
            "windows": (), "scores": make_scores(55, 2),
        },
    ]


def materialize(specs, *, layout="canonical", pad=None):
    """Materialize specs in one of several physically equivalent layouts."""
    pad = pad or {}
    recordings = []
    for spec in specs:
        scores = list(spec["scores"])
        extra = pad.get(spec["id"], 0)
        if extra:
            # Padding values are deliberately non-zero and must be ignored.
            scores.extend(tuple(1000.0 + c for c in range(CLASSES)) for _ in range(extra))
        station = spec["station"]
        order_index = next(i for i, item in enumerate(specs) if item["id"] == spec["id"])
        if layout == "padded_regrouped":
            station = {"a1": "north", "a2": "south", "c1": "east",
                       "b1": "west", "b2": "west"}[spec["id"]]
        elif layout == "reverse":
            station = {"a1": "S1", "a2": "S2", "c1": "S2",
                       "b1": "S1", "b2": "S3"}[spec["id"]]
        recordings.append(SpeakerRecording(
            recording_id=spec["id"],
            speaker_id=spec["speaker"],
            station_id=station,
            vocabulary=VOCAB,
            scores=tuple(scores),
            target=spec["target"],
            windows=spec["windows"],
            score_version="v1",
            valid_frames=len(spec["scores"]),
        ))
    if layout == "reverse":
        recordings.reverse()
    return tuple(recordings)


def independent_reference(specs, reduction="mean", vocabulary=VOCAB):
    """Straightforward reference composed from the public CTC analyzer."""
    width = vocabulary.size
    probabilities = {}
    for spec in specs:
        probabilities[spec["id"]] = [softmax(row) for row in spec["scores"]]

    speaker_of = {spec["id"]: spec["speaker"] for spec in specs}
    speaker_frames = {}
    for spec in specs:
        speaker_frames[spec["speaker"]] = speaker_frames.get(spec["speaker"], 0) + len(spec["scores"])
    total_frames = sum(speaker_frames.values())
    speakers = tuple(speaker_frames)

    priors = {}
    reference_counts = {}
    for speaker in speakers:
        other_ids = [spec["id"] for spec in specs if spec["speaker"] != speaker]
        count = sum(len(probabilities[rid]) for rid in other_ids)
        reference_counts[speaker] = count
        priors[speaker] = tuple(
            fsum(probabilities[rid][t][c]
                 for rid in other_ids for t in range(len(probabilities[rid]))) / count
            for c in range(width)
        )

    losses = {}
    gradients = {}
    adjoint_sums = {}
    corrected_predictions = {}
    for spec in specs:
        rid = spec["id"]
        speaker = spec["speaker"]
        prior = priors[speaker]
        corrected_q_rows = []
        for probability_row in probabilities[rid]:
            unnormalized = tuple(probability_row[c] / prior[c] for c in range(width))
            total = fsum(unnormalized)
            corrected_q_rows.append(tuple(value / total for value in unnormalized))
        corrected_predictions[rid] = tuple(corrected_q_rows)
        corrected = tuple(
            tuple(spec["scores"][t][c] - log(prior[c]) for c in range(width))
            for t in range(len(spec["scores"]))
        )
        analysis = analyze(Utterance(rid, vocabulary, corrected, spec["target"], spec["windows"]))
        losses[rid] = analysis.loss
        gradients[rid] = analysis.gradient
        adjoint_sums[rid] = tuple(
            fsum(analysis.gradient[t][c] for t in range(len(spec["scores"])))
            for c in range(width)
        )

    speaker_adjoints = {}
    coefficients = {}
    for speaker in speakers:
        ids = [spec["id"] for spec in specs if spec["speaker"] == speaker]
        aggregated = tuple(fsum(adjoint_sums[rid][c] for rid in ids) for c in range(width))
        speaker_adjoints[speaker] = aggregated
        coefficients[speaker] = tuple(
            -aggregated[c] / (reference_counts[speaker] * priors[speaker][c])
            for c in range(width)
        )

    cross = {}
    for spec in specs:
        rid = spec["id"]
        speaker = spec["speaker"]
        rows = []
        for probability_row in probabilities[rid]:
            terms = []
            for other_speaker in speakers:
                if other_speaker == speaker:
                    continue
                coefficient = coefficients[other_speaker]
                weighted = fsum(coefficient[c] * probability_row[c] for c in range(width))
                terms.append(tuple(
                    coefficient[c] * probability_row[c]
                    - probability_row[c] * weighted
                    for c in range(width)
                ))
            rows.append(tuple(fsum(term[c] for term in terms) for c in range(width)))
        cross[rid] = tuple(rows)

    count = len(specs)
    scale = 1.0 / count if reduction == "mean" else 1.0
    batch_loss = fsum(losses[spec["id"]] for spec in specs) * scale
    return {
        "losses": losses,
        "corrected_predictions": corrected_predictions,
        "gradients": gradients,
        "cross": cross,
        "priors": priors,
        "counts": reference_counts,
        "batch_loss": batch_loss,
        "scale": scale,
    }


def assert_close_rows(testcase, actual, expected, tol=1e-10):
    testcase.assertEqual(len(actual), len(expected))
    for actual_row, expected_row in zip(actual, expected, strict=True):
        testcase.assertEqual(len(actual_row), len(expected_row))
        for actual_value, expected_value in zip(actual_row, expected_row, strict=True):
            testcase.assertAlmostEqual(actual_value, expected_value, delta=tol)


class SpeakerPriorTests(unittest.TestCase):
    def test_independent_reference_and_layout_invariance(self):
        specs = logical_specs()
        reference = independent_reference(specs)
        canonical = materialize(specs, layout="canonical")
        result = evaluate_speaker_prior_batch(canonical)

        self.assertEqual(result.reference_frame_count("A"), 7)
        self.assertEqual(result.reference_frame_count("B"), 7)
        self.assertEqual(result.reference_frame_count("C"), 10)
        self.assertEqual(result.reference_statistics.speaker_frame_counts,
                         {"A": 5, "B": 5, "C": 2})

        self.assertAlmostEqual(result.batch_loss, reference["batch_loss"], delta=1e-12)
        for speaker, prior in reference["priors"].items():
            assert_close_rows(
                self,
                (result.reference_prior(speaker),),
                (prior,),
                tol=1e-12,
            )

        for spec in specs:
            item = result.item(spec["id"])
            self.assertAlmostEqual(item.loss, reference["losses"][spec["id"]], delta=1e-10)
            assert_close_rows(
                self, item.corrected_predictions,
                reference["corrected_predictions"][spec["id"]], tol=1e-12,
            )
            for row in item.corrected_predictions:
                self.assertAlmostEqual(fsum(row), 1.0, delta=1e-12)
            assert_close_rows(self, item.own_loss_gradient, reference["gradients"][spec["id"]])
            assert_close_rows(self, item.other_speaker_loss_gradient, reference["cross"][spec["id"]])
            expected_submitted = tuple(
                tuple(reference["scale"] * (
                    reference["gradients"][spec["id"]][t][c]
                    + reference["cross"][spec["id"]][t][c]
                ) for c in range(CLASSES))
                for t in range(len(spec["scores"]))
            )
            assert_close_rows(self, item.batch_gradient, expected_submitted)
            self.assertEqual(item.padded_batch_gradient[len(spec["scores"]):], ())

        padded_specs = materialize(
            specs,
            layout="padded_regrouped",
            pad={"a1": 2, "a2": 1, "b1": 3, "b2": 0, "c1": 2},
        )
        padded_result = evaluate_speaker_prior_batch(padded_specs)
        self.assertEqual(padded_result.reference_counts, result.reference_counts)
        self.assertAlmostEqual(padded_result.batch_loss, result.batch_loss, delta=1e-12)
        for spec in specs:
            old = result.item(spec["id"])
            new = padded_result.item(spec["id"])
            self.assertAlmostEqual(new.loss, old.loss, delta=1e-12)
            self.assertEqual(new.padded_frames, len(spec["scores"]) + {"a1": 2, "a2": 1, "b1": 3, "b2": 0, "c1": 2}[spec["id"]])
            assert_close_rows(self, new.own_loss_gradient, old.own_loss_gradient, tol=1e-12)
            assert_close_rows(self, new.other_speaker_loss_gradient, old.other_speaker_loss_gradient, tol=1e-12)
            assert_close_rows(self, new.batch_gradient, old.batch_gradient, tol=1e-12)
            # Every supplied padding row is explicitly zero in both terms.
            for padded_own, padded_cross in zip(
                new.padded_own_loss_gradient[new.valid_frames:],
                new.padded_other_speaker_loss_gradient[new.valid_frames:],
                strict=True,
            ):
                self.assertEqual(padded_own, (0.0,) * CLASSES)
                self.assertEqual(padded_cross, (0.0,) * CLASSES)

        reverse = materialize(specs, layout="reverse", pad={"a1": 4})
        reverse_result = evaluate_speaker_prior_batch(reverse)
        self.assertEqual(reverse_result.reference_counts, result.reference_counts)
        self.assertAlmostEqual(reverse_result.batch_loss, result.batch_loss, delta=1e-12)
        for spec in specs:
            old = result.item(spec["id"])
            new = reverse_result.item(spec["id"])
            assert_close_rows(self, new.batch_gradient, old.batch_gradient, tol=1e-12)

        # An empty station with no data does not change counts or outputs.
        bundles = [
            StationScoreBundle("north", [_recording_for(padded_specs, "a1")]),
            StationScoreBundle("south", [_recording_for(padded_specs, "a2")]),
            StationScoreBundle("east", [_recording_for(padded_specs, "c1")]),
            StationScoreBundle("west", [
                _recording_for(padded_specs, "b1"),
                _recording_for(padded_specs, "b2"),
            ]),
            StationScoreBundle("unused-empty", ()),
        ]
        declaration = SpeakerBatchDeclaration(tuple(
            BatchRecordingDeclaration(
                spec["id"], spec["speaker"],
                {"a1": "north", "a2": "south", "c1": "east", "b1": "west", "b2": "west"}[spec["id"]],
                "v1", len(spec["scores"]),
            )
            for spec in specs
        ))
        declared_result = evaluate_declared_speaker_batch(declaration, bundles)
        self.assertEqual(declared_result.reference_counts, result.reference_counts)
        self.assertAlmostEqual(declared_result.batch_loss, result.batch_loss, delta=1e-12)
        self.assertEqual(declared_result.station_report("unused-empty").items, ())
        self.assertEqual(declared_result.station_gradients("unused-empty"), ())

    def test_builder_requires_all_declared_versions(self):
        specs = [logical_specs()[0], logical_specs()[2]]
        recordings = materialize(specs)
        declaration = SpeakerBatchDeclaration(tuple(
            BatchRecordingDeclaration(r.recording_id, r.speaker_id, r.station_id, "v1", r.effective_frames)
            for r in recordings
        ))
        bundle = StationScoreBundle(recordings[0].station_id, [recordings[0]])
        builder = SpeakerPriorBatchBuilder(declaration)
        builder.add_station(bundle)
        self.assertFalse(builder.complete)
        self.assertEqual(builder.missing_recording_ids, ("b1",))
        with self.assertRaises(IncompleteSpeakerBatch):
            builder.publish()

        wrong_version = SpeakerRecording(
            recordings[1].recording_id, recordings[1].speaker_id, recordings[1].station_id,
            VOCAB, recordings[1].scores, recordings[1].target, recordings[1].windows,
            score_version="v2", valid_frames=recordings[1].effective_frames,
        )
        with self.assertRaises(ValueError):
            builder.add(wrong_version)

        builder.add(recordings[1])
        result = builder.publish()
        self.assertEqual(tuple(item.recording_id for item in result.items), ("a1", "b1"))

    def test_reduction_scaling(self):
        specs = [logical_specs()[0], logical_specs()[2]]
        recordings = materialize(specs)
        mean = evaluate_speaker_prior_batch(recordings, reduction="mean")
        total = evaluate_speaker_prior_batch(recordings, reduction="sum")
        self.assertAlmostEqual(total.batch_loss, mean.batch_loss * len(recordings), delta=1e-12)
        for mean_item, total_item in zip(mean.items, total.items, strict=True):
            assert_close_rows(
                self, total_item.batch_gradient,
                tuple(tuple(value * len(recordings) for value in row) for row in mean_item.batch_gradient),
                tol=1e-12,
            )
            assert_close_rows(self, total_item.own_loss_gradient, mean_item.own_loss_gradient)

    def test_empty_other_reference_is_not_estimable(self):
        only_speaker = SpeakerRecording(
            "only", "solo", "station", VOCAB,
            ((0.1, -0.2, 0.3, 0.0),) * 2, (1,),
        )
        with self.assertRaises(SpeakerPriorNotEstimable):
            reference_statistics([only_speaker])
        with self.assertRaises(SpeakerPriorNotEstimable):
            evaluate_speaker_prior_batch([only_speaker])

        positive = SpeakerRecording(
            "positive", "A", "station", VOCAB,
            ((0.0, 1.0, 0.0, 0.0),) * 2, (1,),
        )
        empty_recording = SpeakerRecording(
            "empty-target", "B", "station", VOCAB, (), (),
        )
        with self.assertRaises(SpeakerPriorNotEstimable):
            evaluate_speaker_prior_batch([positive, empty_recording])

    def test_invalid_alignment_names_recording(self):
        good = SpeakerRecording(
            "good", "A", "s1", VOCAB,
            ((0.0, 0.2, -0.1, 0.1),) * 3, (1,),
        )
        bad = SpeakerRecording(
            "bad-repeat", "B", "s2", VOCAB,
            ((0.0, 0.2, -0.1, 0.1),), (1, 1),
        )
        with self.assertRaises(NoAlignment) as context:
            evaluate_speaker_prior_batch([good, bad])
        self.assertIn("bad-repeat", str(context.exception))

    def test_tiny_but_supported_prior_retains_correction(self):
        small_vocab = Vocabulary(("blank", "rare"))
        tiny = 1e-12
        rare_score = log(tiny / (1.0 - tiny))
        # Speaker B supplies a reference whose rare-class prior is about 1e-12.
        b = SpeakerRecording(
            "b-rare-reference", "B", "station-b", small_vocab,
            ((0.0, rare_score), (0.0, rare_score)), (1,),
        )
        # Speaker A has a near-uniform original prediction for its own frames.
        a = SpeakerRecording(
            "a-corrected", "A", "station-a", small_vocab,
            ((0.0, 0.0), (0.0, 0.0)), (1,),
        )
        result = evaluate_speaker_prior_batch([a, b])
        prior_a = result.reference_prior("A")
        self.assertGreater(prior_a[1], 0.0)
        self.assertLess(prior_a[1], 1e-10)
        self.assertTrue(all(all(isfinite(value) for value in row)
                            for item in result.items for row in item.batch_gradient))

        ref = independent_reference([
            {"id": a.recording_id, "speaker": "A", "scores": a.scores,
             "target": a.target, "windows": ()},
            {"id": b.recording_id, "speaker": "B", "scores": b.scores,
             "target": b.target, "windows": ()},
        ], vocabulary=small_vocab)
        assert_close_rows(self, result.item("a-corrected").own_loss_gradient,
                          ref["gradients"]["a-corrected"], tol=1e-9)
        assert_close_rows(self, result.item("a-corrected").other_speaker_loss_gradient,
                          ref["cross"]["a-corrected"], tol=1e-9)
        self.assertLess(result.item("a-corrected").loss, 2.0)

    def test_total_gradient_matches_finite_difference(self):
        specs = logical_specs()[:3]
        recordings = materialize(specs)
        result = evaluate_speaker_prior_batch(recordings)
        epsilon = 1e-6
        worst = 0.0
        for spec, recording in zip(specs, recordings, strict=True):
            item = result.item(spec["id"])
            for frame in range(len(spec["scores"])):
                for class_index in range(CLASSES):
                    def evaluate_with(delta):
                        changed = []
                        for old_spec, old_recording in zip(specs, recordings, strict=True):
                            scores = [list(row) for row in old_spec["scores"]]
                            if old_spec["id"] == spec["id"]:
                                scores[frame][class_index] += delta
                            changed.append(SpeakerRecording(
                                old_recording.recording_id, old_recording.speaker_id,
                                old_recording.station_id, VOCAB,
                                tuple(tuple(row) for row in scores),
                                old_recording.target, old_recording.windows,
                                score_version=old_recording.score_version,
                            ))
                        return evaluate_speaker_prior_batch(changed).batch_loss

                    finite = (evaluate_with(epsilon) - evaluate_with(-epsilon)) / (2 * epsilon)
                    analytic = item.batch_gradient[frame][class_index]
                    worst = max(worst, abs(finite - analytic))
        self.assertLess(worst, 2e-7)


def _recording_for(recordings, recording_id):
    for recording in recordings:
        if recording.recording_id == recording_id:
            return recording
    raise KeyError(recording_id)


if __name__ == "__main__":
    unittest.main()
