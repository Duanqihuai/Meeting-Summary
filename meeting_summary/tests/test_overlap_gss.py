import unittest

import numpy as np

from overlap_gss.activity import (
    SpeakerTurn,
    activity_matrix,
    activity_time_to_frequency,
    build_gss_windows,
    detect_overlap_regions,
)
from overlap_gss.pipeline import diarization_frame_metrics
from overlap_gss.overlap_detector import (
    assign_overlap_speakers,
    augment_turns_for_overlaps,
    powerset_mapping,
)


class ActivityTests(unittest.TestCase):
    def test_overlap_requires_two_distinct_speakers(self):
        turns = [
            SpeakerTurn(0.0, 2.0, "A"),
            SpeakerTurn(1.0, 3.0, "B"),
            SpeakerTurn(1.5, 2.5, "A"),
        ]
        regions = detect_overlap_regions(turns, duration=4.0)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].speakers, ("A", "B"))
        self.assertAlmostEqual(regions[0].start, 0.95)
        self.assertAlmostEqual(regions[0].end, 2.05)

    def test_activity_matrix_and_frequency_frames(self):
        turns = [SpeakerTurn(0.0, 1.0, "A"), SpeakerTurn(0.5, 1.5, "B")]
        labels, activity = activity_matrix(
            turns,
            ["A", "B"],
            start=0.0,
            end=2.0,
            sample_rate=16000,
        )
        self.assertEqual(labels, ["A", "B"])
        self.assertEqual(activity.shape, (3, 32000))
        self.assertTrue(activity[-1].all())
        frames = activity_time_to_frequency(
            activity,
            stft_size=1024,
            stft_shift=256,
        )
        self.assertEqual(frames.shape[0], 3)

    def test_gss_windows_apply_context(self):
        turns = [SpeakerTurn(0.0, 2.0, "A"), SpeakerTurn(1.0, 3.0, "B")]
        regions = detect_overlap_regions(turns, duration=4.0)
        windows = build_gss_windows(
            regions,
            duration=4.0,
            context=0.2,
            max_duration=10.0,
        )
        self.assertEqual(len(windows), 1)
        self.assertLessEqual(windows[0].start, 0.8)
        self.assertGreaterEqual(windows[0].end, 2.2)


class DiarizationMetricTests(unittest.TestCase):
    def test_label_permutation_has_zero_error(self):
        turns = [SpeakerTurn(0.0, 1.0, "A"), SpeakerTurn(1.0, 2.0, "B")]
        hypothesis = [
            SpeakerTurn(0.0, 1.0, "Z"),
            SpeakerTurn(1.0, 2.0, "Y"),
        ]
        result = diarization_frame_metrics(
            turns,
            hypothesis,
            duration=2.0,
        )
        self.assertEqual(result["frame_der"], 0.0)
        self.assertEqual(result["jer"], 0.0)
        self.assertEqual(result["speaker_mapping"], {"Y": "B", "Z": "A"})


class PowerSetTests(unittest.TestCase):
    def test_seven_class_mapping(self):
        mapping = powerset_mapping(
            num_classes=7,
            num_speakers=3,
            powerset_max_classes=2,
        )
        self.assertEqual(mapping.sum(axis=0).tolist(), [3, 3, 3])
        self.assertEqual(mapping[4].tolist(), [1, 1, 0])
        self.assertEqual(mapping[5].tolist(), [1, 0, 1])

    def test_detected_overlap_activates_two_nearest_speakers(self):
        turns = [
            SpeakerTurn(0.0, 3.0, "A"),
            SpeakerTurn(4.0, 6.0, "B"),
        ]
        from overlap_gss.activity import OverlapRegion

        regions = assign_overlap_speakers(
            [OverlapRegion(2.8, 4.2, tuple())],
            turns,
            duration=6.0,
        )
        self.assertEqual(regions[0].speakers, ("A", "B"))
        augmented = augment_turns_for_overlaps(turns, regions)
        active = [
            turn.speaker
            for turn in augmented
            if turn.start <= 3.5 <= turn.end
        ]
        self.assertEqual(active, ["A", "B"])


if __name__ == "__main__":
    unittest.main()
