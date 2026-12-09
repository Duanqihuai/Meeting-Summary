import unittest

from overlap_gss.cpcer import (
    char_spans,
    cpcer,
    edit_distance,
    normalize_characters,
    region_cer,
)


class CPCERTests(unittest.TestCase):
    def test_global_speaker_permutation(self):
        result = cpcer(
            {"A": "你好世界", "B": "今天开会"},
            {"x": "今天开会", "y": "你好世界"},
        )
        self.assertEqual(result["cpcer"], 0.0)
        self.assertEqual(result["speaker_mapping"], {"x": "B", "y": "A"})

    def test_missing_hypothesis_is_counted_as_deletions(self):
        result = cpcer({"A": "你好"}, {})
        self.assertEqual(result["cpcer"], 1.0)
        self.assertEqual(result["errors"], 2)
        self.assertEqual(result["reference_characters"], 2)

    def test_extra_hypothesis_is_counted_as_insertions(self):
        result = cpcer({"A": "你好"}, {"A": "你好", "B": "多余"})
        self.assertEqual(result["errors"], 2)
        self.assertEqual(result["cpcer"], 1.0)

    def test_punctuation_and_width_are_normalized(self):
        self.assertEqual(normalize_characters("你，好！ＡＢＣ"), ["你", "好", "a", "b", "c"])
        self.assertEqual(edit_distance(["你", "好"], ["你", "号"]), 1)

    def test_region_cer_uses_time_midpoints(self):
        reference = {"A": char_spans("你好", 0.0, 2.0)}
        hypothesis = {"x": char_spans("你好", 0.0, 2.0)}
        result = region_cer(reference, hypothesis, {"x": "A"}, [(0.0, 1.0)])
        self.assertEqual(result["reference_characters"], 1)
        self.assertEqual(result["cer"], 0.0)


if __name__ == "__main__":
    unittest.main()
