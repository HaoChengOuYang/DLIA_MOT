import unittest

from prepare_crowdhuman import convert_odgt_record


class ExperimentBTests(unittest.TestCase):
    def test_convert_odgt_record_filters_and_clips(self):
        record = {
            "ID": "sample",
            "gtboxes": [
                {"tag": "person", "fbox": [100, 50, 200, 400], "extra": {"ignore": 0}},
                {"tag": "person", "fbox": [-20, 10, 60, 100], "extra": {}},
                {"tag": "person", "fbox": [300, 100, 50, 120], "extra": {"ignore": 1}},
                {"tag": "mask", "fbox": [10, 10, 50, 50], "extra": {"ignore": 0}},
                {"tag": "person", "fbox": [999.5, 10, 10, 50], "extra": {"ignore": 0}},
            ],
        }
        lines = convert_odgt_record(record, 1000, 500)
        self.assertEqual(len(lines), 2)
        # First box: xc=200/1000=0.2, yc=250/500=0.5, w=0.2, h=0.8
        self.assertEqual(lines[0], "0 0.200000 0.500000 0.200000 0.800000")
        # Second clipped to [0, 40] x [10, 110]: xc=20/1000=0.02, yc=60/500=0.12, w=0.04, h=0.20
        self.assertEqual(lines[1], "0 0.020000 0.120000 0.040000 0.200000")
