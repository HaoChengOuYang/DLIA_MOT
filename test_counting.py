import math
import unittest

from counting import Event, Line, LineCounter, MotionAnalyzer, count_frames, direction_label, match_events


H = Line(0, 100, 200, 100)  # positive side is below (larger y)


def walk(counter, ys, tid=1, x=100, start=1):
    for t, y in enumerate(ys, start):
        counter.update(t, {tid: (x, y)})
    return counter


class LineTests(unittest.TestCase):
    def test_parse_and_side(self):
        line = Line.parse("0,100,200,100")
        self.assertGreater(line.signed_distance(50, 150), 0)
        self.assertLess(line.signed_distance(50, 50), 0)
        self.assertAlmostEqual(line.projection(50, 0), 0.25)
        with self.assertRaises(ValueError):
            Line.parse("1,2,3")
        with self.assertRaises(ValueError):
            Line.parse("5,5,5,5")

    def test_reversed_endpoints_swap_directions(self):
        down = walk(LineCounter(H, margin=5, confirm=1), [80, 90, 110, 120])
        flipped = walk(LineCounter(Line(200, 100, 0, 100), margin=5, confirm=1), [80, 90, 110, 120])
        self.assertEqual(down.counts, {"IN": 1, "OUT": 0})
        self.assertEqual(flipped.counts, {"IN": 0, "OUT": 1})


class CounterTests(unittest.TestCase):
    def test_in_and_out(self):
        c = walk(LineCounter(H, margin=5, confirm=2), [60, 80, 120, 130, 140, 80, 70, 60])
        self.assertEqual(c.counts, {"IN": 1, "OUT": 1})
        self.assertEqual([e.direction for e in c.events], ["IN", "OUT"])
        self.assertEqual(c.events[0].frame, 3)
        self.assertAlmostEqual(c.events[0].y, 100)

    def test_jitter_inside_band_never_counts(self):
        c = walk(LineCounter(H, margin=10, confirm=1), [80, 95, 104, 97, 108, 92, 105, 80])
        self.assertEqual(c.counts, {"IN": 0, "OUT": 0})

    def test_single_frame_spike_needs_confirmation(self):
        c = walk(LineCounter(H, margin=5, confirm=2), [80, 80, 120, 80, 80])
        self.assertEqual(c.counts, {"IN": 0, "OUT": 0})
        c = walk(LineCounter(H, margin=5, confirm=1), [80, 80, 120, 80, 80])
        self.assertEqual(c.counts, {"IN": 1, "OUT": 1})

    def test_start_on_line_is_not_counted(self):
        c = walk(LineCounter(H, margin=5, confirm=1), [100, 102, 130])
        self.assertEqual(c.counts, {"IN": 0, "OUT": 0})

    def test_outside_segment_extent(self):
        c = walk(LineCounter(H, margin=5, confirm=1), [80, 120], x=300)
        self.assertEqual(c.counts["IN"], 0)
        c = walk(LineCounter(H, margin=5, confirm=1, extent_tol=0.6), [80, 120], x=300)
        self.assertEqual(c.counts["IN"], 1)

    def test_relative_margin_absorbs_box_jitter(self):
        jitter = [(100, 80, 100), (100, 115, 100), (100, 85, 100), (100, 118, 100), (100, 82, 100)]
        fixed, relative = LineCounter(H, margin=5, confirm=1), LineCounter(H, margin=5, confirm=1, margin_rel=0.2)
        for t, p in enumerate(jitter, 1):
            fixed.update(t, {1: p})
            relative.update(t, {1: p})
        self.assertEqual(fixed.counts, {"IN": 2, "OUT": 2})
        self.assertEqual(relative.counts, {"IN": 0, "OUT": 0})
        walk(relative, [80, 140], start=6)
        self.assertEqual(relative.counts["IN"], 1)

    def test_once_per_id(self):
        ys = [80, 120, 80, 120, 80]
        self.assertEqual(walk(LineCounter(H, margin=5, confirm=1), ys).counts, {"IN": 2, "OUT": 2})
        self.assertEqual(walk(LineCounter(H, margin=5, confirm=1, once=True), ys).counts, {"IN": 1, "OUT": 1})

    def test_gap_keeps_identity_state(self):
        c = LineCounter(H, margin=5, confirm=1)
        c.update(1, {7: (100, 80)})
        c.update(9, {7: (100, 130)})
        self.assertEqual(c.counts["IN"], 1)

    def test_id_switch_at_line_is_not_counted(self):
        c = LineCounter(H, margin=5, confirm=1)
        c.update(1, {1: (100, 80)})
        c.update(2, {2: (100, 120)})
        self.assertEqual(c.counts, {"IN": 0, "OUT": 0})

    def test_count_frames_uses_bottom_centre(self):
        frames = {1: {3: (90, 40, 20, 50)}, 2: {3: (90, 70, 20, 50)}}  # bottoms 90 and 120
        c = count_frames(frames, H, margin=5, confirm=1)
        self.assertEqual(c.counts["IN"], 1)
        self.assertAlmostEqual(c.events[0].x, 100)


class MatchingTests(unittest.TestCase):
    def test_one_to_one_by_direction(self):
        truth = [Event(10, 1, "IN", 50, 100, .25), Event(30, 2, "OUT", 150, 100, .75)]
        pred = [Event(12, 5, "IN", 55, 100, .27), Event(13, 6, "IN", 52, 100, .26), Event(31, 7, "IN", 150, 100, .75)]
        pairs, fp, fn = match_events(pred, truth, frame_tol=5, dist_tol=20)
        self.assertEqual(pairs, [(0, 0)])  # cost .65 beats .70
        self.assertEqual(sorted(fp), [1, 2])
        self.assertEqual(fn, [1])


class MotionTests(unittest.TestCase):
    def test_direction_labels(self):
        self.assertEqual(direction_label(1, 0, 1, .1), "E")
        self.assertEqual(direction_label(0, 1, 1, .1), "S")
        self.assertEqual(direction_label(-1, -1, 1, .1), "NW")
        self.assertEqual(direction_label(1, 0, .05, .1), "STOP")

    def test_analyzer(self):
        m = MotionAnalyzer(fps=10, window_s=0.5, min_speed=0.15)
        self.assertIsNone(m.update(1, {1: (0, 0, 10, 100)})[1])
        out = None
        for t in range(2, 8):
            out = m.update(t, {1: (10 * t, 0, 10, 100)})
        vx, vy, label = out[1]
        self.assertTrue(math.isclose(vx, 100) and vy == 0)
        self.assertEqual(label, "E")
        self.assertEqual(len(m.history[1]), m.window + 1)


class ReproductionTests(unittest.TestCase):
    def test_committed_counts_reproduce(self):
        import csv
        import json
        from pathlib import Path
        from eval_counting import count_all, count_rows, load_sources
        if not Path("data/raw/MOT17/train/MOT17-09-FRCNN/gt/gt.txt").exists():
            self.skipTest("Requires MOT17 GT under data/raw")
        config = json.loads(Path("configs/count_lines.json").read_text())
        config["sequences"] = {"MOT17-09-FRCNN": config["sequences"]["MOT17-09-FRCNN"]}
        sources = {"MOT17-09-FRCNN": load_sources("MOT17-09-FRCNN", 525)}
        rows = count_rows(config, count_all(config, sources, config["rule"]))
        with open("results/counting/counts.csv") as f:
            saved = [r for r in csv.DictReader(f) if r["sequence"] == "MOT17-09-FRCNN"]
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in rows], saved)


if __name__ == "__main__":
    unittest.main()
