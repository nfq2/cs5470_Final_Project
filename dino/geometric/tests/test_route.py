"""Checks of the route, heading and decision code on drawn scenes. Needs no dataset and no GPU.

python -m unittest discover -s dino/geometric/tests      # from the repository root
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("PSCRATCH", tempfile.gettempdir())       # paths.py only needs the variable to exist
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import evaluate  # noqa: E402
import route  # noqa: E402

ROW = 600                                                      # the drawn vessel and wire lie along this image row


def straight_vessel():
    """Grid mask with one horizontal vessel from x = 60 to x = 1000."""
    mask = np.zeros((route.GRID_H, route.GRID_W), bool)
    mask[ROW // route.DS - 2:ROW // route.DS + 3, 20:334] = True
    return mask


def frame_with_wire(x_from, x_to):
    """White frame with a dark 3 px wire along ROW between two x positions."""
    frame = np.ones((route.H, route.W), np.float32)
    frame[ROW - 1:ROW + 2, min(x_from, x_to):max(x_from, x_to) + 1] = 0.0
    return frame


def features(frame, tip, goal, first_tip=None, depth_first=0.0):
    tips = np.array([first_tip or tip] * 5 + [tip], float)
    search = route.search_from(straight_vessel(), np.array(goal, float))
    return route.decision_features(search, frame, tips, np.array(goal, float), [depth_first, 0, 0, 0, 0, 0])


class WireHeading(unittest.TestCase):
    def test_points_the_way_the_tip_points(self):
        heading = route.wire_heading(frame_with_wire(100, 400), (400, ROW))
        self.assertGreater(heading[0], 0.95)
        heading = route.wire_heading(frame_with_wire(400, 950), (400, ROW))
        self.assertLess(heading[0], -0.95)

    def test_no_wire_gives_no_heading(self):
        self.assertIsNone(route.wire_heading(np.ones((route.H, route.W), np.float32), (400, ROW)))


class DecisionInputs(unittest.TestCase):
    def test_target_ahead_gives_cosine_near_plus_one(self):
        f = features(frame_with_wire(100, 400), (400, ROW), (800, ROW))
        self.assertGreater(f["c60"], 0.9)
        self.assertLess(f["s60"], 0.3)
        self.assertAlmostEqual(f["d6"], 400, delta=1)
        self.assertAlmostEqual(f["geod"], 400, delta=15)
        self.assertAlmostEqual(f["detour"], 1.0, delta=0.05)

    def test_target_behind_gives_cosine_near_minus_one(self):
        f = features(frame_with_wire(400, 950), (400, ROW), (800, ROW))
        self.assertLess(f["c60"], -0.9)

    def test_change_since_first_frame(self):
        f = features(frame_with_wire(100, 400), (400, ROW), (800, ROW), first_tip=(300, ROW), depth_first=-5.0)
        self.assertAlmostEqual(f["eu"], 100 * route.MM_PER_PX, delta=0.01)
        self.assertAlmostEqual(f["geod_prog"], 100, delta=15)
        self.assertAlmostEqual(f["push"], 5.0)


class Route(unittest.TestCase):
    def test_route_follows_the_vessel_around_a_corner(self):
        mask = np.zeros((route.GRID_H, route.GRID_W), bool)
        mask[98:103, 50:253] = True                            # horizontal leg
        mask[98:253, 248:253] = True                           # vertical leg
        tip, goal = np.array([165.0, 300.0]), np.array([750.0, 740.0])
        points, arc = route.path_to_target(route.search_from(mask, goal), tip)
        cells = [route.cell(p) for p in points[1:]]
        self.assertGreater(np.mean([mask[c] for c in cells]), 0.95)
        self.assertGreater(arc[-1], 1.2 * np.hypot(*(goal - tip)))

    def test_small_gap_is_jumped(self):
        mask = straight_vessel()
        mask[:, 150:153] = False                               # a 9 px break in the vessel
        points, arc = route.path_to_target(route.search_from(mask, np.array([800.0, ROW])), np.array([200.0, ROW]))
        self.assertAlmostEqual(arc[-1], 600, delta=15)


class Vesselness(unittest.TestCase):
    def test_dark_line_responds_and_background_does_not(self):
        response = route.vesselness(frame_with_wire(300, 500)[ROW - 48:ROW + 49, 352:449], route.WIRE_SIGMAS)
        self.assertGreater(response[48, 48], 0.5)
        self.assertLess(response[10, 48], 0.01)


class Classifier(unittest.TestCase):
    def test_fit_separates_an_easy_feature(self):
        rng = np.random.default_rng(0)
        y = np.r_[np.ones(40), np.zeros(40)]
        x = np.c_[np.r_[rng.normal(1, 0.3, 40), rng.normal(-1, 0.3, 40)], rng.normal(0, 1, 80)]
        p = evaluate.fit_logistic(x, y)(x)
        self.assertGreater(np.mean((p >= 0.5) == y), 0.95)

    def test_missing_values_take_the_train_median(self):
        x = np.array([[1.0], [3.0], [np.nan], [100.0]])
        filled = evaluate.impute(x, train=np.array([0, 1, 2]))
        self.assertEqual(filled[2, 0], 2.0)


if __name__ == "__main__":
    unittest.main()
