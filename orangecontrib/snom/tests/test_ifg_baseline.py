import unittest

import numpy as np

from Orange.data import ContinuousVariable, Domain, Table

from orangecontrib.spectroscopy.preprocess.utils import PreprocessException
from orangecontrib.spectroscopy.tests.test_preprocess import (
    TestCommonIndpSamplesMixin as TCommonIndpSamplesMixin,  # hide it from pytest
    SMALLER_COLLAGEN,
)

from orangecontrib.snom.preprocess.ifg_baseline import (
    InterferogramBaseline,
    detect_jumps,
    estimate_burst_region,
)

BURST = 300.0
JUMP = 100.5


def simulated_ifgs(n=3, jump=0.0):
    """Return a table, centerbursts and baselines"""
    x = np.arange(401.0)
    scale = np.arange(1, n + 1)[:, None]
    burst = scale * 10 * np.exp(-(((x - BURST) / 8) ** 2)) * np.cos((x - BURST) / 2)
    baseline = scale * (5 + 0.01 * x + jump * (x > JUMP))
    domain = Domain([ContinuousVariable(str(a)) for a in x])
    return Table.from_numpy(domain, burst + baseline), burst, baseline


class TestInterferogramBaseline(unittest.TestCase, TCommonIndpSamplesMixin):
    preprocessors = [
        InterferogramBaseline(),
        InterferogramBaseline(low=1200, high=1300, jumps=[1500]),
        InterferogramBaseline(sub=InterferogramBaseline.View),
    ]
    data = SMALLER_COLLAGEN

    def test_estimate_region(self):
        data, _, _ = simulated_ifgs()
        x = np.arange(401.0)
        self.assertEqual(estimate_burst_region(x, data.X), (BURST - 25, BURST + 25))
        self.assertIsNone(estimate_burst_region(x, data.X[:0]))
        self.assertIsNone(estimate_burst_region(x, data.X * np.nan))

    def test_recovers_baseline(self):
        data, burst, baseline = simulated_ifgs()
        view = InterferogramBaseline(250, 350, sub=InterferogramBaseline.View)(data)
        np.testing.assert_allclose(view.X, baseline, atol=1e-4)
        out = InterferogramBaseline(250, 350)(data)
        # level at the centerburst is kept
        np.testing.assert_allclose(out.X, burst + baseline[:, [300]], atol=1e-4)

    def test_input_not_changed(self):
        data, _, _ = simulated_ifgs(n=1000)  # large arrays
        original = data.X.copy()
        InterferogramBaseline()(data)
        np.testing.assert_equal(data.X, original)

    def test_jumps(self):
        data, _, baseline = simulated_ifgs(jump=3.0)
        view = InterferogramBaseline(
            250, 350, jumps=[JUMP], sub=InterferogramBaseline.View
        )(data)
        np.testing.assert_allclose(view.X, baseline, atol=1e-4)
        view = InterferogramBaseline(250, 350, sub=InterferogramBaseline.View)(data)
        self.assertGreater(np.abs(view.X - baseline).max(), 1)

    def test_region_does_not_influence_baseline(self):
        data, _, _ = simulated_ifgs()
        pp = InterferogramBaseline(250, 350, sub=InterferogramBaseline.View)
        expected = pp(data).X
        with data.unlocked(data.X):
            data.X[:, 251:350] = 1000
        np.testing.assert_equal(pp(data).X, expected)

    def test_swapped_limits(self):
        data, _, _ = simulated_ifgs()
        np.testing.assert_equal(
            InterferogramBaseline(350, 250)(data).X,
            InterferogramBaseline(250, 350)(data).X,
        )

    def test_region_to_the_edge(self):
        data, _, _ = simulated_ifgs()
        pp = InterferogramBaseline(250, 1000, sub=InterferogramBaseline.View)
        ys = pp(data).X
        np.testing.assert_allclose(ys[:, 250:], np.repeat(ys[:, [250]], 151, axis=1))

    def test_too_few_points(self):
        data, _, _ = simulated_ifgs()
        for kwargs in [
            {"low": -1, "high": 1000},
            {"low": 250, "high": 399},
            {"low": 250, "high": 350, "jumps": [1]},
        ]:
            with self.subTest(kwargs), self.assertRaises(PreprocessException):
                InterferogramBaseline(**kwargs)(data)

    def test_eq(self):
        data, _, _ = simulated_ifgs()
        domain = InterferogramBaseline(250, 350)(data).domain
        self.assertEqual(domain, InterferogramBaseline(250, 350)(data[:1]).domain)
        self.assertNotEqual(domain, InterferogramBaseline(250, 351)(data).domain)


class TestDetectJumps(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(401.0)
        self.noise = np.random.RandomState(0).normal(scale=0.1, size=(10, 401))

    def detect(self, ys, x=None):
        return detect_jumps(self.x if x is None else x, ys, 275, 325)

    def ifgs(self, jump=0.0):
        data, _, _ = simulated_ifgs(n=10, jump=jump)
        return data.X + self.noise

    def test_no_jumps(self):
        self.assertEqual(self.detect(self.ifgs()), [])

    def test_no_noise(self):
        self.assertEqual(self.detect(simulated_ifgs()[0].X), [])
        self.assertEqual(self.detect(simulated_ifgs(jump=1.0)[0].X), [JUMP])

    def test_jumps(self):
        self.assertEqual(self.detect(self.ifgs(jump=0.5)), [JUMP])
        self.assertEqual(self.detect(self.ifgs(jump=-0.5)), [JUMP])
        ys = self.ifgs(jump=0.5) - 2 * (self.x > 200) + 2 * (self.x > 360)
        self.assertEqual(self.detect(ys), [JUMP, 200.5, 360.5])

    def test_dropout_is_not_jump(self):
        ys = self.ifgs()
        ys[:, 150:152] -= 5
        self.assertEqual(self.detect(ys), [])

    def test_jump_in_section_ignored(self):
        self.assertEqual(self.detect(self.ifgs() + 5 * (self.x > 310)), [])

    def test_unordered(self):
        ys = self.ifgs(jump=0.5)
        self.assertEqual(self.detect(ys[:, ::-1], self.x[::-1]), [JUMP])

    def test_unknown_values(self):
        ys = self.ifgs(jump=0.5)
        ys[0] = np.nan
        ys[1, 50:60] = np.nan
        ys[2, :5] = np.nan
        self.assertEqual(self.detect(ys), [JUMP])

    def test_nothing_to_detect(self):
        ys = self.ifgs()
        for x, data in [
            (self.x, ys[:0]),
            (self.x, ys * np.nan),
            (self.x, np.ones_like(ys)),
            (self.x[:10], ys[:, :10]),
            (self.x[:0], ys[:, :0]),
        ]:
            self.assertEqual(self.detect(data, x), [])
