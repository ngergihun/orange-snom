import unittest

import numpy as np

from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
)

from orangecontrib.spectroscopy.preprocess.utils import PreprocessException

from orangecontrib.snom.preprocess.ifg_spikes import SpikeRemoval, channel_harmonics

from pySNOM.interferograms import SpikeCorrection

N_RUNS = 20
N_POINTS = 60
CHANNELS = ("Z", "M", "O0A", "O0P", "O2A", "O2P", "O3A", "O3P")


def simulated_spikes(spikes=((0, 3, 20), (1, 7, 40))):
    """
    Return a table as from a neaSPEC file with two points and spikes at the given
    (point, run, position). They are strong in O2 but weak in O3.
    """
    rng = np.random.RandomState(0)
    x = np.arange(float(N_POINTS))
    rows, metas = [], []
    for point in range(2):
        for run in range(N_RUNS):
            positions = [s[2] for s in spikes if s[:2] == (point, run)]
            values = {"Z": 5 + rng.normal(size=N_POINTS), "M": x + 1000 * point}
            # negative at the beginning
            values["O0A"] = 10 * np.where(x < 30, -1, 1) + rng.normal(
                scale=0.1, size=N_POINTS
            )
            values["O0P"] = np.zeros(N_POINTS)
            for harmonic, level, spike in (("O2", 2, 2), ("O3", 1, 0.05)):
                noise = 0.01 * rng.normal(size=(2, N_POINTS))
                signal = (1 + point) * level * np.exp(1j) + noise[0] + 1j * noise[1]
                signal[positions] *= 1 + spike
                values[harmonic + "A"] = np.abs(signal)
                values[harmonic + "P"] = np.angle(signal)
            for channel in CHANNELS:
                rows.append(values[channel])
                metas.append([float(point), 0.0, float(run), channel])
    domain = Domain(
        [ContinuousVariable(str(a)) for a in x],
        None,
        [ContinuousVariable(name) for name in ("map_x", "map_y", "run")]
        + [StringVariable("channel")],
    )
    return Table.from_numpy(domain, np.array(rows), metas=np.array(metas, dtype=object))


def without_channels(data, *channels):
    return data[~np.isin(data.get_column("channel").astype(str), channels)]


class TestSpikeRemoval(unittest.TestCase):
    def setUp(self):
        self.data = simulated_spikes()

    @staticmethod
    def rows(data, channel, point=0):
        return (data.get_column("channel") == channel) & (
            data.get_column("map_x") == point
        )

    def changed(self, data, out):
        """Return a dictionary with changed (point, run, position) for channels."""
        changed = {}
        for row, position in zip(*np.nonzero(data.X != out.X)):
            point, _, run, channel = data.metas[row]
            changed.setdefault(channel, set()).add((point, run, position))
        return changed

    def test_all_harmonics(self):
        original = self.data.X.copy()
        out = SpikeRemoval()(self.data)
        np.testing.assert_array_equal(self.data.X, original)
        np.testing.assert_array_equal(out.metas, self.data.metas)
        np.testing.assert_array_equal(out.ids, self.data.ids)
        expected = {(0, 3, 20), (1, 7, 40)}
        self.assertEqual(
            self.changed(self.data, out),
            {c: expected for c in ("O0A", "O2A", "O2P", "O3A", "O3P")},
        )
        # replaced with the median of runs of the same point
        for channel in ("O0A", "O2A", "O2P", "O3A", "O3P"):
            for point, run, position in expected:
                rows = self.rows(self.data, channel, point)
                value = out.X[rows][run, position]
                others = np.delete(self.data.X[rows][:, position], run)
                self.assertAlmostEqual(value, np.median(others), delta=0.1)
                self.assertLess(
                    np.abs(value - np.median(others)), 3 * np.std(others) + 1e-12
                )

    def test_as_in_pysnom(self):
        out = SpikeRemoval()(self.data)
        for point in range(2):
            a, p = (self.rows(self.data, c, point) for c in ("O2A", "O2P"))
            signal = self.data.X[a] * np.exp(1j * self.data.X[p])
            expected = SpikeCorrection().transform(signal)
            np.testing.assert_allclose(out.X[a] * np.exp(1j * out.X[p]), expected)

    def test_detect_in(self):
        out = SpikeRemoval(detect_in=None)(self.data)
        self.assertEqual(set(self.changed(self.data, out)), {"O2A", "O2P"})
        out = SpikeRemoval(detect_in="O3")(self.data)
        self.assertEqual(self.changed(self.data, out), {})

    def test_threshold(self):
        out = SpikeRemoval(threshold=1e4)(self.data)
        self.assertEqual(self.changed(self.data, out), {})

    def test_missing_phase(self):
        data = without_channels(self.data, "O2P")
        pp = SpikeRemoval()
        self.assertEqual(pp.problems(data), (["O2A"], [], False, False))
        changed = self.changed(data, pp(data))
        self.assertEqual(changed["O2A"], {(0, 3, 20), (1, 7, 40)})
        self.assertEqual(changed["O3P"], changed["O2A"])
        rows = self.rows(data, "O2A")
        np.testing.assert_array_equal(
            pp(data).X[rows], SpikeCorrection().transform(data.X[rows])
        )

    def test_missing_amplitude(self):
        data = self.data.copy()
        with data.unlocked(data.X):
            data.X[self.rows(data, "O2P")] *= -1
            # phases around pi should not look like spikes
            data.X[self.rows(data, "O2P", 1)] += np.pi - 1
            data.X[np.flatnonzero(self.rows(data, "O2P", 0))[3], 20] += 1
            wrapped = data.X > np.pi
            data.X[wrapped & self.rows(data, "O2P", 1)[:, None]] -= 2 * np.pi
        data = without_channels(data, "O2A", "O3A", "O3P", "O0A", "O0P")
        pp = SpikeRemoval()
        self.assertEqual(pp.problems(data), ([], ["O2P"], False, False))
        out = pp(data)
        self.assertEqual(self.changed(data, out), {"O2P": {(0, 3, 20)}})
        self.assertAlmostEqual(out.X[self.rows(data, "O2P")][3, 20], -1, delta=0.05)

    def test_missing_detection_harmonic(self):
        data = without_channels(self.data, "O2A", "O2P")
        pp = SpikeRemoval()
        self.assertEqual(pp.problems(data), ([], [], True, False))
        np.testing.assert_array_equal(pp(data).X, SpikeRemoval(detect_in=None)(data).X)

    def test_no_problems(self):
        for detect_in in ("O2", None):
            pp = SpikeRemoval(detect_in=detect_in)
            self.assertEqual(pp.problems(self.data), ([], [], False, False))

    def test_different_runs(self):
        # the phase of a single run is missing
        rows = np.flatnonzero(self.rows(self.data, "O2P"))
        data = self.data[np.delete(np.arange(len(self.data)), rows[5])]
        pp = SpikeRemoval()
        self.assertEqual(pp.problems(data), (["O2A"], ["O2P"], False, False))
        changed = self.changed(data, pp(data))
        self.assertIn((0, 3, 20), changed["O2A"])
        self.assertIn((0, 3, 20), changed["O3A"])

    def test_few_runs(self):
        run, x = self.data.get_column("run"), self.data.get_column("map_x")
        data = self.data[(run < 2) | (x == 0)]
        pp = SpikeRemoval()
        self.assertTrue(pp.problems(data).few_runs)
        self.assertEqual(self.changed(data, pp(data))["O2A"], {(0, 3, 20)})
        with self.assertRaises(PreprocessException):
            pp(self.data[run < 2])

    def test_order_does_not_matter(self):
        order = np.random.RandomState(1).permutation(len(self.data))
        np.testing.assert_allclose(
            SpikeRemoval()(self.data[order]).X, SpikeRemoval()(self.data).X[order]
        )

    def test_other_variables(self):
        # renamed, categorical and a class variable
        domain = self.data.domain
        channel = DiscreteVariable("signal", values=CHANNELS)
        new = Domain(
            domain.attributes, channel, (*domain.metas[:2], ContinuousVariable("scan"))
        )
        names = self.data.get_column("channel")
        data = Table.from_numpy(
            new,
            self.data.X,
            [CHANNELS.index(name) for name in names],
            self.data.metas[:, :3].astype(float),
        )
        out = SpikeRemoval(run_attr="scan", channel_attr="signal")(data)
        np.testing.assert_array_equal(out.X, SpikeRemoval()(self.data).X)

    def test_invalid_variables(self):
        for kwargs in (
            {"run_attr": "missing"},
            {"channel_attr": "missing"},
            {"run_attr": self.data.domain.attributes[0].name},
            {"run_attr": "channel"},  # the same as for channels
            {"channel_attr": "map_x"},  # no channels
            {"run_attr": "map_y"},  # the same for all runs
        ):
            with self.subTest(kwargs), self.assertRaises(PreprocessException):
                SpikeRemoval(**kwargs)(self.data)

    def test_unknown_values(self):
        data = self.data.copy()
        a = np.flatnonzero(self.rows(data, "O3A"))
        with data.unlocked(data.X):
            data.X[a[3], 20] = np.nan  # at the spike
            data.X[a[5]] = np.nan
        out = SpikeRemoval()(data)
        np.testing.assert_array_equal(np.isnan(out.X), np.isnan(data.X))
        self.assertIn((0, 3, 20), self.changed(data, out)["O2A"])

    def test_no_data(self):
        no_features = self.data.transform(Domain([], None, self.data.domain.metas))
        for data in (self.data[:0], no_features):
            self.assertEqual(SpikeRemoval()(data).X.shape, data.X.shape)

    def test_channel_harmonics(self):
        self.assertEqual(channel_harmonics(self.data, "channel"), ["O0", "O2", "O3"])
