import unittest

import numpy as np

from Orange.data import ContinuousVariable, Domain, StringVariable, Table

from orangecontrib.spectroscopy.preprocess.utils import PreprocessException

from orangecontrib.snom.preprocess.ifg_dropouts import DropoutCorrection

N_LINES, N_COLUMNS = 12, 10
BURST = 300


def simulated_map():
    """Return interferograms of a map; the signal level and fringes depend on
    the pixel. The first pixels are in the first scan line."""
    x = np.arange(401.0)
    map_y, map_x = np.divmod(np.arange(N_LINES * N_COLUMNS), N_COLUMNS)
    scale = 1 + 0.02 * map_x + 0.01 * map_y
    fringes = 4 * np.exp(-(((x - BURST) / 8) ** 2)) * np.cos((x - BURST) / 2)
    values = scale[:, None] * (5 + 0.002 * x + fringes)
    values += np.random.RandomState(0).normal(scale=0.02, size=values.shape)
    domain = Domain(
        [ContinuousVariable(str(a)) for a in x],
        None,
        [ContinuousVariable("map_x"), ContinuousVariable("map_y")],
    )
    return Table.from_numpy(domain, values, metas=np.column_stack((map_x, map_y)))


def add_dropout(data, position, lines, factor=0.3):
    data = data.copy()
    rows = np.isin(data.get_column("map_y"), lines)
    with data.unlocked(data.X):
        data.X[rows, position] *= factor
    return data


def changes(before, after):
    """Return {position: lines} of changed values"""
    changed = (before.X != after.X) & ~np.isnan(before.X)
    lines = before.get_column("map_y")
    return {
        int(i): sorted({int(a) for a in lines[changed[:, i]]})
        for i in np.flatnonzero(changed.any(axis=0))
    }


class TestDropoutCorrection(unittest.TestCase):
    def setUp(self):
        self.original = simulated_map()
        self.data = add_dropout(self.original, 150, [4, 5, 6])

    def test_no_dropouts(self):
        out = DropoutCorrection()(self.original)
        self.assertEqual(changes(self.original, out), {})
        self.assertIsNot(out, self.original)

    def test_replaced(self):
        before = self.data.X.copy()
        out = DropoutCorrection()(self.data)
        # one additional line on each side
        self.assertEqual(changes(self.data, out), {150: [3, 4, 5, 6, 7]})
        np.testing.assert_allclose(out.X, self.original.X, atol=0.15)
        np.testing.assert_equal(self.data.X, before)  # input did not change
        self.assertEqual(out.domain, self.data.domain)
        np.testing.assert_equal(out.ids, self.data.ids)

    def test_smaller_dropout_beside(self):
        # deviations between both thresholds
        data = add_dropout(self.original, 151, [7], factor=0.85)
        self.assertEqual(changes(data, DropoutCorrection()(data)), {})
        data = add_dropout(data, 150, [4, 5, 6])
        self.assertEqual(
            changes(data, DropoutCorrection()(data)),
            {150: [3, 4, 5, 6, 7], 151: [6, 7, 8]},
        )

    def test_dropout_in_fringes(self):
        data = add_dropout(self.original, BURST, [0, 1])
        out = DropoutCorrection()(data)
        self.assertEqual(changes(data, out), {BURST: [0, 1, 2]})
        np.testing.assert_allclose(out.X, self.original.X, atol=0.3)

    def test_jump_is_not_dropout(self):
        jump = 2 * (np.arange(401) > 100)
        with self.data.unlocked(self.data.X):
            self.data.X += jump
        out = DropoutCorrection()(self.data)
        self.assertEqual(list(changes(self.data, out)), [150])
        np.testing.assert_allclose(out.X, self.original.X + jump, atol=0.15)

    def test_threshold(self):
        out = DropoutCorrection(threshold=0.8)(self.data)
        self.assertEqual(changes(self.data, out), {})

    def test_keep(self):
        data = add_dropout(self.data, 200, [1])
        out = DropoutCorrection(keep=[150.2])(data)
        self.assertEqual(changes(data, out), {200: [0, 1, 2]})

    def test_order_does_not_matter(self):
        expected = DropoutCorrection()(self.data)
        rows = np.random.RandomState(0).permutation(len(self.data))
        shuffled = self.data[rows]
        np.testing.assert_allclose(
            DropoutCorrection()(shuffled).X, expected.X[rows], atol=1e-10
        )
        domain = self.data.domain
        reverse = Domain(domain.attributes[::-1], None, domain.metas)
        np.testing.assert_allclose(
            DropoutCorrection()(self.data.transform(reverse)).X,
            expected.X[:, ::-1],
            atol=1e-10,
        )

    def test_incomplete_map(self):
        rows = np.ones(len(self.data), dtype=bool)
        rows[[3, 45, 77]] = False
        rows[90:100] = False  # a whole line
        data = self.data[rows]
        out = DropoutCorrection()(data)
        self.assertEqual(changes(data, out), {150: [3, 4, 5, 6, 7]})

    def test_unknown_values(self):
        with self.data.unlocked():
            self.data.X[0] = np.nan
            self.data.X[1, 10:20] = np.nan
            self.data.X[45, 150] = np.nan  # in the dropout
            self.data.metas[2, 1] = np.nan
        out = DropoutCorrection()(self.data)
        np.testing.assert_equal(np.isnan(out.X), np.isnan(self.data.X))
        self.assertEqual(changes(self.data, out), {150: [3, 4, 5, 6, 7]})

    def test_empty(self):
        self.assertEqual(len(DropoutCorrection()(self.data[:0])), 0)
        no_features = self.data.transform(Domain([], None, self.data.domain.metas))
        self.assertEqual(DropoutCorrection()(no_features).X.shape[1], 0)

    def test_line_attr(self):
        out = DropoutCorrection(line_attr="map_x")(self.data)
        self.assertEqual(changes(self.data, out), {})
        with self.assertRaises(PreprocessException):
            DropoutCorrection(line_attr="unknown")(self.data)
        strings = Domain(self.data.domain.attributes, None, [StringVariable("map_y")])
        data = Table.from_numpy(
            strings, self.data.X, metas=np.full((len(self.data), 1), "a", dtype=object)
        )
        with self.assertRaises(PreprocessException):
            DropoutCorrection()(data)
