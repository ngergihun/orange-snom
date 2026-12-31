import unittest

import numpy as np

from AnyQt.QtCore import QPointF
from AnyQt.QtTest import QSignalSpy

from Orange.data import Domain, Table
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.tests.utils import simulate

from orangecontrib.snom.widgets.owpolariton import (
    OWPolariton,
    extract_line_profile,
)


def wait_for_image(widget, timeout=5000):
    spy = QSignalSpy(widget.imageplot.image_updated)
    assert spy.wait(timeout), "Failed update image in the specified timeout"


class TestExtractLineProfile(unittest.TestCase):
    # pixels are 2 wide and 1 high
    image = np.arange(12.0).reshape(3, 4)
    lsx = (10, 16, 4)
    lsy = (0, 2, 3)

    def extract(self, start, end):
        return extract_line_profile(self.image, self.lsx, self.lsy, start, end)

    def test_horizontal(self):
        distances, values = self.extract((10.3, 1.2), (15.8, 0.9))
        np.testing.assert_allclose(distances, [0, 2, 4, 6])
        np.testing.assert_equal(values, [4, 5, 6, 7])

    def test_reversed(self):
        distances, values = self.extract((16, 1), (10, 1))
        np.testing.assert_allclose(distances, [0, 2, 4, 6])
        np.testing.assert_equal(values, [7, 6, 5, 4])

    def test_vertical(self):
        distances, values = self.extract((12, 0), (12, 2))
        np.testing.assert_allclose(distances, [0, 1, 2])
        np.testing.assert_equal(values, [1, 5, 9])

    def test_diagonal(self):
        distances, values = self.extract((10, 0), (14, 2))
        np.testing.assert_allclose(distances, np.arange(3) * 5**0.5)
        np.testing.assert_equal(values, [0, 5, 10])

    def test_outside(self):
        distances, values = self.extract((6, 0), (30, 0))
        np.testing.assert_allclose(distances, [0, 2, 4, 6])
        np.testing.assert_equal(values, [0, 1, 2, 3])
        distances, values = self.extract((10, 5), (16, 5))
        self.assertEqual((len(distances), len(values)), (0, 0))

    def test_single_pixel(self):
        distances, values = self.extract((10, 0), (10, 0))
        np.testing.assert_equal(distances, [0])
        np.testing.assert_equal(values, [0])


class TestOWPolariton(WidgetTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.mosaic = Table("agilent/5_mosaic_agg1024.dmt")

    def setUp(self):
        self.widget = self.create_widget(OWPolariton)

    def test_load_unload(self):
        for data in [self.mosaic, Table("iris.tab"), self.mosaic[:0], None]:
            self.send_signal("Data", data)
            wait_for_image(self.widget)
        self.assertIsNone(self.widget.imageplot.data)
        self.assertIsNone(self.widget.curveplot.data)

    def test_no_features(self):
        domain = self.mosaic.domain
        no_attributes = self.mosaic.transform(Domain([], None, domain.metas))
        self.send_signal("Data", no_attributes)
        wait_for_image(self.widget)
        # only a discrete variable: there is an axis but no feature to show
        iris = Table("iris.tab")
        self.send_signal("Data", iris.transform(Domain([], iris.domain.class_vars)))
        wait_for_image(self.widget)
        self.assertIsNone(self.widget.attr_value)
        self.assertIsNone(self.widget.imageplot.data_values)

    def test_shows_chosen_feature(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        values = self.widget.imageplot.data_values
        np.testing.assert_equal(values, self.mosaic.X[:, :1])

        simulate.combobox_activate_index(self.widget.feature_value, 5)
        wait_for_image(self.widget)
        self.assertEqual(self.widget.attr_value, self.mosaic.domain.attributes[5])
        values = self.widget.imageplot.data_values
        np.testing.assert_equal(values, self.mosaic.X[:, 5:6])

    def test_no_other_selection(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        plot = self.widget.imageplot
        texts = [a.text() for a in plot.actions()]
        self.assertIn("Line profile", texts)
        self.assertFalse([t for t in texts if "Select" in t or "Trace" in t])
        plot.select_by_click(QPointF(*plot.data_points[3]))
        self.assertFalse(np.any(plot.selection_group))
        self.assertIsNone(self.widget.curveplot.data)

    def test_old_settings(self):
        """Settings from the time when pixels and colors could be selected."""
        iris = Table("iris.tab")
        self.send_signal("Data", iris)
        settings = self.widget.settingsHandler.pack_data(self.widget)
        settings["compat_no_group"] = False
        settings["imageplot"]["selection_group_saved"] = [(0, 1)]
        for context in settings["context_settings"]:
            context.values["curveplot"]["feature_color"] = ("iris", 101)
        widget = self.create_widget(OWPolariton, stored_settings=settings)
        self.send_signal("Data", iris, widget=widget)
        self.assertFalse(np.any(widget.imageplot.selection_group))
        self.assertIsNone(widget.curveplot.feature_color)

    def test_saved_feature(self):
        self.send_signal("Data", self.mosaic)
        simulate.combobox_activate_index(self.widget.feature_value, 5)
        settings = self.widget.settingsHandler.pack_data(self.widget)
        widget = self.create_widget(OWPolariton, stored_settings=settings)
        self.send_signal("Data", self.mosaic, widget=widget)
        self.assertEqual(widget.attr_value, self.mosaic.domain.attributes[5])

    def draw_line(self, start, end):
        """Draw a line in the same way as a user does."""
        plot = self.widget.imageplot
        action = next(a for a in plot.actions() if a.text() == "Line profile")
        action.trigger()
        plot.plot.vb.current_selection = [QPointF(*start)]
        plot.plot.vb._add_selection_point(QPointF(*end))

    def column(self):
        """Indices of rows in the first image column, ordered by y"""
        x = self.mosaic.get_column("map_x")
        y = self.mosaic.get_column("map_y")
        ind = np.flatnonzero(x == x.min())
        return ind[np.argsort(y[ind])], x.min(), np.sort(y[ind])

    def test_line_profile(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        self.assertIsNone(self.get_output("Line profile"))

        ind, x, y = self.column()
        self.draw_line((x, y[0]), (x, y[-1]))
        out = self.get_output("Line profile")
        attributes = self.mosaic.domain.attributes
        np.testing.assert_equal(out.X, self.mosaic.X[ind, 0][None, :])
        distances = [float(a.name) for a in out.domain.attributes]
        np.testing.assert_allclose(distances, y - y[0], atol=1e-3)
        self.assertEqual([m.name for m in out.domain.metas], ["wn"])
        self.assertEqual(out[0]["wn"], float(attributes[0].name))
        # the line does not select pixels
        self.assertFalse(np.any(self.widget.imageplot.selection_group))

        # the same line is used for the newly shown feature
        simulate.combobox_activate_index(self.widget.feature_value, 5)
        wait_for_image(self.widget)
        out = self.get_output("Line profile")
        np.testing.assert_equal(out.X, self.mosaic.X[ind, 5][None, :])
        self.assertEqual(out[0]["wn"], float(attributes[5].name))

    def test_line_profile_cleared(self):
        _, x, y = self.column()
        for change in [
            lambda: self.send_signal("Data", self.mosaic),
            lambda: self.send_signal("Data", None),
            self.widget.imageplot.update_attr,
        ]:
            self.send_signal("Data", self.mosaic)
            wait_for_image(self.widget)
            self.draw_line((x, y[0]), (x, y[-1]))
            self.assertIsNotNone(self.get_output("Line profile"))
            change()
            wait_for_image(self.widget)
            self.assertIsNone(self.get_output("Line profile"))

    def test_line_profile_not_a_number(self):
        data = Table("whitelight.gsf")
        renamed = data.domain.attributes[0].renamed("O3P")
        data = data.transform(Domain([renamed], None, data.domain.metas))
        self.send_signal("Data", data)
        wait_for_image(self.widget)
        points = self.widget.imageplot.data_points
        self.draw_line(points[0], points[-1])
        self.assertEqual(self.get_output("Line profile")[0]["wn"], "O3P")

    def test_curveplot_shows_only_profile(self):
        curveplot = self.widget.curveplot
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        self.assertIsNone(curveplot.data)

        ind, x, y = self.column()
        self.draw_line((x, y[0]), (x, y[-1]))
        self.assertIs(curveplot.data, self.get_output("Line profile"))
        np.testing.assert_allclose(curveplot.data_x, y - y[0], atol=1e-3)

        # also after the shown feature changes; the plot has to be rescaled
        simulate.combobox_activate_index(self.widget.feature_value, 5)
        wait_for_image(self.widget)
        self.assertIs(curveplot.data, self.get_output("Line profile"))
        np.testing.assert_equal(curveplot.data.X, self.mosaic.X[ind, 5][None, :])
        self.assertTrue(curveplot.rescale_next)

        self.widget.imageplot.update_attr()  # clears the line
        self.assertIsNone(curveplot.data)

        for data in [self.mosaic, None]:
            self.send_signal("Data", self.mosaic)
            wait_for_image(self.widget)
            self.draw_line((x, y[0]), (x, y[-1]))
            self.assertIsNotNone(curveplot.data)
            self.send_signal("Data", data)
            self.assertIsNone(curveplot.data)

    def test_curveplot_draws(self):
        # a class variable must not be offered for colors: the profile lacks it
        iris = Table("iris.tab")
        attributes = iris.domain.attributes
        domain = Domain(attributes[2:], iris.domain.class_var, attributes[:2])
        self.send_signal("Data", iris.transform(domain))
        wait_for_image(self.widget)
        curveplot = self.widget.curveplot
        self.assertEqual(list(curveplot.feature_color_model), [None])
        self.widget.imageplot.attr_x, self.widget.imageplot.attr_y = attributes[:2]
        self.widget.imageplot.update_attr()
        wait_for_image(self.widget)
        for show in [curveplot.show_average, curveplot.show_individual]:
            show()
            spy = QSignalSpy(curveplot.graph_shown)
            self.draw_line((5, 3), (6, 3))
            self.assertTrue(len(spy) or spy.wait(5000))
            self.assertTrue(curveplot.curves)
