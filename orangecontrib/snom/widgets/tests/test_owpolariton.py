import unittest

import numpy as np

from AnyQt.QtCore import QEvent, QPointF, Qt
from AnyQt.QtGui import QMouseEvent
from AnyQt.QtTest import QSignalSpy, QTest
from AnyQt.QtWidgets import QApplication

from Orange.data import Domain, Table
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.tests.utils import simulate

from orangecontrib.snom.widgets.owpolariton import (
    INTERPOLATIONS,
    LineSampler,
    OWPolariton,
)


def wait_for_image(widget, timeout=5000):
    spy = QSignalSpy(widget.imageplot.image_updated)
    assert spy.wait(timeout), "Failed update image in the specified timeout"


def extract_line_profile(image, *args, **kwargs):
    """Distances and values for a single image"""
    sampler = LineSampler(*args, **kwargs)
    values = image[sampler.rows, sampler.cols]
    return sampler.distances, sampler.profile(values[:, None])[:, 0]


class TestLineSampler(unittest.TestCase):
    # pixels are 2 wide and 1 high
    image = np.arange(12.0).reshape(3, 4)
    lsx = (10, 16, 4)
    lsy = (0, 2, 3)

    def extract(self, start, end, **kwargs):
        return extract_line_profile(
            self.image, self.lsx, self.lsy, start, end, **kwargs
        )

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
        _, values = self.extract((10, 0), (10, 0), width=3)  # without a direction
        np.testing.assert_equal(values, [0])

    def test_width_axis_aligned(self):
        distances, values = self.extract((10, 1), (16, 1), width=3)
        np.testing.assert_allclose(distances, [0, 2, 4, 6])
        np.testing.assert_allclose(values, self.image.mean(axis=0))
        # the width is in pixels, regardless of their size
        distances, values = self.extract((12, 0), (12, 2), width=3)
        np.testing.assert_allclose(distances, [0, 1, 2])
        np.testing.assert_allclose(values, self.image[:, :3].mean(axis=1))

    def test_width_outside(self):
        # rows above the image are ignored
        _, values = self.extract((10, 0), (16, 0), width=3)
        np.testing.assert_allclose(values, self.image[:2].mean(axis=0))
        _, values = self.extract((10, 0), (16, 0), width=99)
        np.testing.assert_allclose(values, self.image.mean(axis=0))
        # the line itself is not on the image
        distances, _ = self.extract((10, -1), (16, -1), width=3)
        self.assertEqual(len(distances), 0)

    def test_width_unknown(self):
        image = self.image.copy()
        image[0, 0] = np.nan
        image[:, 1] = np.nan
        _, values = extract_line_profile(
            image, self.lsx, self.lsy, (10, 1), (16, 1), width=3
        )
        np.testing.assert_allclose(values, [6, np.nan, 6, 7])

    def test_width_diagonal(self):
        # square pixels; pixels in 5 steps perpendicular to the diagonal through (3, 3)
        # are (2, 4), (2, 4), (3, 3), (4, 2), (4, 2): each has to be used once
        image = np.random.RandomState(0).rand(7, 7)
        ls = (0, 6, 7)
        _, values = extract_line_profile(image, ls, ls, (0, 0), (6, 6), width=5)
        expected = np.mean([image[2, 4], image[3, 3], image[4, 2]])
        self.assertAlmostEqual(values[3], expected)

    def test_interpolation_in_pixel_centers(self):
        """Without fixed resolution, straight lines do not need interpolation."""
        image = np.random.RandomState(0).rand(3, 4)
        image[1, 2] = np.nan
        for interpolation in INTERPOLATIONS:
            for width in [1, 3]:
                with self.subTest(interpolation, width=width):
                    _, values = extract_line_profile(
                        *(image, self.lsx, self.lsy, (10, 1), (16, 1)),
                        width=width,
                        interpolation=interpolation,
                    )
                    rows = image if width == 3 else image[1:2]
                    expected = [
                        np.mean(c[~np.isnan(c)]) if not np.isnan(c).all() else np.nan
                        for c in rows.T
                    ]
                    np.testing.assert_allclose(values, expected)

    def test_points(self):
        distances, values = self.extract((10, 1), (16, 1), points=7)
        np.testing.assert_allclose(distances, np.arange(7))
        # points with natural resolution are a subset of those with a higher one
        np.testing.assert_equal(values[::2], [4, 5, 6, 7])
        self.assertTrue(set(values) <= {4, 5, 6, 7})
        # also fewer points
        distances, values = self.extract((10, 1), (16, 1), points=2)
        np.testing.assert_allclose(distances, [0, 6])
        np.testing.assert_equal(values, [4, 7])
        # a line within a single pixel
        distances, _ = self.extract((10, 1), (10, 1), points=7)
        np.testing.assert_equal(distances, [0])

    def test_linear(self):
        _, values = self.extract(
            (10, 1), (16, 1), points=7, interpolation="Linear"
        )
        np.testing.assert_allclose(values, np.linspace(4, 7, 7))
        # sloped, averaged: the image is a plane, so averaging has no effect
        x, y = np.meshgrid(np.arange(20), np.arange(20))
        ls = (0, 19, 20)
        _, values = extract_line_profile(
            *(x + 3.0 * y, ls, ls, (5, 5), (14, 9)),
            width=5,
            points=50,
            interpolation="Linear",
        )
        np.testing.assert_allclose(values, np.linspace(20, 41, 50))

    def test_interpolation_order(self):
        """Key has to reproduce polynomials of degree 2 and Schaum of degree 3."""
        x, y = np.meshgrid(np.arange(12.0), np.arange(12.0))
        ls = (0, 11, 12)
        line = (ls, ls, (2, 3), (9, 8))
        xs, ys = np.linspace(2, 9, 40), np.linspace(3, 8, 40)
        for interpolation, degree in [("Linear", 1), ("Key", 2), ("Schaum", 3)]:
            with self.subTest(interpolation):

                def error(d, interpolation=interpolation):
                    _, values = extract_line_profile(
                        *(x**d - 2 * y**d, *line),
                        points=40,
                        interpolation=interpolation,
                    )
                    return np.max(np.abs(values - (xs**d - 2 * ys**d)))

                self.assertLess(error(degree), 1e-9)
                self.assertGreater(error(degree + 1), 1e-2)

    def test_interpolation_unknown(self):
        image = np.ones((5, 9))
        image[2, 4] = np.nan
        for interpolation, reach in [("Linear", 1), ("Key", 2), ("Schaum", 2)]:
            with self.subTest(interpolation):
                distances, values = extract_line_profile(
                    *(image, (0, 8, 9), (0, 4, 5), (0, 2), (8, 2)),
                    points=33,
                    interpolation=interpolation,
                )
                # in the centers of other pixels the unknown one is not needed
                affected = np.abs(distances - 4) < reach
                affected &= (distances % 1 != 0) | (distances == 4)
                np.testing.assert_equal(np.isnan(values), affected)
                np.testing.assert_allclose(values[~affected], 1)


    def test_many_images(self):
        """Images do not influence each other, with and without unknown values."""
        random = np.random.RandomState(0)
        images = random.rand(9, 11, 6)
        images[random.rand(9, 11) < 0.1, 1] = np.nan
        images[random.rand(9, 11) < 0.3, 3] = np.nan
        images[:, :, 4] = np.nan
        for interpolation in INTERPOLATIONS:
            line = ((0, 10, 11), (0, 8, 9), (1, 7), (9, 2))
            kwargs = {"width": 5, "points": 40, "interpolation": interpolation}
            sampler = LineSampler(*line, **kwargs)
            values = images[sampler.rows, sampler.cols]
            for chunk in [sampler.MAX_CHUNK, 1]:
                sampler.MAX_CHUNK = chunk
                with self.subTest(interpolation, chunk=chunk):
                    profiles = sampler.profile(values)
                    self.assertEqual(profiles.shape, (40, 6))
                    self.assertFalse(np.isnan(profiles[:, [0, 2, 5]]).any())
                    self.assertTrue(np.isnan(profiles[:, 4]).all())
                    for i in range(6):
                        _, single = extract_line_profile(
                            images[:, :, i], *line, **kwargs
                        )
                        np.testing.assert_allclose(profiles[:, i], single)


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

    def test_no_selection(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        plot = self.widget.imageplot
        texts = " ".join(a.text() for a in plot.actions())
        for text in ["Select", "Trace", "Line"]:
            self.assertNotIn(text, texts)
        plot.select_by_click(QPointF(*plot.data_points[3]))
        self.assertFalse(np.any(plot.selection_group))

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

    def move_line(self, start, end):
        """Move ends of the line in the same way as dragging them does."""
        line = self.widget.imageplot.line
        for handle, pos in zip(line.getHandles(), [start, end], strict=True):
            line.movePoint(handle, pos, finish=False)
        line.stateChangeFinished()

    def assert_profile(self, rows, feature):
        """Test the output (all features) and the plot (the shown feature)."""
        out = self.get_output("Line profile")
        np.testing.assert_equal(out.X, self.mosaic.X[rows].T)
        self.assertEqual([m.name for m in out.domain.metas], ["wn"])
        names = [float(a.name) for a in self.mosaic.domain.attributes]
        np.testing.assert_equal(out.get_column("wn"), names)
        shown = self.widget.curveplot.data
        np.testing.assert_equal(shown.X, out.X[[feature]])
        self.assertEqual(shown[0]["wn"], names[feature])

    def pixels(self, **fixed):
        """Rows of the data in the given image column or row, ordered"""
        ((name, index),) = fixed.items()
        other = {"map_x": "map_y", "map_y": "map_x"}[name]
        values = self.mosaic.get_column(name)
        rows = np.flatnonzero(values == np.unique(values)[index])
        return rows[np.argsort(self.mosaic.get_column(other)[rows])]

    def test_line_on_data(self):
        self.assertFalse(self.widget.imageplot.line.isVisible())
        self.assertIsNone(self.widget.curveplot.data)
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        self.assertTrue(self.widget.imageplot.line.isVisible())
        # there are 8 rows: a line at 3.5 is rounded to 4
        self.assert_profile(self.pixels(map_y=4), 0)
        x = np.unique(self.mosaic.get_column("map_x"))
        distances = self.get_output("Line profile").domain.attributes
        distances = [float(a.name) for a in distances]
        np.testing.assert_allclose(distances, x - x[0], atol=1e-3)

        self.send_signal("Data", None)
        wait_for_image(self.widget)
        self.assertFalse(self.widget.imageplot.line.isVisible())
        self.assertIsNone(self.get_output("Line profile"))
        self.assertIsNone(self.widget.curveplot.data)

    def test_line_on_single_column(self):
        rows = self.pixels(map_x=1)
        self.send_signal("Data", self.mosaic[rows])
        wait_for_image(self.widget)
        self.assert_profile(rows, 0)

    def test_edit_line(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        line = self.widget.imageplot.line
        column = self.pixels(map_x=0)
        x = self.mosaic.get_column("map_x")
        y = self.mosaic.get_column("map_y")[column]
        self.move_line((x.min(), y[0]), (x.min(), y[-1]))
        self.assert_profile(column, 0)

        # move the whole line to the next column
        line.translate((np.unique(x)[1] - x.min(), 0))
        self.assert_profile(self.pixels(map_x=1), 0)

        # while dragging, only the plot changes
        line.movePoint(line.getHandles()[1], (np.unique(x)[1], y[1]), finish=False)
        self.assertEqual(self.widget.curveplot.data.X.shape, (1, 2))
        self.assertEqual(self.get_output("Line profile").X.shape, (9, 8))
        line.stateChangeFinished()
        self.assert_profile(self.pixels(map_x=1)[:2], 0)

    def test_drag_with_mouse(self):
        """Dragging has to move the line and not the image."""
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        self.widget.show()
        plot = self.widget.imageplot
        view = plot.plotview
        QTest.qWait(100)  # for the layout
        view_range = plot.plot.vb.viewRange()
        column = self.pixels(map_x=0)
        target = plot.data_points[column[-1]]

        def to_widget(x, y):
            return view.mapFromScene(plot.plot.vb.mapViewToScene(QPointF(x, y)))

        start = to_widget(*plot.line_ends()[1])
        end = to_widget(*target)
        QTest.mouseMove(view.viewport(), start)
        QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
        for part in np.linspace(0.1, 1, 10):
            pos = start + (end - start) * part
            event = QMouseEvent(
                QEvent.MouseMove,
                QPointF(pos),
                QPointF(view.viewport().mapToGlobal(pos)),
                Qt.NoButton,
                Qt.LeftButton,
                Qt.NoModifier,
            )
            QApplication.sendEvent(view.viewport(), event)
            QTest.qWait(20)
        QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)
        self.widget.hide()

        pixel = plot.plot.vb.viewPixelSize()[0]
        np.testing.assert_allclose(plot.line_ends()[1], target, atol=3 * pixel)
        self.assertEqual(plot.plot.vb.viewRange(), view_range)
        out = self.get_output("Line profile")
        self.assertEqual(out.X.shape, (9, len(plot.line_sampler().distances)))

    def test_edited_line_is_kept(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        column = self.pixels(map_x=0)
        points = self.widget.imageplot.data_points[column]
        self.move_line(points[0], points[-1])

        # new feature; the plot has to be rescaled
        simulate.combobox_activate_index(self.widget.feature_value, 5)
        wait_for_image(self.widget)
        self.assert_profile(column, 5)
        self.assertTrue(self.widget.curveplot.rescale_next)

        # new data with the same pixels
        self.send_signal("Data", self.mosaic.copy())
        wait_for_image(self.widget)
        self.assert_profile(column, 5)

        # different pixels: a new line
        self.send_signal("Data", self.mosaic[self.pixels(map_x=1)])
        wait_for_image(self.widget)
        self.assert_profile(self.pixels(map_x=1), 5)
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        self.assert_profile(self.pixels(map_y=4), 5)

        # different axes: a new line
        self.move_line(points[0], points[-1])
        imageplot = self.widget.imageplot
        imageplot.attr_x, imageplot.attr_y = imageplot.attr_y, imageplot.attr_x
        imageplot.update_attr()
        wait_for_image(self.widget)
        self.assert_profile(self.pixels(map_x=2), 5)

    def test_averaging_width(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        line = self.widget.imageplot.line
        self.assertTrue(line.band().isEmpty())

        def expected(*rows):
            rows = [self.pixels(map_y=r) for r in rows]
            return np.mean([self.mosaic.X[r] for r in rows], axis=0).T

        # the line is in row 4
        spin = self.widget.profile_width_spin
        spin.setValue(3)
        out = self.get_output("Line profile")
        np.testing.assert_allclose(out.X, expected(3, 4, 5))
        np.testing.assert_allclose(self.widget.curveplot.data.X, out.X[:1])

        # the band is 3 pixels high and as long as the line
        band = line.mapToParent(line.band()).boundingRect()
        x, y = (np.unique(self.mosaic.get_column(n)) for n in ["map_x", "map_y"])
        self.assertAlmostEqual(band.height(), 3 * (y[1] - y[0]), delta=0.01)
        self.assertAlmostEqual(band.width(), x[-1] - x[0], delta=0.01)
        self.assertAlmostEqual(band.center().y(), (y[0] + y[-1]) / 2, delta=0.01)
        self.assertTrue(line.boundingRect().contains(line.band().boundingRect()))

        # even numbers are changed to odd
        spin.setValue(4)
        self.assertEqual((self.widget.profile_width, spin.value()), (5, 5))
        out = self.get_output("Line profile")
        np.testing.assert_allclose(out.X, expected(2, 3, 4, 5, 6))

        # the width is saved
        settings = self.widget.settingsHandler.pack_data(self.widget)
        widget = self.create_widget(OWPolariton, stored_settings=settings)
        self.send_signal("Data", self.mosaic, widget=widget)
        wait_for_image(widget)
        saved = self.get_output("Line profile", widget=widget)
        np.testing.assert_equal(saved.X, out.X)
        self.assertFalse(widget.imageplot.line.band().isEmpty())

    def test_resolution_and_interpolation(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        natural = self.get_output("Line profile")
        self.assertEqual(natural.X.shape, (9, 4))
        w = self.widget
        self.assertFalse(w.resolution_spin.isEnabled())

        def output():
            out = self.get_output("Line profile")
            np.testing.assert_allclose(w.curveplot.data.X, out.X[:1])
            return out

        w.fix_resolution_cb.click()
        self.assertTrue(w.resolution_spin.isEnabled())
        self.assertEqual(output().X.shape, (9, 500))
        w.resolution_spin.setValue(31)
        out = output()
        self.assertEqual(out.X.shape, (9, 31))
        np.testing.assert_equal(out.metas, natural.metas)
        np.testing.assert_equal(out.X[:, ::10], natural.X)
        self.assertEqual(set(out.X[0]), set(natural.X[0]))

        linear = list(INTERPOLATIONS).index("Linear")
        simulate.combobox_activate_index(w.interpolation_combo, linear)
        expected = np.interp(np.linspace(0, 3, 31), np.arange(4), natural.X[0])
        np.testing.assert_allclose(output().X[0], expected)

        settings = w.settingsHandler.pack_data(w)
        widget = self.create_widget(OWPolariton, stored_settings=settings)
        self.send_signal("Data", self.mosaic, widget=widget)
        wait_for_image(widget)
        saved = self.get_output("Line profile", widget=widget)
        np.testing.assert_allclose(saved.X[0], expected)
        self.assertEqual(widget.interpolation_combo.currentText(), "Linear")

        w.fix_resolution_cb.click()
        np.testing.assert_allclose(output().X, natural.X)

    def test_line_outside(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        self.move_line((-1e4, -1e4), (-2e4, -1e4))
        self.assertIsNone(self.get_output("Line profile"))
        self.assertIsNone(self.widget.curveplot.data)

    def test_line_profile_not_a_number(self):
        data = Table("whitelight.gsf")
        renamed = data.domain.attributes[0].renamed("O3P")
        data = data.transform(Domain([renamed], None, data.domain.metas))
        self.send_signal("Data", data)
        wait_for_image(self.widget)
        self.assertEqual(self.get_output("Line profile")[0]["wn"], "O3P")

    def test_output_only_when_changed(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        out = self.get_output("Line profile")
        # the shown feature does not influence the output
        simulate.combobox_activate_index(self.widget.feature_value, 5)
        wait_for_image(self.widget)
        self.assertIs(self.get_output("Line profile"), out)
        # new data has to, even if the line is the same
        data = self.mosaic.copy()
        with data.unlocked():
            data.X += 1
        self.send_signal("Data", data)
        wait_for_image(self.widget)
        np.testing.assert_equal(self.get_output("Line profile").X, out.X + 1)

    def test_output_incomplete_data(self):
        """Missing pixels, unknown values and positions, and shuffled rows."""
        row = self.pixels(map_y=4)
        keep = np.setdiff1d(np.arange(len(self.mosaic)), row[2])
        data = self.mosaic[np.random.RandomState(0).permutation(keep)].copy()
        x, y = data.get_column("map_x"), data.get_column("map_y")
        line_y = np.unique(self.mosaic.get_column("map_y"))[4]
        first = np.flatnonzero((y == line_y) & (x == x.min()))[0]
        other = np.flatnonzero(y != line_y)[0]
        with data.unlocked():
            data.X[first, 3] = np.nan
            data[other, "map_x"] = np.nan
        self.send_signal("Data", data)
        wait_for_image(self.widget)
        expected = self.mosaic.X[row].T.copy()
        expected[:, 2] = np.nan
        expected[3, 0] = np.nan
        np.testing.assert_equal(self.get_output("Line profile").X, expected)

    def test_output_features(self):
        # only continuous attributes are used, regardless of what is shown
        iris = Table("iris.tab")
        a, cls = iris.domain.attributes, iris.domain.class_var
        self.send_signal("Data", iris.transform(Domain([a[2], cls, a[3]], None, a[:2])))
        wait_for_image(self.widget)
        out = self.get_output("Line profile")
        self.assertEqual([d["wn"] for d in out], ["petal length", "petal width"])

        # a meta is shown and there are no attributes
        self.send_signal("Data", iris.transform(Domain([], None, a)))
        wait_for_image(self.widget)
        self.assertIsNotNone(self.widget.curveplot.data)
        self.assertIsNone(self.get_output("Line profile"))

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
            self.move_line((5, 3), (6, 3))
            self.assertFalse(curveplot.curves)  # drawn in a thread
            self.process_events(until=lambda: curveplot.curves)
