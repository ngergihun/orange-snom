import numpy as np

from AnyQt.QtCore import QPointF
from AnyQt.QtTest import QSignalSpy

from Orange.data import Domain, Table
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.tests.utils import simulate

from orangecontrib.snom.widgets.owpolariton import OWPolariton


def wait_for_image(widget, timeout=5000):
    spy = QSignalSpy(widget.imageplot.image_updated)
    assert spy.wait(timeout), "Failed update image in the specified timeout"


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

    def test_selection(self):
        self.send_signal("Data", self.mosaic)
        wait_for_image(self.widget)
        self.assertIsNone(self.get_output("Selection"))
        self.assertEqual(len(self.widget.curveplot.data), len(self.mosaic))

        x, y = self.widget.imageplot.data_points[3]
        self.widget.imageplot.select_by_click(QPointF(x, y))
        out = self.get_output("Selection")
        np.testing.assert_equal(out.X, self.mosaic.X[3:4])
        self.assertEqual(list(self.widget.curveplot.data.ids), [self.mosaic.ids[3]])

    def test_saved_feature(self):
        self.send_signal("Data", self.mosaic)
        simulate.combobox_activate_index(self.widget.feature_value, 5)
        settings = self.widget.settingsHandler.pack_data(self.widget)
        widget = self.create_widget(OWPolariton, stored_settings=settings)
        self.send_signal("Data", self.mosaic, widget=widget)
        self.assertEqual(widget.attr_value, self.mosaic.domain.attributes[5])
