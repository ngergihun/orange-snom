"""
A basic widget for polariton data: an image of a single feature and the spectra.

Most of the widget is reused from orange-spectroscopy. The comments marked with
"Source:" say where each part comes from. "owhyper" and "owoverlay" are modules in
orangecontrib.spectroscopy.widgets.
"""

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QSplitter

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.widgets import gui
from Orange.widgets.settings import (
    ContextSetting,
    DomainContextHandler,
    SettingProvider,
)
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.widget import Input, Msg, OWWidget

# Source: the displays are imported (not copied) from owhyper (HyperSpectra)
from orangecontrib.spectroscopy.widgets.owhyper import (
    BasicImagePlot,
    CurvePlotHyper,
    UndefinedImageException,
)

# Source: the same selection outputs as in owhyper.OWHyper
from orangecontrib.spectroscopy.widgets.utils import SelectionOutputsMixin


class PolaritonImagePlot(BasicImagePlot):
    # Source: owhyper.ImagePlot, without its vector and scatter plot parts
    attr_x = ContextSetting(None, exclude_attributes=True)
    attr_y = ContextSetting(None, exclude_attributes=True)

    def __init__(self, parent):
        super().__init__(parent)
        # Source: owoverlay.AImagePlot; RGB is not needed for a single feature.
        # Unlike there, selection stays enabled because it sets the shown spectra.
        self.rgb_settings_box.hide()


class OWPolariton(OWWidget, SelectionOutputsMixin):
    name = "Polariton"
    description = "Show an image of a single feature and the corresponding spectra."
    icon = "icons/polariton.svg"
    priority = 1020

    # Source: owhyper.OWHyper (input, outputs, context handler, both plots)
    class Inputs:
        data = Input("Data", Table, default=True)

    class Outputs(SelectionOutputsMixin.Outputs):
        pass

    settings_version = 1
    settingsHandler = DomainContextHandler()

    imageplot = SettingProvider(PolaritonImagePlot)
    curveplot = SettingProvider(CurvePlotHyper)

    graph_name = "imageplot.plotview"  # defined so that the save button is shown

    # Source: owoverlay.OWOverlay (image values always come from a single feature)
    value_type = 1  # read by BasicImagePlot; 1 means "Use feature" in OWHyper
    attr_value = ContextSetting(None)

    # Source: owhyper.OWHyper; BasicImagePlot expects these messages in its parent
    class Warning(OWWidget.Warning):
        threshold_error = Msg("Low slider should be less than High")

    class Error(OWWidget.Error):
        image_too_big = Msg("Image for chosen features is too big ({} x {}).")

    class Information(SelectionOutputsMixin.Information):
        not_shown = Msg("Undefined positions: {} data point(s) are not shown.")

    def __init__(self):
        super().__init__()
        SelectionOutputsMixin.__init__(self)

        self.data = None

        # Source: owhyper.OWHyper.__init__ (image above spectra in a splitter),
        # without the integration lines and the trace plot
        splitter = QSplitter(self)
        splitter.setOrientation(Qt.Vertical)
        self.imageplot = PolaritonImagePlot(self)
        self.imageplot.selection_changed.connect(self.output_image_selection)
        self.curveplot = CurvePlotHyper(self)
        self.curveplot.plot.vb.x_padding = 0.005  # so that lines are not hidden
        splitter.addWidget(self.imageplot)
        splitter.addWidget(self.curveplot)
        self.mainArea.layout().addWidget(splitter)

        # Source: owoverlay.OWOverlay.__init__ (feature selection)
        imagebox = gui.widgetBox(self.controlArea, "Image")
        self.feature_value_model = DomainModel(
            order=(
                DomainModel.ATTRIBUTES,
                DomainModel.Separator,
                DomainModel.CLASSES,
                DomainModel.Separator,
                DomainModel.METAS,
            ),
            valid_types=ContinuousVariable,
        )
        self.feature_value = gui.comboBox(
            imagebox,
            self,
            "attr_value",
            label="Show:",
            labelWidth=50,
            orientation=Qt.Horizontal,
            sendSelectedValue=True,
            contentsLength=12,
            searchable=True,
            callback=self.update_feature_value,
            model=self.feature_value_model,
        )

        # Source: owhyper.OWHyper.__init__ (image plot settings in the control area)
        imagebox.layout().addWidget(self.imageplot.axes_settings_box)
        colorsbox = gui.widgetBox(self.controlArea, "Image colors")
        colorsbox.layout().addWidget(self.imageplot.color_settings_box)

        gui.rubber(self.controlArea)
        self.resize(900, 700)

        # Source: owhyper.OWHyper.__init__
        # prepare interface according to the new context
        self.contextAboutToBeOpened.connect(lambda x: self.init_attr_values(x[0]))

    # Source: owoverlay.OWOverlay._init_attr_values; axes are handled by the image plot
    def init_attr_values(self, data):
        domain = data.domain if data is not None else None
        self.feature_value_model.set_domain(domain)
        self.attr_value = (
            self.feature_value_model[0] if self.feature_value_model else None
        )

    # Source: owoverlay.OWOverlay.image_values; called by BasicImagePlot.
    # New here: show an empty image if there is no feature to show.
    def image_values(self):
        attr = self.attr_value

        def values(data):
            if attr is None:
                raise UndefinedImageException
            return data.transform(Domain([data.domain[attr.name]]))

        return values

    # Source: owoverlay.OWOverlay; called by BasicImagePlot
    def image_values_fixed_levels(self):
        return None

    # Source: owhyper.OWHyper.update_feature_value (through redraw_data)
    def update_feature_value(self):
        self.imageplot.update_view()

    # Source: owhyper.OWHyper; show selected spectra or everything if none are selected
    def output_image_selection(self):
        _, selected = self.send_selection(self.data, self.imageplot.selection_group)
        self.curveplot.set_data(selected if selected else self.data)

    # Source: owhyper.OWHyper.set_data, without integrals and visible images
    @Inputs.data
    def set_data(self, data):
        self.closeContext()

        def valid_context(data):
            if data is None:
                return False
            annotation_features = [
                v
                for v in data.domain.metas + data.domain.class_vars
                if isinstance(v, (DiscreteVariable, ContinuousVariable))
            ]
            return len(annotation_features) >= 1

        if valid_context(data):
            self.openContext(data)
        else:
            # to generate valid interface even if context was not loaded
            self.contextAboutToBeOpened.emit([data])
        self.data = data
        self.imageplot.set_data(data)
        self.curveplot.set_data(data)
        self.imageplot.update_view()
        self.output_image_selection()

    # Source: owhyper.OWHyper
    def save_graph(self):
        self.imageplot.save_graph()

    # Source: owhyper.OWHyper
    def onDeleteWidget(self):
        self.curveplot.shutdown()
        self.imageplot.shutdown()
        super().onDeleteWidget()


if __name__ == "__main__":  # pragma: no cover
    from Orange.widgets.utils.widgetpreview import WidgetPreview

    WidgetPreview(OWPolariton).run(Table("agilent/5_mosaic_agg1024.dmt"))
