"""
A basic widget for polariton data: an image of a single feature and a line profile.

Most of the widget is reused from orange-spectroscopy. The comments marked with
"Source:" say where each part comes from. "owhyper" and "owoverlay" are modules in
orangecontrib.spectroscopy.widgets. Parts marked with "New:" were written for this
widget.
"""

from AnyQt.QtCore import Qt, pyqtSignal as Signal
from AnyQt.QtWidgets import QAction, QSplitter

# AnyQt has to be imported before pyqtgraph: otherwise pyqtgraph chooses the Qt
# binding, which could be one that AnyQt does not support (PySide6)
import numpy as np
import pyqtgraph as pg

from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
)
from Orange.widgets import gui
from Orange.widgets.settings import (
    ContextSetting,
    DomainContextHandler,
    SettingProvider,
)
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.widget import Input, Msg, Output, OWWidget

# Source: the displays are imported (not copied) from owhyper (HyperSpectra)
from orangecontrib.spectroscopy.widgets.owhyper import (
    BasicImagePlot,
    CurvePlotHyper,
    UndefinedImageException,
)


# New: owhyper traces (ImageSelectionMixin.select_line) use all pixels touched by the
# line, which are not equidistant. Here there is one value per pixel step.
def extract_line_profile(image, lsx, lsy, start, end):
    """Extract pixel values along a line.

    :param image: 2D array (rows are y, columns are x)
    :param lsx: (first, last, size) of the pixel centers on the x axis
    :param lsy: (first, last, size) of the pixel centers on the y axis
    :param start: line start (x, y) in image coordinates
    :param end: line end (x, y) in image coordinates
    :return: equidistant distances from the line start (in units of the image axes)
        and values of the pixels there. Parts outside of the image are skipped.
    """

    def pixel_size(ls):
        return (ls[1] - ls[0]) / (ls[2] - 1) if ls[2] > 1 else 1

    size = np.array([pixel_size(lsx), pixel_size(lsy)])
    first = np.array([lsx[0], lsy[0]])
    # the line connects centers of the pixels in which it starts and ends
    start = np.rint((np.array(start) - first) / size)
    end = np.rint((np.array(end) - first) / size)

    steps = int(np.max(np.abs(end - start)))
    positions = np.linspace(start, end, steps + 1)
    distances = np.linspace(0, np.linalg.norm((end - start) * size), steps + 1)

    cols, rows = np.rint(positions).astype(int).T
    inside = (cols >= 0) & (cols < lsx[2]) & (rows >= 0) & (rows < lsy[2])
    distances = distances[inside]
    if len(distances):
        distances = distances - distances[0]
    return distances, image[rows[inside], cols[inside]]


class PolaritonImagePlot(BasicImagePlot):
    # Source: owhyper.ImagePlot, without its vector and scatter plot parts
    attr_x = ContextSetting(None, exclude_attributes=True)
    attr_y = ContextSetting(None, exclude_attributes=True)

    selection_group_saved = None  # New: not a setting, pixels can not be selected

    line_changed = Signal()  # New: for the line profile

    def __init__(self, parent):
        super().__init__(parent)
        # Source: owoverlay.AImagePlot; RGB is not needed for a single feature
        self.rgb_settings_box.hide()

        # New: the line of the line profile, which stays visible after drawing
        self.line = None  # ((x1, y1), (x2, y2)) in image coordinates
        self.line_item = pg.PlotCurveItem(pen=pg.mkPen("r", width=2))
        self.line_item.setZValue(1e6)  # above the image
        self.plot.addItem(self.line_item, ignoreBounds=True)

        # New: the default tooltip describes modifier keys for selecting pixels
        vb = self.plot.vb
        vb.update_selection_tooltip()  # creates tiptexts
        tip = "<center>Click the start and the end of the line</center>"
        vb.tiptexts = dict.fromkeys(vb.tiptexts, tip)

    # Source: the "Trace line" action from owhyper.ImageSelectionMixin, renamed. Actions
    # that select pixels (rectangle, polygon) are left out.
    def add_selection_actions(self, menu):
        line = QAction("Line profile", self, triggered=self.plot.vb.set_mode_select)
        line.setShortcuts([Qt.Key_L])
        line.setShortcutContext(Qt.WidgetWithChildrenShortcut)
        self.addAction(line)
        if menu:
            menu.addAction(line)

    # New: turns off selecting pixels with a click
    def select_by_click(self, pos):
        pass

    # New: replaces owhyper.ImageSelectionMixin.select_line, which is called when the
    # user draws a line. It does not select pixels.
    def select_line(self, p1, p2):
        if self.data and self.lsx and self.lsy:
            self.set_line(((p1.x(), p1.y()), (p2.x(), p2.y())))

    # New
    def set_line(self, line):
        self.line = line
        x, y = zip(*line, strict=True) if line is not None else ([], [])
        self.line_item.setData(x=np.array(x), y=np.array(y))
        self.line_changed.emit()

    # New: profile of the image that is currently shown
    def line_profile(self):
        if self.line is None or not self.lsx or not self.lsy:
            return None
        image = self.img.image[:, :, 0]
        return extract_line_profile(image, self.lsx, self.lsy, *self.line)

    # New: a line is only valid for the data and axes on which it was drawn
    def set_data(self, data):
        super().set_data(data)
        self.set_line(None)

    # New: see set_data
    def update_attr(self):
        self.set_line(None)
        super().update_attr()


class ProfilePlot(CurvePlotHyper):
    # New: the profile does not have variables for "Color by"
    feature_color = None  # not a setting

    def init_interface_data(self, data):
        super().init_interface_data(None)


class OWPolariton(OWWidget):
    name = "Polariton"
    description = "Show an image of a single feature and a profile along a line."
    icon = "icons/polariton.svg"
    priority = 1020

    # Source: owhyper.OWHyper (input, context handler, both plots)
    class Inputs:
        data = Input("Data", Table, default=True)

    class Outputs:
        line_profile = Output("Line profile", Table, default=True)  # New

    settings_version = 1
    settingsHandler = DomainContextHandler()

    imageplot = SettingProvider(PolaritonImagePlot)
    curveplot = SettingProvider(ProfilePlot)

    graph_name = "imageplot.plotview"  # defined so that the save button is shown

    # Source: owoverlay.OWOverlay (image values always come from a single feature)
    value_type = 1  # read by BasicImagePlot; 1 means "Use feature" in OWHyper
    attr_value = ContextSetting(None)

    # Source: owhyper.OWHyper; BasicImagePlot expects these messages in its parent
    class Warning(OWWidget.Warning):
        threshold_error = Msg("Low slider should be less than High")

    class Error(OWWidget.Error):
        image_too_big = Msg("Image for chosen features is too big ({} x {}).")

    class Information(OWWidget.Information):
        not_shown = Msg("Undefined positions: {} data point(s) are not shown.")

    def __init__(self):
        super().__init__()

        self.data = None

        # Source: owhyper.OWHyper.__init__ (image above curves in a splitter),
        # without the integration lines and the trace plot
        splitter = QSplitter(self)
        splitter.setOrientation(Qt.Vertical)
        self.imageplot = PolaritonImagePlot(self)
        # New: image_updated also updates the profile when the shown feature changes
        self.imageplot.line_changed.connect(self.update_line_profile)
        self.imageplot.image_updated.connect(self.update_line_profile)
        self.curveplot = ProfilePlot(self)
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

    # New: a table with a single row, where features are distances along the line.
    # Meta "wn" is the feature (its name, a number for spectra) shown in the image.
    def line_profile_table(self):
        profile = self.imageplot.line_profile()
        if profile is None or not len(profile[0]):
            return None
        distances, values = profile

        wn = self.attr_value.name
        try:
            wn, wn_var = float(wn), ContinuousVariable("wn")
        except ValueError:  # not a spectral feature
            wn_var = StringVariable("wn")

        # %g because %f would make equal names for coordinates in meters
        features = [ContinuousVariable(f"{d:.10g}") for d in distances]
        out = Table.from_numpy(
            Domain(features, None, [wn_var]),
            X=values[None, :],
            metas=np.array([[wn]], dtype=object),
        )
        out.name = "Line profile"
        return out

    # New: output and plot the profile; there is nothing to show without a line
    def update_line_profile(self):
        profile = self.line_profile_table()
        self.Outputs.line_profile.send(profile)
        # Source: owhyper.OWHyper.draw_trace also sets None first. This rescales
        # the plot, which is needed because features have different value ranges.
        self.curveplot.set_data(None)
        self.curveplot.set_data(profile)

    # Source: owhyper.OWHyper.set_data, without integrals, visible images
    # and selection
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
        self.imageplot.set_data(data)  # also clears the line and its profile
        self.imageplot.update_view()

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
