"""
A basic widget for polariton data: an image of a single feature and a line profile.

Most of the widget is reused from orange-spectroscopy. The comments marked with
"Source:" say where each part comes from. "owhyper" and "owoverlay" are modules in
orangecontrib.spectroscopy.widgets. Parts marked with "New:" were written for this
widget.
"""

from AnyQt.QtCore import QPointF, Qt
from AnyQt.QtGui import QPolygonF
from AnyQt.QtWidgets import QSplitter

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
    Setting,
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


# New
def pixel_size(ls):
    """Pixel size from the (first, last, size) of the pixel centers on an axis."""
    return (ls[1] - ls[0]) / (ls[2] - 1) if ls[2] > 1 else 1


# New
def perpendicular_step(start, end, size):
    """A vector (x, y) that is perpendicular to the line and one pixel long.

    All arguments are pairs (x, y) in image coordinates; size is the pixel size.
    """
    dx, dy = np.subtract(end, start)
    normal = np.array([-dy, dx])
    pixels = np.linalg.norm(normal / size)
    return normal / pixels if pixels else np.zeros(2)


# New: the options for resolution and interpolation follow the Profile tool in Gwyddion:
# https://gwyddion.net/documentation/user-guide-en/basic-operations.html#profile
# https://gwyddion.net/documentation/user-guide-en/interpolation.html
# Each function gets the relative position (from 0 to 1) between two pixels and returns
# weights of neighbouring pixels: 0 is the preceding pixel and 1 the following.
# B-spline and O-MOMS are left out because there an unknown value affects all others.
INTERPOLATIONS = {
    "Round": None,  # the closest pixel
    "Linear": lambda t: {0: 1 - t, 1: t},
    "Key": lambda t: {
        -1: (-(t**3) + 2 * t**2 - t) / 2,
        0: (3 * t**3 - 5 * t**2 + 2) / 2,
        1: (-3 * t**3 + 4 * t**2 + t) / 2,
        2: (t**3 - t**2) / 2,
    },
    "Schaum": lambda t: {
        -1: -t * (t - 1) * (t - 2) / 6,
        0: (t**2 - 1) * (t - 2) / 2,
        1: -t * (t + 1) * (t - 2) / 2,
        2: t * (t**2 - 1) / 6,
    },
}


# New
def interpolate(image, cols, rows, weights):
    """Values between pixels: cols and rows are 1D arrays with (float) pixel indices.

    A value is unknown if any pixel needed for it is unknown. The image is extended
    with its border pixels.
    """
    col0, row0 = np.floor(cols).astype(int), np.floor(rows).astype(int)
    col_weights, row_weights = weights(cols - col0), weights(rows - row0)
    out = np.zeros(len(cols))
    for i, row_weight in row_weights.items():
        row = np.clip(row0 + i, 0, image.shape[0] - 1)
        for j, col_weight in col_weights.items():
            col = np.clip(col0 + j, 0, image.shape[1] - 1)
            weight = row_weight * col_weight
            # do not multiply unknown values with 0 (or its rounding error)
            used = np.abs(weight) > 1e-9
            out[used] += weight[used] * image[row[used], col[used]]
    return out


# New: owhyper traces (ImageSelectionMixin.select_line) use all pixels touched by the
# line, which are not equidistant. Here there is one value per pixel step, unless the
# number of points is given.
def extract_line_profile(
    image, lsx, lsy, start, end, width=1, points=None, interpolation="Round"
):
    """Extract pixel values along a line.

    :param image: 2D array (rows are y, columns are x)
    :param lsx: (first, last, size) of the pixel centers on the x axis
    :param lsy: (first, last, size) of the pixel centers on the y axis
    :param start: line start (x, y) in image coordinates
    :param end: line end (x, y) in image coordinates
    :param width: number of pixels, perpendicular to the line, to average. It should
        be odd so that the averaged pixels are symmetric around the line.
    :param points: number of points along the line, or None for one per pixel step
    :param interpolation: a key of INTERPOLATIONS
    :return: equidistant distances from the line start (in units of the image axes)
        and (averaged) image values there. Parts of the line outside of the
        image are skipped. Averages ignore unknown values and pixels outside.
    """
    size = np.array([pixel_size(lsx), pixel_size(lsy)])
    first = np.array([lsx[0], lsy[0]])
    # the line connects centers of the pixels in which it starts and ends
    start = np.rint((np.array(start) - first) / size)
    end = np.rint((np.array(end) - first) / size)

    steps = int(np.max(np.abs(end - start)))
    if points is None or steps == 0:  # a single pixel can not have more points
        points = steps + 1
    positions = np.linspace(start, end, points)
    distances = np.linspace(0, np.linalg.norm((end - start) * size), points)

    # parallel lines; the shape of cols and rows is (width, points)
    offsets = np.arange(width) - (width - 1) / 2
    step = perpendicular_step(start * size, end * size, size) / size
    positions = positions + offsets[:, None, None] * step
    cols, rows = np.moveaxis(np.rint(positions).astype(int), -1, 0)

    inside = (cols >= 0) & (cols < lsx[2]) & (rows >= 0) & (rows < lsy[2])
    on_image = inside[width // 2]  # the line itself
    distances = distances[on_image]
    if len(distances):
        distances = distances - distances[0]

    values = np.full(cols.shape, np.nan)
    weights = INTERPOLATIONS[interpolation]
    if weights is not None:
        values[inside] = interpolate(image, *positions[inside].T, weights)
    else:
        values[inside] = image[rows[inside], cols[inside]]
        # with sloped lines neighbouring offsets can hit the same pixel: use it once
        repeated = (cols[1:] == cols[:-1]) & (rows[1:] == rows[:-1])
        values[1:][repeated] = np.nan
    known = ~np.isnan(values)
    with np.errstate(invalid="ignore"):  # no known values
        means = np.where(known, values, 0).sum(axis=0) / known.sum(axis=0)
    return distances, means[on_image]


# New
class AveragingLineROI(pg.LineSegmentROI):
    """An editable line that also shows the band of averaged pixels."""

    width = 1  # in pixels
    pixel_size = (1, 1)

    def set_averaging(self, width, size):
        self.prepareGeometryChange()
        self.width = width
        self.pixel_size = size
        self.update()

    def band(self):
        """Polygon of the averaged area; empty if there is no averaging."""
        if self.width <= 1:
            return QPolygonF()
        start, end = [(p.x(), p.y()) for p in self.listPoints()]
        half = perpendicular_step(start, end, self.pixel_size) * self.width / 2
        corners = [start + half, end + half, end - half, start - half]
        return QPolygonF([QPointF(x, y) for x, y in corners])

    def boundingRect(self):
        return super().boundingRect().united(self.band().boundingRect())

    def paint(self, p, *args):
        p.setPen(pg.mkPen(255, 0, 0, 180))
        p.setBrush(pg.mkBrush(255, 0, 0, 60))
        p.drawPolygon(self.band())
        super().paint(p, *args)


class PolaritonImagePlot(BasicImagePlot):
    # Source: owhyper.ImagePlot, without its vector and scatter plot parts
    attr_x = ContextSetting(None, exclude_attributes=True)
    attr_y = ContextSetting(None, exclude_attributes=True)

    selection_group_saved = None  # New: not a setting, pixels can not be selected

    def __init__(self, parent):
        super().__init__(parent)
        # Source: owoverlay.AImagePlot; RGB is not needed for a single feature
        self.rgb_settings_box.hide()

        # New: the line of the line profile. It can be edited by dragging its ends or
        # moved as a whole.
        self.line = AveragingLineROI(
            [(0, 0), (1, 1)],
            pen=pg.mkPen("r", width=2),
            hoverPen=pg.mkPen("y", width=2),
            handlePen=pg.mkPen("r", width=2),
            handleHoverPen=pg.mkPen("y", width=2),
            rotatable=False,  # disables dragging with modifier keys
            resizable=False,
        )
        self.line.setZValue(1e6)  # above the image
        self.line.hide()
        self.line_grid = None  # image grid for which the line was placed
        self.profile_width = 1  # pixels to average
        self.plot.addItem(self.line, ignoreBounds=True)
        self.image_updated.connect(self.init_line)

    # Source: owoverlay.AImagePlot; no actions for selecting pixels
    def add_selection_actions(self, _):
        pass

    # New: turns off selecting pixels with a click
    def select_by_click(self, pos):
        pass

    # New: place the line when an image is shown. An edited line is kept if the image
    # has the same pixels as before, for example, if only the feature changed.
    def init_line(self):
        has_image = bool(self.lsx and self.lsy)
        self.line.setVisible(has_image)
        grid = (self.attr_x, self.attr_y, self.lsx, self.lsy)
        if not has_image or grid == self.line_grid:
            return
        self.line_grid = grid
        self.set_profile_width(self.profile_width)  # pixel size could change
        x1, x2, columns = self.lsx
        y1, y2, _ = self.lsy
        if columns > 1:  # horizontal, through the middle of the image
            y1 = y2 = (y1 + y2) / 2
        self.set_line((x1, y1), (x2, y2))

    # New
    def set_profile_width(self, width):
        self.profile_width = width
        if self.lsx and self.lsy:
            size = (pixel_size(self.lsx), pixel_size(self.lsy))
            self.line.set_averaging(width, size)

    # New
    def set_line(self, start, end):
        """Set line ends (x, y) in image coordinates without emitting signals."""
        blocked = self.line.blockSignals(True)
        self.line.setState(
            {"pos": (0, 0), "size": (1, 1), "angle": 0, "points": [start, end]}
        )
        self.line.blockSignals(blocked)

    # New
    def line_ends(self):
        """Line ends (x, y) in image coordinates."""
        ends = [self.line.mapToParent(p) for p in self.line.listPoints()]
        return [(p.x(), p.y()) for p in ends]

    # New: profile of the image that is currently shown
    def line_profile(self, points=None, interpolation="Round"):
        if not self.lsx or not self.lsy:
            return None
        image = self.img.image[:, :, 0]
        return extract_line_profile(
            image,
            self.lsx,
            self.lsy,
            *self.line_ends(),
            width=self.profile_width,
            points=points,
            interpolation=interpolation,
        )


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

    # New: settings of the line profile
    profile_width = Setting(1)  # number of averaged pixels, always odd
    fix_resolution = Setting(False)  # if False there is one point per pixel step
    resolution = Setting(500)  # number of points along the line
    interpolation = Setting("Round")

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
        # New: plot the profile while the line is being moved, but only output it when
        # the move is finished. A new image (data, feature or axes) updates both.
        self.imageplot.line.sigRegionChanged.connect(self.plot_line_profile)
        self.imageplot.line.sigRegionChangeFinished.connect(self.output_line_profile)
        self.imageplot.image_updated.connect(self.plot_line_profile)
        self.imageplot.image_updated.connect(self.output_line_profile)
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

        # New
        profilebox = gui.widgetBox(self.controlArea, "Line profile")
        self.profile_width_spin = gui.spin(
            profilebox,
            self,
            "profile_width",
            minv=1,
            maxv=999,
            step=2,
            label="Averaging width:",
            tooltip="Number of pixels perpendicular to the line to average. "
            "It is odd so that they are symmetric around the line.",
            callback=self.update_profile_width,
        )
        self.profile_width_spin.setSuffix(" px")
        # wait until the whole number is typed
        self.profile_width_spin.setKeyboardTracking(False)
        self.imageplot.set_profile_width(self.profile_width)
        self.fix_resolution_cb, self.resolution_spin = gui.spin(
            profilebox,
            self,
            "resolution",
            minv=2,
            maxv=10000,
            label="Fix resolution:",
            checked="fix_resolution",
            tooltip="Number of points along the line. "
            "If not set, there is one point per pixel.",
            callback=self.update_line_profile,
            checkCallback=self.update_line_profile,
        )
        self.resolution_spin.setSuffix(" pts")
        self.resolution_spin.setKeyboardTracking(False)
        self.interpolation_combo = gui.comboBox(
            profilebox,
            self,
            "interpolation",
            label="Interpolation:",
            orientation=Qt.Horizontal,
            items=list(INTERPOLATIONS),
            sendSelectedValue=True,
            tooltip="For points that are not in pixel centers.",
            callback=self.update_line_profile,
        )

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
        profile = self.imageplot.line_profile(
            points=self.resolution if self.fix_resolution else None,
            interpolation=self.interpolation,
        )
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

    # New
    def update_profile_width(self):
        if self.profile_width % 2 == 0:  # even numbers can be typed
            self.profile_width += 1
        self.imageplot.set_profile_width(self.profile_width)
        self.update_line_profile()

    # New
    def update_line_profile(self):
        self.plot_line_profile()
        self.output_line_profile()

    # New
    def plot_line_profile(self):
        # Source: owhyper.OWHyper.draw_trace also sets None first. This rescales
        # the plot, which is needed because features have different value ranges.
        self.curveplot.set_data(None)
        self.curveplot.set_data(self.line_profile_table())

    # New
    def output_line_profile(self):
        self.Outputs.line_profile.send(self.line_profile_table())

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
        self.imageplot.set_data(data)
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
