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
import scipy.sparse as sp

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
def interpolation_weights(cols, rows, shape, weights):
    """Pixels, and their weights, that are needed for values between pixels.

    :param cols: 1D array of (float) pixel indices; the same for rows
    :param shape: image shape; the image is extended with its border pixels
    :param weights: a function from INTERPOLATIONS
    :return: four 1D arrays: index into cols/rows, pixel row, pixel column, weight
    """
    col0, row0 = np.floor(cols).astype(int), np.floor(rows).astype(int)
    parts = []
    for i, row_weight in weights(rows - row0).items():
        row = np.clip(row0 + i, 0, shape[0] - 1)
        for j, col_weight in weights(cols - col0).items():
            col = np.clip(col0 + j, 0, shape[1] - 1)
            weight = row_weight * col_weight
            # pixels with weight 0 (or its rounding error) are not needed: this is
            # important if they are unknown
            used = np.flatnonzero(np.abs(weight) > 1e-9)
            parts.append((used, row[used], col[used], weight[used]))
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


# New: owhyper traces (ImageSelectionMixin.select_line) use all pixels touched by the
# line, which are not equidistant. Here there is one value per pixel step, unless the
# number of points is given.
class LineSampler:
    """Extracts values along a line from any number of images with the same pixels.

    Attributes:
        distances: equidistant distances from the line start (in units of the image
            axes). Parts of the line outside of the image are skipped.
        rows, cols: indices of image pixels that profile() needs

    :param lsx: (first, last, size) of the pixel centers on the x axis
    :param lsy: (first, last, size) of the pixel centers on the y axis
    :param start: line start (x, y) in image coordinates
    :param end: line end (x, y) in image coordinates
    :param width: number of pixels, perpendicular to the line, to average. It should
        be odd so that the averaged pixels are symmetric around the line.
    :param points: number of points along the line, or None for one per pixel step
    :param interpolation: a key of INTERPOLATIONS
    """

    MAX_CHUNK = 10_000_000  # array elements

    def __init__(
        self, lsx, lsy, start, end, width=1, points=None, interpolation="Round"
    ):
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
        self.distances = distances - distances[0] if len(distances) else distances

        # samples are values that are averaged
        samples = inside & on_image
        shape = (lsy[2], lsx[2])
        weights = INTERPOLATIONS[interpolation]
        if weights is not None:
            sample, rows, cols, weight = interpolation_weights(
                *positions[samples].T, shape, weights
            )
        else:
            # with sloped lines neighbouring offsets can hit the same pixel: use it once
            samples[1:] &= (cols[1:] != cols[:-1]) | (rows[1:] != rows[:-1])
            rows, cols = rows[samples], cols[samples]
            sample, weight = np.arange(len(rows)), np.ones(len(rows))

        pixels, pixel = np.unique(rows * lsx[2] + cols, return_inverse=True)
        self.rows, self.cols = np.divmod(pixels, lsx[2])

        # sparse matrices: values of samples from pixels, sums of samples for points
        n_samples = np.count_nonzero(samples)
        self._interpolate = sp.csr_matrix(
            (weight, (sample, pixel)), shape=(n_samples, len(pixels))
        )
        point = (np.cumsum(on_image) - 1)[np.nonzero(samples)[1]]
        self._sum = sp.csr_matrix(
            (np.ones(n_samples), (point, np.arange(n_samples))),
            shape=(len(self.distances), n_samples),
        )

    def profile(self, values):
        """(Averaged) values along the line.

        :param values: array (pixels, images) with values of pixels in self.rows and
            self.cols. A sample is unknown if any of its pixels is unknown; averages
            ignore unknown samples.
        :return: array (points, images)
        """
        out = np.full((len(self.distances), values.shape[1]), np.nan)
        unknown = np.isnan(values)
        with_unknown = unknown.any(axis=0)

        # without unknown values everything can be computed in a single step
        counts = self._sum.sum(axis=1).A1
        known = np.flatnonzero(~with_unknown)
        total = (self._sum @ self._interpolate) @ values[:, known]
        out[:, known] = total / counts[:, None]

        # the rest needs values of all samples: work in parts to limit memory
        needs = (self._interpolate != 0).astype(float)
        rest = np.flatnonzero(with_unknown)
        step = max(1, self.MAX_CHUNK // max(1, needs.shape[0]))
        for i in range(0, len(rest), step):
            part = rest[i : i + step]
            use = (needs @ unknown[:, part].astype(float)) == 0
            samples = self._interpolate @ np.nan_to_num(values[:, part])
            with np.errstate(invalid="ignore"):  # no known samples
                out[:, part] = (self._sum @ (samples * use)) / (self._sum @ use)
        return out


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

    # New
    def line_sampler(self, **kwargs):
        """LineSampler for the current line, or None if there is nothing to sample."""
        if not self.lsx or not self.lsy:
            return None
        sampler = LineSampler(
            *(self.lsx, self.lsy, *self.line_ends()), width=self.profile_width, **kwargs
        )
        return sampler if len(sampler.distances) else None

    # New: profile of the image that is currently shown
    def image_profile(self, sampler):
        """Array (points, 1)"""
        return sampler.profile(self.img.image[sampler.rows, sampler.cols, :1])

    # New: profiles for other columns of the same data
    def data_profiles(self, sampler, columns):
        """Array (points, columns); columns are indices of attributes."""
        # rows of the data for each pixel, positioned as in BasicImagePlot.draw
        valid = np.flatnonzero(self.data_valid_positions)
        data_rows = np.full((self.lsy[2], self.lsx[2]), -1)
        data_rows[tuple(self.data_imagepixels[valid].T)] = valid

        data_rows = data_rows[sampler.rows, sampler.cols]
        values = np.full((len(data_rows), len(columns)), np.nan)
        has_data = data_rows >= 0
        values[has_data] = np.asarray(self.data.X[data_rows[has_data]])[:, columns]
        return sampler.profile(values)


class ProfilePlot(CurvePlotHyper):
    # New: the profile does not have variables for "Color by"
    feature_color = None  # not a setting

    def init_interface_data(self, data):
        super().init_interface_data(None)


class OWPolariton(OWWidget):
    name = "Polariton"
    description = "Show an image of a single feature and extract profiles along a line."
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
        self.output_state = None  # New: see output_line_profile()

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

    # New: features of the table are distances along the line. Meta "wn" is the feature
    # (its name, a number for spectra) from which the values were extracted.
    @staticmethod
    def profile_table(distances, profiles, names):
        try:
            wn, wn_var = [float(n) for n in names], ContinuousVariable("wn")
        except ValueError:  # not all are spectral features
            wn, wn_var = names, StringVariable("wn")

        # %g because %f would make equal names for coordinates in meters
        features = [ContinuousVariable(f"{d:.10g}") for d in distances]
        out = Table.from_numpy(
            Domain(features, None, [wn_var]),
            X=profiles.T,
            metas=np.array(wn, dtype=object)[:, None],
        )
        out.name = "Line profile"
        return out

    # New
    def line_sampler(self):
        return self.imageplot.line_sampler(
            points=self.resolution if self.fix_resolution else None,
            interpolation=self.interpolation,
        )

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
        sampler = self.line_sampler()
        if sampler is not None:
            profile = self.imageplot.image_profile(sampler)
            names = [self.attr_value.name]
            table = self.profile_table(sampler.distances, profile, names)
            self.curveplot.set_data(table)

    # New: profiles of all features, one per row
    def output_line_profile(self):
        sampler = self.line_sampler()
        attributes = self.data.domain.attributes if self.data is not None else []
        columns = [i for i, a in enumerate(attributes) if a.is_continuous]
        if sampler is None or not columns:
            self.output_state = None
            self.Outputs.line_profile.send(None)
            return

        # The output does not depend on the shown feature: do not send it again if
        # only that changed. New data resets output_state.
        plot = self.imageplot
        state = (
            *(plot.attr_x, plot.attr_y, plot.line_ends()),
            *(self.profile_width, self.interpolation),
            *(self.fix_resolution, self.resolution),
        )
        if state == self.output_state:
            return
        self.output_state = state

        profiles = plot.data_profiles(sampler, columns)
        names = [attributes[i].name for i in columns]
        table = self.profile_table(sampler.distances, profiles, names)
        self.Outputs.line_profile.send(table)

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
        self.output_state = None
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
