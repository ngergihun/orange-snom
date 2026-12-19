import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import Qt
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import QFormLayout, QHBoxLayout, QPushButton

from Orange.widgets.widget import Msg

from orangecontrib.spectroscopy.data import getx
from orangecontrib.spectroscopy.preprocess.utils import PreprocessException
from orangecontrib.spectroscopy.widgets.gui import (
    MovableVline,
    connect_line,
    floatornone,
    lineEditFloatOrNone,
    lineEditFloatRange,
    lineEditUpdateWhenFinished,
    round_virtual_pixels,
)
from orangecontrib.spectroscopy.widgets.preprocessors.utils import BaseEditorOrange

from orangecontrib.snom.preprocess.ifg_baseline import (
    InterferogramBaseline,
    detect_jumps,
    estimate_burst_region,
)
from orangecontrib.snom.widgets.preprocessors.registry import (
    preprocess_interferogram_editors,
)

DEFAULT_SMOOTHNESS = 1e4
JUMP_COLOR = (0, 90, 200)


def parse_jumps(text):
    try:
        jumps = [float(a) for a in text.replace(",", " ").split()]
    except ValueError:
        jumps = [np.nan]
    if not np.all(np.isfinite(jumps)):
        raise PreprocessException("Jumps should be numbers separated by commas.")
    return jumps


class InterferogramBaselineEditor(BaseEditorOrange):
    """
    Baseline subtraction that leaves out the centerburst.
    """

    name = "Baseline Correction"
    qualname = "orangecontrib.snom.interferogram_baseline"

    class Information(BaseEditorOrange.Information):
        no_jumps = Msg("No jumps were detected. The list was not changed.")

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent, **kwargs)

        # None means that the limit should be estimated from data
        self.low = None
        self.high = None
        self.smoothness = DEFAULT_SMOOTHNESS
        self.jumps = ""

        form = QFormLayout()
        self.controlArea.setLayout(form)

        self.low_edit = lineEditFloatOrNone(
            self, self, "low", callback=self.edited.emit
        )
        self.high_edit = lineEditFloatOrNone(
            self, self, "high", callback=self.edited.emit
        )
        self.smoothness_edit = lineEditFloatRange(
            self,
            self,
            "smoothness",
            bottom=0.0,
            default=DEFAULT_SMOOTHNESS,
            callback=self.edited.emit,
        )
        self.jumps_edit = lineEditUpdateWhenFinished(
            self, self, "jumps", callback=self.edited.emit
        )
        region_tip = (
            "The section around the centerburst is not used for baseline estimation. "
            "Clear to estimate it from data."
        )
        self.low_edit.setToolTip(region_tip)
        self.high_edit.setToolTip(region_tip)
        self.smoothness_edit.setToolTip("Larger values give a stiffer baseline.")
        self.jumps_edit.setPlaceholderText("none")
        self.jumps_edit.setToolTip(
            "Comma-separated positions of sudden changes of the signal level. "
            "The baseline is estimated separately on each side."
        )
        self.detect_button = QPushButton("Detect", self, autoDefault=False)
        self.detect_button.setToolTip(
            "Replace the list with jumps detected in the previewed interferograms. "
            "Preview more of them to detect smaller jumps."
        )
        self.detect_button.setEnabled(False)  # until there is data
        self.detect_button.clicked.connect(self.detect_jumps)
        jumps_layout = QHBoxLayout()
        jumps_layout.addWidget(self.jumps_edit)
        jumps_layout.addWidget(self.detect_button)

        form.addRow("Centerburst from", self.low_edit)
        form.addRow("Centerburst to", self.high_edit)
        form.addRow("Smoothness", self.smoothness_edit)
        form.addRow("Jumps at", jumps_layout)

        self.low_line = MovableVline(label="Centerburst from")
        connect_line(self.low_line, self, "low")
        self.high_line = MovableVline(label="Centerburst to")
        connect_line(self.high_line, self, "high")
        for line in self._lines():
            line.sigMoveFinished.connect(self.edited)
        self.jump_lines = []  # only for display

        for edit in (
            self.low_edit,
            self.high_edit,
            self.smoothness_edit,
            self.jumps_edit,
        ):
            edit.focusIn.connect(self.activateOptions)
        self.focusIn = self.activateOptions

        # all baselines in a single item, separated by NaN
        self.baseline_curve = pg.PlotCurveItem(connect="finite")
        self.baseline_curve.setPen(pg.mkPen(color=QColor(Qt.red), width=2.0))
        self.baseline_curve.setZValue(10)

        self.preview_data = None
        self.activated = False  # the user is working with this editor

    def _lines(self):
        return self.low_line, self.high_line

    def activateOptions(self):
        self.parent_widget.curveplot.clear_markings()
        self.activated = True
        self._show_lines()
        self._show_baseline()

    def _set_marking(self, item, visible):
        curveplot = self.parent_widget.curveplot
        if visible and not curveplot.in_markings(item):
            curveplot.add_marking(item)
        elif not visible and curveplot.in_markings(item):
            curveplot.remove_marking(item)

    def _input_is_shown(self):
        """The upper plot shows the data that is the input to this preprocessor."""
        return (
            self.preview_data is not None
            and self.parent_widget.curveplot.data is self.preview_data
        )

    def _show_lines(self):
        for line in self._lines():
            line.report = self.parent_widget.curveplot
            self._set_marking(line, self.activated or self._input_is_shown())
        self._show_jump_lines()

    def _show_jump_lines(self):
        for line in self.jump_lines:
            self._set_marking(line, False)
        self.jump_lines = []
        if not (self.activated or self._input_is_shown()):
            return
        try:
            jumps = parse_jumps(self.jumps)
        except PreprocessException:
            return  # the error is already shown by the preview
        for jump in jumps:
            line = pg.InfiniteLine(
                pos=jump,
                angle=90,
                movable=False,
                pen=pg.mkPen(color=JUMP_COLOR, width=2, style=Qt.DashLine),
                label="Jump",
                labelOpts={
                    "color": JUMP_COLOR,
                    "position": 0.8,
                    "rotateAxis": (-1, 0),
                    "anchors": [(0.5, 1), (0.5, 1)],  # to the right of the line
                },
            )
            self.jump_lines.append(line)
            self._set_marking(line, True)

    def _show_baseline(self):
        x, y = self._baseline_curve_data() if self._input_is_shown() else ([], [])
        self.baseline_curve.setData(x=x, y=y)
        self._set_marking(self.baseline_curve, len(x) > 0)

    def _baseline_curve_data(self):
        params = self.parameters()
        try:
            baselines = self._create(params, sub=InterferogramBaseline.View)(
                self.preview_data
            )
        except PreprocessException:
            return [], []  # the error is already shown by the preview
        x = getx(baselines)
        xsind = np.argsort(x)
        separator = np.full((len(baselines), 1), np.nan)
        y = np.hstack((baselines.X[:, xsind], separator))
        x = np.tile(np.append(x[xsind], np.nan), len(baselines))
        return x, y.ravel()

    def update_preview_markings(self):
        """Called by the widget after the plots were updated."""
        if self.parent_widget.data is None:
            self._set_data(None)
        if not self.parent_widget.curveplot.in_markings(self.low_line):
            self.activated = False  # another editor took over
        self._show_lines()
        self._show_baseline()

    def setParameters(self, params):
        self.low = params.get("low", None)
        self.high = params.get("high", None)
        self.smoothness = params.get("smoothness", DEFAULT_SMOOTHNESS)
        self.jumps = params.get("jumps", "")

    def parameters(self):
        return {
            "low": floatornone(self.low),
            "high": floatornone(self.high),
            "smoothness": float(self.smoothness),
            "jumps": self.jumps,
        }

    @staticmethod
    def _create(params, **kwargs):
        return InterferogramBaseline(
            low=floatornone(params.get("low", None)),
            high=floatornone(params.get("high", None)),
            smoothness=float(params.get("smoothness", DEFAULT_SMOOTHNESS)),
            jumps=parse_jumps(params.get("jumps", "")),
            **kwargs,
        )

    @classmethod
    def createinstance(cls, params):
        return cls._create(params)

    def detect_jumps(self):
        if self.preview_data is None:
            return
        self.Information.no_jumps.clear()
        x = getx(self.preview_data)
        low, high = floatornone(self.low), floatornone(self.high)
        jumps = []
        if low is not None and high is not None:  # None only if there are no values
            jumps = detect_jumps(x, self.preview_data.X, low, high)
        if not jumps:
            self.Information.no_jumps()
            return
        x_range = np.max(x) - np.min(x)
        self.jumps = ", ".join(str(round_virtual_pixels(j, x_range)) for j in jumps)
        self.activateOptions()
        self.edited.emit()

    def _set_data(self, data):
        self.preview_data = data
        self.detect_button.setEnabled(data is not None)
        self.Information.no_jumps.clear()

    def set_preview_data(self, data):
        self._set_data(data)
        if data is None or (self.low is not None and self.high is not None):
            return
        x = getx(data)
        region = estimate_burst_region(x, data.X)
        if region is None:
            return
        low, high = (
            float(round_virtual_pixels(v, np.max(x) - np.min(x))) for v in region
        )
        if self.low is None:
            self.low = low
        if self.high is None:
            self.high = high
        self.edited.emit()


preprocess_interferogram_editors.register(InterferogramBaselineEditor, 100)
