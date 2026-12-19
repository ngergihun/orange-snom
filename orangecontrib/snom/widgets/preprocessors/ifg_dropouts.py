import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import Qt
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import QFormLayout, QLabel, QVBoxLayout

from Orange.widgets import gui
from Orange.widgets.utils.itemmodels import PyListModel
from Orange.widgets.widget import Msg

from orangecontrib.spectroscopy.data import getx
from orangecontrib.spectroscopy.widgets.gui import (
    lineEditFloatRange,
    lineEditUpdateWhenFinished,
)

from orangecontrib.snom.preprocess.ifg_dropouts import (
    DEFAULT_THRESHOLD,
    DropoutCorrection,
)
from orangecontrib.snom.widgets.preprocessors.ifg_utils import (
    InterferogramEditor,
    curves_to_single,
    parse_positions,
    position_line,
)
from orangecontrib.snom.widgets.preprocessors.registry import (
    preprocess_interferogram_editors,
)

DEFAULT_LINE_ATTR = "map_y"
MAX_LISTED = 8


class DropoutCorrectionEditor(InterferogramEditor):
    """
    Replacement of scan lines where the signal was lost for some time.
    """

    name = "Dropout Correction"
    qualname = "orangecontrib.snom.interferogram_dropouts"
    needs_whole_data = True

    class Warning(InterferogramEditor.Warning):
        mostly_replaced = Msg("More than half of the image is replaced at {}.")

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent, **kwargs)

        self.line_attr = DEFAULT_LINE_ATTR
        self.threshold = DEFAULT_THRESHOLD
        self.keep = ""

        self.controlArea.setLayout(QVBoxLayout())
        form = QFormLayout()
        self.controlArea.layout().addLayout(form)

        self.line_attr_model = PyListModel([self.line_attr])
        self.line_attr_cb = gui.comboBox(
            None,
            self,
            "line_attr",
            model=self.line_attr_model,
            sendSelectedValue=True,
            callback=self.edited.emit,
        )
        self.line_attr_cb.setToolTip(
            "The coordinate that is constant within a scan line (slow axis)."
        )
        self.threshold_edit = lineEditFloatRange(
            self,
            self,
            "threshold",
            bottom=0.01,
            default=DEFAULT_THRESHOLD,
            callback=self.edited.emit,
        )
        self.threshold_edit.setToolTip(
            "Scan lines are replaced if they deviate from the rest of their image "
            "by more than this fraction of the expected signal."
        )
        self.keep_edit = lineEditUpdateWhenFinished(
            self, self, "keep", callback=self.edited.emit
        )
        self.keep_edit.setPlaceholderText("none")
        self.keep_edit.setToolTip(
            "Comma-separated positions of images that should stay as measured, "
            "for example, if a fringe next to the centerburst was replaced."
        )
        form.addRow("Scan lines", self.line_attr_cb)
        form.addRow("Threshold", self.threshold_edit)
        form.addRow("Do not change at", self.keep_edit)

        self.info = QLabel("", self, wordWrap=True)
        self.controlArea.layout().addWidget(self.info)

        for edit in (self.threshold_edit, self.keep_edit):
            edit.focusIn.connect(self.activateOptions)
        self.focusIn = self.activateOptions

        # replaced parts of all curves in a single item
        self.filled_curve = pg.PlotCurveItem(connect="finite")
        self.filled_curve.setPen(pg.mkPen(color=QColor(Qt.red), width=2.0))
        self.filled_curve.setZValue(10)
        self.position_lines = []

    def activateOptions(self):
        self.parent_widget.curveplot.clear_markings()
        self.show_markings()

    def show_markings(self):
        for line in self.position_lines:
            self.set_marking(line, self.input_is_shown())
        self.set_marking(
            self.filled_curve, self.input_is_shown() and len(self.position_lines) > 0
        )

    def _clear_output(self):
        for line in self.position_lines:
            self.set_marking(line, False)
        self.position_lines = []
        self.filled_curve.setData(x=[], y=[])
        self.info.setText("")
        self.Warning.mostly_replaced.clear()

    def set_preview_data(self, data):
        super().set_preview_data(data)
        self._clear_output()  # the new output will follow, if there are no errors
        if data is not None:
            domain = data.domain
            names = [
                var.name
                for var in domain.metas + domain.class_vars
                if var.is_primitive()
            ]
            if self.line_attr not in names:
                names.append(self.line_attr)
            self._set_line_attrs(names)

    def _set_line_attrs(self, names):
        if list(self.line_attr_model) != names:
            self.line_attr_model[:] = names
        self.line_attr = self.line_attr  # select it in the combo box

    def set_preview_output(self, whole_input, whole_output):
        self._clear_output()
        x = getx(whole_input)
        order = np.argsort(x)
        x = x[order]
        before, after = whole_input.X[:, order], whole_output.X[:, order]
        changed = (before != after) & ~np.isnan(before)
        corrected = np.flatnonzero(changed.any(axis=0))
        if not len(corrected):
            self.info.setText("No dropouts were detected.")
            return

        lines = whole_input.get_column(self.line_attr)
        n_lines = len(np.unique(lines[~np.isnan(lines)]))
        descriptions, mostly_replaced = [], []
        for i in corrected:
            replaced = len(np.unique(lines[changed[:, i]]))
            descriptions.append(f"{x[i]:g} ({replaced} of {n_lines} lines)")
            if replaced > n_lines / 2:
                mostly_replaced.append(f"{x[i]:g}")
        self.info.setText("Replaced at " + self._join(descriptions))
        if mostly_replaced:
            self.Warning.mostly_replaced(self._join(mostly_replaced))

        for i in corrected:
            # label only the first of neighbouring positions
            label = None if i - 1 in corrected else "Dropout"
            self.position_lines.append(position_line(x[i], label=label))

        # include neighbouring points so that the connecting lines are also drawn
        shown = np.isin(whole_input.ids, self.preview_data.ids)
        visible = changed[shown]
        visible[:, 1:] |= changed[shown][:, :-1]
        visible[:, :-1] |= changed[shown][:, 1:]
        cx, cy = curves_to_single(x, np.where(visible, after[shown], np.nan))
        self.filled_curve.setData(x=cx, y=cy)

    @staticmethod
    def _join(texts):
        more = len(texts) - MAX_LISTED
        return ", ".join(texts[:MAX_LISTED]) + (f" and {more} more" if more > 0 else "")

    def setParameters(self, params):
        line_attr = params.get("line_attr", DEFAULT_LINE_ATTR)
        if line_attr not in self.line_attr_model:
            self.line_attr_model.append(line_attr)
        self.line_attr = line_attr
        self.threshold = params.get("threshold", DEFAULT_THRESHOLD)
        self.keep = params.get("keep", "")

    def parameters(self):
        return {
            "line_attr": self.line_attr,
            "threshold": float(self.threshold),
            "keep": self.keep,
        }

    @classmethod
    def createinstance(cls, params):
        return DropoutCorrection(
            line_attr=params.get("line_attr", DEFAULT_LINE_ATTR),
            threshold=float(params.get("threshold", DEFAULT_THRESHOLD)),
            keep=parse_positions(params.get("keep", ""), "Positions"),
        )


preprocess_interferogram_editors.register(DropoutCorrectionEditor, 50)
