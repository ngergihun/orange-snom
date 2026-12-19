import numpy as np
import pyqtgraph as pg
from AnyQt.QtWidgets import QFormLayout, QLabel, QVBoxLayout

from Orange.widgets import gui
from Orange.widgets.utils.itemmodels import PyListModel
from Orange.widgets.widget import Msg

from orangecontrib.spectroscopy.data import getx
from orangecontrib.spectroscopy.widgets.gui import lineEditFloatRange

from orangecontrib.snom.preprocess.ifg_spikes import (
    DEFAULT_THRESHOLD,
    SpikeRemoval,
    channel_harmonics,
)
from orangecontrib.snom.widgets.preprocessors.ifg_utils import InterferogramEditor
from orangecontrib.snom.widgets.preprocessors.registry import (
    preprocess_interferogram_editors,
)

DEFAULT_RUN_ATTR = "run"
DEFAULT_CHANNEL_ATTR = "channel"
DEFAULT_DETECT_IN = "O2"
EACH_HARMONIC = "each harmonic separately"
MAX_LISTED = 8


class SpikeRemovalEditor(InterferogramEditor):
    """
    Replacement of spikes that appear only in single runs.
    """

    name = "Spike Removal"
    qualname = "orangecontrib.snom.interferogram_spikes"
    needs_whole_data = True

    class Warning(InterferogramEditor.Warning):
        missing_phase = Msg("No phase for {}: using only amplitude.")
        missing_amplitude = Msg("No amplitude for {}: using only phase.")
        not_detectable = Msg("No {}: detecting in each harmonic.")
        few_runs = Msg("Fewer than 3 runs are not corrected.")

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent, **kwargs)

        self.run_attr = DEFAULT_RUN_ATTR
        self.channel_attr = DEFAULT_CHANNEL_ATTR
        self.detect_in = DEFAULT_DETECT_IN
        self.threshold = DEFAULT_THRESHOLD

        self.controlArea.setLayout(QVBoxLayout())
        form = QFormLayout()
        self.controlArea.layout().addLayout(form)

        self.models = {
            name: PyListModel([getattr(self, name)])
            for name in ("run_attr", "channel_attr", "detect_in")
        }
        self.run_attr_cb = self._combo("run_attr")
        self.run_attr_cb.setToolTip(
            "The variable with consecutive runs. Rows with the same values of all other "
            "variables, except the channel, are runs of the same interferogram."
        )
        self.channel_attr_cb = self._combo("channel_attr")
        self.channel_attr_cb.setToolTip(
            "The variable with names of channels. Amplitudes and phases, for example O2A "
            "and O2P, are combined. Channels with other names do not change."
        )
        self.detect_in_cb = self._combo("detect_in")
        self.detect_in_cb.setToolTip(
            "Spikes are detected in this harmonic and replaced in all of them."
        )
        self.threshold_edit = lineEditFloatRange(
            self,
            self,
            "threshold",
            bottom=0.0,
            default=DEFAULT_THRESHOLD,
            callback=self.edited.emit,
        )
        self.threshold_edit.setToolTip(
            "Values are replaced if they are this many times further from the median of "
            "all runs than is typical at the same position."
        )
        form.addRow("Runs", self.run_attr_cb)
        form.addRow("Channels", self.channel_attr_cb)
        form.addRow("Detect in", self.detect_in_cb)
        form.addRow("Threshold", self.threshold_edit)

        self.info = QLabel("", self, wordWrap=True)
        self.controlArea.layout().addWidget(self.info)

        self.threshold_edit.focusIn.connect(self.activateOptions)
        self.focusIn = self.activateOptions

        # original values of replaced spikes in the previewed interferograms
        self.spike_points = pg.ScatterPlotItem(
            size=9, pen=pg.mkPen(None), brush=pg.mkBrush(225, 0, 0)
        )
        self.spike_points.setZValue(10)

    def _combo(self, name):
        return gui.comboBox(
            None,
            self,
            name,
            model=self.models[name],
            sendSelectedValue=True,
            callback=self.edited.emit,
        )

    def _set_options(self, name, options):
        """Set options of a combo box, but keep the selected one."""
        selected = getattr(self, name)
        if selected not in options:
            options = options + [selected]
        if list(self.models[name]) != options:
            self.models[name][:] = options
        setattr(self, name, selected)  # select it in the combo box

    def activateOptions(self):
        self.parent_widget.curveplot.clear_markings()
        self.show_markings()

    def show_markings(self):
        has_points = len(self.spike_points.data) > 0
        self.set_marking(self.spike_points, self.input_is_shown() and has_points)

    def _clear_output(self):
        self.set_marking(self.spike_points, False)
        self.spike_points.setData(x=[], y=[])
        self.info.setText("")
        self.Warning.clear()

    def set_preview_data(self, data):
        super().set_preview_data(data)
        self._clear_output()  # the new output will follow, if there are no errors
        if data is not None:
            variables = data.domain.metas + data.domain.class_vars
            self._set_options("run_attr", [v.name for v in variables])
            self._set_options(
                "channel_attr", [v.name for v in variables if not v.is_continuous]
            )

    def set_preview_output(self, whole_input, whole_output):
        self._clear_output()
        harmonics = channel_harmonics(whole_input, self.channel_attr)
        self._set_options("detect_in", [EACH_HARMONIC] + harmonics)
        self._show_problems(whole_input)

        x = getx(whole_input)
        before, after = whole_input.X, whole_output.X
        changed = (before != after) & ~np.isnan(before)
        if not changed.any():
            self.info.setText("No spikes were detected.")
            return
        positions = [f"{p:g}" for p in np.sort(x[changed.any(axis=0)])]
        more = len(positions) - MAX_LISTED
        self.info.setText(
            f"Replaced in {np.sum(changed.any(axis=1))} of {len(before)} rows, at "
            + ", ".join(positions[:MAX_LISTED])
            + (f" and {more} more" if more > 0 else "")
        )
        shown = np.isin(whole_input.ids, self.preview_data.ids)
        rows, columns = np.nonzero(changed & shown[:, None])
        self.spike_points.setData(x=x[columns], y=before[rows, columns])

    def _show_problems(self, data):
        problems = self.createinstance(self.parameters()).problems(data)
        if problems.missing_phase:
            self.Warning.missing_phase(", ".join(problems.missing_phase))
        if problems.missing_amplitude:
            self.Warning.missing_amplitude(", ".join(problems.missing_amplitude))
        if problems.not_detectable:
            self.Warning.not_detectable(self.detect_in)
        self.Warning.few_runs(shown=problems.few_runs)

    def setParameters(self, params):
        for name, default in (
            ("run_attr", DEFAULT_RUN_ATTR),
            ("channel_attr", DEFAULT_CHANNEL_ATTR),
            ("detect_in", DEFAULT_DETECT_IN),
        ):
            value = params.get(name, default) or EACH_HARMONIC
            if value not in self.models[name]:
                self.models[name].append(value)
            setattr(self, name, value)
        self.threshold = params.get("threshold", DEFAULT_THRESHOLD)

    def parameters(self):
        return {
            "run_attr": self.run_attr,
            "channel_attr": self.channel_attr,
            # None for each harmonic separately
            "detect_in": None if self.detect_in == EACH_HARMONIC else self.detect_in,
            "threshold": float(self.threshold),
        }

    @classmethod
    def createinstance(cls, params):
        return SpikeRemoval(
            threshold=float(params.get("threshold", DEFAULT_THRESHOLD)),
            detect_in=params.get("detect_in", DEFAULT_DETECT_IN),
            run_attr=params.get("run_attr", DEFAULT_RUN_ATTR),
            channel_attr=params.get("channel_attr", DEFAULT_CHANNEL_ATTR),
        )


preprocess_interferogram_editors.register(SpikeRemovalEditor, 25)
