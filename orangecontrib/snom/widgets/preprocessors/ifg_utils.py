import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import Qt

from orangecontrib.spectroscopy.preprocess.utils import PreprocessException
from orangecontrib.spectroscopy.widgets.preprocessors.utils import BaseEditorOrange

POSITION_COLOR = (0, 90, 200)


def parse_positions(text, name="Positions"):
    """Parse numbers separated by commas or spaces."""
    try:
        positions = [float(a) for a in text.replace(",", " ").split()]
    except ValueError:
        positions = [np.nan]
    if not np.all(np.isfinite(positions)):
        raise PreprocessException(f"{name} should be numbers separated by commas.")
    return positions


def position_line(position, label=None):
    """A vertical line that only shows a position (it can not be moved)."""
    return pg.InfiniteLine(
        pos=position,
        angle=90,
        movable=False,
        pen=pg.mkPen(color=POSITION_COLOR, width=2, style=Qt.DashLine),
        label=label,
        labelOpts={
            "color": POSITION_COLOR,
            "position": 0.8,
            "rotateAxis": (-1, 0),
            "anchors": [(0.5, 1), (0.5, 1)],  # to the right of the line
        },
    )


def curves_to_single(x, ys):
    """Join curves (in rows) with the same x so that they can be drawn as a single
    item. They are separated with NaN."""
    xsind = np.argsort(x)
    separator = np.full((len(ys), 1), np.nan)
    y = np.hstack((ys[:, xsind], separator))
    return np.tile(np.append(x[xsind], np.nan), len(ys)), y.ravel()


class InterferogramEditor(BaseEditorOrange):
    """
    Base for editors that also draw on the preview plots.
    """

    # Set to True if the preprocessor needs all interferograms of a map. Then,
    # the preview is computed on the whole data and set_preview_output is called.
    needs_whole_data = False

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.preview_data = None

    def set_preview_data(self, data):
        self.preview_data = data

    def set_preview_output(self, whole_input, whole_output):
        """Handle results on the whole data, only called if needs_whole_data is set"""

    def update_preview_markings(self):
        """Called by the widget after the plots were updated."""
        if self.parent_widget.data is None:
            self.set_preview_data(None)
        self.show_markings()

    def show_markings(self):
        """Add to or remove markings from the upper plot."""
        raise NotImplementedError

    def set_marking(self, item, visible):
        curveplot = self.parent_widget.curveplot
        if visible and not curveplot.in_markings(item):
            curveplot.add_marking(item)
        elif not visible and curveplot.in_markings(item):
            curveplot.remove_marking(item)

    def input_is_shown(self):
        """The upper plot shows the data that is the input to this preprocessor."""
        return (
            self.preview_data is not None
            and self.parent_widget.curveplot.data is self.preview_data
        )
