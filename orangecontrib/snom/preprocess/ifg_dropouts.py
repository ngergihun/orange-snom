import numpy as np

from Orange.preprocess import Preprocess

from orangecontrib.spectroscopy.data import getx
from orangecontrib.spectroscopy.preprocess.utils import (
    PreprocessException,
    nan_extend_edges_and_interpolate,
    transform_to_sorted_wavenumbers,
)
from orangecontrib.spectroscopy.utils import index_values, values_to_linspace

from orangecontrib.snom.preprocess.ifg_baseline import (
    baseline_region,
    check_baseline_parts,
    detect_jumps,
    interferogram_baseline,
)

DEFAULT_THRESHOLD = 0.25
# Threshold for images just before and after a dropout
EDGE_THRESHOLD = 0.1

# In this module, interferograms (pixels) are in rows of arrays and the images
# measured at the same position are in columns. To avoid confusion with array rows,
# rows of the images are called lines.


def _fit_oscillation(residual, good, n_iter=15):
    """
    Model the oscillation as one value per pixel (a map) times one amplitude per
    image, with least squares and using only the good points. The amplitude of
    an image therefore comes from its own good lines.
    """
    weight = good.astype(float)
    weighted = residual * weight
    pixel_map = np.ones(len(residual))
    # np.dot because matmul (@) gives unfounded warnings on macOS
    for _ in range(n_iter):
        norm = np.dot(np.square(pixel_map), weight)
        amplitude = np.dot(pixel_map, weighted) / np.maximum(norm, 1e-12)
        norm = np.dot(weight, np.square(amplitude))
        pixel_map = np.dot(weighted, amplitude) / np.maximum(norm, 1e-12)
    return np.outer(pixel_map, amplitude)


def _line_medians(values, lines):
    return np.array(
        [np.median(values[lines == i], axis=0) for i in range(lines.max() + 1)]
    )


def _find_dropouts(residual, baseline, lines, threshold):
    """
    Find lines which do not follow the oscillation of the rest of their image.

    Lines deviating more than the threshold are dropouts. It is a fraction of
    the expected signal (baseline + size of the oscillation), so strong fringes are
    tolerated. One more line on each side is included, as the scan can stop
    in the middle of a line.

    Return a mask with lines in rows and images in columns.
    """
    level = _line_medians(baseline, lines)
    bad = np.zeros(level.shape, dtype=bool)
    for _ in range(3):  # repeat, as the dropouts disturb the first fit
        fit = _fit_oscillation(residual, np.logical_not(bad)[lines])
        misfit = np.subtract(residual, fit)
        misfit -= np.median(misfit, axis=0)
        expected = level + np.abs(_line_medians(fit, lines))
        # multiply instead of dividing by expected, which could be zero
        deviation = np.abs(_line_medians(misfit, lines))
        bad = (deviation > threshold * expected) & (expected > 0)

    hit = bad.any(axis=0)
    beside = np.zeros_like(hit)
    beside[1:] |= hit[:-1]
    beside[:-1] |= hit[1:]
    bad |= beside & (deviation > EDGE_THRESHOLD * expected) & (expected > 0)

    grown = bad.copy()
    grown[1:] |= bad[:-1]
    grown[:-1] |= bad[1:]
    return grown


def fill_dropouts(x, ys, lines, low, high, jumps=(), threshold=0.25, keep=(), n_pass=3):
    """
    Replace dropouts with the values predicted from the good lines of the same image.

    :param x: sorted positions
    :param ys: interferograms in rows, without unknown values
    :param lines: indices of image lines for each interferogram (from 0, all used)
    :param low, high, jumps: baseline parameters, see interferogram_baseline
    :param threshold: minimal deviation, a fraction of the expected signal
    :param keep: positions of images that should not be changed
    :return: filled interferograms and a mask of replaced values
    """
    kept = [int(np.argmin(np.abs(x - position))) for position in keep]
    filled = ys
    for _ in range(n_pass):  # repeat, as the dropouts also pull on the baseline
        baseline = interferogram_baseline(x, filled, low, high, jumps)
        residual = np.subtract(ys, baseline)
        bad_lines = _find_dropouts(residual, baseline, lines, threshold)
        bad_lines[:, kept] = False
        bad = bad_lines[lines]
        if not bad.any():
            return ys, bad
        prediction = baseline + _fit_oscillation(residual, np.logical_not(bad))
        filled = np.where(bad, prediction, ys)
    return filled, bad


class DropoutCorrection(Preprocess):
    """
    Replace parts of images where the signal was lost for some time.

    It compares lines of images measured at the same position, so it needs
    all interferograms of a map. It is intended for amplitudes: deviations are
    relative to the signal level, which has to be positive.
    """

    def __init__(
        self,
        line_attr="map_y",
        threshold=DEFAULT_THRESHOLD,
        keep=(),
        low=None,
        high=None,
        jumps=None,
    ):
        """
        :param line_attr: name of the variable which is constant within a scan line
        :param threshold: minimal deviation, a fraction of the expected signal
        :param keep: positions of images that should not be changed
        :param low, high: limits of the section around the centerburst that is left
            out of the baseline estimation; if None, they are estimated from data
        :param jumps: positions of sudden changes of the signal level; if None,
            they are detected
        """
        self.line_attr = line_attr
        self.threshold = threshold
        self.keep = tuple(keep)
        self.low = low
        self.high = high
        self.jumps = jumps

    def _line_coordinates(self, data):
        try:
            var = data.domain[self.line_attr]
        except KeyError:
            var = None
        if var is None or not var.is_primitive():
            raise PreprocessException(
                f"Scan lines are not defined: there is no numeric '{self.line_attr}'."
            )
        return data.get_column(var).astype(float)

    def __call__(self, data):
        coordinates = self._line_coordinates(data)
        # values depend on other rows so they can not be described with compute_value
        newdata = data.copy()
        valid = ~np.isnan(coordinates) & ~np.isnan(data.X).all(axis=1)
        if not valid.any():
            return newdata

        coordinates = coordinates[valid]
        lines = index_values(coordinates, values_to_linspace(coordinates))
        _, lines = np.unique(lines, return_inverse=True)  # skip missing lines

        xs, xsind, _, ys = transform_to_sorted_wavenumbers(getx(data), data.X[valid])
        x = xs[xsind]
        ys, nans = nan_extend_edges_and_interpolate(x, ys)

        low, high = baseline_region(x, ys, self.low, self.high)
        jumps = self.jumps
        if jumps is None:
            jumps = detect_jumps(x, ys, low, high)
        check_baseline_parts(x, low, high, jumps)

        filled, bad = fill_dropouts(
            x,
            ys,
            lines,
            low,
            high,
            jumps=jumps,
            threshold=self.threshold,
            keep=self.keep,
        )
        if nans is not None:
            bad = bad & ~nans

        rows, cols = np.nonzero(bad)
        with newdata.unlocked(newdata.X):
            newdata.X[np.flatnonzero(valid)[rows], xsind[cols]] = filled[rows, cols]
        return newdata
