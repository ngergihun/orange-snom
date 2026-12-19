import numpy as np

from Orange.data import Domain
from Orange.preprocess import Preprocess

from orangecontrib.spectroscopy.data import getx
from orangecontrib.spectroscopy.preprocess import SelectColumn
from orangecontrib.spectroscopy.preprocess.utils import (
    CommonDomainOrderUnknowns,
    PreprocessException,
)

from pySNOM.interferograms import BaselineCorrection, Tools


def _baseline_correction(low, high, jumps=(), smoothness=1e4):
    # each row of a table is a single run
    return BaselineCorrection(
        averaging=1, burst_region=(low, high), jumps=jumps, smoothness=smoothness
    )


def estimate_burst_region(x, ys):
    """
    Estimate the section around the centerburst that should not influence
    the baseline, see pySNOM.interferograms.Tools.estimate_burst_region.

    Return a tuple (low, high) or None if there is no data to estimate from.
    """
    ys = np.asarray(ys, dtype=float)
    if np.isnan(ys).all():  # also if it is empty
        return None
    return Tools.estimate_burst_region(ys, x)


def detect_jumps(x, ys, low, high):
    """
    Detect sudden lasting changes of the signal level that are common to
    the interferograms, see pySNOM.interferograms.Tools.detect_jumps.

    :param x: positions
    :param ys: interferograms in rows
    :param low, high: limits of the section around the centerburst, which is ignored
    :return: sorted list of positions, in the middle between neighbouring points
    """
    ys = np.asarray(ys, dtype=float)
    if ys.size == 0:
        return []
    return Tools.detect_jumps(ys, x, burst_region=(low, high))


def baseline_region(x, ys, low=None, high=None):
    """Return ordered limits of the section around the centerburst. Those that
    are None are estimated from data."""
    if low is None or high is None:
        estimated = estimate_burst_region(x, ys)
        if estimated is None:
            # without any values there is nothing to leave out
            estimated = (np.min(x), np.min(x)) if len(x) else (0.0, 0.0)
        low = estimated[0] if low is None else low
        high = estimated[1] if high is None else high
    return min(low, high), max(low, high)


def check_baseline_parts(x, low, high, jumps):
    """Raise an exception if there are too few points for a baseline."""
    if len(x) == 0:
        return
    try:
        # it depends only on positions
        _baseline_correction(low, high, jumps).calculate(np.zeros(len(x)), x)
    except ValueError as e:
        raise PreprocessException(str(e)) from e


def interferogram_baseline(x, ys, low, high, jumps=(), smoothness=1e4):
    """
    Smooth baseline of interferograms, see pySNOM.interferograms.BaselineCorrection.

    :param x: positions
    :param ys: interferograms in rows
    :param low, high: limits of the section that does not influence the baseline
    :param jumps: positions of sudden changes of the signal level
    :param smoothness: larger values give a stiffer baseline
    """
    return _baseline_correction(low, high, jumps, smoothness).calculate(ys, x)


class InterferogramBaselineFeature(SelectColumn):
    InheritEq = True


class _InterferogramBaselineCommon(CommonDomainOrderUnknowns):
    def __init__(self, low, high, jumps, smoothness, sub, domain):
        super().__init__(domain)
        self.low = low
        self.high = high
        self.jumps = jumps
        self.smoothness = smoothness
        self.sub = sub

    def transformed(self, ys, x):
        if ys.size == 0:
            return ys
        correction = _baseline_correction(
            self.low, self.high, self.jumps, self.smoothness
        )
        if self.sub == InterferogramBaseline.View:
            return correction.calculate(ys, x)
        return correction.transform(ys, x)

    def _params(self):
        return self.low, self.high, self.jumps, self.smoothness, self.sub

    def __eq__(self, other):
        return super().__eq__(other) and self._params() == other._params()

    def __hash__(self):
        return hash((super().__hash__(), self._params()))


class InterferogramBaseline(Preprocess):
    Subtract, View = 0, 1

    def __init__(self, low=None, high=None, jumps=(), smoothness=1e4, sub=Subtract):
        """
        :param low, high: limits of the section around the centerburst that is left
            out of the baseline estimation; if None, they are estimated from data
        :param jumps: positions of sudden changes of the signal level
        :param smoothness: larger values give a stiffer baseline
        :param sub: Subtract (baseline is subtracted, but the level at
            the centerburst is kept) or View (return the baseline)
        """
        self.low = low
        self.high = high
        self.jumps = tuple(sorted(jumps))
        self.smoothness = smoothness
        self.sub = sub

    def __call__(self, data):
        x = getx(data)
        low, high = baseline_region(x, data.X, self.low, self.high)
        check_baseline_parts(x, low, high, self.jumps)
        common = _InterferogramBaselineCommon(
            low, high, self.jumps, self.smoothness, self.sub, data.domain
        )
        atts = [
            a.copy(compute_value=InterferogramBaselineFeature(i, common))
            for i, a in enumerate(data.domain.attributes)
        ]
        domain = Domain(atts, data.domain.class_vars, data.domain.metas)
        return data.from_table(domain, data)
