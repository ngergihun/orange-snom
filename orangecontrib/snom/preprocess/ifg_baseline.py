import numpy as np
from scipy.ndimage import median_filter
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu

from Orange.data import Domain
from Orange.preprocess import Preprocess

from orangecontrib.spectroscopy.data import getx
from orangecontrib.spectroscopy.preprocess import SelectColumn
from orangecontrib.spectroscopy.preprocess.utils import (
    CommonDomainOrderUnknowns,
    PreprocessException,
    nan_extend_edges_and_interpolate,
    transform_to_sorted_wavenumbers,
)

# Second differences need at least this many points
MIN_PART_POINTS = 3

# Jump detection, sizes are in points
JUMP_WINDOW = 15  # length of the line fitted on each side of a possible jump
JUMP_GAP = 3  # a jump still has to be there if this many points are skipped
JUMP_MEDIAN = 5  # size of the median filter that removes short dropouts
JUMP_THRESHOLD = 5  # minimal size of a jump relative to the noise


def estimate_burst_region(x, ys):
    """
    Estimate the section around the centerburst that should not influence
    the baseline.

    The centerburst is the largest deviation of the average interferogram from
    its median. The section extends for 1/16 of the x range to each side, or to
    the end of data if there would be too few points left for a baseline.

    Return a tuple (low, high) or None if there is no data to estimate from.
    """
    ys = np.asarray(ys, dtype=float)
    valid = ~np.isnan(ys).all(axis=0) if len(ys) else np.zeros(len(x), dtype=bool)
    if not valid.any():
        return None
    mean = np.nanmean(ys[:, valid], axis=0)
    burst = x[valid][np.argmax(np.abs(mean - np.median(mean)))]
    halfwidth = (np.max(x) - np.min(x)) / 16
    low, high = burst - halfwidth, burst + halfwidth
    if 0 < np.sum(x <= low) < MIN_PART_POINTS:
        low = np.min(x) - halfwidth
    if 0 < np.sum(x >= high) < MIN_PART_POINTS:
        high = np.max(x) + halfwidth
    return low, high


def _step_heights(x, y, gap_left=0, gap_right=0):
    """
    Height of a step before each point: the difference between lines fitted to
    JUMP_WINDOW points on each side, after skipping the given number of points.
    It is zero where there are not enough points.
    """

    def line_at(position, sel):
        center = x[sel].mean()
        dx = x[sel] - center
        return y[sel].mean() + (dx @ y[sel]) / (dx @ dx) * (position - center)

    heights = np.zeros(len(x))
    for i in range(JUMP_WINDOW + gap_left, len(x) - JUMP_WINDOW - gap_right + 1):
        middle = (x[i - 1] + x[i]) / 2
        left = slice(i - gap_left - JUMP_WINDOW, i - gap_left)
        right = slice(i + gap_right, i + gap_right + JUMP_WINDOW)
        heights[i] = line_at(middle, right) - line_at(middle, left)
    return heights


def _step_estimates(x, y):
    """Different estimates of step heights, in rows. Short dropouts and the fringes
    next to the centerburst can look like jumps, but not in all of them."""
    return np.array(
        [
            _step_heights(x, y),
            _step_heights(x, y, gap_left=JUMP_GAP),
            _step_heights(x, y, gap_right=JUMP_GAP),
            _step_heights(x, median_filter(y, JUMP_MEDIAN, mode="nearest")),
        ]
    )


def _find_steps(estimates, min_noise):
    """Return indices of the first points after jumps"""

    def noise(h):
        valid = np.abs(h[h != 0])
        return max(1.4826 * np.median(valid), min_noise) if len(valid) else np.inf

    heights, filtered = estimates[0], estimates[-1]
    same_direction = np.abs(np.sign(estimates).sum(axis=0)) == len(estimates)
    score = same_direction * np.minimum(
        np.abs(estimates[:-1]).min(axis=0) / noise(heights),
        np.abs(filtered) / noise(filtered),
    )

    steps = []
    while score.max() > JUMP_THRESHOLD:
        peak = int(np.argmax(score))
        # the estimate without gaps is the most precise about the position
        start = max(peak - JUMP_GAP, 0)
        steps.append(
            start + int(np.argmax(np.abs(heights[start : peak + JUMP_GAP + 1])))
        )
        score[max(peak - JUMP_WINDOW, 0) : peak + JUMP_WINDOW + 1] = 0
    return steps


def detect_jumps(x, ys, low, high):
    """
    Detect sudden lasting changes of the signal level that are common to
    the interferograms. Short dropouts are ignored.

    Jumps closer than about JUMP_WINDOW points to the centerburst section,
    to the ends of data or to a larger jump can not be detected.

    :param x: positions
    :param ys: interferograms in rows
    :param low, high: limits of the section around the centerburst, which is ignored
    :return: sorted list of positions, in the middle between neighbouring points
    """
    x, ys = np.asarray(x, dtype=float), np.asarray(ys, dtype=float)
    xs, xsind, _, ys = transform_to_sorted_wavenumbers(x, ys)
    x = xs[xsind]
    ys = ys[~np.isnan(ys).all(axis=1)]
    if ys.size == 0:
        return []
    ys, _ = nan_extend_edges_and_interpolate(x, ys)
    ys = ys[np.ptp(ys, axis=1) > 0]
    if ys.size == 0:
        return []

    # Average so that noisy interferograms have smaller influence
    diffs = np.abs(np.diff(ys, axis=1))
    noise = np.median(diffs, axis=1)
    noise = np.where(noise > 0, noise, diffs.mean(axis=1))
    weights = 1 / noise**2
    # np.dot because matmul (@) gives unfounded warnings on macOS
    y = np.dot(weights, ys) / weights.sum()

    low, high = min(low, high), max(low, high)
    parts = [part for part in (x <= low, (x >= high) & (x > low)) if part.any()]
    if not parts:
        return []
    # Estimate jumps separately on each side of the section, but compare them to
    # common noise, because a jump could dominate the estimates on a short side
    estimates = np.hstack([_step_estimates(x[part], y[part]) for part in parts])
    # the limit avoids detecting numerical errors in data without noise
    min_noise = 1e-3 * max(np.ptp(y[part]) for part in parts)
    if min_noise == 0:
        return []
    x = np.hstack([x[part] for part in parts])
    return sorted(
        float((x[i - 1] + x[i]) / 2) for i in _find_steps(estimates, min_noise)
    )


def _baseline_parts(x, low, high, jumps):
    """Split x outside of the (low, high) section into separately smoothed parts.
    Return a list of boolean masks."""
    outside = (x <= low) | (x >= high)
    part = np.searchsorted(np.sort(jumps), x) + (len(jumps) + 1) * (x >= high)
    return [(part == p) & outside for p in np.unique(part[outside])]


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
    parts = _baseline_parts(x, low, high, jumps)
    if not parts:
        raise PreprocessException("No data outside of the centerburst section.")
    for sel in parts:
        if sel.sum() < MIN_PART_POINTS:
            px = x[sel]
            raise PreprocessException(
                f"Too few points for a baseline between {px.min():g} and "
                f"{px.max():g}. Check the centerburst section and jumps."
            )


def interferogram_baseline(x, ys, low, high, jumps=(), smoothness=1e4):
    """
    Smooth baseline of interferograms.

    Each part between the jumps is smoothed separately (Whittaker smoother), so the
    baseline follows a jump instead of rounding it off. The section between low and
    high (centerburst) is left out and bridged with a straight line. If there is no
    data on one side of the section, the baseline there is constant.

    :param x: sorted positions
    :param ys: interferograms in rows, without unknown values
    :param low, high: limits of the section that does not influence the baseline
    :param jumps: positions of sudden changes of the signal level
    :param smoothness: larger values give a stiffer baseline
    """
    baseline = np.empty(ys.shape, dtype=float)
    for sel in _baseline_parts(x, low, high, jumps):
        n = int(sel.sum())
        diff2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
        system = (identity(n) + smoothness * diff2.T @ diff2).tocsc()
        baseline[:, sel] = splu(system).solve(ys[:, sel].T).T

    inside = (x > low) & (x < high)
    if inside.any():
        left = np.flatnonzero(x <= low)
        right = np.flatnonzero(x >= high)
        # with data only on one side both anchors are the same point
        start = left[-1] if len(left) else right[0]
        end = right[0] if len(right) else left[-1]
        t = np.zeros(inside.sum())
        if start != end:
            t = (x[inside] - x[start]) / (x[end] - x[start])
        baseline[:, inside] = (1 - t) * baseline[:, [start]] + t * baseline[:, [end]]
    return baseline


def _values_at(x, ys, position):
    """Linearly interpolated column of ys at the given position"""
    position = np.clip(position, x[0], x[-1])
    r = np.searchsorted(x, position)
    if x[r] == position:
        return ys[:, [r]]
    t = (position - x[r - 1]) / (x[r] - x[r - 1])
    return (1 - t) * ys[:, [r - 1]] + t * ys[:, [r]]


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
        baseline = interferogram_baseline(
            x, ys, self.low, self.high, self.jumps, self.smoothness
        )
        if self.sub == InterferogramBaseline.View:
            return baseline
        # keep the level in the middle of the section (at the centerburst)
        level = _values_at(x, baseline, (self.low + self.high) / 2)
        # ys can be a view of the input table. ys - baseline could overwrite large
        # arrays with some combinations of NumPy and Python 3.14; np.subtract does not
        return np.subtract(ys, baseline) + level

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
