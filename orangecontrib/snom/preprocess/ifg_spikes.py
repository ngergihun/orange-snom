import re
from typing import NamedTuple

import numpy as np

from Orange.preprocess import Preprocess

from orangecontrib.spectroscopy.preprocess.utils import PreprocessException

from pySNOM.interferograms import SpikeCorrection

DEFAULT_THRESHOLD = 15.0
MIN_RUNS = 3  # needed by SpikeCorrection


class SpikeProblems(NamedTuple):
    """Problems that do not prevent the correction, but make it less reliable."""

    missing_phase: list  # names of amplitude channels
    missing_amplitude: list  # names of phase channels
    not_detectable: bool  # detect_in is missing for some interferograms
    few_runs: bool  # some interferograms do not have enough runs


def _split_channel(name):
    """Split the name of an amplitude or phase channel, for example, O2A to O2 and A.
    Return None for other channels."""
    match = re.fullmatch(r"(.*\d)([AP])", name)
    return match.groups() if match else None


def channel_harmonics(data, channel_attr):
    """Return sorted names of amplitude and phase channels, without A or P."""
    channels = (_split_channel(c) for c in np.unique(_strings(data, channel_attr)))
    return sorted({channel[0] for channel in channels if channel is not None})


def _variables(data):
    return {v.name: v for v in data.domain.class_vars + data.domain.metas}


def _strings(data, name):
    """Return values of the variable as text."""
    var = _variables(data)[name]
    return np.array([var.str_val(v) for v in data.get_column(var)], dtype=str)


def _parts(channels):
    """Return pairs of amplitudes and phases to be processed together. If there is no
    match, one of them is None."""
    amplitude, phase = channels.get("A"), channels.get("P")
    if amplitude and phase and amplitude.keys() == phase.keys():
        return [(amplitude, phase)]
    parts = [(amplitude, None), (None, phase)]
    return [part for part in parts if part != (None, None)]


def _signal(ys, amplitude, phase):
    """Return an array with runs in rows, which is complex if phases are known."""
    if phase is None:
        return ys[list(amplitude.values())]
    phases = np.exp(1j * ys[list(phase.values())])
    return phases if amplitude is None else ys[list(amplitude.values())] * phases


class SpikeRemoval(Preprocess):
    """
    Replace spikes in single runs with the median of all runs, see
    pySNOM.interferograms.SpikeCorrection.

    Each row of the data is a run of a single channel. Rows are grouped with meta (or
    class) variables: one defines the run and one the channel. Rows with the same values
    of all others belong to the same interferogram.

    Amplitude and phase channels (for example O2A and O2P) are combined into a complex
    signal. If one is missing, only the other is used. Other channels do not change.
    """

    def __init__(
        self,
        threshold=DEFAULT_THRESHOLD,
        detect_in="O2",
        run_attr="run",
        channel_attr="channel",
    ):
        """
        :param threshold: minimal score of a spike, see SpikeCorrection.score
        :param detect_in: harmonic where spikes are detected. They are replaced in all
            harmonics. If it is None or missing, spikes are detected (and replaced) in
            each harmonic separately
        :param run_attr: name of the variable with the run
        :param channel_attr: name of the variable with the channel name
        """
        self.threshold = threshold
        self.detect_in = detect_in
        self.run_attr = run_attr
        self.channel_attr = channel_attr

    def groups(self, data):
        """
        Group rows of amplitude and phase channels.

        :return: a list with a dictionary for each interferogram. It contains
            {harmonic: {"A" or "P": {run: row index}}}, with sorted runs
        """
        variables = _variables(data)
        for name, label in ((self.run_attr, "Runs"), (self.channel_attr, "Channels")):
            if name not in variables:
                raise PreprocessException(
                    f"{label} are not defined: there is no '{name}'."
                )
        if self.run_attr == self.channel_attr:
            raise PreprocessException("Runs and channels need different variables.")

        def codes(name):
            # numbers so that they are sorted correctly
            column = data.get_column(name)
            if not variables[name].is_primitive():
                column = column.astype(str)
            return np.unique(column, return_inverse=True)[1].tolist()

        others = [
            codes(name)
            for name in variables
            if name not in (self.run_attr, self.channel_attr)
        ]
        interferograms = zip(*others) if others else [()] * len(data)
        runs = codes(self.run_attr)
        channels = _strings(data, self.channel_attr)

        groups = {}
        for row, (key, run, name) in enumerate(zip(interferograms, runs, channels)):
            channel = _split_channel(name)
            if channel is None:
                continue
            harmonic, kind = channel
            rows = groups.setdefault(key, {}).setdefault(harmonic, {})
            rows = rows.setdefault(kind, {})
            if run in rows:
                raise PreprocessException(
                    f"Interferograms can not be grouped: some have the same "
                    f"'{self.run_attr}', '{self.channel_attr}' and also the same values "
                    "of all other variables."
                )
            rows[run] = row
        if not groups and len(data):
            raise PreprocessException(
                f"There are no amplitudes or phases, for example O2A or O2P, in "
                f"'{self.channel_attr}'."
            )
        return [
            {
                harmonic: {
                    kind: dict(sorted(rows.items())) for kind, rows in channels.items()
                }
                for harmonic, channels in harmonics.items()
            }
            for harmonics in groups.values()
        ]

    def problems(self, data):
        """Return SpikeProblems of the given data."""
        missing_phase, missing_amplitude = set(), set()
        not_detectable = few_runs = False
        for harmonics in self.groups(data):
            if self.detect_in is not None and self.detect_in not in harmonics:
                not_detectable = True
            for harmonic, channels in harmonics.items():
                for amplitude, phase in _parts(channels):
                    if phase is None:
                        missing_phase.add(harmonic + "A")
                    if amplitude is None:
                        missing_amplitude.add(harmonic + "P")
                    few_runs |= len(amplitude or phase) < MIN_RUNS
        return SpikeProblems(
            sorted(missing_phase), sorted(missing_amplitude), not_detectable, few_runs
        )

    def _detect(self, correction, ys, channels):
        """Return masks of spikes for each run."""
        masks = {}
        for amplitude, phase in _parts(channels):
            runs = amplitude or phase
            if len(runs) < MIN_RUNS:
                continue
            spikes = correction.detect(_signal(ys, amplitude, phase))
            for run, mask in zip(runs, spikes):
                masks[run] = masks[run] | mask if run in masks else mask
        return masks

    @staticmethod
    def _replace(correction, ys, channels, masks, out):
        """Write corrected values of a single harmonic to out."""
        for amplitude, phase in _parts(channels):
            runs = amplitude or phase
            if len(runs) < MIN_RUNS:
                continue
            no_spikes = np.zeros(ys.shape[1], dtype=bool)
            spikes = np.array([masks.get(run, no_spikes) for run in runs])
            if not spikes.any():
                continue
            corrected = correction.transform(_signal(ys, amplitude, phase), spikes)
            run, position = np.nonzero(spikes)
            values = corrected[run, position]
            # Change only spikes, because the original amplitudes can be negative (O0A).
            # There, replacements should also be negative
            if amplitude is not None and phase is not None:
                originals = ys[list(amplitude.values())][:, position]
                sign = np.where(np.nanmedian(originals, axis=0) < 0, -1, 1)
                new = {"A": sign * np.abs(values), "P": np.angle(sign * values)}
            else:
                new = {"A": values, "P": np.angle(values)}
            for rows, kind in ((amplitude, "A"), (phase, "P")):
                if rows is None:
                    continue
                rows = np.array(list(rows.values()))[run]
                known = ~np.isnan(ys[rows, position])
                out[rows[known], position[known]] = new[kind][known]

    def __call__(self, data):
        groups = self.groups(data)
        # values depend on other rows so they can not be described with compute_value
        newdata = data.copy()
        if data.X.size == 0:
            return newdata
        if not any(
            len(rows) >= MIN_RUNS
            for harmonics in groups
            for channels in harmonics.values()
            for rows in channels.values()
        ):
            raise PreprocessException(
                f"At least {MIN_RUNS} runs of the same interferogram are needed."
            )

        correction = SpikeCorrection(threshold=self.threshold)
        ys = data.X
        with newdata.unlocked(newdata.X):
            for harmonics in groups:
                common = None
                if self.detect_in in harmonics:
                    common = self._detect(correction, ys, harmonics[self.detect_in])
                for channels in harmonics.values():
                    masks = common
                    if masks is None:
                        masks = self._detect(correction, ys, channels)
                    self._replace(correction, ys, channels, masks, newdata.X)
        return newdata
