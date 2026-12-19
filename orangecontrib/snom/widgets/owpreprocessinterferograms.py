import random
from typing import NamedTuple

import Orange.data
from Orange.widgets import settings

# Import the module, not OWPreprocess: Orange's widget discovery registers the
# first widget class it finds in this module's namespace
from orangecontrib.spectroscopy.widgets import owpreprocess

from orangecontrib.snom.widgets.preprocessors.registry import (
    preprocess_interferogram_editors,
)


class WholeDataResult(NamedTuple):
    position: int
    input: Orange.data.Table
    output: Orange.data.Table


class InterferogramPreviewRunner(owpreprocess.PreviewRunner):
    """
    Preview runner that supports preprocessors which need all interferograms of a map:
    if there are any, the preview sample is taken after them.
    """

    def on_partial_result(self, result):
        if isinstance(result, WholeDataResult):
            widgets = self.master.flow_view.widgets()
            if result.position < len(widgets):
                widgets[result.position].set_preview_output(result.input, result.output)
        else:
            super().on_partial_result(result)

    def show_preview(self, show_info_anyway=False):
        master = self.master
        if master.data is None:
            super().show_preview(show_info_anyway=show_info_anyway)
            return
        self.preview_pos = master.flow_view.preview_n()
        self.last_partial = None
        self.show_info_anyway = show_info_anyway
        self.preview_data = None
        self.after_data = None
        pp_def = [
            master.preprocessormodel.item(i)
            for i in range(master.preprocessormodel.rowCount())
        ]
        self.start(
            self.run_preview,
            master.data,
            master.sample_indices(master.data),
            master.reference_data,
            pp_def,
            master.process_reference,
        )

    @staticmethod
    def run_preview(data, sample_indices, reference, pp_def, process_reference, state):
        def check_interruption():
            if state.is_interruption_requested():
                raise owpreprocess.InterruptException

        def needs_whole_data(item):
            editor = item.data(owpreprocess.DescriptionRole).viewclass
            return getattr(editor, "needs_whole_data", False)

        # process the whole data only as far as necessary
        n = len(pp_def)
        n_whole = max(
            (i + 1 for i in range(n) if needs_whole_data(pp_def[i])), default=0
        )

        whole = data
        sample = orig_sample = data[sample_indices]
        for i in range(n):
            check_interruption()
            state.set_partial_result((i, sample, reference))
            pp = owpreprocess.create_preprocessor(pp_def[i], reference)
            if i < n_whole:
                output = pp(whole)
                check_interruption()
                if needs_whole_data(pp_def[i]):
                    state.set_partial_result(WholeDataResult(i, whole, output))
                whole = output
                sample = whole[sample_indices]
            else:
                sample = pp(sample)
            check_interruption()
            if process_reference and reference is not None and i != n - 1:
                reference = pp(reference)
        check_interruption()
        state.set_partial_result((n, sample, None))
        return orig_sample, sample


# OWPreprocess is not subclassed directly because its replaces and settings
# migrations only concern old Preprocess Spectra workflows
class OWPreprocessInterferograms(owpreprocess.SpectralPreprocessReference):
    name = "Preprocess Interferograms"
    id = "orangecontrib.snom.widgets.preprocessinterferograms"
    description = "Construct an interferogram preprocessing pipeline."
    icon = "icons/preprocessinterferograms.svg"
    priority = 1020

    settings_version = 1

    BUTTON_ADD_LABEL = "Add preprocessor..."
    editor_registry = preprocess_interferogram_editors

    _max_preview_spectra = 100
    preview_curves = settings.Setting(25)

    create_outputs = owpreprocess.OWPreprocess.create_outputs
    run_task = staticmethod(owpreprocess.OWPreprocess.run_task)

    def __init__(self):
        super().__init__()
        self.preview_runner = InterferogramPreviewRunner(self)
        self.preview_runner.preview_updated.connect(self.update_preview_markings)

    def sample_indices(self, data):
        if len(data) > self.preview_curves:
            return random.Random(0).sample(range(len(data)), self.preview_curves)
        return list(range(len(data)))

    def show_preview(self, show_info_anyway=False):
        super().show_preview(show_info_anyway=show_info_anyway)
        if self.data is None:
            # plots were cleared without running the preview
            self.update_preview_markings()

    def update_preview_markings(self):
        """Let editors draw on the updated plots, for example, baselines"""
        for editor in self.flow_view.widgets():
            if hasattr(editor, "update_preview_markings"):
                editor.update_preview_markings()


if __name__ == "__main__":  # pragma: no cover
    from Orange.widgets.utils.widgetpreview import WidgetPreview

    WidgetPreview(OWPreprocessInterferograms).run(Orange.data.Table("iris"))
