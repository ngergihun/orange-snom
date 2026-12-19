import Orange.data
from Orange.widgets import settings

# Import the module, not OWPreprocess: Orange's widget discovery registers the
# first widget class it finds in this module's namespace
from orangecontrib.spectroscopy.widgets import owpreprocess

from orangecontrib.snom.widgets.preprocessors.registry import (
    preprocess_interferogram_editors,
)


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
        self.preview_runner.preview_updated.connect(self.update_preview_markings)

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
