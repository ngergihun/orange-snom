import numpy as np

from Orange.data import Domain, Table
from Orange.preprocess.preprocess import Preprocess
from Orange.widgets.tests.base import WidgetTest
from orangewidget.workflow.discovery import widget_desc_from_module

from orangecontrib.spectroscopy.tests import spectral_preprocess
from orangecontrib.spectroscopy.tests.spectral_preprocess import (
    pack_editor,
    wait_for_preview,
)
from orangecontrib.spectroscopy.widgets.preprocessors.misc import (
    CutEditor,
    SavitzkyGolayFilteringEditor,
)

from orangecontrib.snom.preprocess.ifg_baseline import InterferogramBaseline
from orangecontrib.snom.widgets import owpreprocessinterferograms
from orangecontrib.snom.widgets.owpreprocessinterferograms import (
    OWPreprocessInterferograms,
)
from orangecontrib.snom.widgets.preprocessors.ifg_baseline import (
    InterferogramBaselineEditor,
)
from orangecontrib.snom.widgets.preprocessors.registry import (
    preprocess_interferogram_editors,
)
from orangecontrib.snom.tests.test_ifg_baseline import simulated_ifgs


class TestOWPreprocessInterferograms(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWPreprocessInterferograms)
        self.data = Table("iris")

    def commit_and_get_outputs(self):
        self.widget.commit.now()
        self.wait_until_finished()
        return (
            self.get_output(self.widget.Outputs.preprocessed_data),
            self.get_output(self.widget.Outputs.preprocessor),
        )

    def test_discovery(self):
        desc = widget_desc_from_module(owpreprocessinterferograms)
        self.assertEqual(desc.name, "Preprocess Interferograms")

    def test_load_unload(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        wait_for_preview(self.widget)
        self.assertIsNotNone(self.widget.curveplot.data)
        self.send_signal(self.widget.Inputs.data, None)
        self.assertIsNone(self.widget.curveplot.data)

    def test_no_inputs(self):
        data, preprocessor = self.commit_and_get_outputs()
        self.assertIsNone(data)
        self.assertIsNone(preprocessor)

    def test_no_preprocessors(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        self.send_signal(self.widget.Inputs.reference, self.data[:1])
        data, preprocessor = self.commit_and_get_outputs()
        self.assertEqual(self.data, data)
        self.assertIsNone(preprocessor)

    def test_widget_vs_manual(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        self.widget.add_preprocessor(pack_editor(CutEditor))
        self.widget.add_preprocessor(pack_editor(SavitzkyGolayFilteringEditor))
        data, preprocessor = self.commit_and_get_outputs()
        self.assertIsInstance(preprocessor, Preprocess)
        np.testing.assert_equal(data.X, preprocessor(self.data).X)


class TestPreprocessInterferogramsWarning(spectral_preprocess.TestWarning):
    widget_cls = OWPreprocessInterferograms


class TestInterferogramBaselineEditor(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWPreprocessInterferograms)
        self.data, _, self.baseline = simulated_ifgs()

    def add_editor(self):
        self.widget.add_preprocessor(pack_editor(InterferogramBaselineEditor))
        return self.widget.flow_view.widgets()[-1]

    def add_editor_with_data(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        editor = self.add_editor()
        self.wait_for_params(editor)
        return editor

    def wait_for_params(self, editor):
        # the first preview sets the parameters, which starts another one
        self.process_events(lambda: editor.low is not None)
        wait_for_preview(self.widget)

    def in_plot(self, editor):
        in_markings = self.widget.curveplot.in_markings
        return [
            in_markings(a)
            for a in (editor.low_line, editor.high_line, editor.baseline_curve)
        ]

    def output(self):
        self.widget.commit.now()
        self.wait_until_finished()
        return self.get_output(self.widget.Outputs.preprocessed_data)

    def test_registered(self):
        self.assertIn(
            InterferogramBaselineEditor, preprocess_interferogram_editors.sorted()
        )

    def test_region_from_data(self):
        editor = self.add_editor_with_data()
        self.assertEqual((editor.low, editor.high), (275, 325))
        self.assertEqual(editor.low_line.value(), 275)
        self.assertEqual(editor.high_line.value(), 325)

    def test_clear_to_estimate(self):
        editor = self.add_editor_with_data()
        editor.low = None
        editor.edited.emit()
        self.wait_for_params(editor)
        self.assertEqual((editor.low, editor.high), (275, 325))

    def test_baseline_shown(self):
        editor = self.add_editor_with_data()
        self.assertEqual(self.in_plot(editor), [True] * 3)
        _, y = editor.baseline_curve.getData()
        y = y.reshape(len(self.data), -1)
        np.testing.assert_allclose(y[:, :-1], self.baseline, atol=1e-2)
        self.assertTrue(np.isnan(y[:, -1]).all())

    def test_move_handle(self):
        editor = self.add_editor_with_data()
        before = editor.baseline_curve.getData()[1]
        editor.low_line.line.setValue(290)
        editor.low_line.line.sigPositionChangeFinished.emit(editor.low_line.line)
        wait_for_preview(self.widget)
        self.assertAlmostEqual(float(editor.low), 290, places=1)
        self.assertFalse(
            np.array_equal(before, editor.baseline_curve.getData()[1], equal_nan=True)
        )
        pp = editor.createinstance(editor.parameters())
        self.assertAlmostEqual(pp.low, 290, places=1)
        np.testing.assert_equal(self.output().X, pp(self.data).X)

    def test_only_previewed_shown(self):
        first = self.add_editor_with_data()
        second = self.add_editor()
        self.wait_for_params(second)
        self.assertEqual(self.in_plot(first), [True] * 3)
        self.assertEqual(self.in_plot(second), [False] * 3)
        self.widget.flow_view.set_preview_n(1)
        self.widget.show_preview()
        wait_for_preview(self.widget)
        self.assertEqual(self.in_plot(first), [False] * 3)
        self.assertEqual(self.in_plot(second), [True] * 3)

    def test_remove_data(self):
        editor = self.add_editor_with_data()
        self.send_signal(self.widget.Inputs.data, None)
        self.assertEqual(self.in_plot(editor), [False] * 3)

    def test_close_editor(self):
        self.add_editor_with_data()
        self.widget.flow_view.widgets()[0].parent().closeRequested.emit()
        wait_for_preview(self.widget)
        self.assertEqual(self.widget.curveplot.markings, [])

    def test_invalid_jumps(self):
        editor = self.add_editor_with_data()
        editor.jumps = "a"
        editor.edited.emit()
        wait_for_preview(self.widget)
        self.assertTrue(editor.Error.exception.is_shown())
        self.assertFalse(self.in_plot(editor)[2])
        editor.jumps = "100.5, 200"
        editor.edited.emit()
        wait_for_preview(self.widget)
        self.assertFalse(editor.Error.exception.is_shown())
        self.assertTrue(self.in_plot(editor)[2])
        self.assertEqual(
            editor.createinstance(editor.parameters()).jumps, (100.5, 200.0)
        )

    def test_settings(self):
        action = next(
            a
            for a in self.widget.PREPROCESSORS
            if a.viewclass is InterferogramBaselineEditor
        )
        self.widget.add_preprocessor(action)
        editor = self.widget.flow_view.widgets()[0]
        editor.low, editor.high, editor.jumps = 240, 360, "100.5"
        editor.edited.emit()
        settings = self.widget.settingsHandler.pack_data(self.widget)
        widget = self.create_widget(OWPreprocessInterferograms, settings)
        loaded = widget.flow_view.widgets()[0]
        self.assertEqual(loaded.parameters(), editor.parameters())

    def test_no_rows_or_features(self):
        no_features = self.data.transform(Domain([]))
        for data in (self.data[:0], no_features):
            widget = self.create_widget(OWPreprocessInterferograms)
            self.send_signal(widget.Inputs.data, data, widget=widget)
            widget.add_preprocessor(pack_editor(InterferogramBaselineEditor))
            wait_for_preview(widget)
            widget.commit.now()
            self.wait_until_finished(widget=widget)
            self.assertFalse(widget.Error.applying.is_shown())

    def jump_positions(self, editor):
        in_markings = self.widget.curveplot.in_markings
        return [line.value() for line in editor.jump_lines if in_markings(line)]

    def test_detect_jumps(self):
        self.data, _, _ = simulated_ifgs(jump=1.0)
        editor = self.add_editor_with_data()
        self.assertEqual(self.jump_positions(editor), [])
        editor.detect_button.click()
        self.assertEqual(float(editor.jumps), 100.5)
        self.assertEqual(float(editor.jumps_edit.text()), 100.5)
        self.assertEqual(self.jump_positions(editor), [100.5])
        wait_for_preview(self.widget)
        self.assertEqual(self.jump_positions(editor), [100.5])
        pp = InterferogramBaseline(editor.low, editor.high, jumps=[100.5])
        np.testing.assert_equal(self.output().X, pp(self.data).X)

    def test_detect_no_jumps(self):
        editor = self.add_editor_with_data()
        editor.jumps = "200"
        editor.detect_button.click()
        self.assertTrue(editor.Information.no_jumps.is_shown())
        self.assertEqual(editor.jumps, "200")
        editor.edited.emit()
        wait_for_preview(self.widget)
        self.assertFalse(editor.Information.no_jumps.is_shown())

    def test_detect_only_with_data(self):
        editor = self.add_editor()
        self.assertFalse(editor.detect_button.isEnabled())
        self.send_signal(self.widget.Inputs.data, self.data)
        self.wait_for_params(editor)
        self.assertTrue(editor.detect_button.isEnabled())
        self.send_signal(self.widget.Inputs.data, None)
        self.assertFalse(editor.detect_button.isEnabled())

    def test_typed_jumps_shown(self):
        editor = self.add_editor_with_data()
        for text, expected in [("100.5, 200", [100.5, 200]), ("a", []), ("", [])]:
            editor.jumps = text
            editor.edited.emit()
            wait_for_preview(self.widget)
            self.assertEqual(self.jump_positions(editor), expected)
        editor.jumps = "100.5"
        editor.edited.emit()
        wait_for_preview(self.widget)
        self.widget.flow_view.widgets()[0].parent().closeRequested.emit()
        wait_for_preview(self.widget)
        self.assertEqual(self.widget.curveplot.markings, [])
