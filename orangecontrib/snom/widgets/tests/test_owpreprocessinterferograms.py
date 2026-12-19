import numpy as np

from Orange.data import Domain, Table
from Orange.preprocess.preprocess import Preprocess
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.tests.utils import simulate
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
from orangecontrib.snom.widgets.preprocessors.ifg_dropouts import (
    DropoutCorrectionEditor,
)
from orangecontrib.snom.widgets.preprocessors.ifg_spikes import (
    EACH_HARMONIC,
    SpikeRemovalEditor,
)
from orangecontrib.snom.widgets.preprocessors.registry import (
    preprocess_interferogram_editors,
)
from orangecontrib.snom.preprocess.ifg_dropouts import DropoutCorrection
from orangecontrib.snom.preprocess.ifg_spikes import SpikeRemoval
from orangecontrib.snom.tests.test_ifg_baseline import simulated_ifgs
from orangecontrib.snom.tests.test_ifg_dropouts import add_dropout, simulated_map
from orangecontrib.snom.tests.test_ifg_spikes import simulated_spikes, without_channels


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


class TestDropoutCorrectionEditor(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWPreprocessInterferograms)
        self.data = add_dropout(simulated_map(), 150, [4, 5, 6])

    def add_editor(self, editor=DropoutCorrectionEditor):
        self.widget.add_preprocessor(pack_editor(editor))
        wait_for_preview(self.widget)
        return self.widget.flow_view.widgets()[-1]

    def edit(self, editor, **kwargs):
        for name, value in kwargs.items():
            setattr(editor, name, value)
        editor.edited.emit()
        wait_for_preview(self.widget)

    def shown_positions(self, editor):
        in_markings = self.widget.curveplot.in_markings
        return [line.value() for line in editor.position_lines if in_markings(line)]

    def test_registered(self):
        self.assertIn(
            DropoutCorrectionEditor, preprocess_interferogram_editors.sorted()
        )

    def test_preview_uses_whole_data(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        self.widget.preview_curves = 5  # fewer than scan lines
        editor = self.add_editor()
        self.assertEqual(self.shown_positions(editor), [150])
        self.assertIn("150 (5 of 12 lines)", editor.info.text())
        before = self.widget.curveplot.data
        after = self.widget.curveplot_after.data
        self.assertEqual(len(before), 5)
        np.testing.assert_equal(before.ids, after.ids)
        expected = DropoutCorrection()(self.data)
        rows = [list(self.data.ids).index(i) for i in after.ids]
        np.testing.assert_equal(after.X, expected.X[rows])

    def test_output(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        self.add_editor()
        self.widget.commit.now()
        self.wait_until_finished()
        out = self.get_output(self.widget.Outputs.preprocessed_data)
        np.testing.assert_equal(out.X, DropoutCorrection()(self.data).X)

    def test_replaced_values_shown(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        self.widget.preview_curves = 100
        editor = self.add_editor()
        self.assertTrue(self.widget.curveplot.in_markings(editor.filled_curve))
        x, _ = editor.filled_curve.getData()
        _, y = editor.filled_curve.getData()
        self.assertEqual(set(x[~np.isnan(y)]), {149, 150, 151})

    def test_followed_by_baseline(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        editor = self.add_editor()
        self.widget.add_preprocessor(pack_editor(InterferogramBaselineEditor))
        baseline = self.widget.flow_view.widgets()[-1]
        self.process_events(lambda: baseline.low is not None)
        wait_for_preview(self.widget)
        self.assertEqual(self.shown_positions(editor), [150])
        self.assertEqual(len(baseline.preview_data), 25)
        self.widget.flow_view.set_preview_n(1)
        self.widget.show_preview()
        wait_for_preview(self.widget)
        self.assertEqual(self.shown_positions(editor), [])
        self.assertIs(self.widget.curveplot.data, baseline.preview_data)
        self.assertTrue(self.widget.curveplot.in_markings(baseline.baseline_curve))

    def test_keep(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        editor = self.add_editor()
        self.edit(editor, keep="150")
        self.assertEqual(self.shown_positions(editor), [])
        self.assertFalse(self.widget.curveplot.in_markings(editor.filled_curve))
        self.assertEqual(editor.info.text(), "No dropouts were detected.")
        self.edit(editor, keep="a")
        self.assertTrue(editor.Error.exception.is_shown())
        self.assertEqual(editor.info.text(), "")

    def test_line_attr(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        editor = self.add_editor()
        self.assertEqual(list(editor.line_attr_model), ["map_x", "map_y"])
        self.assertEqual(editor.line_attr_cb.currentText(), "map_y")
        simulate.combobox_activate_item(editor.line_attr_cb, "map_x")
        wait_for_preview(self.widget)
        self.assertEqual(editor.parameters()["line_attr"], "map_x")
        self.assertEqual(self.shown_positions(editor), [])

    def test_no_coordinates(self):
        self.send_signal(self.widget.Inputs.data, Table("iris"))
        editor = self.add_editor()
        self.assertTrue(editor.Error.exception.is_shown())
        self.assertEqual(editor.line_attr_cb.currentText(), "map_y")

    def test_mostly_replaced(self):
        self.send_signal(
            self.widget.Inputs.data, add_dropout(self.data, 200, [0, 1, 2, 3, 4])
        )
        editor = self.add_editor()
        self.assertFalse(editor.Warning.mostly_replaced.is_shown())
        data = add_dropout(simulated_map(), 200, [0, 1, 2, 9, 10])
        self.send_signal(self.widget.Inputs.data, data)
        wait_for_preview(self.widget)
        self.assertTrue(editor.Warning.mostly_replaced.is_shown())

    def test_remove_data(self):
        self.send_signal(self.widget.Inputs.data, self.data)
        editor = self.add_editor()
        self.send_signal(self.widget.Inputs.data, None)
        self.assertEqual(self.widget.curveplot.markings, [])
        self.assertEqual(editor.info.text(), "")

    def test_settings(self):
        action = next(
            a
            for a in self.widget.PREPROCESSORS
            if a.viewclass is DropoutCorrectionEditor
        )
        self.widget.add_preprocessor(action)
        editor = self.widget.flow_view.widgets()[0]
        editor._set_line_attrs(["map_x", "map_y"])
        editor.line_attr, editor.threshold, editor.keep = "map_x", 0.4, "150"
        editor.edited.emit()
        settings = self.widget.settingsHandler.pack_data(self.widget)
        widget = self.create_widget(OWPreprocessInterferograms, settings)
        loaded = widget.flow_view.widgets()[0]
        self.assertEqual(loaded.parameters(), editor.parameters())
        self.assertEqual(loaded.line_attr_cb.currentText(), "map_x")


class TestSpikeRemovalEditor(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWPreprocessInterferograms)
        self.data = simulated_spikes()

    def add_editor(self):
        action = next(
            a for a in self.widget.PREPROCESSORS if a.viewclass is SpikeRemovalEditor
        )
        self.widget.add_preprocessor(action)
        return self.widget.flow_view.widgets()[-1]

    def send(self, data):
        self.send_signal(self.widget.Inputs.data, data)
        wait_for_preview(self.widget)

    def warnings(self, editor):
        names = ("missing_phase", "missing_amplitude", "not_detectable", "few_runs")
        return [n for n in names if getattr(editor.Warning, n).is_shown()]

    def check_output(self, pp, data=None):
        self.widget.commit.now()
        self.wait_until_finished()
        out = self.get_output(self.widget.Outputs.preprocessed_data)
        np.testing.assert_array_equal(out.X, pp(self.data if data is None else data).X)

    def test_registered(self):
        self.assertIn(SpikeRemovalEditor, preprocess_interferogram_editors.sorted())

    def test_output(self):
        editor = self.add_editor()
        self.send(self.data)
        self.assertEqual(editor.info.text(), "Replaced in 10 of 320 rows, at 20, 40")
        self.assertEqual(self.warnings(editor), [])
        self.check_output(SpikeRemoval())

    def test_options(self):
        editor = self.add_editor()
        self.send(self.data)
        variables = ["map_x", "map_y", "run", "channel"]
        self.assertEqual(list(editor.models["run_attr"]), variables)
        self.assertEqual(list(editor.models["channel_attr"]), ["channel"])
        self.assertEqual(
            list(editor.models["detect_in"]), [EACH_HARMONIC, "O0", "O2", "O3"]
        )
        self.assertEqual(editor.run_attr_cb.currentText(), "run")
        self.assertEqual(editor.channel_attr_cb.currentText(), "channel")
        self.assertEqual(editor.detect_in_cb.currentText(), "O2")

    def test_detect_in(self):
        editor = self.add_editor()
        self.send(self.data)
        simulate.combobox_activate_item(editor.detect_in_cb, EACH_HARMONIC)
        wait_for_preview(self.widget)
        self.assertEqual(self.warnings(editor), [])
        self.check_output(SpikeRemoval(detect_in=None))
        simulate.combobox_activate_item(editor.detect_in_cb, "O3")
        wait_for_preview(self.widget)
        self.assertEqual(editor.info.text(), "No spikes were detected.")

    def test_spikes_shown(self):
        self.widget.preview_curves = 1000
        editor = self.add_editor()
        self.send(self.data)
        self.assertTrue(self.widget.curveplot.in_markings(editor.spike_points))
        x, y = editor.spike_points.getData()
        self.assertEqual(len(x), 10)
        self.assertEqual(set(x), {20, 40})
        changed = SpikeRemoval()(self.data).X != self.data.X
        self.assertEqual(sorted(y), sorted(self.data.X[changed]))
        self.send_signal(self.widget.Inputs.data, None)
        self.assertEqual(self.widget.curveplot.markings, [])
        self.assertEqual(editor.info.text(), "")

    def test_preview_uses_whole_data(self):
        self.widget.preview_curves = 5
        editor = self.add_editor()
        self.send(self.data)
        self.assertIn("at 20, 40", editor.info.text())
        after = self.widget.curveplot_after.data
        rows = [list(self.data.ids).index(i) for i in after.ids]
        np.testing.assert_array_equal(after.X, SpikeRemoval()(self.data).X[rows])

    def test_warnings(self):
        editor = self.add_editor()
        for missing, warnings in [
            (["O2P"], ["missing_phase"]),
            (["O3A"], ["missing_amplitude"]),
            (["O2P", "O3A"], ["missing_phase", "missing_amplitude"]),
            (["O2A", "O2P"], ["not_detectable"]),
            ([], []),
        ]:
            with self.subTest(missing):
                data = without_channels(self.data, *missing)
                self.send(data)
                self.assertEqual(self.warnings(editor), warnings)
                self.assertFalse(editor.Error.exception.is_shown())
                self.check_output(SpikeRemoval(), data)  # still calculated
        run, x = self.data.get_column("run"), self.data.get_column("map_x")
        self.send(self.data[(run < 2) | (x == 0)])
        self.assertEqual(self.warnings(editor), ["few_runs"])

    def test_errors(self):
        editor = self.add_editor()
        self.send(without_channels(self.data, "O2P"))
        self.send(Table("iris"))
        self.assertTrue(editor.Error.exception.is_shown())
        self.assertEqual(self.warnings(editor), [])
        self.assertEqual(editor.run_attr_cb.currentText(), "run")

    def test_no_rows(self):
        editor = self.add_editor()
        self.send(self.data[:0])
        self.assertFalse(editor.Error.exception.is_shown())

    def test_settings(self):
        editor = self.add_editor()
        self.send(self.data)
        for detect_in, expected in (("O3", "O3"), (EACH_HARMONIC, None)):
            editor.detect_in, editor.threshold = detect_in, 12.0
            editor.run_attr = "map_x"
            editor.edited.emit()
            self.assertEqual(editor.parameters()["detect_in"], expected)
            settings = self.widget.settingsHandler.pack_data(self.widget)
            widget = self.create_widget(OWPreprocessInterferograms, settings)
            loaded = widget.flow_view.widgets()[0]
            self.assertEqual(loaded.parameters(), editor.parameters())
            self.assertEqual(loaded.detect_in_cb.currentText(), detect_in)
            self.assertEqual(loaded.run_attr_cb.currentText(), "map_x")
