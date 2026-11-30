"""
Tests for app.py: runs the real app without a browser, using Streamlit's AppTest.

Run with: python3 -m unittest -v test_app
"""

import unittest

from streamlit.testing.v1 import AppTest


def app_with(kind: str, normal_size: int, crash_size: int | None = None) -> AppTest:
    """
    Opens the app in "Explore an event" mode with small, fast settings.
    Parameters:
    - kind (str): "crash", "growth" or "steady".
    - normal_size (int): The normal population size.
    - crash_size (int | None): For a crash, the size to crash to (None keeps the default).
    Returns:
    - AppTest: The app, ready to press Run simulation.
    """
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    # The first radio is the mode ("Explore an event" by default); the second is the event.
    at.sidebar.radio[1].set_value(kind).run()
    at.sidebar.select_slider[0].set_value(normal_size).run()
    if crash_size is not None:
        at.sidebar.slider(key=f"crash_{normal_size}").set_value(crash_size).run()
    slider_labels = [s.label for s in at.sidebar.slider]
    at.sidebar.slider[slider_labels.index("Generations to follow")].set_value(200).run()
    populations = [s.label for s in at.sidebar.select_slider].index("Populations to simulate")
    at.sidebar.select_slider[populations].set_value(50).run()
    return at


def sample_slider(at: AppTest):
    """
    Finds the sample size slider.
    Parameters:
    - at (AppTest): The running app.
    Returns:
    - The "Sequences sampled per population (n)" slider.
    """
    return next(s for s in at.sidebar.slider if s.label.startswith("Sequences sampled"))


class TestSampleSizeDuringCrash(unittest.TestCase):
    def test_default_crash_at_n_100_runs(self):
        """
        N = 100 crashes to N = 5 by default, which has only 10 gene copies. This used
        to stop the app, because it still tried to sample 20 sequences.
        """
        at = app_with("crash", 100)
        slider = sample_slider(at)
        self.assertEqual(slider.max, 10)
        self.assertLessEqual(slider.value, 10)
        self.assertTrue(any("only 2N = 10 gene copies" in c.value for c in at.sidebar.caption))
        at.button(key="run").click().run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertIn("Single samples", [t.label for t in at.tabs])
        # The two animations: the site frequency spectrum and the spread of D.
        self.assertEqual(len(at.get("plotly_chart")), 2)
        # Running again uses the stored simulations, which must not try to move the
        # progress bar of the earlier run.
        at.button(key="run").click().run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.get("plotly_chart")), 2)

    def test_smallest_crash_runs(self):
        """
        A crash to N = 2 leaves 4 gene copies, the smallest sample allowed, so there is
        nothing to choose: no slider is drawn and n is 4.
        """
        at = app_with("crash", 50, crash_size=2)
        self.assertFalse(any(s.label.startswith("Sequences sampled") for s in at.sidebar.slider))
        self.assertTrue(any("At most 4 sequences" in c.value for c in at.sidebar.caption))
        at.button(key="run").click().run()
        self.assertEqual([e.value for e in at.exception], [])

    def test_growth_keeps_full_range(self):
        at = app_with("growth", 50)
        self.assertEqual(sample_slider(at).max, 50)
        self.assertFalse(any("gene copies" in c.value for c in at.sidebar.caption))


class TestRunTimeLimit(unittest.TestCase):
    def settings(self, **changes) -> dict:
        settings = {"kind": "crash", "normal_size": 200, "event_size": 10, "event_gens": 20,
                    "total_gens": 1500, "mu": 0.0125, "sample_size": 20, "num_trials": 200,
                    "seed": 120}
        settings.update(changes)
        return settings

    def test_default_settings_can_run(self):
        """The default crash took 7 s and growth to 4000 took 37 s on an 8-core computer."""
        import app
        self.assertLess(app.estimate_seconds(self.settings()), 30)
        growth = self.settings(kind="growth", event_size=4000)
        self.assertLess(app.estimate_seconds(growth), app.MAX_SECONDS)

    def test_estimate_errs_on_the_slow_side(self):
        """A steady N = 400 at the highest mutation rate took 123 s."""
        import app
        steady = self.settings(kind="steady", normal_size=400, event_size=400, mu=0.05)
        self.assertGreater(app.estimate_seconds(steady), 120)

    def test_heaviest_settings_are_blocked(self):
        """Growth from 400 to 4000 at the highest settings ran for over 8 minutes."""
        import app
        heaviest = self.settings(kind="growth", normal_size=400, event_size=4000,
                                 event_gens=100, total_gens=3000, mu=0.05, sample_size=50,
                                 num_trials=400)
        self.assertGreater(app.estimate_seconds(heaviest), app.MAX_SECONDS)
        at = AppTest.from_file("app.py", default_timeout=120)
        at.run()
        at.sidebar.select_slider[0].set_value(400).run()
        mu = [s.label for s in at.sidebar.select_slider].index(
            "Mutation rate μ (per gene copy per generation)")
        at.sidebar.select_slider[mu].set_value(0.05).run()
        populations = [s.label for s in at.sidebar.select_slider].index("Populations to simulate")
        at.sidebar.select_slider[populations].set_value(400).run()
        self.assertTrue(at.button(key="run").disabled)
        self.assertTrue(any("minutes or more" in w.value for w in at.warning))


class TestExamples(unittest.TestCase):
    def test_examples_set_the_controls(self):
        at = AppTest.from_file("app.py", default_timeout=120)
        at.run()
        buttons = {b.label: b for b in at.sidebar.button}
        buttons["Long and shallow"].click().run()
        self.assertEqual(at.sidebar.radio[1].value, "crash")
        self.assertEqual(at.sidebar.slider(key="crash_200").value, 40)
        self.assertEqual(at.sidebar.slider(key="event_gens").value, 40)

        buttons = {b.label: b for b in at.sidebar.button}
        buttons["Big growth"].click().run()
        self.assertEqual(at.sidebar.radio[1].value, "growth")
        self.assertEqual(at.sidebar.select_slider(key="growth_200").value, 2000)
        self.assertEqual([e.value for e in at.exception], [])

    def test_example_resets_other_controls(self):
        """An example starts from the defaults, not from whatever was set before."""
        at = AppTest.from_file("app.py", default_timeout=120)
        at.run()
        at.sidebar.select_slider(key="num_trials").set_value(50).run()
        at.sidebar.select_slider(key="normal_size").set_value(400).run()
        {b.label: b for b in at.sidebar.button}["Severe crash"].click().run()
        self.assertEqual(at.sidebar.select_slider(key="num_trials").value, 200)
        self.assertEqual(at.sidebar.select_slider(key="normal_size").value, 200)
        self.assertEqual(at.sidebar.slider(key="crash_200").value, 10)
        self.assertEqual([e.value for e in at.exception], [])

    def test_every_example_can_run(self):
        import app
        for name, (_, chosen) in app.EXAMPLES.items():
            settings = {**app.DEFAULTS, **chosen, "sample_size": 20}
            settings["event_size"] = chosen.get("crash_size", chosen.get("growth_size"))
            self.assertLess(app.estimate_seconds(settings), app.MAX_SECONDS, name)


if __name__ == "__main__":
    unittest.main()
