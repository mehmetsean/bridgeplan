import dataclasses

import numpy as np

from bridgeplan import panel
from bridgeplan.types import Panel, Transitions


def assert_same_panel(a: Panel, b: Panel) -> None:
    for f in dataclasses.fields(Panel):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


def assert_same_transitions(a: Transitions, b: Transitions) -> None:
    for f in dataclasses.fields(Transitions):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


def assert_same_everything(a: Panel, b: Panel) -> None:
    assert_same_panel(a, b)
    for rule in panel.WORK_RULES:
        assert_same_transitions(panel.transitions(a, rule), panel.transitions(b, rule))
