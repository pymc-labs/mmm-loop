"""Tests of the shared string names."""

import inspect

import pytest

from mmm_loop import names
from mmm_loop.explore import PolicyRecord
from mmm_loop.loop import RunRecord

NAME_CLASSES = [
    cls
    for _, cls in inspect.getmembers(names, inspect.isclass)
    if cls.__module__ == names.__name__
]


def _values(cls: type) -> list[str]:
    return [getattr(cls, attr) for attr in dir(cls) if attr.isupper()]


@pytest.mark.parametrize("cls", NAME_CLASSES, ids=lambda cls: cls.__name__)
def test_values_are_unique_strings_within_a_class(cls: type) -> None:
    values = _values(cls)
    assert values
    assert all(isinstance(value, str) for value in values)
    assert len(values) == len(set(values))


def test_run_keys_match_the_record_schemas() -> None:
    run_keys = set(_values(names.RunKey))
    assert run_keys == RunRecord.__required_keys__ | RunRecord.__optional_keys__
    assert PolicyRecord.__required_keys__ <= run_keys
