"""How a single-file input reaches the script."""

import json

import pytest

from platform_io import single_path, whole_number
from rfd4_common import Rfd4InputError


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("/app/inputs/trainingDataFile.zip", "/app/inputs/trainingDataFile.zip"),  # a single-file input: a path
        (["/app/inputs/a.zip"], "/app/inputs/a.zip"),  # a one-element list
        (json.dumps(["/app/inputs/a.zip"]), "/app/inputs/a.zip"),  # a JSON array, the shape a list input is staged in
        ("['/app/inputs/a.zip']", "/app/inputs/a.zip"),  # its Python repr
        (None, None),
        ("", None),
        ("None", None),
        ([], None),
    ],
)
def test_single_path_unwraps_every_shape_a_file_input_can_arrive_in(value, expected):
    assert single_path(value) == expected


def test_single_path_refuses_several_files_with_the_callers_error():
    with pytest.raises(Rfd4InputError, match="expected one file, got 2"):
        single_path(json.dumps(["/a.zip", "/b.zip"]), "trainingDataFile", Rfd4InputError)


@pytest.mark.parametrize(("value", "expected"), [(2, 2), (2.0, 2), ("3", 3), ("3.0", 3), (" 4 ", 4), ("1e2", 100), (100.0, 100)])
def test_whole_number_accepts_every_spelling_of_an_integer(value, expected):
    assert whole_number(value, "n") == expected


@pytest.mark.parametrize("value", [2.9, "2.9", 100.9, 1024.9, -0.5, "nan", float("nan"), float("inf"), "-inf", "abc", "", None, True, [3]])
def test_whole_number_refuses_what_int_would_truncate_or_misread(value):
    with pytest.raises(Rfd4InputError, match=r"^n must be a whole number \(got"):
        whole_number(value, "n", Rfd4InputError)
