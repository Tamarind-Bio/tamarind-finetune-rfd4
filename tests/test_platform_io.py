"""How a single-file input reaches the script."""

import json

import pytest

from platform_io import single_path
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
