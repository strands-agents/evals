import pytest

from strands_evals.optimization import Int, Space
from tests.strands_evals.optimization.search.test_tpe import request


def test_a_request_built_outside_a_run_cant_store_a_skill_library(tmp_path):
    built = request(Space({"k": Int(1, 9, default=3)}), ["k"])
    with pytest.raises(RuntimeError, match="store_library needs a run"):
        built.store_library("skills", tmp_path)
