import json
import locale

import pytest

from strands_evals import Case, Experiment
from strands_evals.evaluators.deterministic import Equals
from strands_evals.local_file_task_result_store import LocalFileTaskResultStore
from strands_evals.types import EvaluationData


@pytest.fixture
def evaluation_data():
    return EvaluationData(
        input="What is 2+2?",
        actual_output="4",
        name="math_case",
        expected_output="4",
        metadata={"difficulty": "easy"},
    )


@pytest.fixture
def store(tmp_path):
    return LocalFileTaskResultStore(directory=tmp_path / "results")


class TestLocalFileTaskResultStore:
    def test_save_and_load(self, store, evaluation_data):
        store.save("math_case", evaluation_data)
        loaded = store.load("math_case")

        assert loaded is not None
        assert loaded.input == evaluation_data.input
        assert loaded.actual_output == evaluation_data.actual_output
        assert loaded.expected_output == evaluation_data.expected_output
        assert loaded.name == evaluation_data.name
        assert loaded.metadata == evaluation_data.metadata

    def test_load_missing_returns_none(self, store):
        result = store.load("nonexistent_case")
        assert result is None

    def test_creates_directory(self, tmp_path):
        new_dir = tmp_path / "nested" / "results"
        assert not new_dir.exists()
        LocalFileTaskResultStore(directory=new_dir)
        assert new_dir.exists()

    def test_save_writes_json_file(self, store, evaluation_data, tmp_path):
        store.save("math_case", evaluation_data)
        file_path = tmp_path / "results" / "math_case.json"
        assert file_path.exists()
        data = json.loads(file_path.read_text())
        assert data["input"] == "What is 2+2?"
        assert data["actual_output"] == "4"

    @pytest.mark.parametrize(
        "case_name", ["billing/refund", "../outside", "what is 2+2?", "100%", "a:b", "caf\u00e9 \u6771\u4eac"]
    )
    def test_any_case_name_round_trips(self, store, evaluation_data, tmp_path, case_name):
        store.save(case_name, evaluation_data)

        assert store.load(case_name) == evaluation_data
        assert len(list((tmp_path / "results").iterdir())) == 1

    def test_similar_case_names_use_different_files(self, store, evaluation_data):
        store.save("a/b", evaluation_data)

        assert store.load("a%2Fb") is None

    def test_saves_utf8_whatever_the_locale(self, store, evaluation_data, tmp_path):
        evaluation_data.actual_output = "done \u2705 \u6771\u4eac"
        store.save("math_case", evaluation_data)

        data = json.loads((tmp_path / "results" / "math_case.json").read_bytes().decode("utf-8"))
        assert data["actual_output"] == "done \u2705 \u6771\u4eac"
        assert store.load("math_case") == evaluation_data

    @pytest.mark.skipif(
        locale.getpreferredencoding(False).lower() not in ("cp1252", "latin-1", "iso-8859-1"),
        reason="needs a platform encoding other than UTF-8",
    )
    def test_loads_file_saved_in_the_platform_encoding(self, store, evaluation_data, tmp_path):
        evaluation_data.actual_output = "caf\u00e9"
        (tmp_path / "results" / "math_case.json").write_text(evaluation_data.model_dump_json())

        assert store.load("math_case") == evaluation_data

    def test_slash_in_case_name_does_not_fail_the_case(self, store):
        experiment = Experiment(
            cases=[Case(name="billing/refund", input="2+2", expected_output="4")], evaluators=[Equals()]
        )
        calls = []

        def task(case):
            calls.append(case.name)
            return "4"

        for _ in range(2):
            assert experiment.run_evaluations(task, evaluation_data_store=store).scores == [1.0]
        assert calls == ["billing/refund"]
