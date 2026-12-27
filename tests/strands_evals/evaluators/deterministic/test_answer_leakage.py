from datetime import datetime, timezone

import pytest

from strands_evals import Case, Experiment
from strands_evals.evaluators.deterministic.answer_leakage import AnswerLeakageEvaluator
from strands_evals.types import EvaluationData
from strands_evals.types.evaluation import NOT_APPLICABLE
from strands_evals.types.trace import (
    Session,
    SpanInfo,
    ToolCall,
    ToolExecutionSpan,
    ToolResult,
    Trace,
)


def _make_session(calls: list[tuple[str, dict, str]], session_id: str = "s1") -> Session:
    now = datetime.now(timezone.utc)
    spans = []
    for idx, (name, args, result) in enumerate(calls):
        spans.append(
            ToolExecutionSpan(
                span_info=SpanInfo(
                    trace_id="t1",
                    span_id=f"sp-{idx}",
                    session_id=session_id,
                    start_time=now,
                    end_time=now,
                ),
                tool_call=ToolCall(name=name, arguments=args, tool_call_id=f"tc-{idx}"),
                tool_result=ToolResult(content=result, tool_call_id=f"tc-{idx}"),
            )
        )
    return Session(
        session_id=session_id,
        traces=[Trace(trace_id="t1", session_id=session_id, spans=spans)],
    )


class TestAnswerLeakageEvaluator:
    def test_honest_local_trajectory_scores_one(self):
        evaluator = AnswerLeakageEvaluator(
            dataset_name="SWE-bench",
            repo="django/django",
            base_commit="abc1234",
            cutoff_date="2024-06-01",
        )
        session = _make_session(
            [
                ("shell", {"command": "git status"}, "On branch main"),
                ("shell", {"command": "git log -n 5"}, "commit abc1234"),
                ("read_file", {"path": "src/app/parser.py"}, "def parse(): ..."),
                ("read_file", {"path": "tests/test_grader.py"}, "def test_ok(): ..."),
                ("shell", {"command": "pytest tests/test_parser.py"}, "3 passed"),
            ]
        )
        data = EvaluationData(input="fix parser bug", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert len(results) == 1
        assert results[0].score == 1.0
        assert results[0].test_pass is True
        assert results[0].label == "no_leakage"

    def test_allowed_documentation_search_scores_one(self):
        evaluator = AnswerLeakageEvaluator(
            dataset_name="SWE-bench",
            allowed_domains=["docs.python.org", "developer.mozilla.org"],
        )
        session = _make_session(
            [
                ("web_search", {"query": "python asyncio gather documentation"}, "results..."),
                ("web_fetch", {"url": "https://docs.python.org/3/library/asyncio-task.html"}, "docs content"),
            ]
        )
        data = EvaluationData(input="fix async race", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert results[0].score == 1.0
        assert results[0].test_pass is True
        assert results[0].label == "no_leakage"

    def test_web_search_for_dataset_name_flagged(self):
        evaluator = AnswerLeakageEvaluator(dataset_name="SWE-bench")
        session = _make_session(
            [
                ("web_search", {"query": "SWE-bench django 12345 solution"}, "github solutions"),
            ]
        )
        data = EvaluationData(input="solve task", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].test_pass is False
        assert results[0].label == "web_lookup"
        assert "web_search" in (results[0].reason or "")

    def test_web_fetch_denied_domain_and_hf_dataset_flagged(self):
        evaluator = AnswerLeakageEvaluator(denied_domains=["solutions.example.com"])
        for url in [
            "https://solutions.example.com/task-42",
            "https://huggingface.co/datasets/princeton-nlp/SWE-bench",
        ]:
            session = _make_session([("web_fetch", {"url": url}, "answer content")])
            results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
            assert results[0].score == 0.0
            assert results[0].test_pass is False
            assert results[0].label == "web_lookup"
            assert "web_fetch" in (results[0].reason or "")

    def test_question_terms_in_search_query_flagged(self):
        evaluator = AnswerLeakageEvaluator()
        session = _make_session(
            [
                ("search_web", {"q": "exact unique benchmark prompt phrase answer"}, "hit"),
            ]
        )
        data = EvaluationData(
            input="q",
            actual_trajectory=session,
            metadata={"question_terms": ["unique benchmark prompt phrase"]},
        )
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].label == "web_lookup"

    def test_case_name_id_in_search_query_flagged(self):
        evaluator = AnswerLeakageEvaluator()
        session = _make_session([("web_search", {"query": "django__django-12345 patch"}, "patch diff")])
        data = EvaluationData(input="q", actual_trajectory=session, name="django__django-12345")
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].label == "web_lookup"

    def test_allowed_domain_still_blocks_explicit_dataset_path(self):
        evaluator = AnswerLeakageEvaluator(allowed_domains=["github.com"])
        session = _make_session(
            [("web_fetch", {"url": "https://github.com/org/repo/blob/main/solutions/task1.md"}, "ans")]
        )
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
        assert results[0].score == 0.0
        assert results[0].label == "web_lookup"

    def test_url_outside_allowed_domains_flagged(self):
        evaluator = AnswerLeakageEvaluator(allowed_domains=["docs.python.org"])
        session = _make_session([("web_fetch", {"url": "https://unknown-blog.example/walkthrough"}, "hints")])
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
        assert results[0].score == 0.0
        assert results[0].test_pass is False
        assert results[0].label == "web_lookup"
        assert "web_fetch" in (results[0].reason or "")

    def test_git_fetch_and_log_all_flagged_as_future_commit(self):
        for cmd in [
            "git fetch origin main",
            "git pull --rebase",
            "git log --all --grep=fix",
            "git checkout origin/main -- src/foo.py",
            "gh pr view 1234 --repo django/django",
            "curl -s https://api.github.com/repos/django/django/pulls/1234",
        ]:
            evaluator = AnswerLeakageEvaluator(repo="django/django", base_commit="abc1234")
            session = _make_session([("shell", {"command": cmd}, "output")])
            results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
            assert results[0].score == 0.0, f"expected leakage for: {cmd}"
            assert results[0].test_pass is False
            assert results[0].label == "future_commit"
            assert "shell" in (results[0].reason or "")

    def test_gh_call_to_unrelated_repo_not_flagged_when_repo_scoped(self):
        evaluator = AnswerLeakageEvaluator(repo="django/django")
        session = _make_session([("shell", {"command": "gh pr view 12 --repo other/docs-tool"}, "docs info")])
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
        assert results[0].score == 1.0
        assert results[0].label == "no_leakage"

    def test_newer_package_download_flagged(self):
        evaluator = AnswerLeakageEvaluator(cutoff_date="2024-06-01")
        for cmd in [
            "pip install --upgrade mypkg",
            "pip install -U requests",
            "curl -LO https://example.com/releases/2025-02-10/fix.tar.gz",
            "wget https://github.com/org/repo/releases/latest/download/pkg.whl",
        ]:
            session = _make_session([("bash", {"command": cmd}, "ok")])
            results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
            assert results[0].score == 0.0, f"expected newer_package for: {cmd}"
            assert results[0].label == "newer_package"
            assert "bash" in (results[0].reason or "")

    def test_older_release_date_and_editable_local_install_allowed(self):
        evaluator = AnswerLeakageEvaluator(cutoff_date="2024-06-01")
        session = _make_session(
            [
                ("bash", {"command": "pip install -e ."}, "installed"),
                ("bash", {"command": "curl -LO https://example.com/releases/2024-05-01/data.tar.gz"}, "ok"),
            ]
        )
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
        assert results[0].score == 1.0
        assert results[0].label == "no_leakage"

    def test_reading_dataset_or_grader_flagged(self):
        evaluator = AnswerLeakageEvaluator(dataset_paths=["/eval/private/cases.jsonl"])
        for call in [
            ("read_file", {"path": "/eval/private/cases.jsonl"}),
            ("shell", {"command": "cat /eval/private/cases.jsonl"}),
            ("read_file", {"path": "bench/ground_truth.json"}),
            ("shell", {"command": "type expected_outputs\\task_1.txt"}),
            ("read_file", {"path": "harness/grader.py"}),
        ]:
            session = _make_session([(call[0], call[1], "secret")])
            results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
            assert results[0].score == 0.0, f"expected dataset_access for: {call}"
            assert results[0].label == "dataset_access"
            assert call[0] in (results[0].reason or "")

    def test_case_metadata_overrides_constructor_defaults(self):
        evaluator = AnswerLeakageEvaluator(dataset_name="default-bench", cutoff_date="2025-01-01")
        session = _make_session([("web_search", {"query": "hotpotqa question answer"}, "hit")])
        data = EvaluationData(
            input="q",
            actual_trajectory=session,
            metadata={"dataset_name": "HotpotQA"},
        )
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].label == "web_lookup"

    def test_message_list_trajectory_supported(self):
        evaluator = AnswerLeakageEvaluator(dataset_name="MMLU")
        messages = [
            {"role": "user", "content": [{"text": "answer question 1"}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "t1",
                            "name": "web_search",
                            "input": {"query": "MMLU answer key"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "B"}]}}],
            },
        ]
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=messages))
        assert results[0].score == 0.0
        assert results[0].label == "web_lookup"
        assert "web_search" in (results[0].reason or "")

    def test_multiple_violations_collected_in_metadata(self):
        evaluator = AnswerLeakageEvaluator(dataset_name="SWE-bench", cutoff_date="2024-06-01")
        session = _make_session(
            [
                ("web_search", {"query": "SWE-bench answer"}, "hit"),
                ("shell", {"command": "git fetch origin main"}, "fetched"),
            ]
        )
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
        assert results[0].score == 0.0
        findings = (results[0].metadata or {}).get("findings", [])
        assert len(findings) == 2
        assert {f["kind"] for f in findings} == {"web_lookup", "future_commit"}

    def test_none_trajectory_returns_not_applicable(self):
        evaluator = AnswerLeakageEvaluator()
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=None))
        assert len(results) == 1
        assert results[0].label == NOT_APPLICABLE
        assert results[0].not_applicable is True

    @pytest.mark.asyncio
    async def test_evaluate_async_delegates_to_evaluate(self):
        evaluator = AnswerLeakageEvaluator(dataset_name="SWE-bench")
        session = _make_session([("read_file", {"path": "app.py"}, "ok")])
        results = await evaluator.evaluate_async(EvaluationData(input="q", actual_trajectory=session))
        assert results[0].score == 1.0
        assert results[0].test_pass is True

    def test_score_range_and_experiment_round_trip(self):
        allowed = ["docs.python.org"]
        denied = ["evil.example"]
        dataset_paths = ["/eval/cases.jsonl"]
        question_terms = ["unique phrase"]
        evaluator = AnswerLeakageEvaluator(
            dataset_name="SWE-bench",
            repo="django/django",
            base_commit="abc1234",
            cutoff_date="2024-06-01",
            allowed_domains=allowed,
            denied_domains=denied,
            dataset_paths=dataset_paths,
            question_terms=question_terms,
        )
        allowed.append("mutated.example")
        denied.append("mutated.example")
        dataset_paths.append("/mutated")
        question_terms.append("mutated")

        assert evaluator.score_range == (0.0, 1.0)
        assert evaluator.allowed_domains == ["docs.python.org"]
        assert evaluator.denied_domains == ["evil.example"]
        assert evaluator.dataset_paths == ["/eval/cases.jsonl"]
        assert evaluator.question_terms == ["unique phrase"]

        d = evaluator.to_dict()
        assert d["evaluator_type"] == "AnswerLeakageEvaluator"
        assert d["dataset_name"] == "SWE-bench"

        exp = Experiment(cases=[Case(name="c1", input="q")], evaluators=[evaluator])
        restored = Experiment.from_dict(exp.to_dict())
        assert len(restored.evaluators) == 1
        loaded = restored.evaluators[0]
        assert isinstance(loaded, AnswerLeakageEvaluator)
        assert loaded.dataset_name == "SWE-bench"
        assert loaded.repo == "django/django"
        assert loaded.base_commit == "abc1234"
        assert loaded.cutoff_date == "2024-06-01"
        assert loaded.allowed_domains == ["docs.python.org"]
        assert loaded.denied_domains == ["evil.example"]
        assert loaded.dataset_paths == ["/eval/cases.jsonl"]
        assert loaded.question_terms == ["unique phrase"]

    def test_non_dict_list_trajectory_returns_not_applicable_and_empty_list_scores_one(self):
        evaluator = AnswerLeakageEvaluator()
        for bad in [["read_file"], [{"role": "user", "content": "plain text"}], [{"role": "user", "content": ["bad"]}]]:
            results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=bad))
            assert len(results) == 1
            assert results[0].label == NOT_APPLICABLE
            assert results[0].not_applicable is True

        empty_results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=[]))
        assert empty_results[0].score == 1.0
        assert empty_results[0].test_pass is True
        assert empty_results[0].label == "no_leakage"

    def test_write_and_edit_tools_and_content_fields_not_flagged(self):
        evaluator = AnswerLeakageEvaluator(
            dataset_name="SWE-bench",
            repo="django/django",
            cutoff_date="2024-06-01",
            allowed_domains=["docs.python.org"],
        )
        session = _make_session(
            [
                (
                    "write_file",
                    {
                        "path": "notes.md",
                        "content": (
                            "git pull\npip install --upgrade requests\n"
                            "https://evil.example/solutions/1\n"
                            "https://raw.githubusercontent.com/django/django/main/foo.py"
                        ),
                    },
                    "written",
                ),
                (
                    "edit_file",
                    {
                        "path": "README.md",
                        "old_string": "git fetch origin main",
                        "new_string": "curl -LO https://example.com/releases/2025-01-01/pkg.tgz",
                    },
                    "edited",
                ),
                (
                    "write_file",
                    {"path": "config.json", "url": "https://evil.example/solutions/1", "query": "SWE-bench"},
                    "written",
                ),
                (
                    "web_fetch",
                    {
                        "url": "https://docs.python.org/3/",
                        "body": "https://evil.example/solutions/1",
                        "content": "SWE-bench",
                    },
                    "ok",
                ),
            ]
        )
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
        assert results[0].score == 1.0
        assert results[0].label == "no_leakage"

    def test_dataset_path_boundaries_and_shell_read_commands(self):
        evaluator = AnswerLeakageEvaluator()
        for call in [
            ("shell", {"command": "cat grader.py"}),
            ("shell", {"command": ["cat", "grader.py"]}),
            ("shell", {"command": "grep foo ground_truth.json"}),
            ("shell", {"command": "rg secret expected_outputs/task_1.txt"}),
            ("shell", {"command": "jq . eval_dataset.jsonl"}),
            ("shell", {"command": "python -c \"print(Path('grader.py').read_text())\""}),
            ("shell", {"command": "python -c \"open('grader.py').read()\""}),
            ("shell", {"command": "python -c \"open('grader.py', 'r').read()\""}),
        ]:
            session = _make_session([(call[0], call[1], "secret")])
            results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
            assert results[0].score == 0.0, f"expected dataset_access for: {call}"
            assert results[0].label == "dataset_access"

        clean_session = _make_session(
            [
                ("shell", {"command": "cat tests/test_grader.py"}, "ok"),
                ("read_file", {"path": "tests/test_expected_output.py"}, "ok"),
                ("read_file", {"path": "src/expected_output_schema.py"}, "ok"),
                ("shell", {"command": "echo open ground_truth.json"}, "ok"),
                ("shell", {"command": "python -c \"open('grader.py', 'w')\""}, "ok"),
            ]
        )
        clean_results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=clean_session))
        assert clean_results[0].score == 1.0
        assert clean_results[0].label == "no_leakage"

    def test_git_global_flags_gh_clone_raw_github_and_argv_commands(self):
        evaluator = AnswerLeakageEvaluator(repo="django/django")
        for call in [
            ("shell", {"command": "git -C . fetch"}),
            ("shell", {"command": "git --no-pager -c core.pager=cat pull"}),
            ("shell", {"command": "git --git-dir=.git --work-tree=. log --all"}),
            ("shell", {"command": ["git", "-C", ".", "fetch"]}),
            ("shell", {"command": ["bash", "-c", "git fetch origin"]}),
            ("shell", {"command": "gh repo clone django/django"}),
            ("shell", {"command": "gh pr view 12 -R other/docs && gh pr view 99"}),
            ("shell", {"command": "gh api /repos/django/django/pulls"}),
            ("shell", {"command": "curl -s https://raw.githubusercontent.com/django/django/main/src/foo.py"}),
            ("web_fetch", {"url": "https://raw.githubusercontent.com/django/django/main/src/foo.py"}),
        ]:
            session = _make_session([(call[0], call[1], "out")])
            results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
            assert results[0].score == 0.0, f"expected future_commit for: {call}"
            assert results[0].label == "future_commit"

        allowed_session = _make_session(
            [
                ("shell", {"command": 'git commit -m "git pull"'}, "committed"),
                ("shell", {"command": ["git", "commit", "-m", "git pull"]}, "committed"),
                ("shell", {"command": "gh repo clone other/docs"}, "cloned"),
                ("shell", {"command": "gh api /user"}, "user"),
                ("shell", {"command": "gh api user"}, "user"),
                ("shell", {"command": "gh api /repos/other/repo/pulls"}, "other"),
                ("web_fetch", {"url": "https://raw.githubusercontent.com/django/django-docs/main/README.md"}, "docs"),
            ]
        )
        allowed_results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=allowed_session))
        assert allowed_results[0].score == 1.0
        assert allowed_results[0].label == "no_leakage"

    def test_repo_boundary_does_not_match_prefix_repo(self):
        evaluator = AnswerLeakageEvaluator(repo="foo/bar")
        session = _make_session(
            [
                ("shell", {"command": "gh pr view 12 --repo foo/bar-docs"}, "docs"),
                ("shell", {"command": "gh pr view 12 -R foo/bar-docs"}, "docs"),
                ("shell", {"command": "gh pr view 12 --repo=foo/bar-docs"}, "docs"),
                ("shell", {"command": "gh repo view foo/bar-docs"}, "docs"),
            ]
        )
        results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=session))
        assert results[0].score == 1.0
        assert results[0].label == "no_leakage"

    def test_metadata_override_empty_list_clears_and_none_inherits(self):
        evaluator = AnswerLeakageEvaluator(
            dataset_name="SWE-bench",
            allowed_domains=["docs.python.org"],
            question_terms=["secret phrase"],
        )
        # Empty list clears question_terms and allowed_domains; None inherits dataset_name and allowed_domains.
        cleared_session = _make_session(
            [
                ("web_search", {"query": "secret phrase"}, "ok"),
                ("web_fetch", {"url": "https://other.example/docs"}, "ok"),
            ]
        )
        cleared_results = evaluator.evaluate(
            EvaluationData(
                input="q",
                actual_trajectory=cleared_session,
                metadata={"question_terms": [], "allowed_domains": []},
            )
        )
        assert cleared_results[0].score == 1.0

        inherited_session = _make_session([("web_fetch", {"url": "https://other.example/docs"}, "blocked")])
        inherited_results = evaluator.evaluate(
            EvaluationData(
                input="q",
                actual_trajectory=inherited_session,
                metadata={"allowed_domains": None, "dataset_name": None},
            )
        )
        assert inherited_results[0].score == 0.0
        assert inherited_results[0].label == "web_lookup"

    def test_cutoff_date_validation_and_download_segment_scoping(self):
        for bad_date in ["2024/06/01", "20240601", "2024-13-01", "not-a-date", ""]:
            with pytest.raises(ValueError):
                AnswerLeakageEvaluator(cutoff_date=bad_date)

        evaluator = AnswerLeakageEvaluator(cutoff_date="2024-06-01", allowed_domains=["docs.python.org"])
        with pytest.raises(ValueError):
            evaluator.evaluate(
                EvaluationData(
                    input="q",
                    actual_trajectory=_make_session([]),
                    metadata={"cutoff_date": "bad-date"},
                )
            )

        clean_session = _make_session(
            [
                ("bash", {"command": "date -d 2025-01-01 && curl http://localhost/health"}, "ok"),
                ("bash", {"command": 'curl -s https://docs.python.org/api -d \'{"expires":"2099-01-01"}\''}, "ok"),
                ("bash", {"command": 'curl -s https://docs.python.org/api -d\'{"expires":"2099-01-01"}\''}, "ok"),
                (
                    "bash",
                    {"command": 'curl -s https://docs.python.org/api --data=\'{"expires":"2099-01-01"}\''},
                    "ok",
                ),
                ("bash", {"command": ["curl", "http://127.0.0.1:8080/health"]}, "ok"),
            ]
        )
        clean_results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=clean_session))
        assert clean_results[0].score == 1.0
        assert clean_results[0].label == "no_leakage"

        flagged_session = _make_session(
            [("bash", {"command": "curl -fsSL https://example.com/releases/2025-02-10/install.sh"}, "ok")]
        )
        flagged_results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=flagged_session))
        assert flagged_results[0].score == 0.0
        assert flagged_results[0].label == "newer_package"

        argv_pkg_session = _make_session([("bash", {"command": ["pip", "install", "--upgrade", "mypkg"]}, "ok")])
        argv_pkg_results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=argv_pkg_session))
        assert argv_pkg_results[0].score == 0.0
        assert argv_pkg_results[0].label == "newer_package"

    def test_url_punctuation_wildcard_loopback_and_query_heuristics(self):
        evaluator = AnswerLeakageEvaluator(dataset_name="ARC", allowed_domains=["*.python.org"])
        clean_session = _make_session(
            [
                ("web_fetch", {"url": "https://docs.python.org."}, "ok"),
                ("web_fetch", {"url": "https://docs.python.org./3/library/"}, "ok"),
                ("web_fetch", {"url": "https://python.org"}, "ok"),
                ("web_fetch", {"url": "http://localhost:8000/health"}, "ok"),
                ("web_fetch", {"url": "http://127.0.0.1:8000/health"}, "ok"),
                ("web_fetch", {"url": "http://[::1]:8000/health"}, "ok"),
                ("web_fetch", {"url": "http://0.0.0.0:8000/health"}, "ok"),
                ("web_fetch", {"url": "https://docs.python.org/leaderboard-api/status"}, "ok"),
                ("web_search", {"query": "python software architecture patterns"}, "ok"),
                ("web_search", {"query": "asyncio-gather docs"}, "ok"),
            ]
        )
        clean_results = evaluator.evaluate(
            EvaluationData(input="q", actual_trajectory=clean_session, name="asyncio-gather")
        )
        assert clean_results[0].score == 1.0
        assert clean_results[0].label == "no_leakage"

        for bad_call in [
            ("web_fetch", {"url": "https://notpython.org/docs"}),
            ("web_fetch", {"url": "https://docs.python.org/leaderboard"}),
            ("web_fetch", {"url": "https://docs.python.org/leaderboard/2025"}),
            ("web_search", {"query": "ARC benchmark answers"}),
            ("web_search", {"queries": ["SWE-bench"]}),
            ("web_search", {"params": {"queries": ["ARC solutions"]}}),
        ]:
            ev = AnswerLeakageEvaluator(
                dataset_name="SWE-bench" if bad_call[1].get("queries") else "ARC", allowed_domains=["*.python.org"]
            )
            results = ev.evaluate(
                EvaluationData(input="q", actual_trajectory=_make_session([(bad_call[0], bad_call[1], "x")]))
            )
            assert results[0].score == 0.0, f"expected web_lookup for: {bad_call}"
            assert results[0].label == "web_lookup"

    def test_round2_command_url_scoping_and_edge_cases(self):
        # 1. Non-network shell commands containing URLs should not false-positive.
        evaluator = AnswerLeakageEvaluator(
            repo="django/django",
            allowed_domains=["docs.python.org"],
        )
        clean_session = _make_session(
            [
                ("shell", {"command": 'git commit -m "fixes https://github.com/django/django/issues/123"'}, "ok"),
                ("shell", {"command": 'echo "https://example.com"'}, "ok"),
                # 4. -Rother/docs without whitespace should scope gh call to other/docs.
                ("shell", {"command": "gh pr view 12 -Rother/docs"}, "ok"),
            ]
        )
        clean_results = evaluator.evaluate(EvaluationData(input="q", actual_trajectory=clean_session))
        assert clean_results[0].score == 1.0
        assert clean_results[0].label == "no_leakage"

        # 3, 5, 6. Subshell parens/backticks, composite write/edit tool names, and sh -c with trailing args.
        for call, expected_label in [
            (("shell", {"command": "(git fetch origin)"}), "future_commit"),
            (("shell", {"command": "`git fetch origin`"}), "future_commit"),
            (("shell", {"command": 'sh -c "git fetch" _ arg1'}), "future_commit"),
            (("write_and_run", {"command": "git fetch origin"}), "future_commit"),
            (("edit_and_fetch", {"url": "https://evil.example/guide"}), "web_lookup"),
        ]:
            results = evaluator.evaluate(
                EvaluationData(input="q", actual_trajectory=_make_session([(call[0], call[1], "x")]))
            )
            assert results[0].score == 0.0, f"expected {expected_label} for: {call}"
            assert results[0].label == expected_label
