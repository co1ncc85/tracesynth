import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tracesynth.functions.call_llms import ParseError
from tracesynth.functions.evaluate_plan import (
    _basic_plan_validation,
    _build_plan_evaluation_messages,
    _parse_plan_evaluation_response,
)
from tracesynth.functions.plan_trajectory import (
    _build_plan_messages,
    _parse_plan_response,
)
from tracesynth.functions.prompt import plan_trajectory_user_prompt
from tracesynth.configuration import SynthesisComplexity
from tracesynth.graph.graph_virtual_tools import (
    evaluate_plan_node,
    mock_tools_node,
    should_continue_after_tool,
    should_execute_or_replan,
)
from tracesynth.io.samples import build_failure_record


def _xml_evaluation(**evaluation):
    return (
        "<plan_evaluation>"
        + json.dumps(evaluation)
        + "</plan_evaluation>"
    )


def test_planner_prompt_defines_one_runtime_managed_cycle():
    assert "exactly one complete execution cycle" in plan_trajectory_user_prompt
    assert "completed across LangGraph replans" in plan_trajectory_user_prompt
    assert "revise only the related steps" in plan_trajectory_user_prompt
    assert "critique_answer must be the final planned tool step" in plan_trajectory_user_prompt
    assert "evaluation-driven follow-up steps" not in plan_trajectory_user_prompt


def test_t2_messages_scope_two_rounds_to_full_runtime():
    state = {
        "fuzzy_task": "query",
        "task_background": "",
        "initial_workflow": "",
        "restrict": "",
        "checked_tools": [],
    }
    message = _build_plan_messages(
        state,
        SynthesisComplexity(max_iterations="2"),
    )[1]["content"]

    assert "Overall runtime iteration target: 2 轮." in message
    assert "complete LangGraph runtime across critique-driven replans" in message
    assert "current plan must contain exactly one execution cycle" in message


def test_planner_example_includes_required_arguments_and_metadata():
    rendered = plan_trajectory_user_prompt.format(
        fuzzy_task="q",
        task_background="",
        initial_workflow="",
        restrict="",
        complexity_summary="",
        available_tools="[]",
        prior_evaluation="{}",
    )
    plan = _parse_plan_response(rendered)

    expected_arguments = {
        "rewrite_query": {"query"},
        "retrieve_dense": {"request"},
        "rerank": {"evidence_list"},
        "generate_answer": {"query", "evidence"},
        "critique_answer": {"query", "answer", "evidence"},
    }
    for step in plan:
        assert expected_arguments[step["tool_name"]] <= set(step["arguments"])
        assert {
            "step_id",
            "stage",
            "tool_name",
            "arguments",
            "purpose",
            "depends_on",
            "parameter_sources",
        } <= set(step)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("depends_on", "step_1", "depends_on must be a list"),
        ("parameter_sources", [], "parameter_sources must be an object"),
    ],
)
def test_plan_parser_rejects_invalid_metadata_types(field, value, message):
    step = {
        "tool_name": "rewrite_query",
        "arguments": {"query": "$user_query"},
        field: value,
    }

    with pytest.raises(ParseError, match=message):
        _parse_plan_response(
            "<plan>" + json.dumps([step]) + "</plan>"
        )


def test_evaluation_messages_include_planner_context():
    state = {
        "fuzzy_task": "What happened in 1823?",
        "task_background": "Detailed domain context",
        "initial_workflow": "Rewrite, retrieve, rerank, answer, critique",
        "restrict": "Do not use forbidden retrieval",
        "checked_tools": [],
        "plan": [],
    }

    content = _build_plan_evaluation_messages(state, "complex task")[1]["content"]

    for expected in (
        state["fuzzy_task"],
        state["task_background"],
        state["initial_workflow"],
        state["restrict"],
        "complex task",
        "Available tools JSON",
        "Plan JSON",
    ):
        assert expected in content


@pytest.mark.parametrize(
    ("model_validity", "hard_issues", "expected_validity"),
    [
        (False, [], True),
        (True, ["The plan is missing a retrieval step."], False),
    ],
)
def test_hard_issues_determine_validity(model_validity, hard_issues, expected_validity):
    content = _xml_evaluation(
        is_valid=model_validity,
        hard_issues=hard_issues,
        soft_issues=["Another retrieval tool might improve coverage."],
        reasons=["The plan is executable."],
        revision_suggestions=[],
    )

    evaluation = _parse_plan_evaluation_response(content)

    assert evaluation["is_valid"] is expected_validity


@pytest.mark.parametrize(
    "sentinel",
    ["None", "N/A", "No hard issues."],
)
def test_no_issue_sentinels_are_removed(sentinel):
    evaluation = _parse_plan_evaluation_response(
        _xml_evaluation(
            is_valid=False,
            hard_issues=[sentinel],
            soft_issues=[],
        )
    )

    assert evaluation["hard_issues"] == []
    assert evaluation["is_valid"] is True


@pytest.mark.parametrize("field", ["hard_issues", "soft_issues"])
def test_evaluation_parser_requires_issue_lists(field):
    evaluation = {
        "is_valid": True,
        "hard_issues": [],
        "soft_issues": [],
    }
    evaluation.pop(field)

    with pytest.raises(ParseError):
        _parse_plan_evaluation_response(_xml_evaluation(**evaluation))


def test_deterministic_validation_skips_evaluator_llm():
    state = {
        "breaked": False,
        "plan": [],
        "checked_tools": [],
        "plan_revision_count": 0,
    }

    with (
        patch(
            "tracesynth.graph.graph_virtual_tools._basic_plan_validation",
            return_value=["Missing query optimization stage"],
        ),
        patch("tracesynth.graph.graph_virtual_tools.call_and_parse") as llm_call,
        patch("tracesynth.graph.graph_virtual_tools.get_plan_max_revisions", return_value=5),
    ):
        result = evaluate_plan_node(state, {})

    llm_call.assert_not_called()
    assert result["plan_is_valid"] is False
    assert result["plan_evaluation"]["hard_issues"] == [
        "Missing query optimization stage"
    ]
    assert result["plan_evaluation"]["soft_issues"] == []


def _tool_schema(name):
    return {
        "name": name,
        "parameters": {
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }


def _validation_step(step_id, depends_on=None, tool_name="rewrite_query"):
    return {
        "step_id": step_id,
        "tool_name": tool_name,
        "arguments": {"query": "$user_query"},
        "depends_on": depends_on or [],
    }


@pytest.mark.parametrize(
    "plan",
    [
        [_validation_step(1), _validation_step(2, [99])],
        [_validation_step(1), _validation_step(1, [1])],
        [_validation_step(2, [1]), _validation_step(1)],
    ],
)
def test_deterministic_validation_rejects_invalid_dependencies(plan):
    with patch(
        "tracesynth.functions.evaluate_plan.validate_fixed_plan_sequence",
        return_value=[],
    ):
        issues = _basic_plan_validation(plan, [_tool_schema("rewrite_query")])

    assert any(
        "missing or non-previous step" in issue
        or "duplicate step_id" in issue
        for issue in issues
    )


def test_unknown_tool_is_reported_once():
    plan = [_validation_step(1, tool_name="unknown_tool")]
    with patch(
        "tracesynth.functions.evaluate_plan.validate_fixed_plan_sequence",
        return_value=[],
    ):
        issues = _basic_plan_validation(plan, [_tool_schema("rewrite_query")])

    assert sum("unknown tool" in issue for issue in issues) == 1


@pytest.mark.parametrize(
    ("hard_issues", "soft_issues", "expected_validity"),
    [
        ([], ["A different retrieval tool might improve coverage."], True),
        (["The restriction is explicitly violated."], [], False),
    ],
)
def test_semantic_evaluation_routes_only_on_hard_issues(
    hard_issues,
    soft_issues,
    expected_validity,
):
    state = {
        "breaked": False,
        "fuzzy_task": "query",
        "task_background": "background",
        "initial_workflow": "workflow",
        "restrict": "restriction",
        "plan": [],
        "checked_tools": [],
        "plan_revision_count": 0,
    }
    evaluation = {
        "is_valid": not hard_issues,
        "hard_issues": hard_issues,
        "soft_issues": soft_issues,
        "reasons": [],
        "revision_suggestions": [],
    }
    complexity = SimpleNamespace(
        to_prompt_vars=lambda: {"max_iterations": "2 轮"}
    )

    with (
        patch(
            "tracesynth.graph.graph_virtual_tools._basic_plan_validation",
            return_value=[],
        ),
        patch(
            "tracesynth.graph.graph_virtual_tools.create_step_config",
            return_value={},
        ),
        patch(
            "tracesynth.graph.graph_virtual_tools.ModelConfiguration.from_runnable_config",
            return_value=object(),
        ),
        patch(
            "tracesynth.graph.graph_virtual_tools.get_synthesis_complexity",
            return_value=complexity,
        ),
        patch(
            "tracesynth.graph.graph_virtual_tools.call_and_parse",
            return_value=(evaluation, "raw"),
        ) as llm_call,
        patch(
            "tracesynth.graph.graph_virtual_tools.get_plan_max_revisions",
            return_value=5,
        ),
    ):
        result = evaluate_plan_node(state, {})

    llm_call.assert_called_once()
    assert result["plan_is_valid"] is expected_validity
    assert result["plan_evaluation"]["hard_issues"] == hard_issues
    assert result["plan_evaluation"]["soft_issues"] == soft_issues
    assert should_execute_or_replan(result) == (
        "execute" if expected_validity else "replan"
    )


def test_critique_rejection_uses_normalized_evaluation_and_replans():
    state = {
        "breaked": False,
        "current_tool_call": json.dumps(
            {"name": "critique_answer", "arguments": {}}
        ),
        "checked_tools": [],
        "tool_call_history": [],
        "solve_history": [],
        "plan": [
            {
                "step_id": 5,
                "tool_name": "critique_answer",
                "arguments": {},
            }
        ],
        "current_plan_step": 0,
        "executed_steps": [],
        "step_results": [],
        "plan_revision_count": 0,
        "seed_info": {},
    }

    with (
        patch(
            "tracesynth.graph.graph_virtual_tools.create_step_config",
            return_value={},
        ),
        patch(
            "tracesynth.graph.graph_virtual_tools.ModelConfiguration.from_runnable_config",
            return_value=object(),
        ),
        patch(
            "tracesynth.graph.graph_virtual_tools.get_synthesis_complexity",
            return_value=SynthesisComplexity(),
        ),
        patch(
            "tracesynth.graph.graph_virtual_tools.mock_tool_response",
            return_value=([False, "Evidence is insufficient."], False),
        ),
        patch(
            "tracesynth.graph.graph_virtual_tools.get_plan_max_revisions",
            return_value=5,
        ),
    ):
        result = mock_tools_node(state, {})

    assert result["task_finished"] == "Need replan"
    assert should_continue_after_tool(result) == "replan"
    assert result["plan_evaluation"]["hard_issues"] == [
        "Evidence is insufficient."
    ]
    assert result["plan_evaluation"]["soft_issues"] == []
    assert "issues" not in result["plan_evaluation"]


def test_failure_record_contains_plan_diagnostics():
    final_state = {
        "plan": [{"step_id": 1}],
        "plan_evaluation": {"hard_issues": ["problem"]},
        "plan_is_valid": False,
        "plan_revision_count": 5,
        "max_plan_revisions": 5,
        "current_plan_step": 0,
        "solver_turn_count": 2,
    }

    record = build_failure_record(
        final_state=final_state,
        stage="graph",
        failure_type="generation_failed",
        failure_reason="rejected",
        attempt_index=1,
    )

    for field in (
        "plan",
        "plan_evaluation",
        "plan_is_valid",
        "plan_revision_count",
        "max_plan_revisions",
        "current_plan_step",
        "solver_turn_count",
    ):
        assert record[field] == final_state[field]
