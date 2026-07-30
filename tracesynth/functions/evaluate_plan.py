import json
import logging
from typing import Any, Dict, List


from tracesynth.functions.call_llms import ParseError
from tracesynth.functions.prompt import (
    plan_evaluation_system_prompt,
    plan_evaluation_user_prompt,
)
from tracesynth.graph.node_utils import (
    AgentState,
    validate_tool_call,
)
from tracesynth.functions.plan_trajectory import _extract_xml_json, _tools_for_prompt
from tracesynth.fixed_tools import validate_fixed_plan_sequence

logger = logging.getLogger(__name__)

_NO_ISSUE_SENTINELS = {
    "",
    "none",
    "n/a",
    "no hard issue",
    "no hard issues",
    "no execution-blocking issue",
    "no execution-blocking issues",
}


def _normalize_issue_list(
    issues: Any,
    field_name: str,
) -> List[str]:
    if not isinstance(issues, list):
        raise ParseError(f"plan_evaluation.{field_name} must be a list")
    if not all(isinstance(issue, str) for issue in issues):
        raise ParseError(
            f"plan_evaluation.{field_name} must contain strings"
        )

    normalized = []
    for issue in issues:
        stripped = issue.strip()
        if stripped.lower().rstrip(".") in _NO_ISSUE_SENTINELS:
            continue
        normalized.append(stripped)
    return normalized


def _parse_plan_evaluation_response(content: str) -> Dict[str, Any]:
    evaluation = _extract_xml_json(content, "plan_evaluation")
    if not isinstance(evaluation, dict):
        raise ParseError("plan_evaluation must be a JSON object")

    hard_issues = _normalize_issue_list(
        evaluation.get("hard_issues"),
        "hard_issues",
    )
    soft_issues = _normalize_issue_list(
        evaluation.get("soft_issues"),
        "soft_issues",
    )
    evaluation["hard_issues"] = hard_issues
    evaluation["soft_issues"] = soft_issues
    evaluation.setdefault("reasons", [])
    evaluation.setdefault("revision_suggestions", [])
    evaluation["is_valid"] = not hard_issues
    return evaluation


def _build_plan_evaluation_messages(
    state: AgentState,
    complexity_summary: str,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": plan_evaluation_system_prompt,
        },
        {
            "role": "user",
            "content": plan_evaluation_user_prompt.format(
                fuzzy_task=state["fuzzy_task"],
                task_background=state.get("task_background", ""),
                initial_workflow=state.get("initial_workflow", ""),
                restrict=state.get("restrict", ""),
                complexity_summary=complexity_summary,
                available_tools=_tools_for_prompt(state["checked_tools"]),
                plan_json=json.dumps(state.get("plan", []), ensure_ascii=False, indent=2),
            ),
        },
    ]


def _basic_plan_validation(plan: List[Dict[str, Any]], checked_tools: List[Dict[str, Any]]) -> List[str]:
    issues = validate_fixed_plan_sequence(plan)
    tool_names = {tool.get("name") for tool in checked_tools}
    seen_step_ids = set()
    for index, step in enumerate(plan):
        step_id = step.get("step_id", index + 1)
        if (
            isinstance(step_id, bool)
            or not isinstance(step_id, (int, str))
            or (isinstance(step_id, str) and not step_id.strip())
        ):
            issues.append(f"plan[{index}].step_id must be a non-empty string or integer")
        elif step_id in seen_step_ids:
            issues.append(f"plan[{index}] has duplicate step_id: {step_id}")

        depends_on = step.get("depends_on", [])
        if not isinstance(depends_on, list):
            issues.append(f"plan[{index}].depends_on must be a list")
        else:
            for dependency in depends_on:
                if (
                    isinstance(dependency, bool)
                    or not isinstance(dependency, (int, str))
                    or dependency not in seen_step_ids
                ):
                    issues.append(
                        f"plan[{index}].depends_on references a missing or "
                        f"non-previous step: {dependency}"
                    )

        if isinstance(step_id, (int, str)) and not isinstance(step_id, bool):
            seen_step_ids.add(step_id)

        tool_name = step.get("tool_name")
        if tool_name not in tool_names:
            issues.append(f"plan[{index}] references unknown tool: {tool_name}")
            continue
        # 把计划步还原为标准 tool_call，复用 Solver 的工具合法性校验规则。
        tool_call = json.dumps(
            {"name": tool_name, "arguments": step.get("arguments", {})},
            ensure_ascii=False,
        )
        is_valid, error = validate_tool_call(tool_call, checked_tools)
        if not is_valid:
            issues.append(f"plan[{index}] invalid tool call: {error}")
    return issues


parse_plan_evaluation_response = _parse_plan_evaluation_response
build_plan_evaluation_messages = _build_plan_evaluation_messages
basic_plan_validation = _basic_plan_validation
