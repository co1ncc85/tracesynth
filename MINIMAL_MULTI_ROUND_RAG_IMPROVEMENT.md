# TraceSynth 最小多轮 RAG 改进方案

## 1. 文件范围

只修改或新增：

```text
configs/tool_use_data_gen.yaml
tracesynth/graph/node_utils.py
tracesynth/graph/graph_virtual_tools.py
tracesynth/functions/mock_tools.py
tracesynth/functions/prompt.py
tracesynth/functions/resolve_plan_arguments.py  # 新增
```

不修改数据映射、`samples.py`、`fixed_tools.py`、`plan_trajectory.py` 和 `execute_plan.py`。

输入沿用现有字段，`context` 必须包含可识别的：

```text
doc1:
...
doc2:
...
doc3:
...
```

不新增 `context_chunks` 输入字段。

## 2. 配置

AgenticRAGTracer：

```yaml
synthesis:
  iteration_complexity:
    # 最多3次补检，可覆盖4个完整周期。
    max_iterations: "3"
  context_release:
    policy: "sequential_docs"

processing:
  max_plan_revisions: 4
  max_solver_turns: 50

evaluation:
  use_label_as_answer: false
```

其他数据集默认：

```yaml
synthesis:
  context_release:
    policy: "all"
```

`sequential_docs` 的周期数等于解析出的 `docN` 数量；`all` 不强制最低周期。

## 3. `node_utils.py`

在 `AgentState` 增加：

```python
context_chunks: List[Dict[str, Any]]
released_context_ids: List[str]
completed_retrieval_cycles: int
required_retrieval_cycles: int
max_retrieval_cycles: int
round_history: List[Dict[str, Any]]
```

## 4. `resolve_plan_arguments.py`

新增：

```python
def resolve_plan_arguments(
    arguments: Any,
    *,
    user_query: str,
    step_results: List[Dict[str, Any]],
) -> Any:
    ...
```

递归解析：

```text
$user_query
$step_N.output
$step_N.output.FIELD
```

要求：

- `$step_N.output` 返回当前轮对应步骤的 `tool_response`。
- `.FIELD` 读取嵌套字段。
- 只查当前轮 `step_results`，避免跨轮 `step_id` 冲突。
- 引用不存在时抛出明确异常，禁止继续传递占位符。

## 5. `graph_virtual_tools.py`

### 5.1 拆分 context

增加：

```python
def _split_numbered_context(context: str) -> List[Dict[str, Any]]:
    ...
```

匹配：

```python
r"(?im)^\s*doc\s*(\d+)\s*:\s*"
```

返回：

```python
[
    {"id": "doc1", "order": 1, "content": "..."},
    {"id": "doc2", "order": 2, "content": "..."},
]
```

按编号排序、忽略空文档；未匹配时回退为单个 `context` 文档。

### 5.2 初始化状态

读取：

```python
policy = (
    raw_config.get("synthesis", {})
    .get("context_release", {})
    .get("policy", "all")
)
```

初始化规则：

```python
if policy == "sequential_docs":
    chunks = _split_numbered_context(seed_info.get("context", ""))
    required_cycles = len(chunks)
else:
    chunks = [{
        "id": "context",
        "order": 1,
        "content": seed_info.get("context", ""),
    }]
    required_cycles = 1

_, max_iterations = parse_range(
    get_synthesis_complexity(run_config).max_iterations
)
max_cycles = max_iterations + 1
```

若 `required_cycles > max_cycles`，在图执行前报配置错误。

写入 `initial_state`：

```python
"context_chunks": chunks,
"released_context_ids": [],
"completed_retrieval_cycles": 0,
"required_retrieval_cycles": required_cycles,
"max_retrieval_cycles": max_cycles,
"round_history": [],
```

### 5.3 逐轮开放

```python
current_cycle = state["completed_retrieval_cycles"] + 1
visible_count = min(current_cycle, len(state["context_chunks"]))
visible_chunks = state["context_chunks"][:visible_count]
```

结果：

```text
第1轮：doc1
第2轮：doc1+doc2
第3轮：doc1+doc2+doc3
第4轮：doc1+doc2+doc3+doc4
```

`all` 策略直接开放完整 context。`released_context_ids` 使用集合并集更新，不能因同轮 dense/sparse 重复计数。

### 5.4 解析工具参数

`execute_plan_node()` 构造 `tool_call` 前执行：

```python
resolved_arguments = resolve_plan_arguments(
    step.get("arguments", {}),
    user_query=state["fuzzy_task"],
    step_results=state.get("step_results", []),
)
```

解析失败时调用 `build_failure()`。

### 5.5 信息权限

调用 `mock_tool_response()` 时按工具传参：

| 工具 | 可见信息 |
|---|---|
| Query 优化 | Query、world state、上轮 critic |
| Retrieval | 当前开放 context，不含 label |
| Post Retrieval | 实际 evidence、world state |
| `generate_answer` | 已召回 evidence，不含 label/完整 context |
| `critique_answer` | 真实答案、evidence、完整 context、label |

### 5.6 critic 门控和路由

必须先门控，再将 critic 返回写入 `solve_history`、`tool_call_history` 和 `step_results`：

```python
completed_cycles = state["completed_retrieval_cycles"] + 1

if completed_cycles < state["required_retrieval_cycles"]:
    critique_passed = False
    critique_text = (
        "Current evidence is incomplete. Revise the query and "
        "retrieve additional supporting evidence."
    )
```

路由：

```text
未达到 required_cycles     → Need replan
达到后且 critic=false      → Need replan
达到后且 critic=true       → 结束
达到 max_cycles 仍然失败   → build_failure
```

### 5.7 轮次历史

每次 critic 完成后追加：

```python
round_history.append({
    "round": completed_cycles,
    "released_context_ids": list(state["released_context_ids"]),
    "plan": list(state.get("plan", [])),
    "step_results": list(state.get("step_results", [])),
    "answer_attempt": current_answer,
    "critique_passed": critique_passed,
    "critique_text": critique_text,
})
```

更新：

```python
"completed_retrieval_cycles": completed_cycles,
"round_history": round_history,
```

重规划时允许清空当前轮状态，因为前轮已保存在 `round_history`，累计工具结果仍在 `tool_call_history`。

### 5.8 落盘

主任务 JSONL 字段不变，只在 `more_info.json` 增加：

```python
"completed_retrieval_cycles": final_state.get(
    "completed_retrieval_cycles", 0
),
"required_retrieval_cycles": final_state.get(
    "required_retrieval_cycles", 1
),
"released_context_ids": final_state.get(
    "released_context_ids", []
),
"round_history": final_state.get("round_history", []),
```

不重复写入完整 `context_chunks`。

## 6. `mock_tools.py`

修改接口：

```python
def mock_tool_response(
    cfg,
    query,
    tool_description,
    history_interactions,
    complexity=None,
    *,
    visible_context: str = "",
    reference_context: str = "",
    oracle_label: str = "",
):
    ...
```

按 `tool_name` 选择 prompt：

```python
if tool_name in RETRIEVAL_TOOL_NAMES:
    prompt = retrieval_tool_user_prompt.format(...)
elif tool_name == "generate_answer":
    prompt = answer_generation_tool_user_prompt.format(...)
elif tool_name == "critique_answer":
    prompt = answer_critique_tool_user_prompt.format(...)
else:
    prompt = generic_pipeline_tool_user_prompt.format(...)
```

禁止所有工具继续共用包含完整 context 和 label 的 prompt。critic 返回格式仍为 `[bool, str]`。

## 7. `prompt.py`

拆分：

```python
retrieval_tool_user_prompt
answer_generation_tool_user_prompt
answer_critique_tool_user_prompt
generic_pipeline_tool_user_prompt
```

要求：

```text
Retrieval
  只能从 visible_context 返回证据；
  不得看到 label 或未开放文档。

Answer generation
  只能使用真实 evidence；
  不得看到 label 或完整 context；
  证据不足时不得猜测。

Critic
  使用真实答案、evidence、完整 reference context 和 label；
  检查正确性、grounding 和证据完整性；
  反馈证据缺口，但不得泄露标准答案；
  保持 [bool, str] 输出。

Query/Post Retrieval
  Query 优化使用上轮 critic 反馈修改 Query；
  Post Retrieval 只处理实际 evidence。
```

## 8. 验收标准

3hop：

```text
completed_retrieval_cycles == 3
round_history 长度 == 3
前2轮 critic=false，最后1轮 critic=true
最终开放 doc1、doc2、doc3
存在不同的 Query 和答案尝试
```

4hop：

```text
completed_retrieval_cycles == 4
round_history 长度 == 4
前3轮 critic=false，最后1轮 critic=true
最终开放 doc1、doc2、doc3、doc4
存在不同的 Query 和答案尝试
```

通用检查：

```text
Retrieval/Generate prompt 不包含 label
Retrieval 看不到未开放文档
Generate 只使用实际 evidence
Critic 参数不存在未解析的 $step_N.output
最终答案未被 label 覆盖
超过最大周期时明确失败
主任务 JSONL 字段保持兼容
```

## 9. 实施顺序

1. 新增并接入参数解析器。
2. 增加状态字段。
3. 实现 `docN` 拆分和逐轮开放。
4. 拆分 prompt 并隔离 context/label。
5. 实现 critic 门控、重规划和历史保存。
6. 使用 3hop、4hop 样本完成验收。

