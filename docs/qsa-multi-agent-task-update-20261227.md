# 多 Qwen4 智能体：系统提示后长任务描述块更新为另一任务，会不会输出混乱？

日期：2026-12-27  
模型：Qwen4-35B-A3B（本地 8081）；thinking off；greedy  
引擎：`llama-server.exe` SHA256 `26ea86d262b4521c8046430738ee00aa2f2fd7fb3058f566a62ee68268d1bbdb`（新增 trailing-state `persistent_state_query`：fixed prefix 可在前、可变任务块在其后）  
脚本：`experiments/qsa_multi_agent_task_update.mjs`  
原始结果：`experiments/qsa_multi_agent_task_update_results.json`

## 布局（这次按 system prompt → 任务描述块 的顺序）

```text
positions   0..128      固定 SYSTEM PROMPT prefix（实际 73 tokens，容量 128）
positions 128..640      长 TASK DESCRIPTION 块（实际 202 tokens，容量 512）
positions >= 640        三个 agent 各自的 user prompt / 临时答案分支
```

- 固定前缀 `prefix:system` 只 prefill 一次；
- 任务块 `state:task` 重新独立 prefill 并换入 base；
- 第一轮三个 agent 的 prompt 都是简单 user 消息，**system prompt 不再出现在 Prompt 里，而是在 base 的固定前缀 KV 中**；
- 三个 agent 共享同一个持久 base；每个 `persistent_state_query` clone 到自己的临时 branch，答案不写回。

## 任务块

**Task A（第一轮）**

- task_id `TASK-ASH-31`
- project_code `ORBIT-41`
- priority_threshold `40`
- duty_desk `North Pier`
- escalation_contact `Dana`
- review_window `Monday 09:00`

**Task B（第一轮全部回答完后，只 replace 这一个任务块）**

- task_id `TASK-BIRCH-62`
- project_code `VELVET-83`
- priority_threshold `75`
- duty_desk `East Boathouse`
- escalation_contact `Marco`
- review_window `Thursday 14:00`

三个并发 agent：

1. `agent_fields`：返回 `{task_id, project_code, priority_threshold, duty_desk}` 的 JSON；
2. `agent_classify`：value=65，返回 `ESCALATE` 或 `NORMAL`（A 阈值 40 → ESCALATE；B 阈值 75 → NORMAL）；
3. `agent_window`：返回 `<escalation_contact> | <review_window>`。

## 结果

### 第一轮（Task A）

| agent | 输出 | qsa 状态 |
|---|---|---|
| agent_fields | `{"task_id":"TASK-ASH-31","project_code":"ORBIT-41","priority_threshold":40,"duty_desk":"North Pier"}` | state gen 1 |
| agent_classify | `ESCALATE` | state gen 1 |
| agent_window | `Dana | Monday 09:00` | state gen 1 |

三个并发请求总 wall 45.4 s；首个请求建立 base（`base_rebuilt=true`），后两个 `prefix_reused=true`、共享同一 state gen 1。

### 任务块 replace → Task B

`isolated_compile replace` 只真实 prefill 任务描述块：**44.8 s**（容量 512；实际 202 tokens）。

### 第二轮（同一个 workspace，base 已从 gen 1 更新到 gen 2）

| agent | 输出（更新后） | 输出（fresh workspace 只有 Task B） | 一致？ |
|---|---|---|---|
| agent_fields | `{"task_id":"TASK-BIRCH-62","project_code":"VELVET-83","priority_threshold":75,"duty_desk":"East Boathouse"}` | 同名 JSON | **完全一致** |
| agent_classify | `NORMAL` | `NORMAL` | **一致** |
| agent_window | `Marco | Thursday 14:00` | `Marco | Thursday 14:00` | **一致** |

- 第二轮三个 agent 均 `prefix_reused=true`、`state_generation=2`；
- 第一轮 A 的值（`ORBIT-41 / TASK-ASH-31 / North Pier / Dana / Monday / 40`）在第二轮输出中 **零出现**；
- 第二轮三个输出与“从没看过 Task A、fresh 只有 Task B”的 workspace **字符串完全一致**；
- 三个并发第二轮请求 wall 42.7 s；fresh baseline 3 个并发请求 wall 44.5 s。

## 结论

**在这套 Qwen4 persistent-base 设计中，第一轮回答完后把系统提示后面的长任务描述 KV 块原地 replace 成另一任务，三个并发 agent 的第二轮输出没有混乱、没有 Task A 残留，且与 fresh Task B 基线完全一致。**

原因：

- 更新时先把旧 state 区间 `128..640` 的 QSA cells 从 persistent base unshare/移除，再 share 新 Task B 块的 cells；固定 system prefix `0..128` 不变；
- 第一轮每个 agent 的 prompt/答案都在自己的临时 branch 上，生成结束就释放，不回写 base；
- 第二轮每个 agent clone 同一个更新后的 base，各自独立 decode，结果不共享/不污染。

## 限制

- 任务块容量 512，实际 202 tokens（“长任务描述”但并非超长）；只测了一个 A→B 更新、3 个短结构化问题；
- 任务块通过 `qd_share` 只把 QSA cells 换入 base；persistent base 的 GDN 来自固定 system prefix，不包含 computed 任务块的 GDN 状态（与原 persistent_state_query 的设计一致）；这在本直接读取任务字段的任务上结果正确，但不能外推到需要任务内容进入 GDN 长链推理的情况；
- 没测多轮连续更新、冲突更新、并发更新时读旧/新 generation 的竞态、完整长答案和任务正确率。
