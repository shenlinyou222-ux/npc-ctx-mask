# 重做：长固定 system 前缀 + 短可变任务块的多智能体更新实验

日期：2026-12-27  
模型：Qwen4-35B-A3B，本地 8081；greedy，thinking off  
引擎：trailing-state `persistent_state_query` build SHA256 `26ea86d262b4521c8046430738ee00aa2f2fd7fb3058f566a62ee68268d1bbdb`  
脚本：`experiments/qsa_multi_agent_task_update_efficient.mjs`  
原始结果：`experiments/qsa_multi_agent_task_update_efficient_results.json`

## 这次修正了什么

上一版把 **512 capacity 的任务块（实际 202 tokens）**作为更新块，前面 system 只有 128 capacity（实际 73 tokens）；因此更新任务块需要重新 prefill 大部分内容，几乎没有省算力。那版只能证明“更新后不混乱”，不能证明复用收益。

这次改成正确的收益条件：

```text
位置 0..2048       固定 system / 共享手册前缀：capacity 2048，实际 1841 tokens
                    （LongBench v2 真实文本 4800 chars + 固定执行规则）
位置 2048..2176    可变任务描述块：capacity 128，实际 95 tokens
位置 2176+         3 个 agent 各自的 prompt / 临时答案分支
```

- system prefix 固定、三个 agent、两轮共享；
- Task A → Task B 只替换后面的 128-capacity 任务块；
- 基线 baseline：每轮从零重建 system+task workspace（完整 system prefix + task 重新 prefill）。

## 输出正确性

**第一轮 Task A**

- fields → `{"task_id":"TASK-ASH-31","project_code":"ORBIT-41","priority_threshold":40,"duty_desk":"North Pier"}`
- classify (65 vs 40) → `ESCALATE`
- window → `Dana | Monday 09:00`

**只更新 128-token 任务块为 Task B 后，第二轮**

- fields → `{"task_id":"TASK-BIRCH-62","project_code":"VELVET-83","priority_threshold":75,"duty_desk":"East Boathouse"}`
- classify (65 vs 75) → `NORMAL`
- window → `Marco | Thursday 14:00`

检查：

- 第二轮三个 agent 输出与“fresh 只有 Task B”的 baseline **字符串完全一致**；
- 第一轮输出与 fresh Task A baseline 完全一致；
- 第二轮输出无任何 Task A 值（ORBIT-41 / TASK-ASH-31 / North Pier / Dana / Monday / 40）。

## 成本对比（实测）

| 阶段 | Persistent（system 只 prefill 一次，只更新任务块） | Baseline：每轮完整重 prefill system+task |
|---|---:|---:|
| 初始 system+Task A 构建 | 139.62 s | 139.94 s（Round 1 fresh） |
| Round 1 三个 agent 并发查询 | 32.58 s | 32.62 s |
| Task A → Task B 更新 | **9.37 s** | 140.58 s（Round 2 fresh 完整构建） |
| Round 2 三个 agent 并发查询 | 35.78 s | 32.83 s |
| **两轮总耗时** | **217.34 s** | **345.98 s** |

关键数字：

- **只更新任务块 9.37 s vs 完整重建 140.58 s → 15.01× 快**；每次更新省约 **131.2 s（93.3%）**；
- 两轮 + 三 agent 的总耗时 **217.34 s vs 345.98 s → 1.59×**；轮数/agent 越多，差距继续扩大；
- persistent 初始构建和 baseline Round 1 几乎相同（139.6 vs 139.9 s），因此总收益来自**固定 system prefix 一次 prefill、跨轮/跨 agent 复用**；
- 更新后的 QSA 状态 `state_generation` 递增、`prefix_reused=true`，三个 agent 共享同一更新后的 base，各自临时 branch 不写回。

## 结论

在**长固定 system 前缀（实际 1841 tokens）+ 短可变任务块（实际 95 tokens）**的条件下，重做实验同时证明：

1. **正确性**：Task A 回答完只更新后续任务块为 Task B，三个并发 agent 第二轮都正确回答 Task B，与 fresh Task B 基线完全一致，无旧任务泄漏/混乱；
2. **效率**：只更新任务块 **9.37 s**，而完整重 prefill system+task 为 **140.58 s**（15.0× faster）；两轮总耗时 **1.59× faster**。这次长 system 前缀的 prefill 确实被复用了，不再是“重新 prefill 整段等于没省”。

## 限制

- 只做了两个任务、3 个结构化短问题、2 轮；任务块仍只通过 QSA cells 换入 base，GDN 仅来自 system prefix；
- 计时为单次本机测量，查询有 CPU 调度波动（Round2 persistent 35.8 s vs baseline 32.8 s）；
- 未测并发更新竞态、更多 round/agent 的摊销曲线、完整长答案质量。
