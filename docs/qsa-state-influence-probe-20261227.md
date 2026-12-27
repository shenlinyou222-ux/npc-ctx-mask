# 前部状态块“短暂使用后自然被忽略”假设：因果探针首轮统计

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `404801EFE4141381D1417D2E65FF0329E1C91FCA6DBBB4E229DECE1E4D349029`（新增 `qd_last_logits` 与 `state_influence_probe`，PID 10340）  
模型：Qwen4-35B-A3B，thinking off  
脚本：`experiments/qsa_state_influence_probe.mjs`  
原始结果：`experiments/qsa_state_influence_probe_dummy_results.json`

## 探针方法

由于当前 QSA 构建没有直接导出每层 softmax 注意力权重，先做**因果块反事实探针**：

- 固定前缀 `prefix:fixed` 192-token capacity；前部状态块 `state:probe` 128-token capacity；状态块在固定位置 0..128；
- 每个 episode 只更新 state block（真实独立 replace），然后同步 persistent base；
- 在同一个 prompt 上跑两条 teacher-forced 分支：
  - **with-state**：base 带当前状态块 QSA cells；
  - **dummy-state**：把状态块同样位置/容量/128 cells 替换成 neutral dummy 状态块（单独 workspace 实际 prefill 128 cells），**cells 数量、位置、prefix、prompt 完全相同**，只改变状态块内容；
- 同一 greedy token 在每个 step 喂给两条分支，取 next-token logits 比较：KL(with||dummy)、JS、TVD=½Σ|p−q|、top-1 是否一致。
- 若状态内容不再被使用，两条分支的 next-token 分布应趋于相同（TVD≈0）。这测的是**状态内容对输出的因果影响**，不是 raw attention 权重本身。

## 结果（8 个 episode，每 episode 40 生成步）

| Episode | 类型 | peak TVD | 平均 TVD (step≥5) | TVD≥0.05 步数 | 最后 TVD≥0.01 步 |
|---|---:|---:|---:|---:|---:|
| tool_result_then_handoff_v1 | brief_state | 0.984 | 0.279 | 31/40 | 39 |
| tool_result_then_handoff_v2 | brief_state | 0.978 | 0.253 | 30/40 | 38 |
| budget_parameter_then_plan_v1 | brief_state | 0.556 | 0.124 | 21/40 | 37 |
| budget_parameter_then_plan_v2 | brief_state | 0.229 | 0.080 | 22/40 | 39 |
| specialist_conclusion_then_handoff_v1 | brief_state | 0.992 | 0.251 | 27/40 | 38 |
| specialist_conclusion_then_handoff_v2 | brief_state | 0.997 | 0.312 | 24/40 | 39 |
| control_state_not_needed | 不应使用状态（weather） | 0.501 | 0.089 | 19/40 | 37 |
| control_repeated_use | 持续使用状态（access code） | 0.680 | 0.127 | 22/36 | 35 |

聚合（6 个 brief_state episodes）：

- 平均 peak TVD = **0.789**（中位 0.984）
- step≥5 平均 TVD = **0.217**
- 平均 **25.8 / 40** 步 TVD ≥ 0.05
- 平均最后显著步（TVD≥0.01）在 **38.3 / 40**

## 结论：这一轮**没有证明**“一次/数次后自然不再使用”

如果假设成立，状态块在首次使用之后应迅速变为 TVD≈0；实际在 40 步生成中，brief_state 的 TVD 持续显著，最后一步仍大多 ≥0.01。甚至 control_state_not_needed（weather 问题，根本不需要状态）也出现了非零影响（19/40 步 ≥0.05）。

因此当前可说的更准确结论是：

> **在 Qwen4-35B-A3B 的这个设置下，前部状态块在 40 步生成过程中并没有自然被注意力“丢掉”；其内容持续影响 next-token 分布。用户提出的“短暂使用后自然忽略”假设没有被这轮因果探针支持，至少在 synthetic 40-token 续写中没有。**

## 限制

- 这是**因果影响探针**（block content swap），不是 raw QSA softmax weights；它回答“若换掉这块内容，输出分布是否改变”，不是“QSA 给这块多少注意力概率”。
- 只有 8 个 episode（6 brief_state + 2 controls），每 episode 40 tokens，Qwen4 单模型、thinking off、greedy、一个短 prefix；统计描述性，不是跨任务/跨模型的普遍规律。
- controls 设计仍有局限：`control_repeated_use` 的 dummy 分支没有相同状态内容，模型可能因为“找不到状态”改变行为；`control_state_not_needed` 的非零 TVD 也说明 state 内容会影响风格/上下文，不等于任务相关使用。
- 之前使用“删除状态 cells”的初步探针也有上下文长度/布局混杂，本报告主表使用 same-extent dummy swap；旧结果保留为 `qsa_state_influence_probe_results.json`，不作主证据。

## 对架构的影响

1. **不能**凭当前结果宣称可以在一次/几次使用后直接把前部状态块 mask 掉或复用，而“不影响后续计算”；因果影响仍明显。
2. 如果后续要把某块 mask/回收，必须先显式验证该视图/任务下的无害性，或者采用真正的注意力路由/强制屏蔽并测质量损失。
3. 下一步需要：
   - 直接在 QSA/attention kernel 中导出每层对状态块的 attention weight，验证 raw attention 是否也衰减；
   - 扩大任务分布：更长生成（100–500 tokens）、更多真实 agent/tool traces、不同 prefix/state 内容位置、thinking on；
   - 测“显式 mask 状态块后继续生成”的质量变化，确定安全屏蔽时点，而不是假设自然冷却。
