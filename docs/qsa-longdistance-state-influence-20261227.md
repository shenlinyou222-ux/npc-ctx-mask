# 长距离下前部状态块的因果影响：512 / 1024 / 2048 / 4096-token 前缀实测

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `404801EFE4141381D1417D2E65FF0329E1C91FCA6DBBB4E229DECE1E4D349029`（含 `state_influence_probe` + same-extent dummy 状态对照）  
模型：Qwen4-35B-A3B，thinking off，greedy  
脚本：`experiments/qsa_state_influence_longdistance.mjs`  
原始结果：`experiments/qsa_state_influence_longdistance_results.json`、`experiments/qsa_state_influence_distance4096_results.json`

## 设计（这次确实把状态块放到远距离之前）

```text
state:probe      位置 0..128            （真实 20 tokens，静置，不再更新）
prefix:fixed     位置 128..128+L        （固定前缀，容量 L）
prompt           qpos = 128+L
```

- 状态块只写入一次；做完之后不再 replace，不在询问前更新它；
- 在状态块与问题之间放容量 **L = 512 / 1024 / 2048** 的固定前缀，真实前缀 tokens 分别 **423 / 839 / 1700**（其余为 padding）；总上下文分别约 640 / 1152 / 2176 cells；
- 两个 prompt：
  - `tool_result_then_handoff_v1`：先用一句话读状态块（部署版本/Canary），然后写泛化交接文，**不再引用状态**；
  - `control_state_not_needed`：天气+士气，完全不需要状态；
- 每个条件 teacher-force 24 个 greedy token，在同一位置用同容量 neutral dummy 状态块作为反事实；
- 逐 token 比较 next-token 分布：TVD（0=无影响，1=完全不同的预测）。

## 结果

| 前缀容量 L（真实 tokens） | 条件 | 平均 TVD | step≥5 平均 TVD | 峰值 TVD | TVD≥0.05 步数 | 最后 TVD≥0.01 步 |
|---|---:|---:|---:|---:|---:|---:|
| 512（423） | tool_result→handoff | **0.422** | **0.421** | 0.986 | 21/24 | 23 |
| 512（423） | weather 控制 | 0.119 | 0.105 | 0.530 | 11/24 | 21 |
| 1024（839） | tool_result→handoff | **0.377** | **0.328** | 0.989 | 19/24 | 19 |
| 1024（839） | weather 控制 | 0.118 | 0.083 | 0.543 | 16/24 | 22 |
| 2048（1700） | tool_result→handoff | **0.423** | **0.422** | 0.982 | 21/24 | 22 |
| 2048（1700） | weather 控制 | 0.153 | 0.135 | 0.587 | 15/24 | 23 |
| **4096（3492）** | **tool_result→handoff** | **0.427** | **0.432** | 0.991 | 21/24 | 22 |
| 4096（3492） | weather 控制 | 0.138 | 0.138 | 0.414 | 15/24 | 23 |

初始真实 prefill 用时（随容量变大）：L=512 57.0s、L=1024 109.0s、L=2048 208.4s、**L=4096 368.1s**；state replace/sync 不参与此前距离（状态只写一次，之后静置）。

## 解读

- **补测到 L=4096（真实前缀 3492 tokens，总上下文约 4224 cells）**：相关任务平均 TVD 仍 **0.427**、step≥5 平均 **0.432**、峰值 0.991，24 步中 21 步 ≥0.05；weather 控制仅 0.138。状态块只写入一次、整段长前缀期间静置不更新；prompt 位于 qpos=4224。
- 状态块与问题之间相隔 **3492 个真实 tokens / 4096 个位置**，并且状态块在放好之后**没有再更新**；在 `tool_result→handoff` 条件下，换掉状态内容仍使后续 next-token 分布平均变化 **TVD≈0.43**，24 步中有 21 步 ≥0.05，到最后一步（step 22）仍有 ≥0.01 的影响。
- 长距离并没有让影响如“快速变冷”假设那样掉到接近 0；从 L=512 到 L=4096，平均 TVD 大致维持 0.38–0.43（4096 甚至略高，非单调下降）。
- 不需要状态的 weather 控制也有 0.12–0.15 的背景影响，但明显低于 brief_state 的 0.38–0.42；说明因果探针能区分“任务相关状态使用”和一般风格影响，而状态内容在长距离后仍对相关任务有明显因果作用。
- 因此在本机这个 Qwen4-35B-A3B / QSA 构建上，**在 512–2048 tokens 距离内，状态块没有因为位置远而自然失去影响**；把“早期状态块已经被稀疏注意力自然丢弃”作为不使用显式 mask 的理由在本实验里不成立。

## 仍需注意

- 这仍是**因果影响探针**（same-extent dummy state swap），不是 raw QSA softmax 权重；我们尚未直接读取每层 attention weight。
- 最长补到了 **4096-token 前缀 / 真实 3492 tokens（总上下文约 4224 cells）**，仍没有观测到自然冷却；还没有测 8K / 16K / 32K；Qwen4 自身上下文 98K，仍未到极限；如果假设是“数万 token 才衰减”，还要继续扫更长距离。
- 只测 2 个 prompt、单模型、greedy、thinking off；未覆盖真实多轮工具调用与不同内容类型。
- padding 的容量固定为 L，真实前缀 tokens 少于 L；位置距离按容量计算。

## 下一步

1. 继续 L=8192/16384/32768（若硬件时间允许；4K 已补测并仍高），判断是缓慢衰减还是长平台；
2. 直接导出 QSA indexer/attention 对状态块各层的权重，与因果 TVD 曲线对照；
3. 在真实 agent 多轮流程中，状态更新后加入大量无关工作，再测显式 mask 状态块前后的答案变化。
