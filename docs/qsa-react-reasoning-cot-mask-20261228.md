# 修正版真实 ReAct：只屏蔽隐藏 `reasoning_content`，保留可见回答/动作/观察

日期：2026-12-28  
模型：Qwen4-35B-A3B，本地 8081；greedy；thinking **on**（reasoning_content 与 visible content 分开）  
脚本：`experiments/react_reasoning_trace.py`、`experiments/react_reasoning_cot_mask_probe.mjs`  
结果：`experiments/react_reasoning_trace_results.json`、`experiments/react_reasoning_cot_mask_probe_results.json`

## 修正上一轮的问题

上一轮用 `enable_thinking=false` 的 Qwen4 跑 ReAct，模型把推理和阶段结论都写在 assistant 的 `Thought:` 文本里；我们把整个 `Thought` 段都当成 CoT mask 掉，连“Shirley Temple played Corliss Archer... Now find her government position”这类**高度浓缩的阶段回答**也一起屏蔽了。因此上一轮 `Shirley` 概率从 92.6%→62.8% 不能代表“只屏蔽隐藏 CoT、保留可见回答”的效果。

这一轮重跑了真实 ReAct：打开 thinking，Qwen4 的响应分开给出：

- `reasoning_content`：模型隐藏的原始思维链（**本轮要 mask 的全部 CoT**）；
- `content`：模型可见的回答（包含浓缩的阶段结论 + `Action: search[...]` / `Final Answer:`），**保留不 mask**；
- 工具返回的 `Observation`、系统指令、用户问题也都保留。

## 真实轨迹

仍是 HotpotQA validation row 1（bridge, hard，答案 Chief of Protocol），Qwen4 实际完成两轮搜索：

1. hidden reasoning：确认 *Kiss and Tell (1945 film)* 中 Corliss Archer 由 Shirley Temple 扮演，并回忆其政府历任职务；visible content：`Thought: I need to identify ...` + `Action: search[Kiss and Tell 1945 film Corliss Archer played by]` → Observation 返回包含 Shirley Temple 的真实 HotpotQA 段落；
2. hidden reasoning：54 chars（`Now, find Shirley Temple Black's government positions.`）；visible content：`Thought: Corliss Archer was played by Shirley Temple, who later had a career in public service...` + `Action: search[Shirley Temple government positions ambassador Chief of Protocol]` → Observation 返回 Shirley Temple 段落（含 Chief of Protocol）；
3. 模型随后给出最终答案（含 Shirley Temple 与 Chief of Protocol）。

## Mask 设置

- QSA view 共 **852 cells**：system 96 / question 24 / reasoning_0 176 / visible_0 52 / obs_0 216 / reasoning_1 12 / visible_1 44 / obs_1 232；
- hidden segments 仅 `reasoning_0`、`reasoning_1`；visible 0/1（浓缩阶段结论 + Actions）、obs 0/1、system、question **全部保留**；
- 同一 final-answer prompt、同一串 greedy token 强制进入 full / masked 分支，比较 12 个 next-token 分布；
- 与上一版一样，只 mask QSA KV cells；两条分支 clone 自同一个 joint-prefill view，GDN state 仍保留全量上下文。

## 结果

生成 12 token：`Final Answer: Shirley Temple (Black), who played Corl`；**10/12 步 top-1 相同**。

关键步骤：

| step | full top-1 token | top1 一致 | p_full(top1) | p_masked(top1) | TVD |
|---:|---|:---:|---:|---:|---:|
| 0–4 | `Final Answer: Shirley Temple` | 是 | — | — | 多数近 0；step3 `Shirley` p .8167→.7601，TVD .0938 |
| 5 | ` (` | 否 | .5909 | .0081 | **.6326** |
| 6 | `Black` | 否 | .3049 | .0002 | **.8054** |
| 7–11 | `), who played Corl` | 是 | — | — | <0.016 |

聚合：平均 **TVD=0.1297**、平均 **KL=0.6166**、平均 JS=0.4638；但差异高度集中在 step5–6 的中间名括注 ` (Black)`：

- full 分支更倾向写 `Shirley Temple (Black)`（` (` .591、`Black` .305）；
- masked 分支几乎不写这个中间名（` (` .008、`Black` .0002），`Black` 的 top-1 翻转；
- 核心答案实体 `Shirley Temple` 在前几步仍是 top-1，概率只是从 .817 降到 .760。

## 结论（修正后）

> **把隐藏 reasoning_content 全部 mask、但保留可见的阶段回答/动作/观察后，核心答案仍是 Shirley Temple，12 个生成 token 中 10 个 top-1 不变；但输出分布并非完全不变：模型显著更少写出中间名 `Black`，在该处出现 top-1 翻转（step5–6），并有 TVD 0.63/0.81 的集中差异。**

所以用户指出的问题成立：上一轮的概率骤降主要是因为把**可见的阶段回答**也一起 mask 了。修正后，屏蔽纯隐藏 CoT 的影响小得多，主要体现在具体表述/中间名等细节与置信度，而不是核心答案改变。

限制：1 个任务、2 个搜索步、12 token；只 mask QSA attention，GDN 状态未消融；只有一个真实 trace。
