# 真实多层 ReAct 任务：屏蔽上下文全部思维链前后的输出分布

> **修正说明（见 [修正版报告](QSA_REACT_REASONING_COT_MASK_2026-12-28.md)）**：本报告用 thinking off 的 ReAct 文本，将整个 `Thought:` 段（其中含浓缩的阶段回答）全部当 CoT mask 掉了；因此 `Shirley` 概率 92.6%→62.8% 不是“只屏蔽隐藏 CoT、保留可见回答”的效果。已用 Qwen4 原生分离的 `reasoning_content` / 可见 `content` 重跑，修正结论见新报告。

日期：2026-12-28  
模型：Qwen4-35B-A3B，本地 8081；thinking off；greedy  
引擎：`llama-server.exe` SHA256 `929071676a4b686ed0fd69aa9fd7aa118afdca5215f3a40df4b41d85a7571d8b`（新增 `cot_mask_logit_probe`）  
脚本：`experiments/react_hotpot_trace.py`、`experiments/react_cot_mask_probe.mjs`  
结果：`experiments/react_hotpot_trace_results.json`、`experiments/react_cot_mask_probe_results.json`

## 真实 ReAct 任务

- 数据集：**HotpotQA validation row 1**（bridge, hard）  
  Q: *What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?*  
  A: `Chief of Protocol`
- 本地检索工具：`search[query]` 从该题的 10 个真实 HotpotQA paragraphs 中按真实词项/IDF 检索返回 top-2；
- 用 Qwen4 实际跑 ReAct 循环（不是手写轨迹）：
  1. `Thought: I need to find out who played Corliss Archer...` → `Action: search[Kiss and Tell film Corliss Archer actress]` → Observation：`Kiss and Tell (1945 film)` 等；
  2. `Thought: Shirley Temple played Corliss Archer... now find what government position...` → `Action: search[Shirley Temple government position career]` → Observation：`Shirley Temple` 段落，含 *Chief of Protocol of the United States*；
  3. 模型进入 `Final Answer`（实际答案列出多个外交职务，包含正确答案 Chief of Protocol）。
- 共 2 次搜索、2 个真实 Thought 段（22 / 27 tokens）、2 个 Action、2 个 Observation。

## CoT 屏蔽探针

把 ReAct trace 编译为一个 context workspace（system 108 + question 24 + thoughts 24/28 + actions 16/12 + observations 216/180 = **608 cells**）。然后对比：

- **full**：所有段可见；
- **masked**：把全部 `Thought` 段的 QSA KV cells unshare（`thought_0` 132..156、`thought_1` 388..416），Actions / Observations / system / question 全部保留；
- 同一个最终请求 prompt、同一串 greedy token 强制进两条分支，比较 next-token 分布 8 步。

**注意**：这是 QSA KV attention mask；`cot_mask_logit_probe` 两条分支克隆的是同一个联合 prefill view，GDN recurrent state 都保留全量上下文（本次没有消融 GDN 中的 CoT 贡献）。

## 结果

8 个 greedy 生成 token：`Final Answer: Shirley Temple, who played`；**8/8 步 top-1 相同**。但分布并非完全不变：

| step | token | top1 一致 | p_full(top1) | p_masked(top1) | KL(full‖mask) | TVD |
|---:|---|:---:|---:|---:|---:|---:|
| 0 | `Final` | ✓ | 0.9977 | 0.9341 | 0.0595 | 0.0638 |
| 1 | ` Answer` | ✓ | 1.0000 | 0.9999 | 0.00005 | 0.0001 |
| 2 | `:` | ✓ | 0.9999 | 0.9999 | 0.00001 | 0.0000 |
| 3 | ` Shirley` | ✓ | **0.9256** | **0.6282** | **0.2459** | **0.2992** |
| 4 | ` Temple` | ✓ | 1.0000 | 0.9998 | 0.00008 | 0.0001 |
| 5 | `,` | ✓ | 0.8128 | 0.8387 | 0.0286 | 0.0397 |
| 6 | ` who` | ✓ | 0.9820 | 0.9921 | 0.0048 | 0.0101 |
| 7 | ` played` | ✓ | 0.9989 | 0.9996 | 0.0004 | 0.0006 |

聚合：

- 平均 **KL = 0.0424**，平均 **TVD = 0.0517**，平均 JS = 0.0568；
- 最大变化不在首 token，而在 **answer entity token ` Shirley`**：TVD **0.2992**，top-1 概率从 **92.56%** 掉到 **62.82%**（仍保持 top-1）；
- step0 `Final` TVD 6.38%、p from .9977→.9341；其余多数 token 的分布差异 <1%。

## 结论

**屏蔽上下文里所有先前的 Thought，并没有改变前 8 个生成 token 的 top-1（8/8 一致）；但输出分布不是零变化。**

- 在关键的 answer entity 位置（` Shirley`），CoT masked 后概率从 92.56% 降到 62.82%，TVD 0.299、KL 0.246——这是明显的不确定性增加/分布偏移；
- 整体平均 TVD 0.052，说明平均只是小幅，但某些关键位置变化很大；
- 所以在这条真实多层 ReAct 任务上，**行为/答案 token 没变，不能说输出分布完全不受影响；屏蔽 CoT 会让关键答案 token 的置信度明显下降**。
- **答案事实并不依赖 Thought**：Observation 0 已写明 *Kiss and Tell (1945 film) ... starring Shirley Temple as Corliss Archer*；Observation 1 也写明 *Shirley Temple ... served as Chief of Protocol of the United States*；Action 查询本身也保留了检索线索。因此 masked 分支仍能从 Observations/Actions 得到答案，top-1 不变正说明这一点。`Shirley` 概率下降是去掉两段 Thought 对关键实体的重复/摘要强调后的置信度变化，不是“事实被删了”。另注意本次只 mask QSA attention，GDN 状态仍在两条分支中保留全量上下文。

## 限制

- 只测了 1 个 HotpotQA bridge 任务、2 个 Thought 段、8 个生成 token；未测完整答案长度/最终准确率；
- 只 mask QSA attention 中的 Thought 段；GDN state 仍包含全部上下文，因此不是“彻底从所有状态删除 CoT”的消融；
- `react_hotpot_trace_results.json` 中实际 ReAct 最终回答列举了多个外交职务（包含正确答案 Chief of Protocol），不是单独回答一个职位。
