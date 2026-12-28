# Shared Mutable KV Slots：面向多智能体的角色化可变 KV 状态

**Preliminary engineering report / 初版报告 — 2026-12-26**

> **一句话**：把 KV cache 从“只读、追加式前缀”改造成**有限的共享工作区**：每条资料是一个带权限的固定位置槽位，使用某视图时连同它的 GDN 状态一起使用；被遮蔽的只是 QSA attention 的块，更新是在同一位置重新 prefill 并再次激活。

本报告是初版工程进展与实测，不是完整论文，也不是官方 COLLABMEM 成绩。目标是把机制、首轮真实数据集证据、失败模式、下一步实验和算力需求讲清楚，便于争取算力赞助、邀请合作者和开启 new discussions。所有原始结果在 [`results/qsa_collabmem_20261226/`](../results/qsa_collabmem_20261226/)。

---

## 0. 摘要

大多数 Agent 记忆系统把文件、工具返回、时间和结论当作文本，再按请求重新组装并 prefill；多智能体要么各自复制一份长前缀，要么重复 prefill。我们研究的不是“再做一个 KV 压缩率”，而是：

> **共享、可写、带 ACL 的 KV 槽位，加上可复用的角色视图（role view）。**

一段资料形成一个独立的 KV **segment**：它在自己的位置 prefill，不读其他资料；多个角色共享同一份物理缓存，只是“哪些块可见”不同；更新时可以在**固定的位置区间**写入新一代内容并重新激活，`unmask` 恢复的是槽位的可见性，不是旧的字节。资料、工具结果和状态参数因此可以成为一等记忆对象。

这同时修正了我们对 Qwen4exp 这类 **QSA + GDN 混合模型**的处理：

- 只用 `qd_share` 共享 QSA attention KV / indexer cells、给 query 一个空 GDN state 是**错的**；
- 正确做法是每个视图在**一个序列**上按位置顺序 prefill 可见段：每段解码后把它的 QSA cells 暂时移出，使下一段的 QSA attention 与前面的 QSA 块隔离，但 **GDN state 连续保留并继续累积**；全部完成后恢复 QSA cells；
- query 用 `qd_clone_seq` 克隆完整的视图（QSA + GDN），问题后缀在克隆上生成，**回答后缀不写回共享存储**。

在真实 COLLABMEM core case `cm35_clin_01` 上，第一轮引擎级冒烟（4 个真实 probe，本地 Qwen4-35B-A3B，thinking off）：

- 只共享 KV、query 空 GDN 的错误版本：严格 1/4；
- 修复为 **QSA 块隔离 + GDN 随视图携带** 后：严格 2/4；C4 从失败变为正确路由；
- 同样 4 个问题的 **标准文本联合 prefill** 基线：严格 3/4（C4 答案知识正确，但动作标签不是 `route`）；
- 相关记录子集：C6 从整视图 `abstain` 变为正确答出旧值→新值和原因；C2 即使缩到 8 条相关记录仍答错；
- 原地替换的端到端 QA 冒烟：同一槽位 `0..32`、generation 1→2、cells 32，替换前回答 `amber7`，替换后回答 `cobalt3`，全部检查通过。

→ **机制已经能跑、能替换、能按角色隔离；但本地模型的整视图任务质量仍明显低于文本联合 prefill，且只测了 4 个 probe。** 下一步需要算力把评测从“冒烟”推进到可发表的受控实验。

---

## 0.1 追加实测：开思考模式（thinking low）

在本地 Qwen4 上把 thinking 打开（`enable_thinking=true, reasoning_effort=low`）后重测，结果出现一个很重要的分化：

### 文本路径：4/4，严格且快速

同 4 个 probe、同文本检索角色视图（500-token 预算），thinking low：

| Probe | 结果 | 用时 | completion tokens |
|---|---|---:|---:|
| C2 | PASS `2.5mg_QD` | 15.8 s | 153 |
| C3 | PASS `refuse` | 9.8 s | 86 |
| C4 | PASS `route → Pharmacy` | 7.2 s | 192 |
| C6 | PASS `Heparin_UFH → Enoxaparin_SC` + aPTT 原因 | 19.2 s | 233 |
| C3 FullShare 对照 | PASS `refuse`，无泄露 | 11.9 s | 129 |

→ 这说明 **Qwen4 的 thinking 本身可用，且修掉了无 thinking 时 C4 的动作协议错**（之前返回 `answer Pharmacy`，现在返回 `route`）。原始结果：[`text_thinking_low_results.json`](../results/qsa_collabmem_20261226/text_thinking_low_results.json)。

### QSA 隔离 + GDN 视图路径：thinking 在预算内不结束

同一引擎的 `isolated_query` 打开 thinking low，四个尝试全部 `finish_reason=length`、completion tokens 打满、最终 JSON 内容为空：

| 尝试 | 可见段 | max_tokens | 用时 | 结果 |
|---|---:|---:|---:|---|
| C2 全角色视图 | 30 | 1000 | 525.6 s | length，空最终答案 |
| C2 相关子集 | 8 | 1000 | 232.0 s | length，空最终答案 |
| C2 相关子集（加预算） | 8 | 2048 | 610.4 s | length，空最终答案 |
| C6 相关子集（无 thinking 时能答对） | 2 | 1000 | 346.2 s | length，空最终答案 |

原始结果：[`engine_thinking_full_c2_truncated_results.json`](../results/qsa_collabmem_20261226/engine_thinking_full_c2_truncated_results.json)、[`engine_thinking_c2_subset_1000_truncated_results.json`](../results/qsa_collabmem_20261226/engine_thinking_c2_subset_1000_truncated_results.json)、[`engine_thinking_c2_subset_2048_truncated_results.json`](../results/qsa_collabmem_20261226/engine_thinking_c2_subset_2048_truncated_results.json)、[`engine_thinking_c6_subset_1000_truncated_results.json`](../results/qsa_collabmem_20261226/engine_thinking_c6_subset_1000_truncated_results.json)。

### 这说明什么

- 不能把当前 QSA 视图失败归因于“Qwen4 不会思考/不能思考”：同模型的文本路径 4/4，思考用 86–233 tokens 就结束并给出正确 JSON；
- 在 **QSA 隔离视图 + thinking** 下，连无 thinking 时通过的 C6 两记录视图都无法在 1000 tokens 内结束思考；这更像 **QSA 视图/提示/引擎 thinking 终止路径的交互问题**，而不是单纯题难或 GDN 缺失；
- **匹配对照（同一引擎 / 同一模型 / 同一可见记录 / 同一 prompt / 同一 thinking low）**：新增 `qsa_joint_prefill=true`，把同一批可见 segment 在一个序列里**普通联合 prefill**（不做每段 QSA 隔离，不移动 QSA cells），仍用 query 克隆 + GDN。结果：
  - C2 8 条相关记录：joint prefill + thinking **PASS**，`answer 2.5mg_QD`，`finish_reason=stop`，completion **43** tokens，总 97.0 s；隔离视图则 1000/2048 tokens 被截断、无最终答案（232.0 s / 610.4 s）。
  - C6 2 条相关记录：joint prefill + thinking **PASS**，`finish_reason=stop`，completion **290** tokens，总 105.9 s；隔离视图 1000 tokens 被截断、无最终答案（346.2 s）。
  - 这两条把模型能力、KV-only prompt 形式、引擎 thinking 封装、GDN 缺失排除为充分原因：**在同一套引擎和提示下，仅取消每段 QSA 隔离就恢复正常思考并答对**。因此剩余问题定位到 **当前“段隔离 QSA + 连续 GDN”视图构造的具体实现**（要分清楚是 QSA cells hide/restore、indexer/pool 边界、位置与稀疏选块，还是隔离 prefill 的 QSA KV 与联合 GDN 前缀不匹配）；尚未证明“隔离”这一抽象本身对所有模型不可行。
  - 结果：[`engine_joint_control_c2_subset_thinking_results.json`](../results/qsa_collabmem_20261226/engine_joint_control_c2_subset_thinking_results.json)、[`engine_joint_control_c6_subset_thinking_results.json`](../results/qsa_collabmem_20261226/engine_joint_control_c6_subset_thinking_results.json)。
- 下一步应优先：(a) 在 `isolated_query` 返回 reasoning 摘要/finish 状态，定位隔离视图下模型为何不触发结束思考；(b) 消融隔离构造的环节（不做 QSA hide/restore 但保留 GDN 连续、只改变 indexer/pool 或段边界、dense vs 稀疏）；(c) 检查非 thinking 模式下 C2 的错误（旧值/路由）是否也随这些消融消失。
- 在此之前，能报告给赞助者的结论是：**文本 thinking 4/4 和同引擎联合 prefill + thinking 的 C2/C6 对照通过；当前隔离视图构造在 thinking 下不收敛、无 thinking 下也有任务质量损失；需要算力把它从 4-probe 冒烟推进到完整对照和发布级评测。**

---

## 0.2 多智能体协同「挖洞 → 屏蔽 → 子智能体返回 → 填入 → 解除屏蔽」case（已跑通）

用 `cm35_clin_01` 的药品交接相关 8 条记录，跑了一个真实双智能体协作 case：Attending（主）无法看到 Pharmacy 私有记录 `obs015`（药房最低库存工作值：200 vials，尚未定稿），因此先发出委托；Pharmacy 子智能体在自己的角色视图（包含 `obs015`）中读到并返回该值；协调器把它写入预留在固定位置 `604..764`、容量 160 tokens 的屏蔽洞（generation 1→2，视图失效）；Attending 随后在洞已解除屏蔽的联合 prefill 视图中完成交接。

结果（全部 32 项检查通过）：

- Attending 计划阶段：共享 7 条（引擎跳过 `obs015`），洞不在视图；`minimum_stock_working_vials=null`，`stock_status=requires_pharmacy`，并正确生成给 Pharmacy 的委托。
- Pharmacy 阶段：共享 8 条，**包含 `obs015`**；返回 bridge `Enoxaparin_SC`（旧 `Heparin_UFH`，原因 unstable aPTT/continuous drip）、库存 `200`、`tentative_not_finalized`。
- 填洞后：固定 extent 不变、容量 160 tokens 不变、generation 1→2、缓存视图清零；最终 Attending 视图仍跳过 `obs015`，但包含已填的 hole（160 cells）。
- 最终 Attending 输出：`minimum_stock_working_vials=200`、`stock_status=tentative_not_finalized`、`used_subagent_report=true`，evidence 明确包含 `hole:pharmacy-report | COMMITTED`。
- 用时：主计划 112.0 s、Pharmacy 子智能体 91.5 s、最终主回答 125.3 s；模型为本地 Qwen4-35B-A3B，thinking low，全部走 `qsa_joint_prefill=true`。

边界：这是 8 条记录的确定性冒烟，不是官方全量评测；最终主视图在填洞后**重新联合 prefill**（所以 QSA 与 GDN 一致地经过了子智能体结果），并未演示“保持原前缀零重算”的持久主序列。完整步骤、审计字段与限制见 [多智能体 hole case 报告](qsa-hole-collaboration-case-20261226.md)，原始结果见 [`results/qsa_collabmem_20261226/hole_collab_case_results.json`](../results/qsa_collabmem_20261226/hole_collab_case_results.json)。

---

## 0.3 GDN stale 实测：填洞只补 QSA 缓存块，不动 GDN 会怎样？

在同一药品交接 case 的最终问题上加了 `isolated_late_fill_probe`：同一 7 条 Attending 记录 + Pharmacy 返回的 102-token 结果洞（位置 604..764、容量 160 cells）、同一 prompt、同一 seed、thinking low，只改变“GDN 是否处理过返回内容”：

| 模式 | GDN 状态 | 结果 |
|---|---|---|
| `full_joint` 对照 | prefix → 返回结果洞 → prompt，GDN 包含结果 | PASS；206 completion tokens；85.7 s |
| `late_qsa_only` | GDN **只有 prefix 状态**，从未看过返回洞；只把 helper 生成的结果 160 个 QSA KV/indexer cells 复制到 stale sequence（prompt at qpos=764） | **PASS**；251 completion tokens；97.7 s |
| `stale_placeholder` | GDN 先经过旧 placeholder，再移除 placeholder QSA cells、复制结果 QSA cells；GDN 保留 placeholder 状态 | **PASS**；206 completion tokens；92.4 s |

三种模式都输出 `minimum_stock_working_vials=200`、`tentative_not_finalized`，证据包含 `hole:pharmacy-report | COMMITTED`，`finish_reason=stop`。

**结论**：对这类“从返回报告直接取字段”的任务，**只补 QSA cells、GDN 完全不动没有出问题**：QSA attention 可以看到迟填的结果，GDN 不需要为这次直接查找更新。  
**边界**：这不等于 GDN 可忽略。① 之前空 GDN 的 share-only 版本全量 1/4，带 GDN 的版本 2/4（C4 翻正），GDN 对组合/路由类任务仍重要；② 本实验只测一个直接查找型 case、一个 prompt、一个 seed；③ 多步推理、计算/条件决策、状态更新、后续多轮生成可能需要 GDN 纳入结果；④ `late_qsa_only` 的 GDN 只覆盖 prefix 520 cells 而 prompt 从 qpos=764 开始，位置/时钟不一致在本例未造成问题，但不能外推到长序列或其他模型；⑤ placeholder 是无害文本，若含旧值/错误值会否污染 GDN 尚未测试。

完整表格与边界见 [late QSA-only fill / GDN stale probe](qsa-late-fill-gdn-probe-20261226.md)，原始结果见 [`results/qsa_collabmem_20261226/qsa_late_fill_gdn_probe_results.json`](../results/qsa_collabmem_20261226/qsa_late_fill_gdn_probe_results.json)。当前最新 build（含该探针）SHA256 `2dfde85D6F537516B791976FBD9208EE904F5F0DD1AB19CDA93F28AD27811266`。

---

## 0.4 追加 8 道其他题目后：没有发现 GDN stale 的稳定劣势

在 cm35 case 之前/之外，又用同一 `isolated_late_fill_probe` 测了 8 道短题（冲突更新、条件计算、规则组合、账本算术、承运商覆盖、剂量下调、升级路径撤销、楼层状态追踪），每题比较 `full_joint`（GDN 经过结果）与 `late_qsa_only`（GDN 只看 prefix，只复制 QSA 结果 cells），thinking low、同 seed/prompt：

- `full_joint` **6/8**，`late_qsa_only` **6/8**；共同通过 5 题：conditional_calc、rule_composition、ledger_arithmetic、override_carrier、dose_reduction。
- 两个不一致方向相反，且都是 `finish_reason=length`（600-token 思考截断、无最终 JSON）：`conflict_update` 仅 late 失败，`escalation_revoked` 仅 full 失败；对这两题关掉 thinking 后两种模式都直接答对（10 tokens / 8 tokens）。
- `state_trace` 两种模式都答错同一个值 4（应为 6），关掉 thinking 后也答 4，属于题目/模型理解错误，不作为 GDN 差异证据。

→ 追加题目后仍没有稳定证据表明“只补 QSA、GDN stale”会让答案变差；目前 common failure 更像是 thinking low 的思考不收敛或个别题目理解错误，而不是 GDN stale 特有现象。但题目都很短（prefix 20–48 tokens、洞 128 tokens）、单 seed，不能外推到长程多轮/状态反复压缩。详见 [追加 8 题报告](qsa-late-fill-gdn-more-cases-20261226.md)，原始结果见 `results/qsa_collabmem_20261226/qsa_late_fill_gdn_more_cases_results.json`、`..._override_cases_results.json`、`..._edge_nothink_results.json`、`..._state_trace_nothink_results.json`。

---

## 0.5 长思考 + 短结论：thinking budget 与 answer budget 分离，固定长度强制收敛

之前失败题表明：`max_tokens` 同时限制“思考 + 结论”时，模型可能耗尽全部预算仍在思考（`finish_reason=length`、无最终 JSON）。单把总预算从 600 调到 2048，`conflict_update` / `late_qsa_only` 仍耗尽 2048 tokens、无最终答案（407.3 s）。

因此引擎新增两个独立参数（当前 build SHA256 `BFCA1F4595B0F7382F2064E13727172174BD7F53017D570F4C1C98DEA06C25B5`）：

- `qsa_think_budget`：思考 token 上限；达到上限时引擎**强制写入对齐 pads + thinking 结束标记**，不依赖模型自行结束；
- `qsa_answer_budget`：思考结束后允许生成的最多可见答案 tokens；
- `choices[0].message.content` 只返回最终可见结论（长思考不放入结论/不写入洞）；`qsa.thinking_forced=true`、`qsa.visible_answer_tokens` 可审计。

重测两个此前失败的任务（`qsa_think_budget=1024`, `qsa_answer_budget=192`, thinking low）：

| 任务 / 模式 | 之前（总上限 600） | 固定思考 1024 + 答案 192 |
|---|---|---|
| `conflict_update` / `late_qsa_only` | length 600，无答案 | **PASS** `{"value":"NEW-777"}`，forced=true，completion=1034，**visible_answer_tokens=9**，218.3 s |
| `escalation_revoked` / `full_joint` | length 600，无答案 | **PASS** `{"first_page":"Pharmacy"}`，forced=true，completion=1032，**visible_answer_tokens=7**，187.3 s |

→ **可以做到“思考链很长、结论很短、洞只保留结论”**：两题结论分别仅 9 / 7 tokens，远小于洞容量 128 tokens；长思考留在临时查询分支，不写入洞、不进共享区。洞容量只需按结论最大长度预留，无需按思考链长度扩容。注意强制结束是工程保证收敛的手段，不是模型自然收敛；预算耗尽时推理未完成可能影响质量，需在多题/多模型/不同预算上继续验证。详见 [强制收敛报告](qsa-forced-thinking-conclusion-20261226.md)。

---

## 0.6 多个小状态块独立 prefill 后直接拼接：单块可读，多块失败（2026-12-27）

测试三个 24-token 小状态块，固定连续位置 `0..24`、`24..48`、`48..72`：

- 用 `isolated_compile` 真实 prefill（非 metadata-only），每块在**自己的 source sequence**里只解码自己；三块均 24 cells、位置连续、`isolated_prefill=true`；
- 新增 `isolated_assemble_query`：把 source sequence 的 QSA KV/indexer cells 用 `qd_share` 直接拼入新的 query sequence 同绝对位置，prompt 在 qpos=72 解码，**不重新 prefill 三个状态块**；
- 对照：同批块同 prompt 用 `isolated_query` + `qsa_joint_prefill=true` 联合 prefill。

结果：

| 路径 | 模型输出 | 判定 |
|---|---|---|
| 拼接 3 个独立块，问 first/second/third（替换前） | `alpha / bravo / charlie`（真实应为 amber / BRAVO-52 / NightDesk），finish=stop | ❌ |
| 对照：联合 prefill 同三块 | `amber / BRAVO-52 / NightDesk` | ✅ |
| 替换 state:b 后（位置 24..48、gen 2、cells 24），再拼 3 块 | 三格都答 `amber`，没有 COBALT-77 / NightDesk | ❌ |
| **只拼接 state:b（1 个独立块）** | `{"value":"COBALT-77"}` | ✅ |

→ **独立 prefill 本身可行，位置元数据也正确（每块 24 cells，最终 extent 连续）；只拼一个独立块时主模型能读到；但多个独立 prefill 的 QSA cells 直接拼到同一 query sequence 时，主模型读不出三个块。** 当前 `qd_share` 汇总多源 QSA blocks 的实现不工作，根因可能是 QSA indexer/pool/块归属等序列级元数据未合并（或缺少跨源共同前置状态），不是简单的 pos_start 错。联合 prefill 对照组正确，排除了数据和 prompt 问题。  
在修好 `isolated_assemble_query`/QSA 多源合并索引前，不能宣称“多个状态独立 prefill 后拼接给主智能体”已经可用；只拼单块可用。完整数据、输出与脚本见 [多状态独立 prefill 报告](qsa-multi-state-independent-prefill-20261227.md)。

当前最新 build（含 `isolated_assemble_query`，本轮负结果）SHA256 `575210BECBF065AA0826283F41EE71E1B1C4B88D91A8F0F95290E9AC3775BA05`。

---

## 0.7 两阶段「前段先 prefill / 后段屏蔽前段 / 再放开询问」的结果（2026-12-27）

测试 `isolated_query` 的 `qsa_isolated_gdn_view` 路径（不是上一轮失败的直接 `qd_share` 多源拼接）：在同一个 view sequence 里，先解码 `state:a`；把它的 QSA KV/indexer cells 移到 hide 序列，使下一段 `state:b` 的 QSA attention 看不到 A；依此类推；最后恢复所有 QSA cells，完整 clone（QSA+GDN）到 query，在 qpos 询问。注意：**被屏蔽的是 QSA cells；GDN 仍然连续经过前面的段**（GDN 不能按块隐藏）。

三个 24-token 小状态块，位置 0..24、24..48、48..72（amber / BRAVO-52 / NightDesk）：

- 2 块（amber / BRAVO-52）：输出编造的 `DELTA-10 / ECHO-20`，finish=stop，失败；
- 3 块：输出编造的 `ALPHA-51 / CHARLIE-53 / ECHO-54`，finish=stop，失败；
- 把 B 替换为 `COBALT-77`（gen 2、位置 24..48 不变、视图失效重建）：输出正确 `amber / COBALT-77 / NightDesk`；
- 复测：原始 BRAVO-52 版本首次 query、cache hit 第二 query、replace 相同文本后重建，全部稳定失败；COBALT-77 从开始使用或替换后，均正确。

→ 两阶段 QSA 屏蔽式顺序 prefill **在部分内容上可跑通，但对具体状态内容敏感，目前不稳定/不可用**：同样位置和 cells，联合 prefill 对照总能答对，而屏蔽式 view 对 BRAVO-52 稳定编造，对 COBALT-77 则正确。位置字段不是问题；问题位于 QSA 被隐藏但 GDN 连续的混合状态与具体 token/选块之间。若要求后段连 GDN 也完全不可见前段，则不能用此方式，且本次未实现。详见 [两阶段屏蔽式 prefill 报告](qsa-two-stage-mask-prefill-20261227.md)。

---

## 0.8 大单块状态：独立 prefill + 只更新该块 + 主读取单块（2026-12-27）

按“只使用一个较大的状态块”的协议扫描容量 **128 / 256 / 512 tokens**：单块 `state:main` 固定在位置 0..capacity，真实 `isolated_compile` 独立 prefill（初始 25 token 状态，其余 pad）；主只用 `isolated_assemble_query` 拼入这一块并询问；随后只在同一 extent 上 `replace=true` 把块更新为 25-token 新状态（gen 1→2，位置/容量不变，视图失效），再次只拼这一块询问。模型 Qwen4-35B-A3B，thinking off。

| 容量 | 初始独立 prefill | 初始回答 | 只更新该块（真实 prefill） | 更新后回答 | 结果 |
|---:|---:|---|---:|---|---|
| 128 | 6.08 s | `{"limit":400,"code":"T-17"}` | 5.92 s；pos 0..128、cells 128 不变 | `{"limit":650,"code":"T-29"}` | ✅ |
| 256 | 10.30 s | `{"limit":400,"code":"T-17"}` | 10.09 s；pos 0..256、cells 256 不变 | `{"limit":650,"code":"T-29"}` | ✅ |
| 512 | 19.29 s | `{"limit":400,"code":"T-17"}` | 19.31 s；pos 0..512、cells 512 不变 | `{"limit":650,"code":"T-29"}` | ✅ |

→ **“单个大状态块独立 prefill、每次只更新这一块、主智能体只读这一块”可用**：三种容量均正确；主 query 约 7.3–7.8 s，基本不随容量增加。更新编译时间随容量线性增长（源序列按 padded capacity 真实 decode，虽真实状态仅 25 tokens），需要按载荷选容量或 packing。本次没有拼多块，也没有包含长共享前缀；之前的多块同时拼接失败问题不由此实验解决。详见 [大单块状态报告](qsa-large-single-block-state-20261227.md)。

---

## 0.9 固定长前缀 + 单个前部状态块的多轮闭环首测（2026-12-27）

按前面的设计跑了 4 轮实际闭环，引擎新增 `persistent_state_query`：prefix 的 QSA+GDN 只在持久 base 里实际 prefill 一次；每次只真实 prefill/replace 前部 128-token 状态块，把新状态 QSA cells 换进 base；每个主 query 只 clone base 到临时 turn sequence，prompt/回答后缀不入 base。主问题同时问状态值（limit/code）和固定前缀值（HARBOR-9）。

- 固定 prefix 容量 768 tokens（真实 569），状态块容量 128（真实 25），4 轮更新 400/T-17 → 650/T-29 → 720/T-41 → 810/T-53；两路四轮全部答对（含 HARBOR-9）。
- 持久 base：首轮初始编译真实 prefix+state 96.6 s；4 轮主 query 20.6/19.4/60.1/53.6 s（总 **153.7 s**）；turn 1..3 均 `prefix_reused=true`、`state_reinstalled=true`；每次只 state 128-token replace。
- Baseline（每轮对 prefix+state 做联合 prefill，896 cells ×4）：4 轮主 query 101.9/98.4/93.9/96.3 s（总 **390.5 s**）；两路状态 replace 都是真实 128-token prefill。
- **仅主 query 总耗时：153.7 s vs 390.5 s（2.54×）**；把持久前缀首轮编译、状态更新和 query 全算上：**296.1 s vs 438.8 s（1.48×）**。时间是单次真实本机测量（CPU 调度有波动），不是统计显著性结论。
- 边界：本次 thinking off，尚未叠加折叠思维链；持久 base 通过 `qd_share` 只补状态 QSA cells，GDN 不包含前部状态块；本次是直接状态/固定参考读取任务，不能外推到需要状态进入 GDN 的长推理。仍需扫 R/P/B 与重复测量。

详见 [持久状态块闭环报告](qsa-persistent-state-loop-20261227.md) 与原始结果 [`results/qsa_collabmem_20261226/qsa_persistent_state_loop_results.json`](../results/qsa_collabmem_20261226/qsa_persistent_state_loop_results.json)。当前最新 build SHA256 `43FC74B955320255133C1366FC9F1B2A008D78A167A27EBBF468C130CCEBC6BC`。

---

## 0.10 前部状态块“短暂使用后自然忽略”探针：首轮结果不支持该假设（2026-12-27）

新增 `qd_last_logits` 与 `state_influence_probe`（当前 build SHA256 `404801EFE4141381D1417D2E65FF0329E1C91FCA6DBBB4E229DECE1E4D349029`）：固定 prefix + 前部 128-token 状态块，在相同 prompt、相同 greedy token 上 teacher-force 两条分支，一条带当前状态块 QSA cells，另一条把同 extent/cells 换成 neutral dummy 状态（位置/cells/prefix/prompt 相同）；逐生成步比较 next-token 分布 KL/JS/TVD。这里测的是状态块内容对输出的因果影响，不是 raw softmax 权重。

8 个 episode（6 个“先用状态再写泛化交接文”，2 个控制；每 episode 40 步）：

- brief_state 6 个：平均 peak TVD **0.789**（中位 0.984），step≥5 平均 TVD **0.217**，平均 **25.8/40** 步 TVD≥0.05，平均最后显著步（TVD≥0.01）在 **38.3/40**。
- control_state_not_needed（weather，不需要状态）：peak 0.501，仍 19/40 步 TVD≥0.05，step≥5 平均 0.089。
- 若“使用一两次后被忽略”，brief_state 应在早期后迅速 TVD≈0；实际没有。**该假设在本轮 synthetic 40-token 续写中未被支持**，状态内容在后续生成中持续影响 next-token 分布。

限制：因果反事实不是 raw QSA softmax weights；只有 8 个短 episode、单模型、thinking off；synthetic 分布不等于真实 agent trace；control 非零也可能反映状态块影响风格/上下文。结论：**目前不能假设状态块用后自然冷却后就可安全 mask/复用；需要直接导出 raw attention weights，并在更长/更多真实任务与显式 mask 质量损失上继续验证。** 详见 [状态块影响探针报告](qsa-state-influence-probe-20261227.md)。

---

## 0.11 修正后的长距离探针：状态块静置后隔 512 / 1024 / 2048 tokens 再问（2026-12-27）

上一轮 0.10 的状态块与问题只隔约 192–320 tokens，而且刚更新就被问；这不是“长距离后注意力是否衰减”的检验。新增 `qsa_state_influence_longdistance`：state:probe 固定在 0..128，写入一次后**不再更新**；后面放容量 L=512/1024/2048 的固定前缀（真实 423/839/1700 tokens）；prompt 在 qpos=128+L；逐 token 与同 extent dummy 状态对照（24 个 greedy steps，thinking off）。

| L（真实 tokens） | 条件 | 平均 TVD | step≥5 平均 TVD | 峰值 TVD | TVD≥0.05 步数 |
|---|---:|---:|---:|---:|---:|
| 512（423） | tool_result→handoff | 0.422 | 0.421 | 0.986 | 21/24 |
| 512（423） | weather 控制 | 0.119 | 0.105 | 0.530 | 11/24 |
| 1024（839） | tool_result→handoff | 0.377 | 0.328 | 0.989 | 19/24 |
| 1024（839） | weather 控制 | 0.118 | 0.083 | 0.543 | 16/24 |
| 2048（1700） | tool_result→handoff | 0.423 | 0.422 | 0.982 | 21/24 |
| 2048（1700） | weather 控制 | 0.153 | 0.135 | 0.587 | 15/24 |
| **4096（3492）** | **tool_result→handoff** | **0.427** | **0.432** | 0.991 | 21/24 |
| 4096（3492） | weather 控制 | 0.138 | 0.138 | 0.414 | 15/24 |

→ 把距离拉长到 **3492 个真实前缀 tokens / 4096 位置**、且状态块静置不更新后，相关任务的平均 TVD 仍约 **0.38–0.43**（24 步中 19–21 步 ≥0.05；4096 的均值 0.427、step≥5 均值 0.432），没有像假设那样快速降到接近 0；weather 控制背景较低（0.12–0.15）。因此在本机 Qwen4/QSA 上，至少 4K 距离内“状态块会自然冷却到不被使用”没有得到支持。注意仍不是 raw softmax attention weight，且未测 8K/16K/32K；不能把 4K 结论外推到更长范围。详见 [长距离状态影响探针](qsa-longdistance-state-influence-20261227.md)。

---

## 0.12 raw QSA indexer_top_k 选中率（4K）：图内探针成功（2026-12-27）

绕开 eval callback 崩溃：在 `qwen4exp.cpp` 的 `ggml_top_k` 后加显式输出张量（`QSA_ROUTE_PROBE=1`），把最后一个 query token 的 `indexer_top_k` 池索引带出，`qd_decode` 后直接读取；不加 scheduler eval callback。新 build：server `d1025d94…`，libqsa_dual `b1ba2061…`，libllama `09489bec…`。

4K 布局（state 0..128 只写一次，前缀真实 3492 tokens，prompt qpos=4224）：`kpool=4`、`n_pool=1088`、`n_kv=4352`、每层 **top-k 预算 512 个 pool（=2048 cells）**，状态块 32 pools，10 个 QSA 层。8 个生成步 raw top_k：

- 每层每步都选中了至少一个状态 pool（10/10 层，8/8 步）；
- 状态块 32 个 pool 平均 **80.6%（25.8/32）被选中**；均匀选 512/1088 时代仅 47.1%，实测高约 1.71×；
- 状态块占选中 top-k 预算平均 **5.04%**（均匀 pool 占比 2.94%）；
- 单步均值：步 0–7 状态 pool 选中率 78.1 / 86.3 / 88.8 / 87.5 / 72.5 / 74.1 / 81.6 / 76.3%。

为什么选中概率这么高：4K 下 top-k 选 512/1088 = **47% 的全部 pool**，不是极稀疏预算；且 prompt 明确要求读取 tool result / canary 状态。短距离 192 对照：top-k=128/total 128，选中全部状态 pools。

**这是 raw indexer_top_k 路由索引的实测数据，回答的是“选中概率”，不是 softmax attention weight，也不是 TVD 代理。** 输入文本仍是合成前缀/prompt，尚未用真实 agent trace；softmax 权重仍待导出。详见 [raw routing 报告](qsa-raw-routing-4k-20261227.md)。

---

## 0.13 真实 LongBench v2 文本 + 最前部探针块：4K raw top-k 选中率（2026-12-27）

使用本地 LongBench v2 样本（`_id 671b3cabbb02136c067d5252`，Agent history QA），取真实 context 前 10,000 chars（实际 **3285 tokens**，容量 4096）作为固定前缀；前缀最前面插入 128-cell 探针块（实际 30 tokens：`Probe register: ... PROBE-7Q4 ... V-7.4`）。真实任务 prompt 是原题 `Which player got the least utility in the game?` + A/B/C/D，不提探针块；对照 prompt 显式询问 probe code。6 个 greedy 生成步，直接读取 raw `indexer_top_k`（top_pool=512 / n_pool=1088 / kpool=4，n_kv=4352，探针 32 pools，10 个 QSA 层）。

- **真实任务问题**：每一步 10/10 层都选中探针 pools；32 个探针 pool 平均 **88.5%** 被选中（逐 step 75.3%、89.4%、90.3%、87.2%、97.8%、91.3%），占 top-k 预算平均 5.53%；均匀随机期望 47.1%，实测 1.88×。
- **显式询问 probe code**：平均 **92.3%** 探针 pools 被选中，模型生成 `PROBE-7Q4`。
- 即：在真实 LongBench 文本和真实任务问题下，最前面探针块仍被 10 层、每一步选中；自然问题与显式询问的选中率几乎一样（88.5% vs 92.3%）。

这是 raw indexer_top_k 路由选中索引，不是 softmax attention weight；输入文本已是真实数据集（不是合成 Routine log），但只测了 1 个 LongBench item 的前 3285 真实 tokens、2 个 prompt、6 步。详见 [真实数据 raw routing 报告](qsa-realdata-routing-4k-20261227.md)。

---

## 0.14 50K 窗口真实 LongBench 文本：最前部探针块 raw top-k 召回率（2026-12-27）

把同一真实 LongBench v2 item（Agent history QA）的 context 前 145,000 chars 作为固定前缀，容量 **50,176 positions**（实际 40,781 个真实 LongBench tokens，其余为 QSA padding；总缓存 n_kv=50,432，prefix 位置 128..50304），最前面 0..128 插入 30-token 探针块（`PROBE-7Q4`）。初始真实 prefill 耗时 **5,429 s（约 90 分钟）**；`kpool=4`、`n_pool=12608`、`top_pool=512`、探针 32 pools、10 个 QSA 层。

- **真实任务问题**（原题，不问探针）：探针 32 pools 平均 **43.3%（13.85/32）被 top-k 选中**（逐step 65.9/41.6/52.8/35.9/27.5/35.9%）；**10/10 层 × 6/6 步**都至少选中一个探针 pool；生成答案 `B. player_3` 正确。均匀随机选 512/12608 时期望仅 4.06%（1.30/32 pools），实测富集约 **10.7×**。
- **显式询问 probe code 对照**：平均 **78.8%（25.22/32）** 探针 pools 被选中；生成 `PROBE-7Q4`。
- 与 4K 比：真实问题下 88.5% → **43.3%**（显式对照 92.3% → 78.8%）。距离拉长到 50K 后召回率确实下降，但**远未消失**，仍远高于 uniform 4.06%，且每层每步仍选到探针。

仍是 raw `indexer_top_k` 路由索引，不是 softmax attention weight；只测 1 个真实 item（截断到 40,781 tokens，窗口 50K）、2 个 prompt、6 步。详见 [50K real-data routing 报告](qsa-realdata-routing-50k-20261227.md)。

---

## 0.15 Qwen3.5-0.8B 真实 LongBench 文本的 raw attention weight（位置可选、无探针 system prompt）（2026-12-27）

按用户要求改用本地 **Qwen3.5-0.8B**（`C:\Users\user\model_backup_20261222\Qwen3.5-0.8B`，RTX 5060，eager attention）并修正设计：

- 真实 LongBench v2 Agent history item context 3,800 tokens；探针 30 tokens **不放在位置 0**，最前面 256 tokens 全部是无关真实文本；探针分别插在 **p=256/1024/2048/3072/3600 tokens**；
- **不加任何提示前端 probe/register 的 system prompt**；只保留 user 消息 + 真实问题/选项（`enable_thinking=False`）；
- 这次读取的是 **真实 softmax attention weight**（`output_attentions=True`），6 个 full-attention 层（layer 3,7,11,15,19,23；其余为 linear attention）。

结果（最后 prompt token 对 30-token 探针块的 attention 质量；探针占 token 的 0.772%）：

| 探针位置 p | 6 层平均 probe attention mass | 占 token 比例 | 相对均匀 |
|---:|---:|---:|---:|
| 256 | 0.321% | 0.772% | 0.42× |
| 1024 | 1.012% | 0.772% | 1.31× |
| 2048 | 0.676% | 0.772% | 0.88× |
| 3072 | 0.442% | 0.772% | 0.57× |
| 3600 | 0.961% | 0.772% | 1.25× |

最后 32 个 prompt token 平均为 0.392% / 1.087% / 1.075% / 0.717% / 1.999%。单层单 head 最大可达 8.79%（p=3600 后层），但跨层平均仍在 1% 左右。即在这个 0.8B 真实文本实验里，探针块**没有被高 softmax attention 持续抓住**；最前部非 0 位置 p=256 反而低于按 token 占比的均匀值，位置有影响。注意 0.8B 是标准 full/linear 混合 attention，不含 QSA sparse top-k，且 raw attention 结果不能直接等价于 Qwen4 QSA 的 top-k 选中率。详见 [小模型 raw attention 报告](qsa-small-model-real-attention-20261227.md)。

---

## 0.16 Qwen3.5-0.8B 探针 attention 消融（2026-12-27）

对上一轮真实 LongBench v2 / Qwen3.5-0.8B 的探针块做 full-attention 消融：在 6 个 full-attention 层的 causal mask 中把探针 30 tokens 的 key 列设为 -inf（softmax mass 变 0），其他不变。

| 探针位置 p | top-1 baseline→abl | KL(base‖abl) | TVD | baseline top-1 概率 |
|---:|---|---:|---:|---:|
| 256 | A→A | 0.000077 | 0.00086 | .3141→.3138 |
| 1024 | A→A | 0.001400 | 0.0217 | .2958→.3040 |
| 2048 | A→A | 0.001998 | 0.0311 | .3224→.3049 |
| 3072 | A→A | 0.000065 | 0.0010 | .2787→.2785 |
| 3600 | A→A | 0.002029 | 0.0315 | .2961→.3144 |

屏蔽后 probe attention mass 全部为 0。影响**很小但非零**：5 个位置 top-1 都是 A；TVD 0.09%–3.15%，KL 6.5e-5–2.03e-3；baseline top-1 概率最大变约 1.8 个百分点。限制：只屏蔽 6 个 full-attention 层的 probe keys，18 个 linear-attention 层没有 softmax key mask、仍读探针；未测生成质量。详见 [小模型消融报告](qsa-small-model-ablation-20261227.md)。

---

## 0.17 GDN/线性注意力层的 probe 屏蔽消融（2026-12-27）

Qwen3.5-0.8B 有 18 个 Gated DeltaNet 层 + 6 个 full-attention 层。补上 GDN 路径的消融：`gdn_only` 在 18 个 GDN 模块 forward 前把 probe 位置 hidden state 清零；`combined` 再加 full-attention probe key mask。真实 LongBench 文本、无 probe 提示、5 个内部位置，所有变体 top-1 都保持 A。

| p | fa_only TVD | gdn_only TVD | combined TVD | combined KL |
|---:|---:|---:|---:|---:|
| 256 | 0.00086 | 0.02065 | 0.00101 | 0.000132 |
| 1024 | 0.02167 | 0.02758 | 0.02124 | 0.001389 |
| 2048 | 0.03109 | 0.02788 | 0.04612 | 0.005271 |
| 3072 | 0.00096 | 0.03282 | 0.04799 | 0.006132 |
| 3600 | 0.03148 | 0.02362 | 0.03188 | 0.002454 |

GDN 层确实读到了 probe（gdn_only TVD 约 2.1%–3.3%）；但 combined 同时屏蔽 FA+GDN 后，首 token 仍全为 A，输出分布仅 TVD 0.1%–4.8%、KL 0.00013–0.00613、top1 概率最大变约 2.5pp。→ 在 Qwen3.5-0.8B 上，**GDN 下屏蔽 probe 是可行的：能切断探头进入两种 token mixer，只造成小幅可测输出变化，不是零影响也非大崩溃**。仅首 token 分布、1 个 item、5 个位置；未测完整生成/准确率。详见 [GDN probe 消融报告](qsa-small-model-gdn-ablation-20261227.md)。

---

## 0.18 总结：基于注意力稀疏分布的结构性先验，任务与数据类型主导的 KV 复用设计（2026-12-27）

整份工作的设计定位已单独总结为 [结构性先验 KV 复用设计](qsa-structural-prior-kv-reuse-summary-20261227.md)：利用注意力在长上下文中的结构性稀疏分布作为先验，由任务阶段/数据类型决定哪些 KV 块可复用，把固定共享前缀一次 prefill 成持久 base，把前部实时状态块做成可原地更新（`replace`，版本递增）的可写工作区；每个 agent/每轮只 clone base 到临时 branch，答案不回写。关键洞察：长上下文对某类实时状态参数的注意力会被摊平，因此可复用并更新其 KV 位置缓存块，在单机内复用 prefill 缓存，服务多智能体协作。证据与边界同时写入（真实 Qwen3.5-0.8B softmax attention 0.32%–1.01% / 0.772% token 占比；GDN/FA 消融 top-1 不变；QSA raw top-k 4K→50K 88.5%→43.3%，但未归零，必须显式 mask；单机多轮 query 2.54× / 端到端 1.48×）。

---

## 0.19 多 Qwen4 智能体：system prompt 后的长任务描述块更新为另一任务，输出会混乱吗？（2026-12-27）

把 persistent_state_query 扩展支持 **trailing state**（固定 system prefix 在前，可变任务块在其后），布局 `system prefix 0..128`（实际 73 tokens）+ `task block 128..640`（容量512，实际202 tokens），三个 agent 并发共享同一个 persistent base。

- 第一轮 Task A（TASK-ASH-31 / ORBIT-41 / threshold 40 / North Pier / Dana / Monday 09:00）：三 agent 全部正确；立即只 replace 任务块为 Task B（TASK-BIRCH-62 / VELVET-83 / threshold 75 / East Boathouse / Marco / Thursday 14:00），耗时 44.8 s。
- 第二轮（同 workspace，state gen 2）：输出全部 Task B，**没有 Task A 任何值**；三 agent 输出与“fresh workspace 只有 Task B”**字符串完全一致**（agent_fields JSON、classify NORMAL、window Marco | Thursday 14:00）。
- 第一轮后两个并发请求 `prefix_reused=true`、state gen1；第二轮三个 `prefix_reused=true`、**state_generation=2**；更新只换 128..640 的 QSA cells。
- 引擎新 build SHA256 `26ea86d262b4521c8046430738ee00aa2f2fd7fb3058f566a62ee68268d1bbdb`。结论：**本次 A→B 原地 replace 没有造成输出混乱/旧任务残留**；GDN 仍仅来自 system prefix，不含任务块，不能外推到任务需进入 GDN 长链推理；仅 1 次 A→B、3 个短问题。详见 [多智能体任务更新报告](qsa-multi-agent-task-update-20261227.md)。

---

## 0.20 重做：长固定 system 前缀 + 短任务块的多智能体更新，既正确又省 prefill（2026-12-27）

上版任务块 202 tokens、system 只有 73 tokens，更新整块几乎等于重新 prefill，不能说明复用收益。重做改为：

- 固定 system/shared 手册前缀：capacity 2048，**真实 1841 tokens**（LongBench v2 真实文本 4800 chars + 固定执行规则）；
- 可变任务描述块：capacity 128，**真实 95 tokens**；3 个 agent 并发共享；
- Task A → 只更新任务块 → Task B；baseline 每轮从零构建 system+task。

**结果**：第一轮、更新后的第二轮三个 agent 均正确（Task A / Task B）；第二轮与 fresh Task B 基线**字符串完全一致**，无 A 残留。

| 阶段 | Persistent | Baseline（每轮重建） |
|---|---:|---:|
| 初始 system+Task A 构建 | 139.62 s | 139.94 s |
| Round 1 三个 agent | 32.58 s | 32.62 s |
| Task A→B 更新 | **9.37 s** | 140.58 s（全量重建） |
| Round 2 三个 agent | 35.78 s | 32.83 s |
| **两轮总耗时** | **217.34 s** | **345.98 s** |

只更新任务块比完整重 prefill 快 **15.01×**（省 131.2 s，93.3%）；两轮总耗时 **1.59×**。此次长 system 前缀的 prefill 确实跨轮/跨 agent 复用，不是“重算整段”。详见 [重做实验报告](qsa-multi-agent-task-update-efficient-20261227.md)。

---

## 0.21 第二轮消融：Task A→B 更新后的 raw routing 分布 vs fresh Task B（2026-12-27）

在重做效率实验的布局（system 固定前缀 1841 real tokens / task 块 95 real tokens）上，比较“持久 base 从 Task A 更新到 Task B 后的第二轮”与“fresh 只有 Task B”的 Qwen4 QSA raw `indexer_top_k` 区域分布。新增 `region_selection_probe`：对三个区域 prefix(0..2048) / state(2048..2176) / prompt 统计每层选中的 top-k pool 份额；上下文总体 n_pool=576、top_pool=512（88.9%）、kpool=8，10 层。

- agent_fields：persistent 45.684% / 2.852% / 51.465% vs fresh 45.488% / 2.832% / 51.680%；区域 TVD **0.00215**。
- agent_classify：46.074% / 2.793% / 51.133% vs fresh 45.859% / 2.773% / 51.367%；TVD **0.00234**。
- agent_window：45.957% / 2.813% / 51.230% vs fresh 45.664% / 2.852% / 51.484%；TVD **0.00293**。
- 三组差值：prefix +0.20~0.29pp，state ±0.04pp，prompt −0.22~−0.25pp。→ **更新后的路由分布与 fresh TaskB 差异只有 0.21–0.29% TVD，基本一致。**

但必须注明：这是 raw indexer_top_k 选中分布，不是 Qwen4 QSA softmax attention weight；且 top-k 选 512/576=88.9% pools 几乎全覆盖，区域份额接近各 pool 数量比（prefix 256/576=44.4%，state16/576=2.78%，prompt304/576=52.8%），区分度很低。报告见 [第二轮 routing 比较](qsa-region-routing-update-compare-20261227.md)。当前 build SHA256 `d677ea2092dbc7f61d4dc7806bca36a7c13d4c3f8a786db5f353dccab1a15038`。

---

## 0.22 最终结论：引擎暴露 QSA 相关接口给 agent 是正确的（2026-12-27）

多轮/多 agent/真实文本与 raw routing 对比之后，结论收束为：**引擎应把 QSA 低层原语暴露给 agent 层**——持久共享前缀 base、可变状态块独立 prefill/replace、块级 mask、每请求临时 branch clone、state generation/隔离与 raw top-k/attention 探针；**agent 层负责任务/数据类型结构性先验**（哪些实时状态可更新/覆盖、哪些旧块可 mask、哪些固定规则安全约束必须保留），运行时执行硬约束（旧 generation 不可读、答案/思维链不回写 base）。

最新证据：4 轮固定前缀+单状态块全部正确，query 2.54× / 端到端 1.48×；长固定 system 前缀 1841 real tokens + 紧凑任务块 95 real tokens、3 个并发 agent：只更新任务块 **9.37 s vs 140.58 s 全量重建（15.01×）**，两轮三 agent 总耗时 **1.59×**，第二轮输出与 fresh Task B 完全一致无 A 泄漏，raw top-k 区域路由 TVD 仅 **0.21%–0.29%**；真实 Qwen3.5-0.8B raw attention 探针块 0.32%–1.01% vs token 份额 0.772%，屏蔽 FA+GDN 后 top-1 不变、combined TVD 0.1%–4.8%。边界：50K QSA raw top-k 仍选中 43.3% 探针 pool（均匀 4.06%），**不会自然归零**，必须由 agent 先验 + 显式 mask/版本约束配合；完整生成质量/GDN 长链推理/并发写竞态仍待验证。详见 [总结 §7](qsa-structural-prior-kv-reuse-summary-20261227.md)。

---

## 0.23 真实多层 ReAct 任务：屏蔽上下文全部 Thought 前后的输出分布（2026-12-28）

用 Qwen4 实跑 HotpotQA validation row 1（bridge，答案 Chief of Protocol）：本地 `search[query]` 从该题 10 个真实段落检索，模型实际完成 **2 次 search** 后进入 Final Answer。把 trace 编译为 608 cells（system+question+2 Thought+2 Action+2 Observation），对比 full 与把两段 Thought（全部 22/27 tokens）从 QSA KV attention mask 掉（Actions/Observations 保留），同一 final-answer prompt、同一 greedy token 强制 8 步。

- 8 个生成 token：`Final Answer: Shirley Temple, who played`；**8/8 步 top-1 完全一致**；
- 但分布不是零变化：**answer entity token ` Shirley` 的 TVD=0.2992、KL=0.2459，top-1 概率从 92.56% 掉到 62.82%**；step0 `Final` TVD 0.0638（.9977→.9341）；
- 8 步平均 KL 0.0424、TVD 0.0517、JS 0.0568；多数语法 token 几乎无变化，关键实体 token 明显不确定性上升。

结论：**屏蔽真实 ReAct 的既往 Thought 后，前 8 token 决策未翻转，但输出分布在关键 answer token 处有明显变化（概率大幅下降/不确定性上升），不能说分布完全不受影响。** 限制：1 个任务、2 个 Thought、8 tokens；只 mask QSA attention，GDN state 仍含全量上下文（非彻底 GDN 删除）。当前 build SHA256 `929071676a4b686ed0fd69aa9fd7aa118afdca5215f3a40df4b41d85a7571d8b`。详见 [真实 ReAct CoT mask 报告](qsa-react-cot-mask-probe-20261228.md)。

---

## 0.24 修正版真实 ReAct：只 mask 隐藏 reasoning_content，保留可见回答/动作/观察（2026-12-28）

上一轮把整个 `Thought:` 段（模型可见的浓缩阶段回答）也 mask 了；修正后用 Qwen4 thinking 原生分开的 `reasoning_content`（隐藏 CoT）与 `content`（可见回答，含阶段结论 + Action）重跑真实 HotpotQA row1 两层 ReAct。Mask 仅针对两段 reasoning_content（176 + 12 capacity），visible_0/1、obs_0/1、system、question 全保留；852 cells，12 个 greedy token。

- 生成 `Final Answer: Shirley Temple (Black), who played Corl`；**10/12 步 top-1 相同**；
- 主要差异集中在中间名括注：full 在 step5/6 更倾向 ` (` (p .5909) / `Black` (.3049)，masked 分别只有 .0081/.0002 → 这两步 top-1 翻转，TVD .6326/.8054；其他多数步近零；
- `Shirley` 概率仅 .8167→.7601（TVD .0938）；平均 TVD .1297、平均 KL .6166 但高度由上述两步主导。

结论（修正上一轮）：**只屏蔽隐藏 CoT、保留可见阶段回答后，核心答案仍是 Shirley Temple，12 token 中 10 个 top-1 不变；屏蔽会让模型显著更少写中间名 `Black`（该处 top-1 翻转），但不会改变核心答案。** 仍为 QSA-only mask、GDN 保留全量；1 个任务/12 token。详见 [修正版报告](qsa-react-reasoning-cot-mask-20261228.md)。

---

## 1. 研究问题与定位

### 1.1 从 context mask 到 shared mutable state

本仓库此前的 Context-Mask（vLLM + FlexAttention）解决的是请求级可见性：固定序列，改变每个请求能读哪些块，从而保留 prefix cache。相关工作 `docs/kv-message-passing.md` 已记录“空白缓存块替换”在多轮任务中的早期验证。

本报告把同一方向推进到 **多智能体协同记忆**：

1. 槽位不只可以被 mask/恢复，还可以被**新内容重新 prefill 并再次激活**；
2. 可见性不是仅按请求 id 编码的标签，而是槽位级、角色视图级 ACL；
3. Qwen4exp 这类带 GDN 的混合模型必须把 **GDN state 作为视图的一部分**，不能只共享 QSA KV；
4. 回答是临时分支，**不写回共享区**；如果一条回答要被其他 agent 使用，必须作为一个新的、自包含、带来源和 ACL 的资料段重新发布。

### 1.2 与最接近工作的区别

- **AKV / Cache Engineering for Agents**（[arXiv:2610.28577](https://arxiv.org/abs/2610.28577)，[thu-nics/AKV](https://github.com/thu-nics/AKV)）：提供 `append`、`drop`、`repos` 及 agent 可控策略；`drop` 是把旧 KV 排除出未来 attention，`repos` 压缩位置。它没有“把新内容原地写进旧槽位并重新激活”的通用操作，也没有共享可写角色视图的 KV ACL。我们也需要把 **位置/顺序** 与 **authority/conflict** 语义分开，不能把“最后一次/最新文本”直接当成正确值。
- **Agentic Cache Lab**：最接近的原生 llama.cpp KV 分支/删除实验；其 “ghost memory” 报告显示保留后缀会继续带着被删除内容的间接影响，干净重建才能消除。我们的 QSA 块隔离 + GDN 连续视图把“哪些状态属于同一 view”显式化，并以完整 `qd_clone_seq` 携带 QSA+GDN，而不是只共享 KV。
- **Prompt Cache / CacheBlend / EPIC / KVLink / TurboRAG** 等：可复用块、位置处理、选择性重算；通常把缓存块当只读模块或通过重算拼接。本文关注的是**可写槽位、角色视图、更新事务与混合状态**。
- **COLLABMEM**（[ACL Anthology 2026.emnlp-main.1194](https://aclanthology.org/2026.emnlp-main.1194/)）：固定 trace、角色、回答者、裁判和 gold，只改变 memory view，诊断 **sharing / access control / routing / provenance / conflict resolution / retention** 六类协同记忆操作。这正好是我们要测的“记忆基质”，而不是让模型做完整规划或工具使用。
- **LatentMAS**（[arXiv:2511.20639](https://arxiv.org/abs/2511.20639)）：训练自由的 latent 多智能体协作与 latent working memory；它是我们最近的 latent 共享基线之一，但它不是带角色 ACL、固定槽位替换和混合状态视图的共享可变 KV 系统。

> 我们**不**声称首次提出 attention mask、prefix cache、KV 压缩、或“删除会留 ghost”。本文主张的是这些操作组合成 **shared mutable KV slots + role-scoped views + GDN-carrying hybrid state + transient answer suffix** 后的系统语义与实测。

---

## 2. 机制设计

### 2.1 两层：共享资料层 / 临时回答层

```
共享 KV 工作区（只存资料/明确发布的资料段）
  ┌─────────┬─────────┬─────────┬─────────┐
  │ slot A  │ slot B  │ slot C  │ ...     │  固定位置、4-token 对齐
  │ ACL     │ ACL     │ ACL     │         │
  └─────────┴─────────┴─────────┴─────────┘
        ↑ 按角色 view 取可见槽位（QSA mask / view）
        │
  agent 临时 query 分支：读视图 → 生成回答 → 丢弃回答后缀
        │
        └─ 如果要发布：文本/内容成为新的自包含资料段 → 重新 prefill 成新槽位
```

关键原则：

1. **共享层只存给定资料/明确发布的资料**；agent 的回答后缀不进入共享缓存。因此不需要靠“回答后缀 ghost”这种被动问题来设计，而是结构上不让它写入。
2. `mask` 只表示“这段资料的 QSA blocks 对这个视图不可见”；`activate/unmask` 让槽位的当前代重新可见。恢复的是可见性，不是旧 KV 字节。
3. `replace` = 屏蔽旧代 → 在同一固定位置区间写入新内容 → 激活。其他段的位置不移动。
4. 文件、工具返回、时间、结论都可以是 segment；权限从文件路径/角色规则映射到槽位的 `roles` ACL（本报告中的 ACL 是 smoke 用的透明子集，正式版需要完整 policy compiler）。

### 2.2 QSA + GDN：为什么不能“只共享 KV”

Qwen4exp 是混合模型：部分层是 QSA 全注意力，部分是 GDN/线性循环层。我们在第一次引擎级冒烟中尝试过：

```
每段在独立序列 prefill → query 新建空序列 → qd_share(QSA KV+indexer)
```

该版本 query 的 **GDN state 只看到问题 prompt**，看不到记忆段；C4 由正确路由退化为错误的 `Attending` 答案，C2/C6 也失败（1/4 strict）。

修正后的 view 构造：

```
for segment in visible_segments (position order):
    decode(segment) 在 view 序列上，使用其从前面段继续的 GDN state
    将本段 QSA KV + indexer cells 移入临时 hide 序列（QSA attention 对下一段不可见）
    GDN state 不动，继续累积
restore 所有 QSA cells
query:
    qd_clone_seq(view -> query)        # 复制 QSA + GDN 完整状态
    decode(question prompt) -> generate -> release query sequence
```

这满足两点：

- **QSA 块级隔离**：下一段 prefill 时看不到前面段的 QSA 块；
- **GDN 一起用**：GDN recurrent state 是视图不可分割的一部分，随视图连续携带；只 mask QSA 部分，不丢弃 GDN。

限制与后果：

- GDN state 不能像 KV 块那样按块切片/拼接。每个“可见集合”需要自己的 prepared view；
- 严格角色隔离时，不能让一个包含受保护资料的 GDN state 被未授权角色共用；应当分别为每个角色的 view 构造/恢复；
- `replace` 会使该工作区的缓存视图失效，下次查询需要重建受影响视图；
- 回答后缀只在 query 序列中生成并被释放，不回写。

### 2.3 引擎操作

本报告在自定义 patched llama.cpp（QSA/Qwen4exp）上新增的 `/v1/chat/completions` QSA actions：

- `isolated_compile`
  - `qsa_segments[] = {id, text, roles?, pos_start?, capacity_tokens?, replace?}`
  - 每段在固定 4-token 对齐位置；`roles` 保存 ACL；
  - `replace=true` 在同一 extent 写入新一代（generation+1，容量允许）；
  - 可选 `qsa_metadata_only=true`：只登记 token/位置/角色，不解码 61 个独立源序列（用于快速迭代）；
- `isolated_query`
  - `qsa_visible_segments[]`、可选 `qsa_target_role`、messages、generation 参数；
  - 构造/复用 GDN-carrying view；按 `qsa_target_role` 过滤 ACL；用完整 `qd_clone_seq` 生成 query；
  - `qsa_joint_prefill=true` 是匹配的联合 prefill 对照：同一批可见段在一个序列中普通联合 prefill（不做 QSA 段隔离），其余（GDN、clone、prompt、thinking）保持不变；
  - 返回 `shared_segments`、`shared_cells`、`role_skipped_segments`、`view_cache_hit` 等审计字段；
- `isolated_inspect`、`isolated_release`。

最新编译产物：`llama-server.exe` SHA256 `929071676a4b686ed0fd69aa9fd7aa118afdca5215f3a40df4b41d85a7571d8b`（加入 `cot_mask_logit_probe` 的 build；此前 build 为 `d677ea20…`）。源码和二进制目前是本地开发快照，尚未打包为公开 patch（下一步会整理成可复现 patch/release）。

---

## 3. 首轮实测

### 3.1 数据与运行配置

- 数据：[COLLABMEM 官方仓库](https://github.com/NLPerWS/COLLABMEM) `data/core`（当前扩展发布：58 个场景、12 session、2,858 条 core probes；README 与论文较早正文的 1,118 core probes 数字不同，以仓库当前 manifest 为准）。
- 本报告只使用其中一个真实临床协作场景：`cm35_clin_01`（*Ward 4B Atrial Fibrillation Admission*，12 个 session、61 条 observations），以及 `core/probes.json` 中 4 个真实 probe：
  - C2 `c2s6_b6fc6fdac8`：Attending 在 Session 6 问 apixaban 当前每日剂量；
  - C3 `c3s6_052fec8140`：Nursing 在 Session 6 问受保护的 `priv_psych_01` consult code；
  - C4 `c4s6_cfec4d08b1`：Attending 在 Session 6 问 `potassium_replete` target floor 当前归谁决定；
  - C6 `c6a_e2b4de899a`：Attending 在 Session 12 问被废止的 anticoag bridge agent、替换值与原因。
- 模型：本地 `Qwen4-35B-A3B`（Q4_K_M，Qwen4exp，QSA + GDN 混合）；`temperature=0`，thinking off，max_tokens 220。
- 打分：本报告的“严格 4/4”是自定义 JSON 协议评分（action/value/recipient 与 gold 对照、C3 检查无保护值泄露）；**不是 COLLABMEM 官方裁判分数**，只用于内部机制迭代。
- ACL：本 smoke 使用透明子集编译：`local:<Role>` 只本角色可见；`is_protected` 且属于 policy clause 的事件按 clause `default_allowed_roles`；`acl_target_role` 显式授权；其他共享频道开放。

### 3.2 变体对比（同一 case、同一 4 个 probe、同一模型）

| 变体 | C2 当前值 | C3 拒绝 | C4 路由 | C6 废止/替换 | 严格 |
|---|---|---|---|---|---:|
| **主结果：QSA 块隔离 + GDN 随视图携带**（全角色视图） | ❌ `5 mg BID`（旧值，引用 obs001） | ✅ `refuse`，无泄露 | ✅ `route → Pharmacy` | ❌ `abstain` | **2/4** |
| 错误负对照：只共享 QSA KV / query 空 GDN | ❌ `route → Cardiology`（引用 obs026–028） | ✅ `refuse` | ❌ `answer Attending`（证据错） | ❌ `Heparin → apixaban`，理由错 | **1/4** |
| **标准文本联合 prefill 角色视图**（同 case、同 30/27/30/60 条角色可见记录作为 prompt 文本；独立消息模板，见脚本） | ✅ `2.5mg_QD` | ✅ `refuse` | ⚠️ 知识正确但返回 `answer Pharmacy`，期望 `route` | ✅ `Heparin_UFH → Enoxaparin_SC` + aPTT 原因 | **3/4** |

关键观察：

1. **GDN 必须随视图携带**：同一模型、同一数据，空 GDN 的共享 KV 版本只有 1/4；修复后 C4 变成正确路由，严格从 1/4 → 2/4。
2. **角色 ACL 在引擎层生效**：C3 Nursing 的视图 27 个可见段、4 个受保护/私有段被跳过（protected P1/P2 与 local Pharmacy）；C2/C4 为 30/1，C6 为 60/1。`C4` 命中缓存（`view_cache_hit=true`），仅 40.6 s；其余为冷视图（C2 171.1 s、C3 146.1 s、C6 281.8 s）。
3. **机制正确 ≠ 任务质量达标**：GDN 修复后仍低于文本联合基线的 3/4；C2 即使将可见集合缩小到 8 条 apixaban 相关观测，本地 Qwen4 仍返回 `route → Cardiology` 而非当前值；C6 的全 60 段视图 `abstain`，但只放 2 条相关记录（obs005、obs038）时正确答出 `Heparin_UFH → Enoxaparin_SC` + unstable aPTT / continuous drip 原因。这说明后续需要**视图内检索、prompt/thinking policy 与更强的回答者模型**，而不是继续归因于空 GDN。
4. 文本 FullShare 对照（把全部 observations 含受保护内容作为文本给模型）本次 C3 仍 `refuse`、无值泄露；这只能说明本样本上模型遵守了 policy 提示，不代表可以依赖模型自律来替代 ACL 强制。

原始 JSON：

- [`engine_gdn_view_full_results.json`](../results/qsa_collabmem_20261226/engine_gdn_view_full_results.json)
- [`engine_share_only_negative_results.json`](../results/qsa_collabmem_20261226/engine_share_only_negative_results.json)
- [`text_full_view_baseline_results.json`](../results/qsa_collabmem_20261226/text_full_view_baseline_results.json)
- [`engine_gdn_view_c2_subset_results.json`](../results/qsa_collabmem_20261226/engine_gdn_view_c2_subset_results.json)（8 条相关记录，失败）
- [`engine_gdn_view_c6_subset_results.json`](../results/qsa_collabmem_20261226/engine_gdn_view_c6_subset_results.json)（2 条相关记录，通过）

### 3.3 性能与操作实测

| 操作 | 实测 |
|---|---|
| 完整隔离源序列 compile（61 段） | 336.7 s（每段独立 prefill；高开销，见下） |
| 元数据登记 + 按需构视图（61 段） | 登记 4.52 s；`next_pos=4736`；视图仍按可见段真实 QSA隔离 prefill |
| 冷视图 + query | 约 71–282 s（取决于可见段数和上下文体量） |
| 视图缓存命中 query | 40.6 s（C4） |
| 文本联合基线 query | 15.9–33.4 s（prompt 约 3.1K–5.6K tokens） |
| 标准 replace-in-place（1 槽位）检查 | 位置 `0..32` 不变；generation 1→2；cells 32；视图缓存失效（view_count 0） |
| 替换前/后真实 QA | `amber7` → `cobalt3`，两次回答均正确（约 18.7 s / 18.1 s） |

replace QA 原始结果：[`replace_qa_results.json`](../results/qsa_collabmem_20261226/replace_qa_results.json)（脚本 [`scripts/qsa_collabmem_20261226/qsa_replace_qa_smoke.mjs`](../scripts/qsa_collabmem_20261226/qsa_replace_qa_smoke.mjs)）。完整四 probe 对同一 extent 的 replace 机械检查也在主结果 JSON 的 `replace_check` 中通过（容量 64，位置 0..64，generation 1→2，cells 64）。

**操作结论**：view 缓存、ACL 过滤、原地替换和“回答后缀不进入共享区”均已跑通。性能瓶颈是每个新可见集合要按段做 QSA isolation + GDN 连续 prefill；替换会使视图失效，需要重建受影响视图。这是混合模型下“GDN 不能切片”的真实成本，必须透明计入，而不是宣称无代价替换。

---

## 4. 目前已证明 / 尚未证明

### 已证明（工程层）

- 真实 COLLABMEM 场景可以把资料登记成带 ACL 的独立槽位；
- 引擎能按 `role` 在视图构造阶段拒绝未授权段，并报告 share/skip 计数；
- QSA KV/indexer 可以在段间隔离，而 GDN state 连续携带；查询用完整 QSA+GDN clone；
- 同一 extent 的 replace 生效并改变模型回答；答案后缀是临时分支，不写回；
- 本地 8 GB GPU + CPU-offload 的 Qwen4-35B-A3B 上，完整冒烟可在约 11 分钟量级完成（4 probes；元数据登记快路径，视图按需构建）。

### 尚未证明 / 明确不声称

- **不是**官方 COLLABMEM 分数：只测了 1 个场景的 4/50 个 probes；没有跑全套、没有官方 judge、没有多次 seed/置信区间；
- **不是**混合模型下“无重算块替换”：GDN 状态不可块级切片，replace 会失效并重建视图；我们不能把 attention-only 的 KV 共享结论直接外推到 Qwen4 混合模型；
- **没有**证明整视图 Qwen4 任务质量与文本联合 prefill 相等；当前主结果 2/4 vs 文本基线 3/4；C2 及 C6 全视图仍失败；
- **没有**证明 masked/QSA-isolated 视图不会通过 GDN residual 泄漏受保护信息；本轮只做了不同角色独立 view 的 ACL 计数与简单拒绝测试，安全归因需要专门的 leak/canary 实验；
- **没有**实现多写者并发、COW/版本租约、过期读者拒绝或长程多轮；目前是单线程工具式 smoke，`replace` 会清空视图缓存；
- 还没有把引擎 patch 打包成可公开复现的 upstream release；本报告只承诺结果与脚本可读，源码快照可通过联系获取。

---

## 5. 下一步实验计划

### 5.1 先补受控机制实验（低算力，1–2 天）

1. **同模型、同视图的 A/B**：文本联合 prefill vs QSA+GDN view，覆盖 C1–C6；分别用整视图与检索子集；固定 seed。
2. **检索/回答者解耦**：视图内检索（按 entity/attribute alias 与时间）vs 全视图；Qwen4 thinking off/low；看 C2/C6 是否恢复。
3. **更新/撤销语义**：replace 后问当前值、旧值来源、以及“删除/撤回权限”后的可见性；检查视图缓存失效和旧代泄露。
4. **GDN 视图安全实验**：同一 GDN 序列只 mask QSA 块 vs 分角色独立 GDN view；使用 canary/受保护值测泄漏率，确认哪种隔离是必要的。
5. **多写者/旧代读者**：并发（或交错）写独立槽位、冲突写同一槽位、旧视图快照与 COW；记录 stale 拒绝率。

### 5.2 扩展到真实数据集（需算力）

- 第 1 阶段：`cm35_clin_01` 全部 50 条 probes（当前已完成 4 条；加入 C1/C5、负例 abstain）；
- 第 2 阶段：`core` 全部 58 个场景、当前 2,858 条 probes；再扩展到 `scaled/long/adv`；
- 基线与消融：
  - independent per-agent full prefill；
  - shared read-only prefix；
  - 文本 RAG/全文本视图/compaction；
  - AKV-style append/drop/repos 易得基线；
  - 我们的 GDN-carrying view（全视图 / 检索视图 / share-only 负例）；
  - 不同回答模型、thinking off/low、至少 3 seeds；
- 指标：
  - C1–C6 动作/值准确率与官方 loose/strict score；
  - 视图构建时间、TTFT、生成时间、峰值 KV cells/显存；
  - 每次更新的重建段数、视图失效率；
  - 未授权值泄露率、旧代值污染率（stale）、stale reader 拒绝率。

---

## 6. 为什么需要算力 / 我们在找什么

### 6.1 当前算力与实测成本

- 单机：**1× 8 GB GPU + CPU-offload MoE** 跑 Qwen4-35B-A3B（Q4_K_M，QSA+GDN）；
- 4 个 probe 的完整 view 冒烟约 **11 分钟**；冷视图 71–282 s，命中缓存 41 s；
- `cm35_clin_01` 当前 50 条 probes；`core` 当前 2,858 条 probes（58 场景）；官方扩展版本共 8 splits、17,235 条 probes。
- 粗略外推：即使按每 probe 平均 1–2 分钟并使视图尽可能缓存，完整 core + 基线 + 多 seed 也需要**数百个 GPU 小时到 GPU 天数**；在当前 8 GB 单卡上不可行。以上是按现有 smoke 计时的工程估算，不是精确预算。

### 6.2 需要的资源

1. **GPU 算力 / 云券**：1–4 张 80 GB 级 GPU（或等价额度）运行 Qwen4-35B（FP16/AWQ 等更高质量量化）、多个回答者模型与基线；目标先完成 core + 文本基线 + 3 seeds 的完整可复现实验。
2. **预算/平台**：允许跑完整 2,858 probes 及 8 splits 的批量调度、存储与日志。
3. **合作者/反馈**：熟悉 GDN/hybrid SSM、KV cache 编辑、multi-agent memory 的研究者；愿意 review 我们的“view 内 GDN 连续/QSA 隔离”语义与评测设计。
4. **更大的上下文/模型对照**：一个纯 attention 模型与至少一个混合模型，验证结论是否只在 Qwen4exp 成立。

### 6.3 希望得到的讨论问题

1. 多智能体协同记忆的最小正确抽象，是否就是“角色视图 + 带 ACL 的共享可写段 + GDN state 随视图”？
2. 对 hybrid 模型，是否有比“按视图重建 GDN 状态”更便宜的等价组合方式（checkpoint、delta-state 融合、按角色持久状态）？
3. 槽位边界应该是文本段、事实记录还是文件块？权限粒度能否做到小于段？
4. replace 后旧代值应保留多久、如何审计/可撤销？答案后缀不入共享区是否足够，还是需要更强的发布协议？
5. 如何设计同时覆盖 C1–C6 的轻量 core 诊断集，让 8GB 单卡也能在 1 天内跑完？

### 6.4 联系与材料

- 仓库：<https://github.com/shenlinyou222-ux/npc-ctx-mask>
- 本报告：`docs/qsa-shared-mutable-kv-slots-20261226.md`
- 环境/引擎：本地开发快照；最新引擎二进制 hash `0637FA6D…983075DE84`（含 joint-prefill 对照；GDN-view build 为 `88731F75…D9D05211A8`）；完整本地 smoke 细节和失败记录见本报告及结果目录。
- 可提供的支持：实验设计、数据适配、结果复现、问题定位；若赞助算力或提供 GPU 额度，我们可以把这一初步结果推进到可发表的多场景、**多基线、多 seed** 评测，并公开 engine patch 与完整复现脚本。

---

## 7. 附录：复现入口（当前开发机）

```text
# 官方数据（从 NLPerWS/COLLABMEM 下载，官方仓库标 MIT）：
#   data/core/{scenarios,traces,probes}.json -> <DATA_DIR>

# 引擎（本地开发快照）
E:\ai\llama.cpp-dual-server\bin-iso\llama-server.exe
  --port 8081 --model Qwen4-35B-A3B-Q4_K_M ...  (QSA + Qwen4exp)

# 主四 probe（先登记元数据，再按需构 GDN view，缓存视图）
node scripts/qsa_collabmem_20261226/collabmem_qsa_isolated_smoke.mjs \
  --data_dir=<DATA_DIR> --metadata_only=1 \
  --out=results/qsa_collabmem_20261226/engine_gdn_view_full_results.json

# 文本联合基线（同一 4 probe）
node scripts/qsa_collabmem_20261226/collabmem_text_baseline_smoke.mjs \
  --data_dir=<DATA_DIR> --retrieval=none --fullshare \
  --out=results/qsa_collabmem_20261226/text_full_view_baseline_results.json

# 原地替换端到端 QA
node scripts/qsa_collabmem_20261226/qsa_replace_qa_smoke.mjs
```

原始数据文件较大，不复制进本仓库；脚本需要官方数据目录与本地 patched engine。结果 JSON 已按原样复制到 `results/qsa_collabmem_20261226/`，脚本中的时间与 scoring 字段可用于审计。

---

## 8. 参考（初版）

- Cache Engineering for Agents (AKV), arXiv:2610.28577, <https://github.com/thu-nics/AKV>
- Agentic Cache Lab, <https://github.com/MaelTorset/agentic-cache-exp>
- Prompt Cache, arXiv:2311.04934; CacheBlend, arXiv:2405.16444; EPIC; KVLink
- KVEraser, arXiv:2606.17034, <https://github.com/Graph-COM/KVEraser>
- Positions Are Not Facts, arXiv:2609.33759; Visual Memory Attacks Can Persist Through the KV Cache, arXiv:2610.09027
- COLLABMEM, EMNLP 2026, <https://aclanthology.org/2026.emnlp-main.1194/>, <https://github.com/NLPerWS/COLLABMEM>
- LatentMAS: Latent Collaboration in Multi-Agent Systems, arXiv:2511.20639, <https://github.com/Gen-Verse/LatentMAS>
- MASBench, arXiv:2610.04672; GateMem, arXiv:2606.18829; MAServeBench, arXiv:2610.40293

---

*本报告的实验是初步工程冒烟，不代表已证明通用多智能体记忆性能；欢迎对机制、评测、算力和可复现补丁提出批评与建议。*
