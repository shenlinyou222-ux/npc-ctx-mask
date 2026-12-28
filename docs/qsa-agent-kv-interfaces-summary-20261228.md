# 引擎向 Agent 暴露 QSA 接口
## 自主屏蔽与更新 KV 缓存块：单机多上下文、空槽广播与结构性先验

**总结报告 · v1.1 · 2026-12-28**  
项目：Context-Mask / QSA Shared Mutable KV Slots

> **核心结论**：把 QSA 的持久前缀、可变 KV 块、块级 mask、分支 clone、状态 generation 以及路由/注意力探针暴露给 Agent 层，由 Agent 按任务阶段与数据类型先验决定“预留、更新、广播、屏蔽”哪些块，是一条经实验支持的正确工程方向。关键收益来自“长固定前缀只 prefill 一次 + 小可变块局部更新 + 多 Agent 共享 base”，而不是假设模型会自然忘掉旧信息。

<!--pagebreak-->

## 1. 问题：多历史、多上下文、多 Agent 的重复 prefill

一个单机内的 Agent 系统通常同时持有：

- 多个历史会话 / 长任务描述 / 工具文档 / 共享手册；
- 多个子 Agent，各自对同一共享历史提出不同问题；
- 会不断变化的实时状态、工具结果、参数、时序信息。

若每个 Agent、每一轮都把共享历史重新 prefill，成本随 Agent 数与轮数线性增长；若把全部旧历史永久留在上下文中，旧推理、过时状态又会继续参与注意力计算，带来干扰与信息陈旧问题。

我们的目标不是让模型“自动记住/忘记”，而是把 **KV cache 做成 Agent 可编程的工作区**：引擎提供低层 QSA/KV 原语，Agent 层决定如何组织、更新、共享和屏蔽这些块。

## 2. 引擎 / Agent / Runtime 的职责划分

| 层 | 负责什么 | 具体内容 |
|---|---|---|
| 引擎 / Runtime | 提供低层原语与硬约束 | 持久共享前缀；独立 prefill 与 `replace`；块级 `qd_share` / `qd_unshare`；可变状态块；每请求 clone 到临时 branch；state generation；块/段级 mask；raw top-k / attention 探针 |
| Agent 层 | 任务与数据类型主导的结构性先验 | 哪些块是固定规则/安全约束，哪些是实时可更新状态，哪些已过期可 mask，哪些可见回答/动作/观察必须保留；何时广播、向哪些子 Agent 开放 |
| Runtime 硬约束 | 保证复用不串味 | 旧 generation 不可读；答案 / 思维链后缀不写回共享 base；每请求独立临时 branch；ACL / 角色过滤；更新原子发布 |

**关键设计原则：** 不是把 QSA 内部全部交给 LLM 自由发挥，而是把“可操作块”的接口暴露给 Agent，同时由确定的版本、隔离与权限机制兜底。

## 3. 基础布局：一次固定前缀，多个临时分支

```text
共享持久 base：
  [ 固定共享前缀：规则 / 工具定义 / 共享历史 / 长文档 ]  (prefill 一次)
  [ 可变状态块 / 任务块 ]                              (可独立 prefill、替换)

每个 Agent / 每轮：
  clone base → 自己的临时 branch → 追加 prompt → 生成 → 释放
  答案、思维链、中间查询后缀不写回 base
```

已实测：固定前缀 768 capacity（真实 569 tokens）+ 前部状态块 128 capacity，4 轮状态更新全部回答正确；仅主 query 总耗时 **153.7 s vs 390.5 s（2.54×）**，含首轮编译/更新的 4 轮端到端 **296.1 s vs 438.8 s（1.48×）**。

## 4. 空白槽广播：在 system prompt 后预留可替换的 KV 槽

### 4.1 布局

```text
[ SYSTEM PROMPT ]
[ 预留空白 KV 槽 S1 | 预留空白 KV 槽 S2 | ... ]     ← 广播/更新位
[ 共享历史上下文 / 长文档 / 任务描述 ]
[ 各子 Agent 的 query / 临时回答 branch ]
```

在真正 prefill 共享上下文之前，先在 system prompt 后**预留一组空白缓存块位置**。初始 prefill 时，所有上下文与查询都不对空白槽做注意力计算（槽位保持占位/不可见），因此空白槽不对初始预填充产生影响。

### 4.2 广播 / 更新流程

当某个事实 F、状态参数或时序信息需要广播时：

1. 将 F 独立编译（真实 prefill）为对应的 KV 块；
2. 把新块 cells 替换进 base 中原来的空白槽位置，递增 broadcast / state generation；
3. 向相关子 Agent 开放该槽（可由角色 / ACL 控制可见集合）；
4. 所有已经/随后 clone 自该 base 的子 Agent 无需重 prefill 长上下文，就能读取同一份 F。

再次更新时，只重新编译并替换该槽，前面固定的 system prompt 与长共享上下文仍保持原 KV。

### 4.3 为什么值得做

- **一次更新、多方同时可见**：广播事实写入一份 KV 槽，多个子 Agent 共享，不必各存一份文本再各自 prefill；
- **长共享上下文不重算**：只付小槽位的编译成本；
- **时序参数可原地刷新**：旧值被新 generation 替换，避免上下文里同时存在新旧值造成混淆；
- **权限与可见性可编程**：可为不同角色开放不同槽或不同广播组；
- **与注意力稀疏先验一致**：长上下文里小块信息只占有限注意力预算，适合用可更新的小槽位承载实时状态。

### 4.4 当前验证状态

**空白槽 + 同时广播**目前是设计设想，尚未按“先占位、屏蔽、再替换”的完整形式实测。与其最接近的已验证机制是 **system prompt 后的 trailing mutable task block**：

- 固定 system/共享手册前缀：capacity 2048，实际 **1841 tokens**；
- 放在其后的可变任务块：capacity 128，实际 **95 tokens**；
- 3 个 Agent 并发共享 base；Task A 回答完后仅替换任务块为 Task B，耗时 **9.37 s**，而完整重建 system+task 需 **140.58 s** → **15.01×**；
- 两轮三 Agent 总耗时 **217.34 s vs 345.98 s（1.59×）**；
- Task B 第二轮输出与 fresh Task B 基线完全一致，无 Task A 残留；
- 第二轮 raw QSA `indexer_top_k` 区域路由分布相对 fresh Task B 的 TVD 仅 **0.21%–0.29%**。

这证明了“长固定前缀后的小可变块更新 + 多 Agent 共享”可行且省算力；广播槽要在此基础上补齐“空白占位 + 预填充不读取 + 一次发布多 Agent 可见”的工程实现与并发验证。

## 5. Agent 自主结构性屏蔽：屏蔽历史中的一部分上下文

### 5.1 什么可以屏蔽，什么必须保留

| 数据类型 / 任务阶段 | 建议策略 |
|---|---|
| 旧的隐藏思维链、已作废推理、被新结论替代的中间尝试 | 可按结构性先验 mask，减少干扰与旧推理牵引 |
| 工具返回的原始 Observation、已确认的可见阶段回答 / 结论、当前 Action | 通常应保留（事实依据与任务状态） |
| system 规则、安全 / 权限约束、当前用户指令 | 必须保留，不能被 blanket mask |
| 尚未解决的约束、最新更新但未确认的状态 | 必须保留或单独标记，不能仅因“旧”就屏蔽 |

**关键教训：** “思维链”与“模型可见的阶段回答”必须分开。只应屏蔽隐藏的 reasoning / raw CoT；对外可见的浓缩结论、Action 与 Observation 应保留。一个 early 实验曾把两者一起屏蔽，使答案实体 token 概率大幅下降；修正后差异大幅缩小。详见第 7 节。

### 5.2 屏蔽的收益与代价

- **潜在收益**：减少旧推理对当前决策的牵引；降低上下文噪声与重复 token；支持“只保留结论、不保留推导过程”的审计 / 隐私策略；可结合任务阶段的变化动态调整 Agent 关注集。
- **代价**：模型置信度可能下降，细节表述可能变化，甚至在新 token 上出现局部 top-1 翻转；不能把 mask 当作零风险操作。
- 因此应把 mask 做成**可回滚、分支局部、按 generation 记录**的运行时操作，并在 Agent 层以任务要求、成本和置信度作为决策依据。

## 6. 真实数据与注意力统计：为什么必须是显式结构性先验

### 6.1 真实 raw softmax attention 是低而平的

Qwen3.5-0.8B（真实 LongBench v2 Agent history 文本，3,800 tokens）中，在真实上下文内部多个位置插入 30-token 探针块（p=256 / 1024 / 2048 / 3072 / 3600），无任何提示该探针的 system prompt；探针 token 占输入的 0.772%。最后 prompt token 对探针块的 6 个 full-attention 层平均 attention mass 为：

| 探针位置 p | 平均 probe attention mass | 相对 token 份额 |
|---:|---:|---:|
| 256 | 0.321% | 0.42× |
| 1024 | 1.012% | 1.31× |
| 2048 | 0.676% | 0.88× |
| 3072 | 0.442% | 0.57× |
| 3600 | 0.961% | 1.25× |

真实 softmax attention 没有给前部块持续高权重，基本在 token 占比附近；这支持“注意力分布在长上下文中被摊平”的结构性先验。

### 6.2 但 QSA raw top-k 不会自动归零

Qwen4 QSA 的真实 `indexer_top_k` 选中率：

- 4K 真实文本：探针块 32 个 pool 平均 **88.5%** 被选中（top-k 选 512/1088 pools）；
- 50K 真实文本：仍 **43.3%（13.85/32）** 被选中；相对均匀期望 4.06%富集约 10.7×；10/10 层 × 6/6 步都仍有至少一个探针 pool 被选中。

结论：**长上下文会摊薄/降低自然注意力，但不是归零。** 因此更新/屏蔽必须由 Agent 层显式决策，由引擎执行块级 mask，而不能假定“模型会自己忘掉”。

### 6.3 屏蔽消融：有影响，但不会轻易改变决策

- Qwen3.5-0.8B full-attention-only mask：所有位置 top-1 不变，TVD 0.09%–3.15%；
- 18 个 GDN 路径 zero-out（gdn_only）：TVD 2.1%–3.3%，说明 GDN 确实携带块信息；
- FA + GDN combined mask：所有位置 top-1 仍不变，combined TVD **0.1%–4.8%**，KL **0.00013–0.00613**。

即：GDN 架构下屏蔽块是可行的，块确实被两种 token mixer 读取；屏蔽后输出发生小幅可测变化，但未出现首 token 决策崩溃。

## 7. 真实 ReAct 多层任务：只屏蔽隐藏 reasoning_content

### 7.1 任务与设置

- 真实 HotpotQA validation bridge（hard）题：“What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?”（答案 Chief of Protocol）；
- Qwen4 实际执行两层 ReAct 搜索（本地 `search[query]` 工具，真实 HotpotQA 段落作为 Observation）；
- 本轮开启 thinking：Qwen4 原生输出分离的 `reasoning_content`（隐藏 CoT）与 `content`（可见回答，含阶段结论 + Action）；**只 mask 两段隐藏 reasoning_content**，保留可见回答、Action、Observation、system、question；
- 共 852 QSA cells；同一 final-answer prompt、同一 greedy token 序列，比较 12 步 next-token 分布。

### 7.2 结果

生成序列：`Final Answer: Shirley Temple (Black), who played Corl`；**12 步中 10 步 top-1 相同**。

| 位置 | full top-1 | top1 一致 | p_full | p_masked | TVD |
|---|---|---|:---:|---:|---:|---:|
| 0–4 | `Final Answer: Shirley Temple` | 是 | — | — | 多数近 0；`Shirley` .817→.760，TVD .094 |
| 5 | ` (` | 否 | .5909 | .0081 | **.6326** |
| 6 | `Black` | 否 | .3049 | .0002 | **.8054** |
| 7–11 | `), who played Corl` | 是 | — | — | <0.016 |

平均 TVD 0.1297、平均 KL 0.6166；差异高度集中在中间名括注 ` (Black)` 上，核心答案实体 **Shirley Temple 保持不变**。

**修正后的结论：** 只屏蔽隐藏 reasoning_content、保留可见阶段结论/Action/Observation 后，核心答案不变；屏蔽会让模型显著更少写出可选中间名 `Black`（该处 top-1 翻转），置信度略有下降（`Shirley` .817→.760）。之前将整个 `Thought:` 段一起 mask 后得到的 92.6%→62.8% 大幅下降，是把可见阶段回答也删掉造成的混合效应，不能归因于隐藏 CoT 屏蔽。

## 8. 已测证据总表

| 实验 | 关键结果 | 边界 |
|---|---|---|
| 固定前缀 + 单状态块 4 轮闭环 | 全对；query 2.54×，端到端 1.48× | P=768/B=128，单 Agent，Qwen4 |
| 多 Agent + 长固定 system 前缀（1841 real tokens）+ 短任务块（95 real tokens） | 只更新任务块 9.37 s vs 全量重建 140.58 s（15.01×）；两轮总耗时 1.59×；第二轮输出 = fresh；raw routing TVD 0.21%–0.29% | 2 轮/3 Agent/1 次更新；GDN 仅来自 system prefix |
| Qwen4 QSA raw top-k：4K→50K 真实 LongBench | 探针 pool 选中率 88.5%→43.3%，仍 ≫ 均匀 4.06%，每层每步仍选中 | raw top-k 非 softmax weight |
| Qwen3.5-0.8B raw softmax attention（真实 LongBench） | 探针块 attention mass 0.32%–1.01% vs token 份额 0.772% | 0.8B 混合模型，6 个 full-attention 层；非 QSA |
| Qwen3.5-0.8B FA/GDN 屏蔽消融 | top-1 全不变；GDN-only TVD 2.1%–3.3%；combined TVD 0.1%–4.8% | 18 个 GDN 层输入 zero-out；首 token 分布 |
| 真实两层 ReAct + 只 mask reasoning_content | 核心答案不变；10/12 top-1 相同；差异集中于可选 ` (Black)` | Qwen4，1 个任务，12 token；GDN 未 mask；仅 QSA mask |

## 9. 工程落点与下一步

### 9.1 应该暴露给 Agent 的接口

- `reserve_slot / publish_slot / replace_slot`：预留空白 KV 槽；按 generation 原子发布事实或时序参数；
- `clone_base → branch`：每个 Agent/请求独立临时分支，后缀不回写；
- `mask(range / block / segment)`：按语义块对 QSA 注意力做 per-request 屏蔽，可恢复；
- `state_generation / prefix_reused / state_reinstalled`：让 Agent 与运行时检查一致性，拒绝旧 generation；
- `route_probe / attention_probe`：暴露 raw top-k / attention 统计，帮助 Agent 做结构性先验与离线评估；
- ACL / roles：控制各子 Agent 可见的广播槽与历史块。

### 9.2 仍需补齐的验证

1. **空白槽广播**的完整实现与实测：空白占位、预填充时严格不读取、原子发布、同时广播多个事实/时序参数、并发读旧/新 generation 的竞态；
2. **直接广播到多 Agent 的端到端测试**：本报告的多 Agent 更新只验证了 system prompt 后的可变任务块，不是完整空白广播槽；
3. **完整生成质量**：当前多数是首 token/短 token 分布，需测长答案正确率、置信度校准、工具调用成功率；
4. **GDN 中的 CoT/广播状态**：当前 object 块多数只替换 QSA cells，GDN 状态来自固定 prefix；若广播事实需要进入 GDN 递归推理，需单独设计并验证；
5. **真实任务多样性**：当前为 LongBench / HotpotQA 少量样本；需要多模型、多数据集、多轮并发；
6. **mask 策略的收益/代价**：结构化屏蔽需要以“任务正确率 + 置信度 + token 成本 + 隐私/审计”综合目标评估，而不是追求零分布变化。

## 10. 第一版交付与验收：masking-only 已经跑通

第一版公开交付仓库是 [`llama.cpp-qsa`](https://github.com/shenlinyou222-ux/llama.cpp-qsa)（fork 自 llama.cpp `b12977`）。第一版明确只做**主动屏蔽（masking-only）**：替换、预留广播槽、块表别名和前缀哈希扩展都放到后续，不在本版承诺内。

### 10.1 第一版说明

**第一版能够跑通，说明的是：主动屏蔽可以作为一个由引擎开放给 Agent 的接口。** Agent 根据任务的“结构性先验”（而不是靠模型自然遗忘）选择历史上下文中哪些块参与当前请求的 QSA 注意力：保留 system 规则、当前指令、可见阶段回答、Action、Observation，把隐藏思维链或其他被判定为过期/干扰的块按请求屏蔽。引擎负责执行、隔离与记录 generation，Agent 负责按数据类型与任务阶段决定屏蔽集合。

### 10.2 代码复现验收

在 fork 根目录执行：

```bash
node experiments/react_reasoning_cot_mask_probe.mjs
```

已在运行中的 Qwen4-35B-A3B 服务上重新验证通过：

- 真实 HotpotQA bridge 两层 ReAct trace，8 个上下文段共 852 QSA cells；
- 只 mask 两段隐藏 `reasoning_content`；可见阶段回答、Action、Observation、system、question 全部保留；
- 12 个 greedy token 中 **10 个 top-1 一致**；核心答案 **Shirley Temple 不变**；
- 差异集中在可选中间名 ` (Black)`：` (` 概率 0.5909→0.0081（TVD 0.6326），`Black` 概率 0.3049→0.0002（TVD 0.8054），这两步 top-1 翻转；
- 平均 TVD **0.1297**、平均 KL **0.6166**（由上述两步主导）；
- 已新增 [MASK_ONLY_V1.md](https://github.com/shenlinyou222-ux/llama.cpp-qsa/blob/master/qsa/MASK_ONLY_V1.md) 固定说明；fork master `a90fe6f`；
- 同一 fork 的 `qsa/smoke_qwen4.mjs` 已验证：`prefix:system` + trailing `state:task`，读 BLUE → replace → 读 RED，`SMOKE_OK`；
- 在干净源码树上完成 Linux 原生 CPU build（194/194 targets）；Windows 参考服务使用同一套源码进行 Qwen4 CUDA offload 实测。

### 10.3 报告与数据验收

- **报告完整**：`llama.cpp-qsa` 的 `qsa/README.md`、`qsa/REPRODUCE.md`、`qsa/API_QSA.md`、`qsa/MASK_ONLY_V1.md` 说明了构建、启动、复现步骤、实测输出与边界；主仓库的总结 PDF、主报告与全部实验报告保留原始测试设置、结果、修正记录和限制。
- **数据完整**：fork 内含 `experiments/` 复现数据和脚本；主仓库内含各实验原始 JSON、真实 HotpotQA item、LongBench 文本与修正版 ReAct 结果。
- **论述完整**：我们明确区分了 raw top-k 与 softmax attention、QSA-only mask 与 GDN state、已验证的 trailing state update 与尚未实现的空白槽广播；修正了“把可见阶段回答一起 mask”的早期混合效应；结论边界写入了主报告与总结。
- **第一版结论**：就“主动屏蔽作为引擎开放给 Agent 的接口”这一目标，代码可复现、数据与论述完整，第一版验收通过。

## 11. 后续路线：vLLM 改进

下一步为了更强的**实用性、适配性**，主引擎计划切到 **vLLM**（SGLang 作为备选；llama.cpp 第一版保留为已验证的 masking-only 基线）。

### 11.1 为什么是 vLLM

- vLLM 有显式的 `block_table`、`BlockPool`、物理 block id、`ref_cnt`、copy-on-write 和 block 级 prefix cache hash，适合把“KV 块”做成 Agent 可操作对象；
- 已有 `patch/npc_ctx_mask.patch` 是 vLLM 0.30 + FlexAttention 的请求级块可见性补丁：`request_id="scope=<name>|..."` + `NPC_VIS_BLOCKS` 黑名单，构建 `BlockMask` 前从 `kv_indices` 剔除被屏蔽块，token 序列不变，prefix cache 继续命中；
- 生态与文档更成熟，其他研究者更容易复现与贡献。

### 11.2 首要 gate：Qwen4 支持验证

在写任何新补丁前，先确认某个固定 vLLM 版本能加载 Qwen4-35B-A3B（QSA + GDN 混合架构）并完成短生成；同时确认 QSA/GDN 层是否走 FlexAttention 的 block mask 路径。若 vLLM 当前不支持该模型，模型适配（或选用能直接加载该模型的 SGLang）成为第一项任务，不能假设 mask 补丁自动适用于 QSA 层。

### 11.3 vLLM 路线图

1. **v0: masking-only（近期目标）**：固定 vLLM 版本 + FlexAttention；把原 `npc_ctx_mask.patch` 移植到该版本；提供安装/补丁/启动脚本；复现 canary mask exactness、真实多跳/干扰实验以及 prefix cache 命中/TTFT 对比。**不做替换。**
2. **v1: 块共享/别名**：在 `KVCacheManager`/`BlockPool` 上增加按显式 block id 的 alias/引用计数入口，支持保留槽位与写入；补 generation、ACL、COW 与 in-flight 旧版本读取。
3. **v2: 广播/可变槽**：预留空白槽（prefill 时不可读）→ 局部 prefill 新事实/时序参数 → 原子替换 → 多 Agent 共享；需要 generation-aware 的前缀哈希 key、后代缓存失效/回收和并发读写协议。
4. **验收原则**：每层都先给出最小可复现实验；不把 SGLang/其他引擎的承诺提前写进已验证结论。

## 12. 结语

**引擎向 Agent 暴露 QSA 接口是正确的方向。** 正确分层不是让模型自己管理隐式缓存，而是：

- 引擎提供可持久、可更新、可屏蔽、可隔离、可审计的 KV 块原语；
- Agent 用任务与数据类型先验决定哪些信息值得保留、哪些应广播、哪些应屏蔽；
- 以 generation / branch / ACL / 显式 mask 保证复用与广播不污染当前请求。

在这套框架中，固定前缀只需 prefill 一次；事实和时序参数可通过预留槽位一次广播、多方共享；历史中的隐藏 CoT 或其他过期块可按结构性先验安全屏蔽。同时必须牢记实测边界：**自然注意力不会自动归零，屏蔽可能降低置信度/改变细节，广播槽与完整广播并发仍待实现验证。**

---

主要实验与原始数据：[文献索引](https://github.com/shenlinyou222-ux/npc-ctx-mask)；仓库报告 `docs/`，脚本 `scripts/qsa_collabmem_20261226/`，结果 `results/qsa_collabmem_20261226/`。
