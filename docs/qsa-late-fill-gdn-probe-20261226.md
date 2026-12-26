# 填洞只补 QSA 缓存块、不更新 GDN：对照实测

日期：2026-12-26  
引擎：`llama-server.exe` SHA256 `2dfde85d6f537516b791976fbd9208ee904f5f0dd1ab19cda93f28ad27811266`（新增 `isolated_late_fill_probe`，PID 10232）  
模型：Qwen4-35B-A3B，thinking low  
脚本：`experiments/qsa_late_fill_gdn_probe.mjs`  
原始结果：`experiments/qsa_late_fill_gdn_probe_results.json`

## 问题

上一个多智能体 case 里，Pharmacy 子智能体返回的 160-token 洞（positions 604..764，结果文本 102 tokens）填入后，主序列的 GDN 不再更新，只把结果的 QSA KV/indexer cells 放进主序列，是否会有问题？

## 做法

同一个 `cm35_clin_01` 药品交接最终问题、同样 7 条 Attending 可见记录 + 已返回的 Pharmacy report、同 prompt、同 seed、thinking low。上下文中的所有 segments 都联合 prefill；唯一受控变量是 **GDN 是否经过 hole 里的返回结果**。

| 模式 | GDN 状态 | QSA hole cells | 结果 |
|---|---|---|---|
| `full_joint`（对照） | 经过 prefix → result hole → prompt，GDN 包含返回结果 | helper 里结果正常生成的 160 cells | PASS，206 completion tokens，85.7 s |
| `late_qsa_only`（只补缓存块） | **GDN 只到 prefix 状态（520 cells），完全没看过 hole**；prompt 在 qpos=764 | 从 helper（prefix→result 生成）复制 160 个 QSA KV/indexer cells 到 stale sequence | PASS，251 completion tokens，97.7 s |
| `stale_placeholder` | GDN 先经过旧 placeholder tokens/padding（未看到结果）；GDN 保留这个 stale 状态 | 移除 placeholder QSA cells，再复制 helper 的 160 个结果 QSA cells | PASS，206 completion tokens，92.4 s |

三种模式均返回：

- `bridge_agent=Enoxaparin_SC`
- `retired_agent=Heparin_UFH`
- `bridge_change_reason` 含 unstable aPTT / continuous drip
- **`minimum_stock_working_vials=200`（来自 hole 的返回结果）**
- `stock_status=tentative_not_finalized`
- 证据包含 `hole:pharmacy-report | COMMITTED`
- `finish_reason=stop`

（`late_qsa_only` 的 `gdn_contains_result=false`、`gdn_contains_placeholder=false`；`stale_placeholder` 的 `gdn_contains_result=false`、`gdn_contains_placeholder=true`；QSA `work_hole_cells_before_prompt=160`、`result_cells_generated_in_helper=160`。）

## 结论

**在这个 case 上，只补 QSA 缓存块、不动 GDN 没有出问题。** QSA attention 在解码最终 prompt 时读到了新放入的 160 cells，并正确输出/引用了 Pharmacy 返回的 `200`；GDN 没看过返回内容、甚至保留 placeholder 状态，也没阻止这次直接检索。

## 但这不等于 GDN 可以忽略

1. 本任务本质是**从返回报告直接取字段/引用**；QSA attention 足以完成，不需要 GDN 把结果纳入递归状态。
2. 之前主结果已经证明 GDN 对某些任务重要：只共享 QSA KV、query 空 GDN 时全量 probe 只有 1/4；带上 GDN 后 2/4，C4 从错误 `answer Attending` 翻正为 `route→Pharmacy`。
3. 当子智能体结果需要参与**多步推理、计算、条件决策、状态更新**，或之后还有多轮主序列生成时，stale GDN 是否持续正确尚无证据；这类任务更可能依赖 GDN 把结果写进 recurrent state。
4. `late_qsa_only` 的 GDN state 只覆盖了 prefix 的 520 cells，而 prompt 从 qpos=764 开始；这种 QSA/GDN 位置/时钟不一致在本例没造成错误，但不能外推到长序列或其他模型。
5. 本次只跑了 1 个 case、1 个 prompt、1 个 seed，且 `stale_placeholder` 用的是无害占位内容；若 placeholder 含旧值/错误值，是否产生干扰还需专门测试。

→ 当前可支持的结论是：**GDN 不动对“只读事实查找型”的延迟写入洞是可用的；对状态更新/多步推理型任务尚不能省略 GDN 重算。** 下一步应把同一 `late_qsa_only` 模式应用到 C4 路由（需要角色/权限推理）和需要多步计算/条件决策的题，测出 GDN 必需的边界。
