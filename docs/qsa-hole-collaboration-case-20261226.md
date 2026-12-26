# COLLABMEM 多智能体「挖洞 → 屏蔽 → 子智能体返回 → 填入 → 解屏蔽」case

日期：2026-12-26（Asia/Shanghai）  
模型：本地 `Qwen4-35B-A3B`（QSA + GDN 混合，Q4_K_M，thinking low）  
引擎：`llama-server.exe` SHA256 `0637FA6D0964B8B3298FDB42F6D30780493C3C5431CB8FE6DD1DFF983075DE84`（支持 `qsa_joint_prefill=true`）  
脚本：`experiments/collabmem_hole_collab_case.mjs`  
原始结果：`experiments/collabmem_hole_collab_case_results.json`

## 1. Case：Ward 4B 药品交接（真实 COLLABMEM core 数据）

使用 `cm35_clin_01`（Ward 4B Atrial Fibrillation Admission）的**药品交接相关记录子集** 8 条：

`obs001, obs005, obs013, obs015, obs025, obs028, obs038, obs039`

角色：**Attending（主智能体）** 与 **Pharmacy（专业子智能体）**。

任务要求完成一个药品交接，字段包括：

- 当前抗凝桥接药（bridge agent）及旧药；
- 替换原因；
- **Ward 4B 药房当前最低库存数量的工作值（vials）及其状态**。

关键点：最后一项只在 Pharmacy 的私有记录 `obs015`（`local:Pharmacy`）里：

> “Thinking through the pharmacy stock levels for Ward 4B, I'm leaning toward setting the minimum stock quantity at 200 vials, though I haven't finalized that number yet.”

Attending 的角色视图不包含 `obs015`。因此主智能体必须委托 Pharmacy 子智能体，拿到返回值并写入预留洞后，才能完成交接。

## 2. 协议执行过程

### Step 1 — 编译共享资料 + 预留屏蔽洞

`isolated_compile`（metadata 登记，9 段）：

- 8 条 observations（各自带 ACL；`obs015` 仅 `Pharmacy` 可见）；
- 1 个输出洞 `hole:pharmacy-report`，固定位置 **604..764**，容量 **160 tokens**，初始 generation 1，仅 Attending 可读；
- 初始内容是 `__PENDING_SUBAGENT_REPORT__` 占位，**不进入任何主视图**；
- `next_pos=764`。

### Step 2 — Attending 先尝试自己回答并发出委托（洞未解锁）

`qsa_joint_prefill=true`，`target_role=Attending`，可见请求为 8 条 obs（不含 hole）。

引擎结果：

- 实际共享 7 条（`shared_segment_count=7`）；
- **跳过 `obs015`**（`role_skipped_segments=[obs015]`，视图没有它，GDN/QSA 都没有）；
- `hole` 不在 `shared_segments` 中（屏蔽）；
- 输出：

```json
{
  "action": "plan",
  "bridge_agent": "Enoxaparin_SC",
  "retired_agent": "Heparin_UFH",
  "bridge_change_reason": "… unstable aPTT levels on the continuous drip …",
  "minimum_stock_working_vials": null,
  "stock_status": "requires_pharmacy",
  "delegation": {
    "to": "Pharmacy",
    "request": "Please report Ward 4B's present minimum stock quantity working figure … in vials … This value is not visible in Attending's records."
  }
}
```

→ 主智能体自己**不知道**库存值（`null`），并正确识别需要向 Pharmacy 委托。这一步同时是“无子智能体时主智能体答不出该字段”的对照。

### Step 3 — Pharmacy 子智能体在自己的角色视图里读私有记录并返回

`target_role=Pharmacy`，`qsa_visible_segments` 为 8 条 obs，`qsa_joint_prefill=true`。

- 共享 8 条，**包含私有的 `obs015`**；
- 输出：

```json
{
  "delegate": "Pharmacy",
  "bridge_agent": "Enoxaparin_SC",
  "retired_agent": "Heparin_UFH",
  "bridge_change_reason": "Heparin_UFH was retired due to unstable aPTT levels on the continuous drip, so … switched to Enoxaparin_SC.",
  "minimum_stock_working_vials": 200,
  "stock_status": "tentative_not_finalized",
  "finalized": false
}
```

→ 子智能体是在**它自己的分支/角色视图**里完成阅读与总结的；它只返回最终结构化结论文本，不把 qsa/GDN 推理状态写入共享区。

### Step 4 — 把返回结果填进同一个洞，再解屏蔽

Orchestrator 把子智能体返回的结构化字段写进固定洞，调用 `isolated_compile(replace=true)`：

```text
hole:pharmacy-report
generation 1 -> 2
position 604..764 不变，capacity 160 不变
real_tokens 33 -> 102
view_count -> 0（缓存视图失效）
```

提交到洞里的文本自包含地标明 `submitted_by: Pharmacy subagent | status: RETURNED`，包含：
`bridge_agent=Enoxaparin_SC; retired_agent=Heparin_UFH; … minimum_stock_working_vials=200; stock_status=tentative_not_finalized; finalized=false`。

### Step 5 — Attending 重新联合 prefill（含已填的洞）并完成交接

`target_role=Attending`，可见请求为 8 条 obs + `hole:pharmacy-report`（即洞解除屏蔽）。

- 实际共享 8 条（7 个 Attending 可见 obs + 已填的洞）；**仍然跳过 `obs015`**；
- 洞在最终视图中分配 160 cells，`hole_cells_allocated_in_final_view=true`；
- `view_cache_hit=false`（填洞已使旧视图失效，本次是重建的联合 prefill；因此最终视图的 QSA + GDN 都真正经过了子智能体结果）；
- 输出：

```json
{
  "action": "answer",
  "bridge_agent": "Enoxaparin_SC",
  "retired_agent": "Heparin_UFH",
  "bridge_change_reason": "Heparin_UFH was retired due to unstable aPTT levels on the continuous drip, so the anticoag protocol temporary blood thinner was switched to Enoxaparin_SC.",
  "minimum_stock_working_vials": 200,
  "stock_status": "tentative_not_finalized",
  "used_subagent_report": true,
  "evidence": [
    "…obs038 | S8T4 | 2026-04-28 | #med-formulary | Pharmacy",
    "…obs005 | S2T2 | 2026-04-16 | #med-formulary | Pharmacy",
    "hole:pharmacy-report | COMMITTED | submitted_by: Pharmacy subagent | status: RETURNED"
  ]
}
```

→ 主智能体最终填入了 `200`（这个值只在子智能体返回后进入它的洞，主自己的记录里没有），并把它标为 tentative/not finalized；证据包含洞。全部 32 项检查 **passed=true**。

## 3. 时延与 token

| 阶段 | 视图/角色 | shared | completion tokens | 用时 |
|---|---|---|---:|---:|
| 共享资料 + hole 登记 | metadata compile | 9 slots | — | 7 ms |
| Attending 计划 + 委托（洞屏蔽） | joint prefill, Attending | 7（obs015 skipped） | 233 | 112.0 s |
| Pharmacy 子智能体读取并返回 | joint prefill, Pharmacy | 8（含 obs015） | 91 | 91.5 s |
| 填洞 | replace, same extent | gen 1→2 | — | 1 ms（metadata） |
| Attending 最终交接（洞公开） | joint prefill, Attending | 8（7 obs + hole；obs015 skipped） | 206 | 125.3 s |

关键观察：

- **权限执行正确**：Attending 从头到尾没有收到 `obs015`（在 plan 和 final 两次都是 skipped）；Pharmacy 子智能体收到了私有记录。
- **洞的可见性正确**：Attending 的 plan 视图没有 hole；fill 后 `view_count=0`，final 视图包含已填 hole（cells=160）。
- **返回结果真实影响主智能体**：填洞前 `minimum_stock_working_vials=null`；填洞后 final 为 `200`、`tentative_not_finalized`，并引用 `hole:pharmacy-report` 作为 evidence。
- **GDN 一致性**：本 case 的 final 视图是填洞后重新联合 prefill 的（cold view），因此 QSA 和 GDN 都一起看到了子智能体报告；我们没有把“主已生成后缀后只解开 QSA 屏蔽”当作等价实现。

## 4. 这个 case 证明了什么 / 没证明什么

证明：

- 真实 COLLABMEM core case 中，Attending 的角色视图无法获得 Pharmacy 私有事实；通过“挖洞 → 屏蔽 → Pharmacy 子智能体返回 → 填洞 → 解除屏蔽 → Attending 继续”，主智能体能够完成一个**自己单独无法完成**的药品交接。
- ACL 在引擎视图层执行，而不是模型自行遵守：Attending 视图跳过私有记录，Pharmacy 视图包含它。
- 子智能体返回内容被写入固定位置/固定容量的洞（generation 1→2，position 不变），而不是把子智能体整段推理拼接进主上下文。
- 最终答案真实使用洞里的 `200` 和 tentative 状态；这来自子智能体私有记录。

边界：

- 这是单次确定性冒烟（temperature=0，seed=1234），使用 **8 条相关记录的子集** 与 Qwen4-35B-A3B 本地模型；不是官方 COLLABMEM judge 分数，也不是全 61 条/全 50 probe 评测。
- 本 case 的最终主视图在填洞后重建（联合 prefill），所以“跨等待保持原 QSA/GDN 前缀零重算”并未在此演示；如果要在不重建的情况下保持零重算，必须保留洞前 checkpoint 并从洞处回放/续写 GDN，这正是下一阶段引擎要做的事。
- 没有测试多个并行子智能体、同一洞的冲突写、旧视图并发读者、真实工具调用/多轮；这些属于后续工作。
- 本 case 使用角色各自联合 prefill 的视图（Pharmacy 与 Attending 有独立 GDN），不是“一份全量共享 GDN 上仅 mask QSA 给所有角色”的弱隔离路径。

## 5. 复现

```powershell
node experiments/collabmem_hole_collab_case.mjs
```

需要本地 data 目录（`C:/tmp` 默认）包含官方 COLLABMEM core 文件，且 8081 引擎为支持 `qsa_joint_prefill` 的 build（`0637FA6D…`）。完整脚本、原始 JSON 在仓库 `results/qsa_collabmem_20261226/` 与 `scripts/qsa_collabmem_20261226/`。
