# 只补 QSA 缓存块、GDN stale：追加 8 道其他题目

日期：2026-12-26  
引擎：`llama-server.exe` SHA256 `2dfde85d6f537516b791976fbd9208ee904f5f0dd1ab19cda93f28ad27811266`  
模型：Qwen4-35B-A3B，thinking low（另对失败题跑 thinking off）  
脚本：`experiments/qsa_late_fill_gdn_more_cases.mjs`  
原始结果：`experiments/qsa_late_fill_gdn_more_cases_results.json`、`..._override_cases_results.json`、`..._edge_nothink_results.json`、`..._state_trace_nothink_results.json`

## 目的与做法

在 cm35 真实药品交接 case 之外，用 8 道短题检查：**填洞只补 QSA KV/indexer cells、不更新 GDN**，长程/多步任务上是否会出现差异。每道题都编译两个 prefix 片段 + 一个容量 128 tokens 的结果洞（真实结果 12–32 tokens），同一 prompt、seed=1234、temperature=0、thinking low；唯一差别：

- `full_joint`：prefix → 结果洞 → prompt 普通联合 prefill，GDN 经过结果；
- `late_qsa_only`：prefix-only GDN 状态；结果 QSA cells 从 helper（prefix→结果）复制过来；GDN 没看过洞。

## 结果（thinking low，max_tokens=600）

| 任务 | 测试内容 | full_joint | late_qsa_only |
|---|---|---|---|
| `conflict_update` | prefix 旧码 OLD-111；洞给出新码 NEW-777 并撤销旧码 | ✅ `{"value":"NEW-777"}`（20 tokens） | ❌ length 600，空最终输出（116.7 s） |
| `conditional_calc` | 洞给 drip rate 7.5；结合 prefix 阈值>6→间隔8h | ✅ 8（68 tokens） | ✅ 8（21 tokens） |
| `rule_composition` | 洞给 Pharmacy 批准+旧药 retired；结合 prefix 审批/有效性规则 | ✅ Enoxaparin_SC + Pharmacy + true（50 tokens） | ✅ 同样正确（152 tokens） |
| `ledger_arithmetic` | prefix 100 credits/每条规则；洞给 3 次迟到−15、2 次申诉+5 | ✅ **65**（41 tokens） | ✅ **65**（201 tokens） |
| `override_carrier` | prefix 旧承运商 NorthLine；洞切换 SouthBay | ✅ SouthBay（70 tokens） | ✅ SouthBay（52 tokens） |
| `dose_reduction` | prefix 500mg/日、每片250mg；洞改为250mg/日 | ✅ 1 tablet（103 tokens） | ✅ 1 tablet（139 tokens） |
| `escalation_revoked` | prefix 先呼 Cardiology；洞撤销并改为先呼 Pharmacy | ❌ length 600，空输出（120.6 s） | ✅ Pharmacy（168 tokens） |
| `state_trace` | floor 3 依次 RED+2、BLUE−1、RED+2，应 6 | ❌ 输出 `final_floor=4`（wrong answer，stop，8 tokens） | ❌ length 600，空输出（117.6 s） |

- thinking low 合计：`full_joint` **6/8**，`late_qsa_only` **6/8**；两者同过的题 5 道。
- 两处不一致方向相反：`conflict_update` 仅 late 失败，`escalation_revoked` 仅 full 失败；`state_trace` 两者都没做对（full 直接答错 4；无 thinking 时也答 4，是题目/模型理解问题）。

## 对失败题补跑 thinking off

| 任务 | full_joint | late_qsa_only |
|---|---|---|
| `conflict_update` | ✅ `NEW-777`，10 tokens，13.1 s | ✅ `NEW-777`，10 tokens，12.9 s |
| `escalation_revoked` | ✅ `Pharmacy`，8 tokens，12.5 s | ✅ `Pharmacy`，8 tokens，12.5 s |
| `state_trace` | ❌ `final_floor=4`，7 tokens | ❌ `final_floor=4`，7 tokens |

→ 两处 thinking low 的失败都是 **打满 600 tokens、`finish_reason=length`、没有最终 JSON 的思考不收敛**；关掉 thinking 后两种填法都直接答对。`state_trace` 在两种填法、开/关 thinking 下都答同一个错误 4，属于模型未按题意做顺序运算，与 GDN stale 无关。

## 更新后的结论

1. **追加 8 题后，没有找到“只补 QSA、GDN stale 导致答案变差”的稳定证据。** 在完整完成的题目上，`late_qsa_only` 和 `full_joint` 给出的答案一致且正确（conditional_calc、rule_composition、ledger_arithmetic、override_carrier、dose_reduction；以及无 thinking 的 conflict_update、escalation_revoked）。
2. 两个出现差异的题，方向相反且均为 thinking low 的 600-token 思考截断：一个仅 full 失败，一个仅 late 失败。**这不是 GDN stale 特有的失败模式**；同一题关掉 thinking 后两种模式都通过。
3. 当前最主要的失败来源仍是 **thinking low 下的思考不收敛**（`finish_reason=length`、无最终答案），而不是 QSA-only 填洞本身。这个非终止现象在此前 full-joint 对照中也出现过。
4. `state_trace` 是题目/模型理解不稳定：两种模式、无 thinking 时都输出 4（正确应为 6），不能作为 GDN 差异证据，保留在结果里作为共同失败。

## 仍需保留的边界

- 这些题目都很短（prefix 约 20–48 tokens，洞 128 tokens），只能说明**短程、单轮、直接取用或简单组合**不依赖 GDN 看过洞。
- 仍可能在某些场景 GDN stale 有影响：需要反复续写很多 token 的长程推理、结果在后续被再次压缩/遮蔽（QSA 看不到）、多轮累积状态、或 placeholder 含强冲突旧值。当前没有证据证明这些场景可省略 GDN 重算。
- 每道题一个 seed，thinking low 的截断也会随模式出现（两方向），因此目前不能把个别截断归因于 GDN；需要更大样本或检查 reasoning token 才能进一步定位。
- 这些是自建机制题，不是 COLLABMEM 官方 probe 分数。
