# 两阶段屏蔽式顺序 prefill：前段先 prefill，后段 QSA 不可见前段，再解除屏蔽询问

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `575210BECBF065AA0826283F41EE71E1B1C4B88D91A8F0F95290E9AC3775BA05`（`isolated_query` + `qsa_joint_prefill=false`）  
模型：Qwen4-35B-A3B，thinking off  
脚本：`experiments/qsa_two_stage_mask_prefill.mjs`、`experiments/qsa_two_stage_recheck.mjs`  
原始结果：`experiments/qsa_two_stage_mask_prefill_results.json`、`experiments/qsa_two_stage_recheck_results.json`

## 测试的协议

用现有 `isolated_query` 的 `qsa_isolated_gdn_view` 路径（不是上一轮失败的直接 QSA cell 拼接）：

1. 在 view sequence 中先解码第一段 `state:a`（QSA+GDN 看到它）；
2. 把 `state:a` 的 QSA KV/indexer cells 移到 hide 序列，下一段 `state:b` 在 view sequence 里 prefill，**其 QSA attention 看不到 `state:a`**；
3. 以此类推（三段时 C 也看不到 A/B 的 QSA cells）；
4. 所有段完成后恢复所有 QSA cells；query sequence 完整 clone 该 view（QSA+GDN），在 qpos=72/48 解码问题并生成。

**重要**：这里隐藏的是 QSA KV/indexer 块；view sequence 的 **GDN recurrent state 仍然连续经过前面的段**（GDN 不可按块隐藏）。所以“后段不可见前段”在本次测试中是 **QSA attention 不可见**，不是整个 hybrid state 完全独立。

## 结果

三块设计：`state:a` = “The stored value is amber.”，`state:b` = “The stored value is BRAVO-52.”，`state:c` = “The stored value is NightDesk.”，固定位置 0..24、24..48、48..72，各 24 cells。

| 测试 | 输出 | 结果 |
|---|---|---|
| 2 块（amber / BRAVO-52），QSA 屏蔽式顺序 view + 询问 | `first=DELTA-10, second=ECHO-20`（编造值，finish=stop，10.5 s，cache miss） | ❌ |
| 3 块（amber / BRAVO-52 / NightDesk），QSA 屏蔽式顺序 view + 询问 | `ALPHA-51 / CHARLIE-53 / ECHO-54`（编造值，finish=stop，11.0 s） | ❌ |
| 把 `state:b` 替换成 COBALT-77（gen 2，位置 24..48 不变，视图失效重建）后再问三块 | `amber / COBALT-77 / NightDesk`（finish=stop，9.7 s） | ✅ |
| 同一原数据联合 prefill 对照（上轮） | `amber / BRAVO-52 / NightDesk` | ✅ |

### 复测（排除“第一次使用 / 缓存 / 重建”巧合）

`experiments/qsa_two_stage_recheck.mjs` 在不同 workspace 重新跑：

| 变体 | 输出 | 结果 |
|---|---|---|
| 原始 BRAVO-52，首次 query | ALPHA-51 / CHARLIE-53 / ECHO-54 | ❌ |
| 原始 BRAVO-52，第二次 query（view cache hit） | 同样 ALPHA-51 / CHARLIE-53 / ECHO-54 | ❌ |
| 原始 BRAVO-52，replace 成相同文本 → 视图重建后 query | 同样 ALPHA-51 / CHARLIE-53 / ECHO-54 | ❌ |
| 从一开始就用 COBALT-77（首次 query） | amber / COBALT-77 / NightDesk | ✅ |
| 原始 BRAVO-52，replace 成 COBALT-77 后 query | amber / COBALT-77 / NightDesk | ✅ |

所以不是“首次使用”或缓存问题，而是**当前 QSA 屏蔽式顺序 view 对具体状态内容敏感**：COBALT-77 版本三块都能读；BRAVO-52 版本两个或三个块都读不出来，稳定答出泛化编造值。

## 结论

- 两阶段协议在 `amber / COBALT-77 / NightDesk` 这个内容组合上成功，说明“前段先 prefill、后段 QSA 屏蔽前段、恢复后询问”的**机制路径能跑通**；
- 但同一结构换成 `BRAVO-52` 就稳定失败，即使位置/容量/cells 都相同，联合 prefill 对照又能答对。**目前不能把它当作稳定可用的多状态独立 prefill 方案**；
- 失败点不是位置元数据（pos_start/pos_end/shared_cells 均正确），更像是 `qsa_isolated_gdn_view` 中“前段 QSA 被隐藏、但 GDN 仍连续”的不对称状态与 QSA 稀疏选块/具体 token 内容之间的交互，导致某些块（BRAVO-52 那段）被漏读或未被正确表示；
- 如果要求后段连 GDN 也不可见前段，那是完全独立 hybrid state 的合并问题；本次没有实现，也不能用 QSA hide 来冒充。

## 下一步

1. 对失败用例查 QSA indexer/attention 是否选中 `state:b` 的块，比较 BRAVO-52 与其 tokenizer 形态；
2. 尝试在 view 构建时使用纯 QSA-only 状态（不把前段放入同一 GDN）或对 GDN 做分段 checkpoint / 回放；
3. 在两段协议下测更多内容/角色状态，确定失败率是否普遍，而不是 1 个 token 组合。
