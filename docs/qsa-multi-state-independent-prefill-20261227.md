# 多个小状态块独立 prefill 后拼接给主智能体：本轮实测

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `575210BECBF065AA0826283F41EE71E1B1C4B88D91A8F0F95290E9AC3775BA05`（包含新增 `isolated_assemble_query`；本次运行 PID 7596）  
模型：Qwen4-35B-A3B，thinking off（排除 thinking 截断干扰）  
脚本：`experiments/qsa_multi_state_independent_prefill.mjs`  
原始结果：`experiments/qsa_multi_state_independent_prefill_results.json`

## 测试设计

三个小状态块，每个容量 24 tokens、真实 tokens 分别 6/10/7，固定连续位置：

| 块 | 位置 | 原始内容 |
|---|---|---|
| state:a | 0..24 | The stored value is amber. |
| state:b | 24..48 | The stored value is BRAVO-52. |
| state:c | 48..72 | The stored value is NightDesk. |

1. 用 `isolated_compile` **真实 prefill**（不是 metadata-only）：三个块分别在三条 source sequence 里独立解码，每条只包含自己的块；随后 `isolated_inspect` 验证三块各自仍有完整 24 cells、位置连续。  
2. 新增 `isolated_assemble_query`：把三个独立 source sequence 的 QSA KV/indexer cells 用 `qd_share` 直接复制到一条新的 query sequence 的同绝对位置上；**不重新 prefill 状态块**；问题 prompt 从 qpos=72 解码。  
3. 对照：同一批块、同一 prompt，用 `isolated_query` + `qsa_joint_prefill=true` 联合 prefill。  
4. 替换 state:b（`replace=true`，真实 prefill）到同一 extent，generation 1→2，位置与容量不变；再独立拼接给主智能体。  
5. 单独拼 state:b，验证“只拼一个块”时是否能读到新值 `COBALT-77`。

## 结果

### 独立 prefill / 位置元数据

- 三个 source sequence 各自真实解码成功：`state:a` 0..24、`state:b` 24..48、`state:c` 48..72，每块 `cells=24`，`isolated_prefill=true`，`next_pos=72`；
- 每个 source sequence 只包含自己的块，没有混合其他块；
- state:b 替换后：位置仍为 24..48、capacity 24、cells 24、generation 2；A/C 未被重写；视图缓存清空。

### 但直接把多个独立 QSA 块拼给主智能体：**失败**

| 测试 | 结果 |
|---|---|
| 拼接 3 个块 → 按顺序回答 first/second/third（替换前） | ❌ `{"first":"The stored value is alpha.","second":"The stored value is bravo.","third":"The stored value is charlie."}`，与真实值无关；`finish=stop`，28 completion tokens |
| 同一拼接，问“列出所有存在的值（顺序不限）” | ❌ 输出 France/Germany/Italy…等通用国家首都列表，根本没读到三个块；`finish=length`（max_tokens=300，不是本题关键） |
| 对照：同三块 `qsa_joint_prefill=true` | ✅ `{"first":"amber","second":"BRAVO-52","third":"NightDesk"}`，`finish=stop`，19 tokens |
| 替换 B 后再拼接 3 个块 → first/second/third | ❌ 三格都回答 `The stored value is amber.`，没有读到更新后的 `COBALT-77` 或 `NightDesk`；`finish=stop` |
| 只拼接 state:b（1 个独立块） | ✅ `{"value":"COBALT-77"}`，`finish=stop`，正确读到更新后的值 |

结论很明确：

> **单个独立预填的 QSA 状态块可以被直接拼进主 query 并读出；但把多个独立预填的 QSA 块拼在一起，主模型当前读不出来。** 位置元数据（0..24、24..48、48..72）在每个 source 和最终 query 中都正确，但结果不等价于同位置的联合 prefill，因此这不是“位置字段没填对”这么简单。

## 这说明什么 / 可能原因

1. **独立 prefill 本身没问题**：三个块各自在自己的 source sequence 中完成真实解码，块大小和位置正确；只拼 state:b 时模型确实读到 `COBALT-77`。
2. **多块拼接失败**：当前 `qd_share` 直接把多个独立 source 的 QSA KV/indexer cells 合入一条新 query sequence，并不能让 QSA 正确检索多个来源；可能是 QSA indexer/attention 的序列级元数据（pool、块归属或索引）没有随 cells 正确合并，或缺少所有状态块共同作用的前置 GDN/hidden state。具体根因还需要读 `qsa_dual` 内部 / 增加逐层选块审计确认。
3. **这不是 GDN 单独导致的简单问题**：单块拼接在 GDN 同样未包含来源块的情况下成功，三块则失败；说明多源 QSA 拼接本身存在目前尚未解决的实现障碍。
4. 也**不能**把联合 prefill 控制的结果当成独立 prefill 成功：联合 prefill 重新按顺序处理了三块，模型当然能答对；它证明了数据和 prompt 没问题，同时反衬独立拼接路径失败。

## 下一步

需要先修 `isolated_assemble_query`/QSA 合并索引，再谈多状态独立 prefill 的效率：

- 检查 `qd_share` 是否只复制 KV cells 而没复制 QSA indexer 的 pool/block 归属；
- 检查多条 source seq 拼入同一条 query seq 后，QSA indexer 是否为合并后的块集合重建索引；
- 对比“只拼 1 个块成功、2 个/3 个失败”的最小二块用例，定位是跨源块索引还是 GDN；
- 修好后再重测顺序问答、序号错位和替换后的新值。
