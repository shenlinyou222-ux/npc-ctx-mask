# 大单块状态：独立 prefill、只更新该块、主智能体单块读取

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `575210BECBF065AA0826283F41EE71E1B1C4B88D91A8F0F95290E9AC3775BA05`  
模型：Qwen4-35B-A3B，thinking off  
脚本：`experiments/qsa_large_single_block_state.mjs`  
原始结果：`experiments/qsa_large_single_block_state_results.json`

## 测试

按“每次只使用/更新一个较大的状态块”的协议，扫描容量 **128 / 256 / 512 tokens**：

- 单块 `state:main` 固定在位置 `0..capacity`；
- 初始内容（真实 25 tokens，其余 pad）：
  `State register: approved transfer limit is 400 USD. Approval code is T-17. Owner is Treasury.`
- **真实** `isolated_compile`（不是 metadata-only）独立 prefill 这一块；记录用时、cells、位置；
- 主智能体只通过 `isolated_assemble_query` 拼入这一个独立块并询问 JSON：`{"limit":0,"code":"..."}`；
- 然后只在同一 extent 上 `replace=true` 重新 prefill 这一块为 650 USD / T-29，记录 compile 用时；再次只拼这一块询问；
- 没有同时拼多个独立块，没有在末尾追加，也没有重新 prefill 其他前缀。

## 结果

| 容量 | 初始 prefill | 初始 query | 只更新该块（gen 1→2） | 更新后 query | 检查 |
|---:|---:|---|---:|---|---|
| 128 | 6.08 s | 7.79 s → `{"limit":400,"code":"T-17"}` | 5.92 s；pos 0..128 不变，cells=128，views=0 | 7.62 s → `{"limit":650,"code":"T-29"}` | ✅ |
| 256 | 10.30 s | 7.63 s → `{"limit":400,"code":"T-17"}` | 10.09 s；pos 0..256 不变，cells=256，views=0 | 7.26 s → `{"limit":650,"code":"T-29"}` | ✅ |
| 512 | 19.29 s | 7.29 s → `{"limit":400,"code":"T-17"}` | 19.31 s；pos 0..512 不变，cells=512，views=0 | 7.30 s → `{"limit":650,"code":"T-29"}` | ✅ |

三个容量全部通过（`PASSED true`）：

- 每次更新只重新真实 prefill `state:main` 这一个块，generation 1→2，位置和容量不变；
- 初始/更新后的主回答均正确：`400 / T-17` → `650 / T-29`；
- 单块直接拼接路径 `isolated_assemble_query` 对 128/256/512 均能读出；
- 主 query 自身约 7.3–7.8 s，基本不随块容量增加而增加。

## 观察

1. **大单块方案可用**：128/256/512 tokens 的独立 prefill、只更新一块、主读取都正确；不需要冒险把多个独立 QSA 块拼在一起。
2. **更新代价随容量线性增长**：真实状态仅 25 tokens，但源序列按容量 padded decode，所以 128/256/512 的更新编译约 5.9/10.1/19.3 s。容量越大，单块更新越贵；需要按状态载荷选择容量或采用更紧凑的分块/packing。
3. 本实验验证的是**单个大块**；之前“三块独立 prefill 后同时拼接”的失败仍在，不能由本实验推出多块同时可见也可用。
4. 本次主 query 只看到这一块；没有包含长共享前缀 `P` 或工具的 GDN 状态；长前缀下 `P+B` vs `B` 的大规模性能对照仍待做。
