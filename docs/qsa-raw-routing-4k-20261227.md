# 4K 距离下 QSA raw indexer_top_k 选中率（图内探针，不是 TVD）

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `d1025d94a976a932211ddae03974c422987fa387f737e59075baa9f72d9ffc46`；`libqsa_dual.dll` SHA256 `b1ba206143abd82856ed13ae2101be55364d48a6b97fa1a0c5a56cbb0bd9a879`；`libllama.dll` SHA256 `09489becd6540f056c13f40bdedf600937487cc66f7724b4ad8ab5dc50777cd1`（启动时 `QSA_ROUTE_PROBE=1`）  
模型：Qwen4-35B-A3B，thinking off  
脚本：`experiments/qsa_state_selection_probe.mjs`  
原始结果：`experiments/qsa_state_selection_probe_4k_results.json`、`experiments/qsa_state_selection_probe_smoke_results.json`

## 之前为什么没数据 / 这次怎么做的

之前用 scheduler eval callback 抓 `indexer_top_k`，在 GPU/MoE 图触发 `llama-context.cpp:3226 GGML_ASSERT(id < n_expert)`，CPU-only 也触发 `ggml-cpu/ops.cpp:5673` 断言，没拿到数据。

这次改走**图内显式输出**（不走 eval callback）：

1. 在 `src/models/qwen4exp.cpp::build_qsa_sel` 里，`ggml_top_k` 之后，如果 `QSA_ROUTE_PROBE=1`，把最后一个 query token 的 `indexer_top_k` 池索引复制到一个显式 `ggml_set_output` 的 I32 输出张量；
2. 在 `qsa_dual.cpp` 的 `qd_probe_begin` 后，`llama_process` 返回立即读这些输出，写入 `qd_probe` 缓存；
3. `server-subagent.cpp` 新增 `state_selection_probe`：在 persistent base 的 clone 上逐 token 解码，按 QSA 层统计 top-k pool 里有多少落在 state block 的 `0..127` 位置，**存的是 raw indexer_top_k 索引，不是 TVD**。

## 4K 实测

布局与之前 4K causal 探针相同：

- `state:probe` 位置 `0..128`，真实 20 tokens，只写入一次，不更新；
- `prefix:fixed` 容量 4096，真实 **3492 tokens**；
- prompt `qpos=4224`（容量坐标系），实际本次 token 序列起点 4311 左右，缓存 `n_kv=4352`；
- QSA 参数（引擎实测）：`kpool=4`，`n_pool=1088`，**每层 top-k 预算 `top_pool=512` 个 pool = 2048 cells**，共捕获 10 个 QSA 层（layer id 3,7,11,15,19,23,27,31,35,39）。
- 状态块 128 cells = **32 个 pool**。

8 个生成步，每步统计：

| step | 选中的 512 个 pool 中来自状态块的平均比例 | 32 个状态 pool 中平均被选中比例 | 10 层中至少选中一个状态 pool 的层数 |
|---:|---:|---:|---:|
| 0 | 4.88% | 78.1%（25.0/32） | 10/10 |
| 1 | 5.39% | 86.3%（27.6/32） | 10/10 |
| 2 | 5.55% | 88.8%（28.4/32） | 10/10 |
| 3 | 5.47% | 87.5%（28.0/32） | 10/10 |
| 4 | 4.53% | 72.5%（23.2/32） | 10/10 |
| 5 | 4.63% | 74.1%（23.7/32） | 10/10 |
| 6 | 5.10% | 81.6%（26.1/32） | 10/10 |
| 7 | 4.77% | 76.3%（24.4/32） | 10/10 |
| **平均** | **5.04%** | **80.6%（25.8/32）** | **10/10** |

各层 raw top-k 计数（state_pools_selected / 32）：

| step | L3 | L7 | L11 | L15 | L19 | L23 | L27 | L31 | L35 | L39 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 32 | 32 | 32 | 26 | 25 | 18 | 22 | 15 | 16 |
| 1 | 32 | 31 | 32 | 28 | 32 | 29 | 20 | 32 | 18 | 22 |
| 2 | 32 | 28 | 32 | 32 | 32 | 32 | 26 | 32 | 23 | 15 |
| 3 | 32 | 32 | 32 | 29 | 31 | 30 | 23 | 32 | 23 | 16 |
| 4 | 32 | 14 | 8 | 32 | 22 | 32 | 22 | 32 | 22 | 16 |
| 5 | 32 | 14 | 11 | 30 | 23 | 32 | 21 | 32 | 27 | 15 |
| 6 | 32 | 18 | 19 | 32 | 32 | 32 | 20 | 32 | 29 | 15 |
| 7 | 32 | 15 | 10 | 30 | 22 | 32 | 20 | 32 | 28 | 22 |

短距离 192 对照：`n_pool=128`、`top_pool=128`、状态块 32 pools 全部被选中；因为此时 top-k 预算覆盖了整个上下文。

## 说明了什么

1. **4K 距离下 QSA 并没有用稀疏 top-k 把前部状态块排除在外**：10 个 QSA 层、8 个生成步中，每层每步都至少选中了状态块的一个 pool。
2. 状态块的 **32 个 pool 平均有 80.6% 被选中**（25.8/32），高于均匀选中概率 **47.1%**（512/1088）约 **1.71 倍**；状态 block 占 top-k 选中的 512 个 pool 的平均 **5.04%**，高于按 pool 数均匀占比 **2.94%**（32/1088）约 1.71 倍。
3. 为什么会这样：**top-k 预算在 4K 下是 512 个 pool / 1088 个 pool，等于选中了 47% 的 pool**，并不是“从几百个里只挑几个”的极稀疏设置；状态块又在 prompt 里被明确要求读取（tool result / deployment version / canary），因此它的 32 个 pool 很容易进入选择集。
4. 这是 raw **indexer_top_k 路由索引** 的真实数据矩阵统计，不是 TVD 代理，也不是 softmax attention weight。它直接回答了“选中概率”：4K 下状态块 pool 平均 80% 被选中，且所有层都选中。softmax 权重尚未导出，仍需再抓 `kq_soft_max`；输入文本这一轮仍是合成前缀/prompt，不是真实 agent trace。
