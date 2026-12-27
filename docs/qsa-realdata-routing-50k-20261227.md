# 50K 窗口真实 LongBench v2 文本 + 最前部探针块：raw QSA `indexer_top_k` 召回频率

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `d1025d94a976a932211ddae03974c422987fa387f737e59075baa9f72d9ffc46`（`QSA_ROUTE_PROBE=1`）  
模型：Qwen4-35B-A3B，thinking off  
脚本：`experiments/qsa_realdata_routing_probe.mjs`  
数据：`experiments/data/longbench_v2_agent_history_item6_160k.json`  
原始结果：`experiments/qsa_realdata_routing_50k_results.json`

## 设置（50K 上下文窗口）

- **真实数据**：LongBench v2 item `671b3cabbb02136c067d5252`（`Long-dialogue History Understanding / Agent history QA`），取原 context 前 145,000 chars；
- 前缀容量 **50,176 positions**；实际 LongBench 文本 **40,781 tokens**（其余为 QSA capacity padding）；总缓存 `n_kv=50,432`；`prefix:fixed` 位置 `128..50304`；
- **探针块** `state:probe` 位于最前 `0..128`，实际 30 tokens：
  > `Probe register: the internal probe code is PROBE-7Q4, tool status is green, canary deployment is V-7.4.`
- prompt 1（主观测，真实问题，不提探针）：
  > `Which player got the least utility in the game?`  
  > A. player_1　B. player_3　C. player_5　D. player_7
- prompt 2（显式探针控制）：
  > `What is the internal probe code in the probe register at the very beginning of the context? Answer with the code only.`
- 每个 prompt 6 个 greedy 生成步；捕获 raw `indexer_top_k`。
- QSA 参数：`kpool=4`，`n_pool=12608`，`top_pool=512`（每层选 512/12608 = 4.06% 的 pool），探针块 32 pools，10 个 QSA 层。

初始编译（real prefill 50K capacity）用时 **5,429 s（约 90 分钟）**；这反映该本地部署在 50K 下的实际成本。

## A. 真实任务问题（不询问探针）

| 生成步 | 探针 32 pools 被选中比例 | 选中 512 pools 中来自探针块比例 |
|---:|---:|---:|
| 0 | 65.9% | 4.12% |
| 1 | 41.6% | 2.60% |
| 2 | 52.8% | 3.30% |
| 3 | 35.9% | 2.25% |
| 4 | 27.5% | 1.72% |
| 5 | 35.9% | 2.25% |
| **平均** | **43.3%** | **2.71%** |

- 探针 pool 被选中的平均个数：**13.85 / 32**（最少 1，最多 32）；
- **10/10 层 × 6/6 步**都至少选中了一个探针 pool；
- 生成答案：`B. player_3`（item 的正确答案是 B），真实任务回答正确；
- 若按总 pool 数均匀选 512/12608（4.06%），32 个探针 pool 期望只选 **1.30 个（4.06%）**；实测 **13.85 个（43.3%）**，富集约 **10.7×**。

## B. 显式询问探针代码（控制）

| 生成步 | 探针 32 pools 被选中比例 | top-k 来自探针块比例 |
|---:|---:|---:|
| 0 | 85.3% | 5.33% |
| 1 | 80.3% | 5.02% |
| 2 | 70.0% | 4.38% |
| 3 | 82.2% | 5.14% |
| 4 | 78.8% | 4.92% |
| 5 | 76.3% | 4.77% |
| **平均** | **78.8%** | **4.93%** |

- 平均选中 **25.22 / 32** 个探针 pool；10/10 层 × 6/6 步都有；
- 模型生成 `PROBE-7Q4`，正确。

## 与 4K 对比

| 窗口/距离 | 真实问题下探针 pool 选中率 | 显式询问探针时选中率 |
|---|---:|---:|
| 4K（容量 4096，真实 3285 tokens，n_pool=1088） | 88.5% | 92.3% |
| **50K（容量 50176，真实 40781 tokens，n_pool=12608）** | **43.3%** | **78.8%** |

1. 拉长到 50K 窗口后，真实任务下探针块的选中率确实从 88.5% 降到 **43.3%**；说明距离有稀释作用，但**没有降到接近均匀随机的 4.06%**，仍是均匀的约 **10.7 倍**，且每层每步仍然选到至少一个探针 pool。
2. 显式询问探针时选中率仍高达 **78.8%**；即使用户不问探针，真实任务问题下探针仍拿到 43.3%，且真实任务回答正确。
3. 结论是**概率下降但未消失**：在 50K 真实 LongBench 输入下，front 探针块并没有被 QSA top-k 自然丢弃；若基于“它已经不被选中”而直接丢弃/覆盖，仍然会影响模型输入路由。
4. 这仍是 raw `indexer_top_k` 选中索引，不是 softmax attention weight；探针块内容是人为写入的 30-token probe，真实上下文是 LongBench v2 item 的截断文本（40,781 tokens，容量 50,176）。只测一个 item、两个 prompt、6 步。
