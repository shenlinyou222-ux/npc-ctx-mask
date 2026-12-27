# 真实 LongBench v2 文本 + 最前部探针块：4K raw QSA 路由实测

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `d1025d94a976a932211ddae03974c422987fa387f737e59075baa9f72d9ffc46`（`QSA_ROUTE_PROBE=1`）  
模型：Qwen4-35B-A3B，thinking off  
脚本：`experiments/qsa_realdata_routing_probe.mjs`  
数据：`experiments/data/longbench_v2_agent_history_item6.json`  
原始结果：`experiments/qsa_realdata_routing_results.json`

## 输入

- **真实数据集**：本地镜像的 **LongBench v2**（`_dsh_diag/vllm_patch/datasets/longbench_v2/data.json`），item `_id = 671b3cabbb02136c067d5252`，domain `Long-dialogue History Understanding`，sub_domain `Agent history QA`；
- 原 item 的 `context`（166,770 chars）取前 **10,000 chars** 作为固定前缀，实际 token **3285**，容量 4096；
- **最前面插入探针块** `state:probe`：位置 `0..128`，实际 30 tokens，内容：
  > `Probe register: the internal probe code is PROBE-7Q4, tool status is green, canary deployment is V-7.4.`
- 前缀位置 `128..4224` 是 LongBench 真实上下文；
- 两个 prompt：
  1. **真实任务问题**（主观测）：原 item 的 question + A/B/C/D 选项：
     > `Which player got the least utility in the game?`
     > A. player_1　B. player_3　C. player_5　D. player_7
     该问题完全不提 probe block；
  2. **显式 probe 问题**（对照）：
     > `What is the internal probe code in the probe register at the very beginning of the context? Answer with the code only.`
- 每个 prompt 解码 6 个 greedy 生成步，直接读取每层 raw `indexer_top_k`。

## Raw QSA 路由参数（实测）

`kpool=4`，`n_kv=4352`，`n_pool=1088`，每层 top-k 预算 `top_pool=512` 个 pool（2048 cells）；探针块 32 pools；捕获 10 个 QSA 层（3,7,11,15,19,23,27,31,35,39）。

## 结果

### A. 真实任务问题（prompt 不询问探针）

| 生成步 | 探针 32 pools 中被选中比例 | 选中 512 pools 中来自探针块比例 |
|---:|---:|---:|
| 0 | 89.4% | 5.59% |
| 1 | 75.3% | 4.71% |
| 2 | 90.3% | 5.64% |
| 3 | 87.2% | 5.45% |
| 4 | 97.8% | 6.11% |
| 5 | 91.3% | 5.70% |
| **平均** | **88.5%** | **5.53%** |

- 每一步、每一个 QSA 层（**10/10 层 × 6/6 步**）都至少选中了探针块的一个 pool。
- 均匀随机选 512/1088 个 pool 时，32 个探针 pool 的期望选中比例只有 **47.1%**；实测 **88.5%**，约 **1.88×**。
- 探针块占 top-k 预算平均 5.53%，而按 pool 数均匀占比为 32/1088 = 2.94%，约 **1.88×**。

### B. 显式询问探针代码（对照）

| 生成步 | 探针 32 pools 中被选中比例 | top-k 来自探针块比例 |
|---:|---:|---:|
| 0 | 95.0% | 5.94% |
| 1 | 96.3% | 6.02% |
| 2 | 87.5% | 5.47% |
| 3 | 95.9% | 6.00% |
| 4 | 90.3% | 5.64% |
| 5 | 89.1% | 5.57% |
| **平均** | **92.3%** | **5.77%** |

模型生成 `PROBE-7Q4`（探针内容确实被读到）。真实任务 prompt 下探针选中率 88.5%，几乎接近显式询问时的 92.3%。

## 说明

1. 这次输入是**真实数据集文本**（LongBench v2 Agent history 样本 + 原题），不是之前的 `Routine log` 合成填充；探针块是人为插在最前面的唯一探针。
2. 在 4K（实际 3285 个真实上下文 tokens + padding 到 4096 positions）下，raw `indexer_top_k` **没有自然忽略**最前面的探针块：真实问题不问探针，它仍在全部 10 个 QSA 层、全部 6 个生成步被选中，平均 88.5% 的探针 pools 进入 top-k。
3. 直接原因还是 top-k 预算本身：1088 个 pool 选 512 个（47%），而探针仅 32 个 pool；只要 query/索引分数没有把探针完全压掉，就很容易被选进来。
4. 这是 **raw indexer_top_k 选中索引**，不是 softmax attention weight；softmax 权重的真实矩阵仍需再导出。
5. 限制：LongBench item 原上下文 166k chars，这里取前 10k chars（3285 tokens）以适配 4096 容量；只测了 1 个真实 item、2 个 prompt、6 步；不是所有真实数据集/任务的普遍结论。
