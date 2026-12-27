# Qwen3.5-0.8B 真实 LongBench v2 文本上的 raw attention weight（位置可选、无探针提示）

日期：2026-12-27  
模型：本地 **Qwen3.5-0.8B**（`C:\Users\user\model_backup_20261222\Qwen3.5-0.8B`，GPU RTX 5060 8GB，bfloat16，eager attention）  
脚本：`experiments/small_model_probe_attention.py`  
原始结果：`experiments/qsa_small_model_attention_probe_results.json`

## 修正的设计

1. **真实数据集文本**：LongBench v2 item `671b3cabbb02136c067d5252`（Agent history QA）的真实 context，取 **3,800 tokens** 作为上下文；真实问题 + A/B/C/D 选项作为 prompt。
2. **探针不放在位置 0**：最前面是真实 LongBench 文本，与探针无关。探针块（30 tokens）插入到真实上下文内部的多个位置：
   - p = **256 / 1024 / 2048 / 3072 / 3600** tokens；
   - 每个位置前面都有一段真实 LongBench 文本，最前面 256 tokens 尤其完全是真实文本。
3. **不加任何提示探针的 system prompt**：只使用 user 一条消息（`enable_thinking=False`）；模板里没有“front state register / probe / cached blocks”等字样。
4. 探针文本是中性寄存器：
   > `Probe register: the internal probe code is PROBE-7Q4, tool status is green, canary deployment is V-7.4.`
5. **这次读的是真实 softmax attention weight**：`output_attentions=True`，对每个位置取 6 个 full-attention 层（layer 3,7,11,15,19,23；其余 18 层是 linear attention、没有 softmax attention matrix）在最后 query token 的 attention 概率。探针块 30 tokens 占输入约 **0.772%**；若无偏好，attention 质量应约为 0.772%。

## 结果：最后 prompt token 对探针块的 raw attention 质量

| 探针插入位置 p（tokens） | 探针起止 token（约） | 6 层平均 probe attention mass（最后一 token） | 最后 32 个 prompt token 平均 probe mass | 相对均匀 0.772% 的倍数 |
|---:|---:|---:|---:|---:|
| 256 | 259–288 | **0.321%** | 0.392% | 0.42× |
| 1024 | 1027–1056 | **1.012%** | 1.087% | 1.31× |
| 2048 | 2051–2080 | **0.676%** | 1.075% | 0.88× |
| 3072 | 3075–3104 | **0.442%** | 0.717% | 0.57× |
| 3600 | 3603–3632 | **0.961%** | 1.999% | 1.25× |

输入总 token 约 3,885–3,886；探针块 30 tokens（部分位置前导空格/边界导致 30 个 token）；前向一次约 1.8–13.7 秒。

分层平均值（最后一 token，按 layer 3,7,11,15,19,23 顺序）：

| p | L3 | L7 | L11 | L15 | L19 | L23 | 单层-单 head 最大 mass |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.22% | 0.07% | 0.16% | 0.21% | 0.80% | 0.46% | 2.43% |
| 1024 | 0.20% | 0.18% | 0.82% | 0.77% | 2.32% | 1.78% | 6.87% |
| 2048 | 0.25% | 0.30% | 0.52% | 0.47% | 1.46% | 1.06% | 4.17% |
| 3072 | 0.10% | 0.14% | 0.37% | 0.37% | 1.11% | 0.57% | 3.32% |
| 3600 | 0.20% | 0.57% | 0.49% | 0.87% | 2.70% | 0.94% | 8.79% |

## 解读

- 真实的 softmax attention 对探针块的质量在最后一 token 上约 **0.32%–1.01%**，而探针块占输入 token 的 0.772%；相对均匀只 **0.42×–1.31×**。
- 位置确实重要：最前但非 0 的 p=256 最低（0.321%，低于按 token 占比的均匀 0.772%）；p=1024 和 p=3600 略高（约 1.0%）。没有任何位置出现“探针块独占大部分注意力”的情况。
- 后层（L19/L23）对 probe 的 mass 更高，单层单 head 最大值在 p=3600 达 8.79%；但跨 6 个 full-attn 层平均仍只有 0.96%。
- 在这个 Qwen3.5-0.8B 真实文本实验中，**没有看到探针块被高注意力持续抓住**；attention mass 基本在 token 占比附近（0.4–1.3×）。这与之前 Qwen4 QSA raw top-k 的 80%+ 选中率不是同一个量：top-k 是选块预算（47% pool），这里是真正的 softmax attention 权重。

## 限制

- Qwen3.5-0.8B 是混合模型（每 4 层一个 full attention），这里只测了 6 个 full-attention 层的 attention weight，18 个 linear-attention 层没有 softmax weight。
- 只测了 1 个 LongBench item 的 3,800-token 上下文、5 个位置、1 个真实问题；没有测 50K（0.8B 的 raw 4K attention 已需要保存 6×8×3886² 权重，50K 的 full attention 矩阵不可行）。
- 只取最后 prompt token / 最后 32 个 prompt token 的 attention mass，未测生成长答案的每一步。
