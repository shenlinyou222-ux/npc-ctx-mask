# Qwen3.5-0.8B 探针块 attention 消融：屏蔽 full-attention 中的 probe keys

日期：2026-12-27  
模型：本地 Qwen3.5-0.8B（`C:\Users\user\model_backup_20261222\Qwen3.5-0.8B`，RTX 5060，eager attention，bfloat16）  
脚本：`experiments/small_model_probe_ablation.py`  
原始结果：`experiments/qsa_small_model_attention_ablation_results.json`

## 消融做法

- 与上一轮相同：真实 LongBench v2 item context（3,800 tokens）、真实问题、无探针 system prompt；探针 30 tokens 插在 p=256/1024/2048/3072/3600（最前面 256 tokens 为无关真实文本）；
- **baseline**：正常 full-attention mask；
- **ablation**：在全部 6 个 full-attention 层（layer 3,7,11,15,19,23）的 causal attention mask 中，把探针 token 对应的 key 列设为 `dtype.min`（softmax 权重为 0）；其他 token、prefix、问题、模型权重、linear-attention 层全部不变；
- 比较最终 next-token logits 分布：KL(baseline‖ablation)、JS、TVD、top-1 是否一致、baseline top-1 概率变化。
- **范围说明**：这里只屏蔽了 6 个 full-attention 层的 probe keys；18 个 linear-attention 层没有 softmax key mask，仍会读到探针输入，所以这是 **full-attention 部分消融**，不是完整删除探针 token。

## 结果

| 探针位置 p | top-1 baseline → ablation | KL(base‖abl) | JS | TVD | max abs logit diff | baseline top-1 概率 |
|---:|---|---:|---:|---:|---:|---:|
| 256 | A → A（同） | 0.000077 | 0.000080 | 0.000862 | 0.656 | 0.3141 → 0.3138 |
| 1024 | A → A（同） | 0.001400 | 0.001384 | 0.021673 | 1.422 | 0.2958 → 0.3040 |
| 2048 | A → A（同） | 0.001998 | 0.002006 | 0.031091 | 0.766 | 0.3224 → 0.3049 |
| 3072 | A → A（同） | 0.000065 | 0.000067 | 0.000960 | 0.531 | 0.2787 → 0.2785 |
| 3600 | A → A（同） | 0.002029 | 0.002027 | 0.031479 | 1.156 | 0.2961 → 0.3144 |

屏蔽后每个 full-attention 层的 probe attention mass 全部为 0（例如 p=1024 的 baseline `[0.00197,0.00181,0.00824,0.00769,0.02319,0.01782]` → ablation `[0,0,0,0,0,0]`）。

## 对“输出有什么影响”的直接回答

1. **有影响，但很小**：全部 5 个位置的 top-1 都完全相同（都是 A）；TVD 为 0.0009–0.0315（约 0.09%–3.15% 的概率质量差异），KL 0.000065–0.00203 nats。
2. baseline top-1 概率最大变化约 1.8 个百分点（p=2048：0.3224→0.3049），p=256/3072 几乎不变（<0.03 个百分点）。
3. p=1024/2048/3600 的 TVD 约 2%–3%，比 p=256/3072 的 <0.1% 更明显；这与上一轮 positional probe attention mass 的位置差异一致（p=1024/3600 后层 mass 较高）。
4. 因此，在 Qwen3.5-0.8B 的这个真实文本 prompt 上，**把 probe 从 full-attention 中屏蔽，对首 token 的 argmax 没影响；对整词表分布的影响是小幅可测的，而不是零**。最大 logit 差（0.5–1.4）经过 softmax 归一化后只体现为小 KL/TVD。

## 限制

- 只消融了 full-attention probe keys；linear-attention 层（18 层）仍读探针，因此不能据此断言“把整个探针彻底移除无影响”。
- 只比较首 token logits 分布；未做完整答案生成质量/准确率评估。
- 1 个 item、5 个位置、1 个真实问题；模型是 0.8B 标准 hybrid attention，不是 Qwen4 QSA sparse top-k。
