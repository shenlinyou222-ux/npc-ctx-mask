# Qwen3.5-0.8B GDN/线性注意力层的 probe 屏蔽消融

日期：2026-12-27  
模型：本地 Qwen3.5-0.8B（18 个 Gated DeltaNet 线性注意力层 + 6 个 full-attention 层）  
脚本：`experiments/small_model_gdn_ablation.py`  
原始结果：`experiments/qsa_small_model_gdn_ablation_results.json`

## 本轮补上的 GDN 消融

上一轮只屏蔽了 full-attention 的 probe key；这次补上 **GDN（linear_attention）路径**：

- **fa_only**：6 个 full-attention 层把 probe token key 列设为 `-inf`；
- **gdn_only**：在 18 个 `Qwen3_5GatedDeltaNet` 模块的 forward pre-hook 中，把输入 hidden states 的 probe 位置清零（不让 probe 进入 causal conv/递归状态）；
- **combined**：fa_only + gdn_only，probe 在两种 token mixer 中都读不到；
- 同样真实 LongBench v2 文本、真实问题、无探针 system prompt、5 个内部位置 p=256/1024/2048/3072/3600；
- 只比较最后一个 prompt token 的 next-token logits 分布；不是完整生成质量评估。

## 结果

表中 TVD 是 baseline vs 消融的 next-token 分布总变差；所有位置、所有变体的 top-1 都是 `A`，没有一个翻转。

| p | fa_only TVD | gdn_only TVD | combined TVD | combined KL | combined top-1 概率 |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.00086 | **0.02065** | 0.00101 | 0.000132 | 0.3141→0.3139 |
| 1024 | 0.02167 | **0.02758** | 0.02124 | 0.001389 | 0.2958→0.2881 |
| 2048 | 0.03109 | **0.02788** | 0.04612 | 0.005271 | 0.3224→0.2973 |
| 3072 | 0.00096 | **0.03282** | 0.04799 | 0.006132 | 0.2787→0.2974 |
| 3600 | 0.03148 | **0.02362** | 0.03188 | 0.002454 | 0.2961→0.2805 |

GDN-only 的 KL 为 0.00135–0.00404；combined KL 为 0.00013–0.00613。所有 top-1 概率最大变化约 2.5 个百分点。

## 解读

1. **GDN 层也读到了 probe**：gdn_only 消融产生了约 2.1%–3.3% 的 TVD 变化（而且通常比 fa_only 更大），说明 probe 内容确实进入了 GDN 递归状态，不是只被 full-attention 使用。
2. **但把 probe 从 GDN 也屏蔽（combined）后，首 token 预测仍不变（A），输出分布只变化 TVD≈0.1%–4.8%、KL≈0.00013–0.00613**；不是“完全无影响”，但属于小幅可测扰动。
3. 因此在 Qwen3.5-0.8B 上，**屏蔽 probe 在 GDN 架构下是可行的/有意义的**：GDN 确实携带 probe 信息，但屏蔽后没有看到首 token 决策/分布出现大崩溃。这里“有意义”应理解为“屏蔽可显著去除 probe 对 token mixer 的输入，同时仅造成小幅输出变化”，而不是“输出严格不变”。

## 限制

- 只测首 token logits 分布；未测完整生成、LongBench 正确率或长答案质量；
- 1 个真实 item、5 个位置、一个 0.8B 模型；
- gdn_only 是把 probe 位置进入 linear_attn 的 hidden state 清零（不含 residual）；combined 同时屏蔽 full-attention key，但 residual 中 probe 位置的自身向量仍可经 MLP 留在该位置；不是物理删除 token。
- 不能说所有 GDN 架构/所有任务都这样；这是一个真实数据样本上的机制验证。
