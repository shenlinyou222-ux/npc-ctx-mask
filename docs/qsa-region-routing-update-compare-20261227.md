# 第二轮消融：更新 TaskB 后的路由分布 vs fresh TaskB 基线

日期：2026-12-27  
模型：Qwen4-35B-A3B（8081；thinking off；`QSA_ROUTE_PROBE=1`）  
引擎：`llama-server.exe` SHA256 `d677ea2092dbc7f61d4dc7806bca36a7c13d4c3f8a786db5f353dccab1a15038`（新增 `region_selection_probe`）  
脚本：`experiments/qsa_region_routing_update_compare.mjs`（及 `qsa_region_routing_update_continue.mjs`）  
结果：`experiments/qsa_region_routing_update_compare_results.json`

## 比较的设置

与重做后的多智能体效率实验相同：

```text
固定 system/shared 手册：positions 0..2048（真实 1841 tokens）
可变任务块：           positions 2048..2176（capacity 128，真实 95 tokens）
prompt：                起点 qpos = 2176
```

对比两条第二轮（Task B）路径：

1. **persistent updated**：同一 workspace 先 Task A（state generation 1），回答 Task A 后只 replace 任务块为 Task B（state generation 2）；system prefix 没重算；第二轮直接复用这个 base。
2. **fresh Task B**：全新 workspace，只有 system + Task B，从未出现 Task A。

对三个 agent prompt，读取 QSA 原始 **`indexer_top_k` 选中的 pool 分布**（每层 top_pool=512、n_pool=576、kpool=8、10 个 QSA 层），按位置分成三个区域：

- `prefix`: system/shared 手册 0..2048（256 pools）
- `state`: 任务描述块 2048..2176（16 pools）
- `prompt`: 用户 prompt（约 45–55 tokens，304 pools）

（这里能读的是 raw **indexer_top_k 路由选中分布**，不是 QSA softmax attention weight；Qwen4 QSA 的 softmax 权重尚未导出。`state` 块在 top-k 中的份额 ~2.8%，其原因是 state 只有 16/576 个 pools，且 top-k 选 512/576≈88.9%，几乎覆盖所有 pool；这个上下文规模下 top-k 区分度很低。）

## 第二步消融结果（step0，首 token 查询路由）

| agent | 路径 | prefix 份额 | state 份额 | prompt 份额 |
|---|---|---:|---:|---:|
| agent_fields | persistent updated | **45.684%** | **2.852%** | **51.465%** |
| | fresh TaskB | 45.488% | 2.832% | 51.680% |
| | 差值(p−f) | +0.195 pp | +0.020 pp | −0.215 pp |
| agent_classify | persistent updated | **46.074%** | **2.793%** | **51.133%** |
| | fresh TaskB | 45.859% | 2.773% | 51.367% |
| | 差值(p−f) | +0.215 pp | +0.020 pp | −0.234 pp |
| agent_window | persistent updated | **45.957%** | **2.813%** | **51.230%** |
| | fresh TaskB | 45.664% | 2.852% | 51.484% |
| | 差值(p−f) | +0.293 pp | −0.039 pp | −0.254 pp |

**区域分布总变差 TVD（三区域）**：

- agent_fields：**0.00215（0.215%）**
- agent_classify：**0.00234（0.234%）**
- agent_window：**0.00293（0.293%）**

即：**第二轮 updated cache 的 raw top-k 区域路由分布与 fresh TaskB 基线的差只有 0.21%–0.29% TVD；state 区域份额差 ≤0.04 个百分点**。两者首 token 输出也一致（都返回 Task B 字段）。

## 解读与限制

- 在这个 Task A→Task B replace 之后，旧任务块已经被完整移除并换入 B，第二轮的路由分布几乎等同于 fresh Task B；没有看到旧 Task A 残留造成的分布偏移。
- 但这是 **raw indexer_top_k 路由分布**，不是连续 softmax attention 权重；真正的 QSA softmax weight 仍未导出。这里 top-k 选 512/576 pools（88.9%），几乎选全，所以分布接近各区 pool 数量比例；区分度低，不能把 2.8% 说成“高注意力”。
- 只测 3 个 agent 的 step0（首 token 查询）；state generation=2；未测所有生成步/所有层的完整权重。
