# 固定长前缀 + 单个前部状态块的多轮闭环：对全量重 prefill 的实测

日期：2026-12-27  
引擎：`llama-server.exe` SHA256 `43FC74B955320255133C1366FC9F1B2A008D78A167A27EBBF468C130CCEBC6BC`（新增 `persistent_state_query`，PID 20296）  
模型：Qwen4-35B-A3B，thinking off  
脚本：`experiments/qsa_persistent_state_loop.mjs`  
原始结果：`experiments/qsa_persistent_state_loop_results.json`

## 这次测的闭环

```text
[state:main 前部状态块，位置 0..128，容量 128]
[prefix:fixed 固定共享前缀，位置 128..896，容量 768，真实 569 tokens]
[每轮 prompt]
```

- `state:main` 是唯一会被更新的块：真实独立 prefill（128-token capacity，真实状态 25 tokens，其余 pad）；
- `prefix:fixed` 初始实际 prefill 一次；之后每轮**不重新 prefill**；
- 每轮主 query 只 clone 持久 base（QSA cells + prefix GDN state）到临时 turn sequence，解码问题、生成回答，然后丢弃 turn sequence；**prompt/回答/思考后缀不回写 base**；
- 状态更新只把 `state:main` 在 `0..128` 原位重新 prefill/replace，再把新 QSA cells 换进持久 base；prefix 不动；
- 主问题同时要求回答状态块中的 `limit` / `approval code`，以及固定前缀中的 `policy_ref=HARBOR-9`，确认主确实读取了固定前缀和当前状态。

四轮状态（每轮写一个状态块）：

| Turn | state limit | code | 固定参考 |
|---:|---:|---|---|
| 0 | 400 | T-17 | HARBOR-9 |
| 1 | 650 | T-29 | HARBOR-9 |
| 2 | 720 | T-41 | HARBOR-9 |
| 3 | 810 | T-53 | HARBOR-9 |

**对照 baseline**：同样四轮状态更新；每轮主 query 用 `isolated_query(qsa_joint_prefill=true)` 对 `prefix:fixed + state:main` 一起联合 prefill（每轮 896 cells），没有持久复用 prefix。两路状态块的 `replace` 都是真实 128-token 独立 prefill。

## 结果

两路四轮全部答对：`limit / code / HARBOR-9` 均正确。

| 指标 | 持久 base：固定前缀 + 单状态块 | Baseline：每轮全量联合 prefill |
|---|---:|---:|
| 首轮前初始编译 | **96.6 s**（真实 prefill prefix 768 + state 128） | 13.0 s（prefix 只 metadata，之后每轮全量重算） |
| 每轮主 query 耗时（4 轮） | 20.6 / 19.4 / 60.1 / 53.6 s | 101.9 / 98.4 / 93.9 / 96.3 s |
| 主 query 总耗时 | **153.7 s** | **390.5 s** |
| 只算主 query 速度比 | **2.54×** | 1× |
| 每轮 state replace（3 次更新） | 12.8 / 13.8 / 19.2 s | 12.0 / 11.9 / 11.4 s |
| 4 轮总耗时（初始 + 更新 + query） | **296.1 s** | **438.8 s** |
| 4 轮总耗时速度比 | **1.48×** | 1× |
| 每轮 baseline prefill view cells | 持久 prefix 复用：state 128 + 初始 prefix 768 一次 | 896 cells × 4 轮 |
| 持久 prefix 复用（turn 1..3） | `prefix_reused=true`、`state_reinstalled=true` 全部通过 | — |

（时间为单次真实本机测量，受 CPU 调度波动影响，尤其是持久 query 后两轮；2.54× 是 query 总耗时口径，不是严格的统计显著性结论。）

## 结论

1. **这套闭环首次实际跑出了效率收益**：`P=768 capacity（真实 569 tokens）+ B=128 capacity（真实 25 tokens）`、4 轮下，只算主 query 总耗时 153.7s vs 390.5s（2.54×），把首轮 prefix 实际编译、状态更新和 query 全算进去仍为 296.1s vs 438.8s（1.48×）。
2. 主回答正确读取了固定前缀的 `HARBOR-9` 和每轮更新后的状态 limit/code；turn 1..3 均 `prefix_reused=true`、`state_reinstalled=true`，说明 prefix QSA/GDN 被保留、只换前部状态 QSA cells。
3. **成本模型与理论一致**：baseline 每轮付 896-cell 联合 prefill，我们只付每次更新 128-cell 独立状态 prefill + 临时 turn query；前缀只付一次。R 越大、P 越长，摊销越明显。
4. **仍需明确的边界**：
   - 本次 thinking off；折叠思维链（强制思考预算并只保留结论/丢弃推理）未在此闭环中叠加，是下一步；
   - 持久 base 的 prefix 来自其真实 prefill 的 QSA+GDN；前部状态块通过 `qd_share` 只补 QSA cells，**GDN 不包含状态块**。本次是直接状态/固定参考读取任务，故回答正确；不能宣称对需要状态进入 GDN 的长推理完全等价；
   - 单 seed、单机、4 轮、P 仅 768 capacity；时间是波动测量，下一步应扫 R=4/8/16、P=4K/8K/16K、B=128/256/512 并重复测；
   - 还需要把 agent 层主动丢弃思维链后的版本接入这个 loop（本引擎已支持 `qsa_think_budget` / `qsa_answer_budget` / `visible_answer_tokens`，但本次 loop 没开启 thinking）。
