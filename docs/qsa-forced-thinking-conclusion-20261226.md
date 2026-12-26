# 长思考链 + 短结论：分离 thinking budget / answer budget，固定长度强制收敛

日期：2026-12-26  
引擎：`llama-server.exe` SHA256 `bfca1f4595b0f7382f2064e13727172174bd7f53017d570f4c1c98dea06c25b5`（PID 21284，新增 think/answer budget 参数）  
模型：Qwen4-35B-A3B，thinking low  
结果：`experiments/qsa_late_fill_gdn_conflict_forced1024_results.json`、`experiments/qsa_late_fill_gdn_escalation_forced1024_results.json`

## 问题

之前 `max_tokens` 同时限制“思考 + 最终结论”。在 600-token 限制下，两个任务出现 `finish_reason=length`、没有最终 JSON：

- `conflict_update` + `late_qsa_only`（只补 QSA、GDN stale）
- `escalation_revoked` + `full_joint`

单把 **总** token 上限调到 2048 再测 `conflict_update` late，仍然 `finish_reason=length`、completion=2048、无最终答案（407.3 s）——说明只调大总长度不能保证它把结论说出来。

## 实现

给引擎的思考生成路径增加两个独立参数：

- `qsa_think_budget`：允许用于思考链的 token 上限；
- `qsa_answer_budget`：答案阶段（推理结束之后）最多生成的可见 token 数。

当思考 token 达到 `qsa_think_budget` 时，引擎**强制写入尾部对齐 pads + thinking 结束标记**，不依赖模型自己结束思考；随后模型进入正常答案生成，最多生成 `qsa_answer_budget` 个可见 tokens。返回：

- `choices[0].message.content` 只包含最终可见结论（不包含长思考文本）；
- `qsa.thinking_forced=true`；
- `qsa.visible_answer_tokens`；
- `qsa.completion_tokens` 仍统计思考+答案的 decode 总数。

调用方随后从最终内容中解析/截取结论（本实验用 JSON 对象截取），只把短结论写入洞的固定槽位；**长思考 token 留在临时查询分支中，从不写入洞，也不进入共享区**。洞只需要容纳结论（本实验洞容量 128 tokens）。

## 重测结果（`qsa_think_budget=1024`, `qsa_answer_budget=192`, `max_tokens=192`）

| 任务 / 模式 | 之前（thinking low, 总上限 600） | 固定思考预算 1024 + 答案预算 192 |
|---|---|---|
| `conflict_update` / `late_qsa_only` | ❌ length 600，无最终输出（116.7 s） | ✅ **PASS**，`{"value":"NEW-777"}`，finish=stop，forced=true，completion=1034，visible_answer_tokens=**9**，218.3 s |
| `escalation_revoked` / `full_joint` | ❌ length 600，无最终输出（120.6 s） | ✅ **PASS**，`{"first_page":"Pharmacy"}`，finish=stop，forced=true，completion=1032，visible_answer_tokens=**7**，187.3 s |

另外，两题在 `thinking=off` 下两种填法都直接答对（10 / 8 tokens），因此这些任务的知识并不需要长思考，只是 thinking low 在部分情况下不会自行结束。

## 结论

1. **“思考链很长、结论很短、洞只存结论”是可行的**：长思考链（约 1024 tokens）留在查询分支里，最终只把 7–9 tokens 的结论截出来；结论远小于洞的 128-token 容量，不需要给洞按思考长度扩容。
2. **单纯提高总 token 上限不够**：`conflict_update` late 在 2048 总上限下仍会耗尽预算且无最终结论，需要独立的 thinking budget 和强制收敛。
3. **强制结束思考是工程手段，不是模型自然收敛**：它保证固定上限内一定进入答案阶段，但若思考在该预算内尚未完成，结论质量可能下降；本实验仅验证了两个此前失败任务，仍需在其他任务/模型/不同预算（如 512/1024/1536）上测质量与稳定性。
4. 洞的容量仍应按**结论最大长度 + 结构字段**预留（如 128/160 tokens），不需要按思考链长度预留；调用方应从最终内容解析出结论后再 `replace` 进洞。
