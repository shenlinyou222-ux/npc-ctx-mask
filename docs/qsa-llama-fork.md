# QSA 改进版 llama.cpp fork（Qwen4-35B-A3B 基准）

日期：2026-12-28

## 仓库

- **Fork 仓库**：<https://github.com/shenlinyou222-ux/llama.cpp-qsa>
- 基线：上游 [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) tag **`b12977`**，commit `1579b02545274244eb159d204218d8dfab37baf0`
- 目标模型：**Qwen4-35B-A3B GGUF Q4_K_M**（三个 shard；模型权重不随仓库分发）
- 当前 master：`a90fe6f`
- Release：<https://github.com/shenlinyou222-ux/llama.cpp-qsa/releases/tag/v0.1-qwen4-b12977>
- **第一版定位：masking-only**。已重新从 fork 目录对运行中的 Qwen4 服务执行 `node experiments/react_reasoning_cot_mask_probe.mjs`，复现隐藏 reasoning_content 屏蔽的结果：12 token 中 10 个 top-1 一致、核心答案不变，差异集中在 ` (Black)`。详见 fork [MASK_ONLY_V1.md](https://github.com/shenlinyou222-ux/llama.cpp-qsa/blob/master/qsa/MASK_ONLY_V1.md)。

## 包含什么

Fork 在完整 llama.cpp b12977 源码上加入 26 个修改/新增文件：

- `tools/qsa-dual/`：`libqsa_dual` 原生 `qd_*` 共享/隐藏 KV cells、clone、logits、routing 探针原语；
- `tools/server/server-subagent.cpp/.h`：QSA server 路由，包含 `isolated_compile`、`isolated_query`、`persistent_state_query`（支持 trailing state）、`region_selection_probe`、`cot_mask_logit_probe`；
- `src/llama-kv-cache.*`、`src/llama-context.*`、`src/llama-memory*`、`src/models/qwen4exp.cpp`：QSA hybrid KV/memory 与 Qwen4 图；
- `qsa/`：构建脚本、启动脚本、API 参考、复现指南与 smoke test；
- `experiments/`：多 Agent 任务块更新基准、真实 ReAct 隐藏 reasoning 屏蔽脚本与数据。

## 别人如何复现

1. Clone fork。
2. `bash qsa/build_linux.sh`（默认 CUDA ON；CPU-only 设 `QSA_CUDA=OFF`）。
3. 设置 `QSA_MODEL` 指向自己的 Qwen4-35B-A3B Q4_K_M 第一分片，运行 `bash qsa/start_server.sh`。
4. `node qsa/smoke_qwen4.mjs`：验证 trailing persistent state 读 BLUE→替换→读 red；本机已跑通。
5. `node experiments/qsa_multi_agent_task_update_efficient.mjs`：复现长固定 system 前缀 1841 real tokens + 任务块 95 real tokens、3 Agent 并发；Task A→B 只更新任务块。参考结果：
   - 更新 9.37 s vs 全量重建 140.58 s（15.01×）；
   - 两轮总耗时 217.34 s vs 345.98 s（1.59×）；
   - 第二轮三个输出与 fresh Task B 完全一致，无 Task A 残留。

## 本机验证状态

- **Windows 参考运行**：`bin-iso/llama-server.exe` 基于同一套源码；Qwen4-35B-A3B 服务在 8081；smoke test 通过；多 Agent 基准通过。
- **Linux 原生 CPU build**：在 WSL2（gcc 13.3 / CMake 4.4.5 / Ninja，20 cores）从 fork clean tree 执行 `QSA_CUDA=OFF bash qsa/build_linux.sh` 成功（194/194 targets），`llama-server --version` 正常。
- **Linux CUDA build**：脚本默认 `QSA_CUDA=ON`，需要系统 nvcc/CUDA；本次没有在 WSL 里重编 CUDA 内核，Windows 参考运行使用了 CUDA DLL offload。

## 与其他文档关系

- [总结 PDF：引擎向 Agent 暴露 QSA 接口](qsa-agent-kv-interfaces-summary-20261228.pdf)
- [主报告](qsa-shared-mutable-kv-slots-20261226.md)
- Fork 的 [qsa/README.md](https://github.com/shenlinyou222-ux/llama.cpp-qsa/blob/master/qsa/README.md) 与 [qsa/REPRODUCE.md](https://github.com/shenlinyou222-ux/llama.cpp-qsa/blob/master/qsa/REPRODUCE.md)

**仍待实现/验证**：system prompt 后预留空白 KV 槽、prefill 不读取、后续发布事实/时序参数并同时向多个 Agent 广播；当前已验证的是 long fixed prefix 之后的 trailing mutable task block。
