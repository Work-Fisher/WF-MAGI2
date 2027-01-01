# CHANGES.patch.md · 本补丁相对基线（WF-MAGI2 v3 外测版）的改动清单

许可要求：分发时保留 `LICENSE`、`NOTICE`、`THIRD_PARTY_LICENSES.md`、`CHANGES.md`、`下载页须知.txt`，并在说明中显著标明修改了哪些文件（本文件即此用途）。

## 修改的文件（overlay/WF-MAGI2/）
| 文件 | 本次改动 | 备注 |
|---|---|---|
| `__init__.py` | 安装 `cuda_cache`（A0）与 `fastlaunch`（A7，带 try/except 回退） | |
| `backend/cuda_cache.py` | **新增**：CUDA 能力/属性查询缓存（A0） | |
| `backend/fastlaunch.py` | **新增**：Triton 快速发射路径（A7），未命中/异常自动回退原 `JITFunction.run` | 依赖 Triton 3.6 内部接口 |
| `backend/live_status.py` | **新增**：采样进度状态文件（默认系统临时目录；`WF_MAGI2_STATUS_FILE` / `WF_MAGI2_TEMP_DIR` 可改） | 相对本机版已改中性路径 |
| `backend/grouped.py` | `_TABLES` / `_shared_table` 环形复用 device_table（A1） | |
| `backend/nvme_io.py` | `ExpertStream` 持久线程池与分片句柄、`_iterate` 结束排空在途读取、`close()` 释放（A4） | 见下方“基线差异说明” |
| `backend/stream.py` | `_heads` 流水线门槛下调（A5）、`_run_expert_batch` 的 `fuse_rot` 去掉 int8 限定（A6） | 见下方“基线差异说明” |
| `backend/memory.py` | `_batch_limits`：`vram_gib>=9` 且 `spare<4` 时按 spare 给 512/2048（A8） | |
| `backend/sampler.py` | 采样前 try 安装 cuda_cache（A0）；在每层 advance/每步结束/完成时写 `live_status` | |

## 新增的可选组件
- `overlay/WF-MAGI2-Monitor/`（`__init__.py` + `web/wf_magi2_monitor.js`）：悬浮进度面板，轮询 `GET /wf_magi2_monitor/status`（读取状态文件）。状态路径与 `live_status.py` 同一规则（`WF_MAGI2_STATUS_FILE` / `WF_MAGI2_TEMP_DIR` / 系统临时目录）。

## 相对“纯净 v3 外测版”的基线差异说明（重要）
本 overlay 取自一台已连续使用数日的 **v3 外测版** 安装快照（2027-01-01）：
- 包内 `backend/stream.py`、`backend/nvme_io.py` 在此前已带有本地兼容性改动，例如 MAGI-2 **lite25** 小模型的 QTIP TCQ 2bit/1.5bit 解码与直读、按层专家数 `_layer_num_experts`、DMD2 与 SAGE/SOL 共存（`_heads` 的 batch 条件、`prefer_fast` 不再排除 dmd2 等）；
- 本机另有早期本地改动的文件**未包含在本包**：`backend/weights.py`、`backend/unpack.py`、`backend/magi2.py`、`backend/auto_accel.py`、`backend/official_bridge.py`、`backend/materials.py`、`web/materials.js`、`nodes.py` 等（多为 lite25 支持、DMD2 共存、素材/桥接等）。
这些**不属于本次 CPU 优化**。在纯净 v3 上：大模型 INT4-ConvRot 主路径 + 本补丁应可用；lite25 与 DMD2+SAGE/SOL 共存特性需要另行合并上述文件。若只想要纯粹的 CPU 优化，请以 `OPTIMIZATION_SPEC.md` 的 A0/A1/A4/A5/A6/A7/A8 逐项对照挑选，不要盲目整文件覆盖 `stream.py` / `nvme_io.py`。若直接使用本 overlay（同款本地安装底子），则与实测一致。

## 上游关系
- 本补丁基于 [Work-Fisher/WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) v3 外测版（作者仓库的 Git 历史从 v4.0.0 开始，v3 无公开 tag/commit）。
- 作者已发布 v4.0.0 / v4.1.0（新增 `backend/ada_fp8.py` 的 SM89 FP8 计算等，改过 `stream.py`），本 overlay **不适用**于 v4.x，请勿直接覆盖。
