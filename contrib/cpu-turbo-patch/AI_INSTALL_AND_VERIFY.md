# AI_INSTALL_AND_VERIFY.md · 给其他 AI 的安装与验证操作手册

> 读者：在一台陌生 Windows 机器上工作的 AI Agent（也适合人按步骤操作）。
> 目标：**判断这台机器该不该装这个补丁 → 先备份 → 安装 → 实际跑一次验证生效 → 失败可回滚**。
> 全程遵守：**不要猜路径**（找不到就问用户）；任何覆盖前先备份；**不删除原文件**；拿不准就停下并报告。
> 配套文档：`README.md`（原理与效果）、`OPTIMIZATION_SPEC.md`（逐项规格/测量协议/移植）、`CHANGES.patch.md`（文件清单）。

## 0. 任务契约

- 只允许改两个目录：`<ComfyUI>/custom_nodes/WF-MAGI2/` 与（可选）`<ComfyUI>/custom_nodes/WF-MAGI2-Monitor/`。
- **禁止**：修改模型文件、用户工作流/素材、其他插件、系统设置；删除用户文件；杀死用户正在运行的进程。
- 适用前提（§1）全部通过才执行安装（§3）；有一项不通过就停，按 §6 报告，不要"尽力装一下"。

## 1. 预检（Preflight，必须逐项核对）

在包目录运行（Python 用 ComfyUI 自带的解释器，或任意装有 torch/psutil 的 Python；先跑这个再决定）：

```bash
python tools/preflight_check.py --comfyui-root "<ComfyUI 根目录>"
```

它会输出一段 JSON（可直接贴进报告）和检查项。逐项对照：

| 检查项 | 通过条件 | 不通过怎么办 |
|---|---|---|
| 操作系统 | Windows 10/11 x64 | **停止**：原插件 NVMe 直读依赖 Win32 API，Linux/macOS 用不了这条路径 |
| 目标插件 | `custom_nodes/WF-MAGI2/` 存在，且含 `backend/nvme_io.py`、`nvme_dynamic`、`ExpertStream` | 停下，向用户确认路径/插件版本 |
| 基线版本 | `CHANGES.md` 含 “v3 外测版”，且 `backend/ada_fp8.py` 不存在 | 若是 **v4.x**：**不要覆盖**；改用 OPTIMIZATION_SPEC 逐项手改，或问用户是否先退回 v3 |
| 显卡 | NVIDIA，compute capability ≥ 8.0（30/40/50 系） | 停止/仅报告 |
| 显存 | 可用显存（规划日志里 available）≥ 约 10.5 GiB 时收益最明确；9–13 GiB 为设计目标区 | <10 GiB：先报告用户再决定（A8/流水线可能不触发或 OOM） |
| PyTorch / Triton | `torch` 可导入；`triton` 可导入并记录版本 | triton 缺失/版本非 3.6：A7 自动回退不报错（无加速），其余项仍可装 |
| 是否已安装过 | 源码含 `_shared_table`、`fastlaunch`、`_io_resources`、`2048 if spare >= 1.0` 等标记即视为"已应用" | 已应用 → 跳过 §2/§3，直接 §4 验证 |

## 2. 备份（强制，先于任何覆盖）

PowerShell 示例（把 `<ComfyUI>` 换为预检确认的绝对路径）：

```powershell
$root = '<ComfyUI>\custom_nodes\WF-MAGI2'
$bak  = '<ComfyUI>\custom_nodes\WF-MAGI2_backup_<YYYYMMDD_HHMMSS>'
Copy-Item $root $bak -Recurse
$bak   # 把路径记入最终报告，回滚要用
```

## 3. 安装

1. 覆盖补丁文件（`overlay/WF-MAGI2/` 下按相同相对路径复制到 `<ComfyUI>/custom_nodes/WF-MAGI2/`）：
   - 改：`__init__.py`、`backend/grouped.py`、`backend/nvme_io.py`、`backend/stream.py`、`backend/memory.py`、`backend/sampler.py`
   - 新：`backend/cuda_cache.py`、`backend/fastlaunch.py`、`backend/live_status.py`
   - 命令（PowerShell）：`Copy-Item "<包>\overlay\WF-MAGI2\*" $root -Recurse -Force`
   - **若预检发现目标文件与 v3 基线明显不同**（例如用户自己改过 stream.py/nvme_io.py）：停止整文件覆盖，改按 OPTIMIZATION_SPEC 逐项合并。
2. （可选）监控浮窗：把 `overlay/WF-MAGI2-Monitor/` 复制到 `<ComfyUI>/custom_nodes/WF-MAGI2-Monitor/`。
3. 重启 ComfyUI：**让用户用他们自己的启动器重启**（不要杀进程）；重启后确认控制台出现 `[WF-MAGI2] registered …`。
4. 可选环境变量：`WF_MAGI2_TEMP_DIR` 或 `WF_MAGI2_STATUS_FILE`（实时状态文件位置，默认系统临时目录，不必设）。

## 4. 验证（必须真实跑一次生成）

4.1 准备：用用户自己的 WF-MAGI2 工作流/提示词（没有就用插件自带的 `example_workflows/WF-MAGI2.json`；不要用他人的素材/隐私内容）。
4.2 运行中采集（另开终端，后台或并行）：
```bash
python tools/watch_cpu.py --duration <预计整单秒数 + 180> --csv telemetry.csv
```
4.3 让用户（或你通过 ComfyUI 界面/API）提交一次生成，等到输出 mp4 存在、history status 为 success。
4.4 检查控制台日志：
- 必须看到 `MAGI-2 planned ... tokens/chunk ...`：显存余量够时 `2048 tokens/chunk`；若显示 512 或 256 属规则正常（spare 不足），不算失败。
- **不应出现** `MAGI-2 NVMe fallback to standard reader`。
- 走全头流水线时不应出现 `MAGI-2 convrot_w4a4 expert rows per launch: ...`（出现说明该层走的是逐头低显存路径，可能显存余量低于门槛；功能仍正常，仅记录）。
- 除 ComfyUI-Manager 的网络报错外，不应出现新的 Traceback。
4.5 汇总采样：`python tools/watch_summary.py --csv telemetry.csv`（默认读系统临时目录的实时状态文件；如设了 `WF_MAGI2_STATUS_FILE` 用 `--status-file` 指定）。
   看三点：GPU 利用率是否比装前高、最忙线程平均核数是否下降、显存峰值（不应 OOM；典型 +约 0.4 GiB）。
4.6 （进阶，可选）严格配对验收：按 OPTIMIZATION_SPEC §2 做“同轮按层交替 A/B”，只比 step2 的 20 对层；任一项 B 不更快就回滚该项。

**通过标准**：4.3 生成成功 + 4.4 日志符合规则（无 fallback/新 Traceback）+ 4.5 指标不劣化（最好 GPU 利用率上升）。进阶验收 4.6 为加分项。

## 5. 失败处理与回滚

- **整包回滚**：把 §2 备份目录里的内容覆盖回原目录（`Copy-Item $bak\* $root -Recurse -Force`），重启 ComfyUI。不要删原目录。
- **单项关闭（不必整包回滚）**：
  - A0 / A7：编辑 `__init__.py`，去掉 `cuda_cache` / `fastlaunch` 的 import 与 install（或注释掉），重启。
  - A8：`memory.py` 的 `_batch_limits` 改回 `if vram_gib < 9 or spare < 4: return 8, 256`，删掉新增的两个分支。
  - A5：`stream.py` 的 `_heads` 门槛改回 `if headroom >= max(4 * _GIB, rows * 64 * 1024 + 2 * _GIB):`。
  - A6：`stream.py` 的 `fuse_rot` 改回 `down.fmt == "int8_tensorwise" and down.rotated and options.fast_grouped_mm`。
  - A4：用备份里的 `backend/nvme_io.py` 覆盖回去。
- **fastlaunch 排错**：若怀疑 A7 有问题，在 ComfyUI 的 Python 里查看 `fastlaunch.LAST_ERROR`（模块加载路径 `WF-MAGI2/backend/fastlaunch.py`）；若为 Triton 内部接口变化，保留自动回退或按上面 A7 单项关闭即可，不影响其他项。
- 显存不足/OOM：先关 A8（回 256 chunk），再不行关 A5（回旧门槛）。

## 6. 完成后向用户报告（模板）

```
预检：OS / GPU / 显存 / CPU / RAM / torch / triton / 插件版本（附 preflight JSON）
备份：<备份目录>
安装：已覆盖 N 个文件；监控：装/未装
验证：生成是否成功；planned 行（tokens/chunk=___）；fallback=有/无；新 Traceback=有/无
采样：GPU 利用率 __→__%；最忙线程 __→__ 核；显存峰值 __ GiB
结论：通过 / 未通过（已回滚/已关闭：___）
遗留问题与建议：___（如：本机显存余量不足导致 A8 未触发；Triton 版本非 3.6 导致 A7 回退）
```

## 7. 绝对不要做

- 不要覆盖 v4.x（含 `backend/ada_fp8.py` 的版本）。
- 不要删除用户文件或原插件目录；不要杀用户进程；不要改工作流/模型/系统设置。
- 不要把本机状态文件、telemetry.csv、layer_times 之类写进仓库目录。
- 不要在 GPU 空闲低频时跑 Triton 微基准下结论（需先升频，脚本已带 1.5s 预设升频）。
- 不要用跨时间的单次整步耗时对比验收（环境噪声 ±10–15%）；用 `watch_cpu` 指标或逐层配对。
