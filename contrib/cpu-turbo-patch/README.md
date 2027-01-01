# WF-MAGI2 CPU 发射开销与分块优化补丁（基准：v3 外测版）

> 面向 [Work-Fisher/WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) **v3 外测版** 的性能补丁包。
> 只改 CPU 侧调度 / 发射 / 分块（Python 调用、Triton 发射、同步缝隙、线程池与显存规划阈值），
> 不修改模型权重与数学公式（分块改了 GEMM 的 M 维度，浮点累加顺序可能有极小差异，不保证逐位一致）。
> 本仓库**不含模型权重、参考素材、提示词与生成视频**；须遵守原许可证（见下）。

## 实测效果（RTX 4070 Ti 12GB · Ryzen 5 3600 · 32GB · WD SN770 2TB NVMe）

| 版本 | step1 | step2 | step3 | step4 | step5 | step6 | 6 步 step 耗时合计 |
|---|---|---|---|---|---|---|---|
| 原版 v3（同 prompt/seed） | 227.9s | 172.3s | 173.6s | 171.6s | 167.3s | 201.8s | 1114.5s（18:34） |
| 应用本补丁后 | 193.4s | 155.8s | 139.2s | 139.6s | 139.2s | 167.0s | **934.2s（15:34）** |

- 6 步合计 **-16.2%**（1114.5s → 934.2s）；稳定步（step2–5）均值 171.2s → 143.5s（-16.2%）；逐步：step1 -15.1%、step2 -9.6%、step3 -19.8%、step4 -18.6%、step5 -16.8%、step6 -17.2%
- GPU 利用率均值 65–71% → **82.0–82.4%**；最忙线程均值 0.84 核（优化前 A0 之后的 step2 采样）→ **0.67 核**；贴顶（≥0.9 核）采样占比 34% → **5%**
- 显存峰值 10.16–10.24 GiB；GPU 温度均值 70.7–71.7°C（未降频）；NVMe 实际读取 1.2–1.4 GB/s（盘能力约 3.5 GB/s，**盘不是瓶颈**）

> 口径：上表为日志逐步耗时（`MAGI-2 step X/6 in Y s`）之和。采样器输出记录里的 `seconds`（本补丁最终跑 937.2s）含步骤外约 3s 开销；基线那天的“整单 20:00”包含编码/加载/解码等，均不与 step 之和直接混用。

测试条件：MAGI-2-INT4-ConvRot（约 229–230 GB/步直读）、DMD2 6 步 LoRA（g0042）、SAGE fp8 第 1 步 + SOL 第 2 步起、
480×848、10s、20fps、6 步、depth=6；Python 3.12 / PyTorch 2.10.0+cu130 / Triton 3.6.0。
背景程序噪声会使整步耗时波动 ±10–15%，所有结论来自“同轮内按层交替 A/B 配对”（见 OPTIMIZATION_SPEC.md），不是单次整步对比。完整数据见 [docs/benchmark_report.md](docs/benchmark_report.md)。

## 适用对象（先对照，再装）

| 项目 | 说明 |
|---|---|
| 操作系统 | **Windows 10/11 x64**（原插件 NVMe 直读依赖 Win32 API；Linux 走不到这条路径） |
| 插件 / 模型 | WF-MAGI2 **v3 外测版**（带 `nvme_dynamic` / `ExpertStream` 的版本）+ INT4-ConvRot 大模型（约 230 GB，显存装不下） |
| 显卡 | NVIDIA **SM80+**（30/40/50 系），**显存 9–13 GiB 最受益**（实测 SM89 RTX 4070 Ti 12GB）；按实测显存峰值 10.2–10.3 GiB 计，建议至少有约 10.5 GiB 可用显存 |
| 序列长度 | 长序列（约 8 万 token 级，例如 10s 480×848）显存余量最紧、收益最大；短序列原本分块就大，收益变小 |
| CPU | 单核越弱收益越大（实测 Ryzen 5 3600）；单核很强的 CPU 上收益百分比按比例缩小（预估 5–10%，未实测） |
| 内存 | 实测 32 GB；本补丁几乎不增加内存占用 |
| 磁盘 | NVMe，顺序读 ≥1.5 GB/s 即可；**盘慢不会因本补丁变快** |
| 依赖 | ComfyUI-MAGI2 自带 Python 3.12、PyTorch 2.10.0+cu130、**Triton 3.6.0**（A7 fastlaunch 依赖 Triton 3.6 内部接口；其他版本自动回退原路径，不报错但无该项收益） |
| 基本无效的场景 | 不用 WF-MAGI2 或未开 nvme_dynamic；显存足以全量驻留模型；显存余量 ≥17 GiB（原版已自动用更大 chunk 与流水线）；Linux；其他引擎/模型需按 [OPTIMIZATION_SPEC.md](OPTIMIZATION_SPEC.md) 自行移植 |

> ⚠️ 作者已发布 **v4.x**（新增 `backend/ada_fp8.py` 等，改动过 `stream.py`）。**不要**把本包直接覆盖到 v4.x；
> 本包以 v3 外测版为基准（作者仓库里没有 v3 的 git 历史/tag，只能以你手上的 v3 外测版安装为基线）。

## 包含内容

```
overlay/
  WF-MAGI2/                    # 补丁后的插件文件（按相对路径覆盖到 ComfyUI/custom_nodes/WF-MAGI2/）
    __init__.py                #   安装 cuda_cache(A0) + fastlaunch(A7)
    backend/
      cuda_cache.py            # 新增：A0 CUDA 查询缓存
      fastlaunch.py            # 新增：A7 Triton 快速发射（失败自动回退）
      live_status.py           # 新增：给监控面板写实时状态（默认写系统临时目录）
      grouped.py               # 改：A1 device_table 环形复用
      nvme_io.py               # 改：A4 线程池/分片句柄整次采样复用
      stream.py                # 改：A5 流水线门槛、A6 融合 swiglu7_rotate
      memory.py                # 改：A8 token_chunk 规则（spare≥1.0GiB → 2048）
      sampler.py               # 改：A0 接线 + live_status 写入
  WF-MAGI2-Monitor/            # 可选：实时进度浮窗（面板 + /wf_magi2_monitor/status 路由）
    __init__.py
    web/wf_magi2_monitor.js
tools/                         # 测量脚本（见下；含 preflight_check.py）
docs/benchmark_report.md       # 测试环境、数据、逐项 A/B 结果、微基准
docs/data/layer_times_*.csv    # 逐层 A/B 原始计时（7 轮，已核对归属）
AI_INSTALL_AND_VERIFY.md       # 给其他 AI 的安装+验证操作手册（预检→备份→安装→跑一次验证→回滚）
OPTIMIZATION_SPEC.md           # 给人与 AI 的逐项规格：症状→改法→验收→回滚、测量协议、移植指南
CHANGES.patch.md               # 相对 v3 的改动文件清单与注意事项
LICENSE / NOTICE / THIRD_PARTY_LICENSES.md / 下载页须知.txt / CHANGES.md   # 原仓库许可与说明原件（必须保留）
```

## 安装

1. **备份**现有 `ComfyUI/custom_nodes/WF-MAGI2` 整个目录（zip）。
2. 将 `overlay/WF-MAGI2/` 下的文件按相同相对路径**覆盖**到 `ComfyUI/custom_nodes/WF-MAGI2/`。
3. （可选）把 `overlay/WF-MAGI2-Monitor/` 整个复制到 `ComfyUI/custom_nodes/WF-MAGI2-Monitor/`。
   状态文件默认写到系统临时目录的 `wf_magi2_live_status.json`；可用环境变量 `WF_MAGI2_STATUS_FILE` 指定完整路径，或 `WF_MAGI2_TEMP_DIR` 指定目录（插件与监控两侧读同一规则）。
4. 重启 ComfyUI，刷新页面。

> 若目标安装不是 v3 外测版（或你只想挑其中几项），不要直接覆盖，按 OPTIMIZATION_SPEC.md 逐项对照合并。
> 另外，本 overlay 的 9 个文件取自一台长期使用的 v3 安装：其中 `stream.py` / `nvme_io.py` 内嵌了早期本地兼容改动（lite25 QTIP 2bit/1.5bit、按层专家数、DMD2 与 SAGE/SOL 共存等）；本机另有早期改动位于**不在本包内**的 `weights.py`、`unpack.py`、`magi2.py`、`auto_accel.py`、`nodes.py` 等文件。在纯净 v3 上大模型 INT4-ConvRot 主路径可用，lite25 与 DMD2+SAGE/SOL 共存需按需另补；详见 CHANGES.patch.md。

## 验证是否生效

- 控制台规划日志出现 `MAGI-2 planned 8 experts, 2048 tokens/chunk …`（显存余量 spare≥1 GiB 时；否则自动 512/256）。
- 控制台不再出现 `MAGI-2 convrot_w4a4 expert rows per launch: …`（该行只在逐头低显存路径打印；启用全头流水线 A5 后由采样器输出记录里的 `expert_rows` 体现，例如 chunk 2048 时是 16384）。
- 运行 `tools/watch_cpu.py --duration 1200 --csv telemetry.csv`，再用 `tools/watch_summary.py --csv telemetry.csv` 看 GPU 利用率是否升到 80%+、最忙线程是否降到 0.7 核左右。

## 回滚

- 整包回滚：恢复第 1 步备份。
- 单项回滚：见 OPTIMIZATION_SPEC.md 每项的“回滚”一栏（如删掉 `__init__.py` 里 fastlaunch/cuda_cache 的引入即可关掉 A0/A7；`memory.py` 恢复原 `if vram_gib < 9 or spare < 4: return 8, 256` 即关掉 A8）。

## 已知限制与未验证项

- 全部实测只在一台机器（4070 Ti 12GB + Ryzen 5 3600 + 32GB + SN770 + Triton 3.6）上完成；其他 GPU/CPU/长宽组合未实测。
- A4 没有单独做逐层配对测量（只并入全套里验证）；最终组合态（A5 流水线 + chunk 2048 → 日志 `expert_rows=16384`）没有再逐层分解。
- fastlaunch 依赖 Triton 3.6 内部结构（`device_caches`/`binder`/`compute_cache_key`/`packed_metadata`），其他版本自动回退原路径。
- 分块从 256 提到 2048 会改变 GEMM 分块维度，数值不保证逐位一致（但任务指标正常）。
- 测试时发现环境噪声（后台程序占用）会让整步耗时漂移 ±10–15%，因此验收必须用同轮配对法（见 OPTIMIZATION_SPEC.md），不要用两次相隔很久的单步对比。

## 发布到 GitHub（仓库已 git init，分支 main，尚未提交）

```bash
cd wf-magi2-cpu-turbo
git add .
git commit -m "CPU dispatch/chunk optimizations for WF-MAGI2 v3 (paired per-layer A/B validated)"
# 在 GitHub 新建空仓库后：
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

- 提交前用 `git config user.email` 配好与 GitHub 账号绑定的邮箱（或 GitHub noreply 邮箱），commit 才会归属到你的头像和主页。
- **不要**把本机生成的 `telemetry.csv`、`layer_times.txt`、`__pycache__` 等加进来（`.gitignore` 已排除 pyc，其余请自行忽略）。
- 如果想同时给原作者提 PR：把上面的仓库 fork 或直接在你的 fork 上建分支改完后向 Work-Fisher/WF-MAGI2 发 Pull Request（注意对方 v4 已改动 stream.py，PR 正文里说明这是针对 v3 外测版的补丁、按 OPTIMIZATION_SPEC 可移植）。

## 许可与致谢

- 本补丁基于 [Work-Fisher/WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2)（其自身是基于 [MAGI-2](https://github.com/SandAI-org/MAGI-2) 与 [mesmerlord/ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) 的非官方修改版）与 MAGI Model Community License Agreement。
- 保留原 `LICENSE`、`NOTICE`、`THIRD_PARTY_LICENSES.md`、`CHANGES.md`、`下载页须知.txt`。**免费、仅限非商业用途**；商业使用需按许可证另行取得书面授权；不得用于训练/改进其他 AI 模型（详见 LICENSE）。
- 本补丁改动的文件已在 CHANGES.patch.md 中逐项列出（满足许可证“显著标明修改文件”的要求）。
