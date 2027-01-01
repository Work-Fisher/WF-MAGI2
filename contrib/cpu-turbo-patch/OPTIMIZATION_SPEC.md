# OPTIMIZATION_SPEC · WF-MAGI2 CPU 发射/调度优化（给人与 AI 的移植与验收规范）

适用基线：WF-MAGI2 v3 外测版（Windows，nvme_dynamic 流式 MoE）。目标：减少 GPU 等待单线程 Python 发射/同步的空隙。

## 0. 先判断：你的环境吃不吃这一套

先测，再改。满足以下多数特征才值得做（我们在基准机上测到的典型值）：

| 指标 | 基准机优化前 | 用什么测 |
|---|---|---|
| GPU 利用率（采样均值） | 65–71% | `tools/watch_cpu.py`（nvidia-smi） |
| 最忙线程 CPU 核数（均值） | 0.84 核（34% 时间 ≥0.9 核；A0 之后的 step2 采样） | 同上（psutil 线程 CPU 差） |
| 单层 Triton 发射次数 | ~11,244 次/层（层内全部 kernel） | cProfile / 观察 `triton.runtime.jit.JITFunction.run` 调用数 |
| 单层 torch 算子调用 | ~4 万次/层，其中 token 分块循环约 340 次/层 | cProfile |
| 每步直读量 / 实读速度 vs 盘能力 | 229.5 GB / 1.2–1.4 GB/s；盘 QD≥2 可 3.5 GB/s → 盘不是瓶颈 | `tools/nvme_bench.py` |
| 显存余量 spare | ~1.3–1.5 GiB（12GB 卡、8.7 万 token） | 控制台 `MAGI-2 planned …` 与 `available` |

如果 GPU 利用率已接近 100%、或盘读速贴着上限、或显存充裕（≥17 GiB 余量）→ 收益很小或没有。

## 1. 逐项规格（每项都可独立开关/回滚）

约定：文件路径相对于 `ComfyUI/custom_nodes/WF-MAGI2/`。验收指标一律用“step2 层对 A/B”（见 §2），不要用跨时间单步。

### A0 · CUDA 设备查询缓存
- 文件：`backend/cuda_cache.py`（新）、`__init__.py`（顶部 `install()`）、`backend/sampler.py`（采样前 try install）。
- 症状：cProfile 单层 `torch.cuda.get_device_capability` 13,891 次 + `get_device_properties` 13,899 次（分布在 grouped/swiglu/unpack/stream 的每次分发判断里）。
- 改法：把两个函数替换为按设备 key 的 dict 缓存；异常回退原函数。设备静态属性不变，缓存安全。
- 验收：单层 profile 里这两个函数调用消失；整步 step2 -7.6%（A0 与 A1 组合阶段的整步对比）。
- 回滚：删掉 `__init__.py` 的 cuda_cache import/install 与 sampler.py 的 try 块。

### A1 · device_table 环形复用
- 文件：`backend/grouped.py`（`_TABLES`、`_shared_table`，由 `_Groups.device_table` 调用）。
- 症状：低显存路径每个专家批 `prepare_groups()` 新建 `_Groups` → `_shared_table` 重建 tile 表：pinned→device 拷贝 + 新建 CUDA Event；单层约 2,071 次建表（cProfile 累计 0.46s）。
- 改法：每设备一个 512 槽的 int32 环形表 `(512, 512, 3)`，pinned + device 各一份；numpy 直接写 slot → `dev_slot.copy_(pin_slot, non_blocking=True)` → `torch.cuda.Event()` 记录；槽事件未完成时回退原来的 `torch.tensor(tiles).to(device)` 路径。tiles 超过 512 时按需扩 cap。
- 验收：`_shared_table` 调用耗时下降；整步 step2 188.0→181.0s（-3.7%，A1 单独阶段）。
- 回滚：恢复原 `grouped.py`。

### A4 · NVMe 线程池与分片句柄整次采样复用
- 文件：`backend/nvme_io.py`（`ExpertStream.__init__/_io_resources/close/_iterate`）。
- 症状：低显存路径 `_heads` 每层 16 个专家头，每个头都新建一个 `ThreadPoolExecutor(depth)` 并重开 depth 个 `CreateFileW` 句柄，头结束 `shutdown` 等待；单层约 96 次开句柄、16 次建/毁线程池。
- 改法：`ExpertStream` 持有 `_io_pool`（`max_workers=max(6,depth)`）和 `_io_files[path] -> [depth 个只读句柄]`，整次采样复用；`_iterate` 的 `finally` 先把 queue 里未消费的 ticket `cancel()/result()` 排空（防止下一个头复用槽位时还有读在跑）；`close()` 里 shutdown 线程池并关闭全部句柄。`_io_resources` 首次打开失败时关闭已开的句柄再抛出。
- 注意：该项**没有单独做配对测量**（搭建逐层 A/B 时它已在代码里）；语义等价，全套运行验证通过。
- 回滚：恢复原 `nvme_io.py`（`_iterate` 内 `ExitStack` 局部建池/开句柄）。

### A5 · 放开全头流水线（`_heads_pipelined`）门槛
- 文件：`backend/stream.py`，`_heads()` 入口。
- 前：`if headroom >= max(4 * _GIB, rows * 64 * 1024 + 2 * _GIB):`
  后：`if headroom >= max(_GIB, rows * 8 * 1024 + 512 * 1024**2):`
- 原因：8.7 万 token 时旧门槛约 7.5 GiB，12GB 卡永远进不去，只能走逐头路径：每头一次 `bincount(...).tolist()` GPU→CPU 同步（每层 16 次）、每头一次 `_iterate` 启动/排空预取管线。新门槛约 1.2 GiB。
- 效果：一次性全头路由 + 单次 `.tolist()` 同步；所有头的 span 合并成一次 `reader.batches`（一个连续 `_iterate`）；`src` 原地 rotate。
- 代价/风险：`_heads_pipelined` 需在显存里保留全头 `tokens_by_head / weights_by_head`（约 rows×topk×4B×2×H ≈ 90 MB @87k/16头/top8）和每头路由临时量（每头 ~100MB 级）；显存紧的机器保留旧门槛更安全（OOM 无自动回退）。
- 验收：step2 层对 A 106.77s vs B 104.10s（-2.5%，18/20 对更快）。
- 回滚：恢复旧门槛表达式。

### A6 · ConvRot 专家也启用融合 `swiglu7_rotate`
- 文件：`backend/stream.py`，`_run_expert_batch()`：
  `fuse_rot = down.rotated and options.fast_grouped_mm`（原：`down.fmt == "int8_tensorwise" and down.rotated and options.fast_grouped_mm`）。
- 原因：`convrot_w4a4` 的 down 权重是旋转基；原来 swiglu7 后再 `rotate(hidden)` 走一次 `torch.mm(x.reshape(-1,256), H256)`（额外一次 cuBLAS GEMM + 一遍显存读写）。`grouped.py` 里已有融合 Triton 核 `swiglu7_rotate`（clamped SwiGLU + 256 宽 Hadamard 旋转），但原版只对 int8 路径启用。
- 安全性：`swiglu7_rotate` 内部会检查 bf16/contiguous/d%256==0，不满足或核失败时自动回退 `rotate(swiglu7(pair))`（与原路径完全一致）。
- 验收：step2 -1.7%（18/20 对更快）。
- 回滚：恢复原 `fuse_rot` 表达式。

### A7 · Triton 快速发射（fastlaunch）
- 文件：`backend/fastlaunch.py`（新）、`__init__.py`（`try: from .backend import fastlaunch; fastlaunch.install() except: pass`）。
- 原因：Triton 3.6 的 `JITFunction.run` 每次发射都有 Python 开销（knobs 读写、driver 取 device/stream、binder 特化、compute_cache_key、全局变量检查、launch_metadata），实测 trivial kernel 27.4µs/次（其中纯 launch 约 12µs）；MoE 单层 1.1 万次发射。
- 改法：替换 `triton.runtime.jit.JITFunction.run`：非 warmup、无 launch hooks、非 debug 且编译缓存命中时，直接用 `self.device_caches[device]` 里的 binder 与缓存键取出 `CompiledKernel`，调 `kernel.run(g0, g1, g2, stream, kernel.function, kernel.packed_metadata, None, None, None, *bound_args.values())`；未命中/任何异常回退原始 `run`（`LAST_ERROR` 记录异常，供排查）。
- 依赖/适用：Triton 3.6.0 的内部结构；其他版本由 try/except 自动回退，不报错也无收益。不要与 debug/hook 同时用（会走原始路径）。
- 验收：离线微基准 27.4→21.0µs/launch；step2 层对 -0.9%（15/20 对更快）。
- 回滚：删掉 `__init__.py` 里 fastlaunch 的 import/install。

### A8 · token 分块（token_chunk）规则
- 文件：`backend/memory.py`，`_batch_limits(vram_gib, spare, tokens)`：
  ```python
  # 原
  if vram_gib < 9 or spare < 4:
      return 8, 256
  # 改
  if vram_gib < 9 or spare < 0.5:
      return 8, 256
  if spare < 4:
      return 8, 2048 if spare >= 1.0 else 512
  ```
  其中 `spare = vram_gib - vram - tokens * 112 / 1024**2`（规划器原有定义；tokens×112B 是全序列激活预留的近似）。
- 原因：`token_chunk=256` 时每层约 340 次分块循环（注意力 QKV 构建、输出投影、mHC 分支输入 ×2、RMSNorm 循环、稠密/共享/模态 FFN、`_norm_modality_inplace`），每次循环都付 Python 调度 + kernel 发射；同时小 M 的 GEMM 效率低。提到 2048 后循环降到约 43 次/层，GEMM M 变大。
- 实测（逐层配对，step2，20 对层合计）：256→512 **-11.4%**；512→1024 -1.9%；1024→2048 **-5.6%**；2048→4096 +0.7%（更慢且显存 10.6GB）→ **上限取 2048**。
- 显存代价：chunk 256→2048 实测 VRAM 峰值约 10.16–10.24 GiB（+约 0.4 GiB 级临时 buffer：`xn_buf` 等）。规则只在 `vram_gib>=9` 且 `spare>=1.0` 时给 2048；`spare` 在 0.5–1.0 给 512；`spare<0.5` 保持 256。
- 注意：仅 12GB 卡/87k token 一档实测过；更长序列（tokens 更大 → spare 变小）自动落回 512/256；超短序列原本走别的分支。分块改变 GEMM 分块方向，数值不保证逐位一致。
- 验收：见上表（逐层配对）。
- 回滚：恢复原 `if vram_gib < 9 or spare < 4: return 8, 256`。

## 2. 测量协议（必需，否则会被环境噪声骗）

背景噪声（桌面程序、常驻应用）能让整步耗时漂移 ±10–15%，单次整步对比不可靠。用“同轮内按层交替 A/B”：

1. 在 `stream.py` 临时加一个包住 `run_layer` 的 wrapper（取值自一个模式文件，例如 `_ab_mode.txt`），把 `run_layer` 耗时写入 `_layer_times.txt`：`step_index,layer,variant,seconds`。
   变体规则：偶数层 = A（基线），奇数层 = B（候选）；通过一个共享 flag（模块级变量）让候选改动只在 B 层生效（例如只对 A5/A6/A7/A8 各自一个模式，一次只开一项）。
2. 启动服务 → 提交基准 prompt → 等到 step2 结束立即中断（`/api/interrupt`）。
3. 只用 **step2**（`step_index==1`）判读：step1 里第 0 层包含首次编译/初始化，A 组包含第 0 层会产生冷启动偏差（经验：每项 B 在 step1 都会虚高 -7~9%，不可作准）。
4. 统计：A/B 各 20 层总时长差（%），以及配对差（odd − 前一偶数层）的符号占比。经验阈值：≥1% 且 ≥15/20 对同向才算通过。原始数据示例见 `docs/data/layer_times_*.csv`。
5. 同步采 `tools/watch_cpu.py`：看最忙线程核数、GPU 利用率、显存/温度/时钟——确认是 CPU 发射受限而非盘/耗时。

wrapper 参考（临时插桩，测完删掉）：

```python
def _ab_layer(i, stats, fn):
    mode = read mode file (e.g. "pipe_alt" / "rot_alt" / "fast_alt" / "chunk_alt" / "chunk1024_alt" / "chunk2048_alt" / "chunk4096_alt" / "")
    variant = "B" if (mode.endswith("_alt") and i % 2 == 1) else "A"
    set candidate flags per mode (only the selected one) -> used by _heads / _run_expert_batch / ab_options
    t0 = perf_counter(); try: return fn(); finally: append f"{step},{i},{variant},{dt}" to _layer_times.txt
```

## 3. 移植到其他引擎 / 其他版本的方法

1. 先测 §0 的指标确认瓶颈类型；不是“GPU 等单线程发射”就别套。
2. 按表找对应位置：
   - 重复静态查询 → 做进程内缓存（A0 类）；
   - 每次调用重建的小表/小对象 → 环形槽 + 事件防复用（A1 类）；
   - 每头/每批创建线程池、文件句柄 → 提到对象级、`close` 时释放（A4 类）；
   - 因保守余量门槛被关掉的流水线/预分配路径 → 按实际峰值内存估算放松门槛（A5 类）；
   - 相邻的 elementwise 操作/已有融合 kernel 未启用 → 打开并保留 fallback（A6 类）；
   - 每次 launch 前的 Python 分发开销 → 缓存编译结果直调（A7 类，注意版本接口）；
   - token 分块过小造成大量小 kernel → 按显存余量放大 chunk（A8 类，先测显存峰值）。
3. 每改一项：备份 → 单项配对 A/B → 记录数据 → 无效/变慢立即回滚。不要一次叠多项后再归因。
4. 不要照抄数字阈值（如 spare≥1.0、2048）：先在目标机器测峰值显存与 spare 再定。

## 4. 风险清单（别踩）

- 显存紧时强行放大 chunk 或强行走流水线可能 OOM；本包规则已按 spare 分级，但仍需按机器实测。
- 分块变化不是逐位等价；需要严格复现旧输出的场景不要用 A8。
- 环境噪声：整步单次对比不可作依据；务必同轮配对。
- fastlaunch 依赖 Triton 3.6 内部 API；升级 Triton 后请重测或删掉该文件。
- 不要在 debug/hook 打开时测 fastlaunch（它自动回退原路径，测不到差异）。

## 5. 原始实验数据索引（docs/data/）

| 文件 | 对比内容 | step2（A→B 20 层合计） |
|---|---|---|
| layer_times_pipe_alt.csv | A5 流水线门槛 | 106.77 → 104.10s（-2.5%） |
| layer_times_rot_alt.csv | A6 融合 swiglu7_rotate | 107.19 → 105.37s（-1.7%） |
| layer_times_fast_alt.csv | A7 Triton 快速发射 | 107.60 → 106.60s（-0.9%） |
| layer_times_chunk_alt.csv | A8 256→512 | 106.82 → 94.62s（-11.4%） |
| layer_times_chunk1024_alt.csv | A8 512→1024 | 92.70 → 90.96s（-1.9%） |
| layer_times_chunk2048_alt.csv | A8 1024→2048 | 90.21 → 85.16s（-5.6%） |
| layer_times_chunk4096_alt.csv | 2048→4096（不采用） | 83.81 → 84.40s（+0.7%；14/20 对略快但被离群值拉高，判定无收益） |

（A1/A0 为整步对照：A1 -3.7%（188.0→181.0）、A0 -7.6%（181.0→167.3）；A4 未单测。）
