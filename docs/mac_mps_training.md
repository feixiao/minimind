# Apple Silicon (Mac Studio / MPS) 训练评估与适配说明

本文记录在 **Mac Studio (Apple M4 Max, 40-core GPU, 128 GB 统一内存)** 上对 `MiniMind-3` 仓库（commit `96de892`）进行 MPS 兼容性审计与端到端实测的结果，以及与单卡 RTX 3090 的对比和最小化适配建议。

---

## 1. 结论摘要

- **能否直接跑**：可以。无需设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，`MiniMindForCausalLM`（含 Dense `63.9M` 与 MoE `198.4M-A64M`，包括 SDPA、RMSNorm、RoPE、topk/`index_add_`、AdamW）在 PyTorch MPS 上 **0 算子回退**，全流程原生执行。
- **速度差距**：
  - 纯 GEMM（FP16/BF16）：M4 Max 实测 **15.0 TFLOP/s**，RTX 3090（FP32 累加 Tensor Core 稠密峰值 71 TFLOP/s，stock 实测 65–75 TFLOP/s），差距约 **4.5–5×**。
  - 端到端训练 64M Dense：M4 Max 实测 **15.2k tok/s**（Pretrain） / **13.7k tok/s**（SFT），相比单卡 3090 慢约 **3.5–5×**（若不做 MPS 步同步则慢 **6–7×**）。
- **关键反直觉发现**：
  1. **MPS 上开 `autocast(bf16/fp16)` 不能提速，反而持平或变慢**（Dense 慢 1–5%，MoE 慢 22%）。128 GB 统一内存跑百 M 级模型无显存瓶颈，直接跑 **fp32** 即为最快。
  2. **MPS 异步命令队列堆积是最大性能陷阱**：按当前代码每 100 step 才 `.item()` 同步一次时，Dense 吞吐下跌约 **40%**；每优化步调用一次 `torch.mps.synchronize()` 可立即恢复 **+66%** 吞吐。
- **场景建议**：

| 任务 | Mac Studio (M4 Max) 可行性 | 说明 |
|---|---|---|
| 推理 / 评测 / Web Demo | 推荐 | 128 GB 统一内存无压力，交互流畅 |
| LoRA 微调 / 小规模实验 | 可行 | 跑通调试与小数据集微调体验良好 |
| `MiniMind Zero`（`*_t2t_mini` 1 epoch） | 可行（过夜） | 单卡 3090 约 2.31h；M4 Max 估算约 8–10h（每阶段 4–5h） |
| 主线全量数据（`pretrain_t2t` 10GB + `sft_t2t` 14GB） | 不推荐 | 耗时数十至百小时级，租 3090（约 1.3￥/h）性价比高得多 |
| 多卡 DDP 训练 | 不支持 | macOS 无 NCCL 后端，仅限单设备 |

---

## 2. 现有代码 MPS 兼容性审计

基于 `master`（`96de892`）逐文件检查：

| 项目 | 涉及位置 | 当前行为 | 对 MPS 的影响 |
|---|---|---|---|
| `--device` 默认值 | 8 个训练脚本（`trainer/train_*.py`）及 `eval_llm.py`、`scripts/eval_toolcall.py`、`scripts/serve_openai_api.py`、`scripts/web_demo.py`、`scripts/convert_model.py` | 仅探测 `torch.cuda.is_available()`，无 CUDA 时回退 `cpu` | 不会自动使用 MPS，必须手动传 `--device mps` |
| 混合精度 `autocast` | 8 个训练脚本（如 `trainer/train_pretrain.py:113-116`、`trainer/train_full_sft.py:114-117`） | `device_type` 仅区分 `cuda` / `cpu`；非 `cuda` 走 `nullcontext()` | 传 `--device mps` 时自动退回 fp32（在 M4 Max 上反而最优） |
| `resolve_dtype` | `trainer/trainer_utils.py:47-53` | 非 CUDA 直接原样返回 `dtype` | 无报错 |
| `GradScaler` | `train_pretrain.py:131`、`train_full_sft.py:132`、`train_lora.py:146`、`train_dpo.py:186`、`train_distillation.py:208` | 硬编码 `torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))` | 无 CUDA 时触发弃用警告并自动禁用（不崩溃）；如确需 MPS fp16 需改用 `torch.amp.GradScaler("mps", ...)` |
| `DataLoader(pin_memory=True)` | 全部 8 个训练脚本 | 固定传入 `pin_memory=True` | MPS 不支持 pinned memory，运行时打印 warning |
| 随机种子与显存清理 | `trainer/trainer_utils.py:82-83, 131` | 调用 `torch.cuda.manual_seed(_all)`、`torch.cuda.empty_cache()` | 无 CUDA 时为 no-op，**不会报错**；但未调用 `torch.mps.manual_seed` / `torch.mps.empty_cache` |
| 推理半精度转换 | `eval_llm.py:31`、`scripts/eval_toolcall.py:67`、`scripts/serve_openai_api.py:47`、`scripts/web_demo.py:212` | 仅 `device.type == 'cuda'` 时调用 `model.half()` | 传 `--device mps` 时以 fp32 推理 |
| 分布式训练 | `trainer/trainer_utils.py:71` | `dist.init_process_group(backend="nccl")` | Mac 无法使用 DDP |

---

## 3. 实测基准数据

### 3.1 测试环境

- **硬件**：Mac Studio (`Mac16,9`)，Apple M4 Max（16 核 CPU：12P + 4E；40 核 GPU，Metal 4），128 GB 统一内存
- **系统与软件**：macOS (Darwin 27.2.0, arm64)，Python 3.9 + PyTorch 2.8.0，`PYTORCH_ENABLE_MPS_FALLBACK` 未设置

### 3.2 纯矩阵乘法（GEMM, $n \times n$）

| 精度 | $n=2048$ | $n=4096$ | $n=8192$ |
|---|---:|---:|---:|
| `float32` | 6.54 TFLOP/s (2.63 ms) | 13.60 TFLOP/s (10.10 ms) | 13.38 TFLOP/s (82.16 ms) |
| `float16` | 14.39 TFLOP/s (1.19 ms) | 15.01 TFLOP/s (9.16 ms) | 14.95 TFLOP/s (73.57 ms) |
| `bfloat16` | 14.43 TFLOP/s (1.19 ms) | 15.02 TFLOP/s (9.15 ms) | 14.92 TFLOP/s (73.68 ms) |

- 对比参考（NVIDIA Ampere GA102 白皮书）：RTX 3090 用于混合精度训练的 **FP16/BF16 Tensor Core（FP32 累加）稠密峰值 = 71 TFLOP/s**（142 TFLOP/s 为 FP16 累加或 2:4 稀疏口径），stock 实测 BF16 GEMM 约 **65–75 TFLOP/s**。
- Apple Silicon GPU 无独立 Tensor Core，M4 Max 的 fp16/bf16 GEMM 相比 fp32 仅快约 **10–12%**（$n \ge 4096$）。

### 3.3 真实 `MiniMind-3` 模型训练步速

直接导入仓库 `model/model_minimind.py`（`hidden_size=768, num_hidden_layers=8`），完整包含前向 + 反向 + `clip_grad_norm_` + `AdamW`。

#### A. 每步 `torch.mps.synchronize()`（推荐模式）

| 模型与配置 | 精度模式 | 耗时 (ms/step) | 吞吐 (tok/s) | 相对 fp32 |
|---|---|---:|---:|---:|
| Pretrain Dense (`63.9M`, `B=32, L=340`) | `fp32` | 717.1 | **15,173** | 1.00× |
| Pretrain Dense (`63.9M`, `B=32, L=340`) | `autocast("mps", bf16)` | 726.6 | 14,974 | 0.99× |
| Pretrain Dense (`63.9M`, `B=32, L=340`) | `autocast("mps", fp16)` + `GradScaler("mps")` | 755.6 | 14,400 | 0.95× |
| SFT Dense (`63.9M`, `B=16, L=768`) | `fp32` | 897.8 | **13,687** | 1.00× |
| SFT Dense (`63.9M`, `B=16, L=768`) | `autocast("mps", bf16)` | 908.7 | 13,523 | 0.99× |
| SFT Dense (`63.9M`, `B=16, L=768`) | `autocast("mps", fp16)` + `GradScaler("mps")` | 934.3 | 13,153 | 0.96× |

#### B. 无每步同步（模拟现有脚本每 `log_interval=100` 步同步一次）

| 模型与配置 | 精度模式 | 耗时 (ms/step) | 吞吐 (tok/s) | 相对每步 sync |
|---|---|---:|---:|---:|
| Pretrain Dense (`63.9M`, `B=32, L=340`) | `fp32` | 1196.1 | 9,096 | -40% |
| Pretrain Dense (`63.9M`, `B=32, L=340`) | `autocast("mps", bf16)` | 1213.2 | 8,968 | -40% |
| Pretrain Dense (`63.9M`, `B=32, L=340`) | `autocast("mps", fp16)` + `GradScaler("mps")` | 1265.0 | 8,601 | -40% |
| SFT Dense (`63.9M`, `B=16, L=768`) | `fp32` | 1488.1 | 8,257 | -40% |
| SFT Dense (`63.9M`, `B=16, L=768`) | `autocast("mps", bf16)` | 1460.7 | 8,412 | -38% |
| SFT Dense (`63.9M`, `B=16, L=768`) | `autocast("mps", fp16)` + `GradScaler("mps")` | 1529.6 | 8,034 | -39% |
| Pretrain MoE (`198.4M-A64M`, `B=32, L=340`) | `fp32` | 2655.5 | 4,097 | — |
| Pretrain MoE (`198.4M-A64M`, `B=32, L=340`) | `autocast("mps", bf16)` | 3403.7 | 3,196 | 相对 fp32 -22% |

#### C. SFT Dense (`B=16, L=768`) 分阶段耗时与 SDPA 对比

| 模式 | Total (ms) | Forward (ms) | Backward (ms) | Optimizer (ms) | 吞吐 (tok/s) |
|---|---:|---:|---:|---:|---:|
| `fp32 (flash=True)` | **908.5** | 340.2 | 535.5 | 32.8 | **13,526** |
| `autocast bf16 (flash=True)` | 911.2 | 363.1 | 520.0 | 28.2 | 13,485 |
| `pure bf16 (flash=True)` | 925.2 | 357.7 | 501.2 | 66.3 | 13,281 |
| `pure bf16 (flash=False)` | 978.2 | 326.3 | 623.9 | 27.9 | 12,562 |
| `fp32 (flash=False)` | 1017.1 | 324.7 | 663.9 | 28.5 | 12,082 |

> 注：保持默认 `flash_attn=True`（即 PyTorch `F.scaled_dot_product_attention`）在 MPS 上有效，反向传播比手写注意力快约 19%，总耗时快约 11%。

---

## 4. 与 README 中 3090 训练耗时对照

`README.md`（L654–L672）给出的单卡 RTX 3090 经验估算值（1 epoch）：

| 模型 | 参数量 | `pretrain_t2t_mini` (1.2GB) | `sft_t2t_mini` (1.6GB) | Zero 合计 (1 epoch) |
|---|---|---:|---:|---:|
| `minimind-3` | 64M | ≈ 1.21h (≈ 1.57￥) | ≈ 1.10h (≈ 1.43￥) | ≈ 2.31h (≈ 3.0￥) |
| `minimind-3-moe` | 198M-A64M | ≈ 1.69h (≈ 2.20￥) | ≈ 1.54h (≈ 2.00￥) | ≈ 3.23h (≈ 4.2￥) |

结合本机实测推算（按 `pretrain_t2t_mini` / `sft_t2t_mini` 约 200M–250M tokens 计）：
- M4 Max（启用每步 MPS 同步）跑 `minimind-3` Dense：`pretrain_t2t_mini` 与 `sft_t2t_mini` 单轮预计各约 **4–5 小时**，合计 **8–10 小时**（可过夜完成）。
- `minimind-3-moe` 由于原生 PyTorch 逐专家循环分桶，MPS 上 kernel 调度开销更重，吞吐仅为 Dense 的约 45%（4.1k vs 9.1k tok/s，同口径无 sync）。

---

## 5. 最小化 MPS 适配建议

如果要修改代码以支持开箱即用的 MPS 训练，**不要为了提速去给 MPS 开 `autocast(bf16/fp16)`**，真正有价值的改动只有以下 4 项：

1. **每优化步同步 MPS 队列（收益最大，+66% 吞吐）**
   在梯度更新后增加：
   ```python
   if device_type == "mps":
       torch.mps.synchronize()
   ```
2. **仅在 CUDA 下开启 `pin_memory`（消除警告）**
   将 8 个训练脚本的 `DataLoader(..., pin_memory=True)` 改为：
   ```python
   pin_memory=(device_type == "cuda")
   ```
3. **自动探测设备 + MPS 种子/缓存清理**
   - `--device` 默认值统一为 `"cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")`（推理脚本为 `"cuda"` / `"mps"` / `"cpu"`）。
   - `trainer/trainer_utils.py` 中 `setup_seed` 补充 `if torch.backends.mps.is_available(): torch.mps.manual_seed(seed)`；`lm_checkpoint` 清理缓存按设备调用 `torch.mps.empty_cache()`。
4. **本地 Python 环境建议**
   避免使用 macOS 自带的 Python 3.9（PyTorch 最高只提供到 2.8.0），建议使用独立的新版 Python 虚拟环境（如 `uv` / `python3.12+`）安装最新 PyTorch。
