# 950DT DeepSeek-V4.1-Flash Prefill 性能排查记录（`v0.34.0rc1-a5` vs `main` vs DeepInfer）

> 背景：单机 8 × Ascend 950DT、DP8/TP1/EP8、131,072 输入 / 126,976 命中 / 4,096 新增、扫不同 `max_num_batched_tokens`（MNBT）。
> 现象：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a5` 跑 `offline_prefill/bench.py` 仅约 **7,000+ tokens/s/NPU**，明显低于 DeepInfer 与 `vllm-ascend` 近期 PR 数据（**14K–26K tokens/s/NPU**）。

## 1. 结论速览

压测与计时框架本身（8 进程离线 DP、126,977 预热、严格校验 `local_hit=126976`、去 warmup 取末尾 10 个满步稳态窗口）**没有 bug**。差距来自两个叠加因素：

1. **`vllm-ascend v0.34.0rc1` 版本过旧（占大头）**：`v0.34.0rc1` 切于 `2026-12-03`（`f76408ca`），完全不包含 12 月 7 日～16 日合入 `main` 的 RFC `#24571` 整套 Ascend 950 高性能算子栈（落后 430+ commits）。
2. **脚本默认沿用了 5.1 节「单机混部」参数而非 5.2 节「950DT Prefill 节点」参数**：最致命的是关闭了 `swa_bounded_replay`，导致后 20 层 Decoder（L20–L39）未裁剪，4,096 个 token 全量跑完了全部 40 层；同时未启用 `enable_fused_mc2=3`、`enforce_eager`、`multistream_engram_overlap=false` 等 Prefill 配置。

---

## 2. `vllm-ascend` 官方仓调研与参考 PR 数据

`vllm-project/vllm-ascend` 目前**没有**内置 128K/124K 扫 MNBT 的专用脚本（`benchmarks/` 下只有局部算子微基准与通用 `run-performance-benchmarks.sh`；`tools/` 下是 `vllm_bench.py` / `aisbench.py`）。

但官方团队在近期 DSV4.1-Flash Prefill 优化 PR 中，均使用「单机 8 × 950DT、DP8/TP1/EP8、131,072 输入 / 126,976 命中 / 4,096 新增 / 1 输出、开启 `swa_bounded_replay`、稳态连续满步间隔」作为测试口径：

| PR | 合并/状态 | 测试配置要点 | 实测稳态新增吞吐（tokens/s/NPU） |
| :--- | :--- | :--- | :--- |
| [#25663](https://github.com/vllm-project/vllm-ascend/pull/25663) | Merged (`12-16`) | `main` 基线 `8eb7f08` vs PR (`--sparse-indexer-topk-backend deep_select`)；DP8/EP8/TP1、eager、CPU Engram、CPU binding、**forced EPLB** | **基线**：2K `14,436` / 4K `21,861` / 8K `23,638` / 16K `24,512` / 32K `24,851`<br>**PR 后**：2K `15,788` / 4K `22,819` / 8K `24,269` / 16K `25,456` / 32K `25,390` |
| [#26090](https://github.com/vllm-project/vllm-ascend/pull/26090) | Merged (`12-15`) | DP8/EP8/TP1、**forced EPLB off**、每请求调度 `4,224` tokens（含 128 replay），净新增按 `mnbt × 4096 / (4224 × step_s)` 折算 | 并发 512 稳态：`21,153 -> 21,504` |
| [#26128](https://github.com/vllm-project/vllm-ascend/pull/26128) | Open (`12-16`) | DP8/EP8/TP1、eager MRv2、**forced EPLB**、host Engram、Engram overlap off | 8K：`25,418 -> 25,542`；16K：`26,318 -> 26,442` |
| [#26103](https://github.com/vllm-project/vllm-ascend/pull/26103) | Open (`12-16`) | DP8/EP8/TP1、eager MegaMoE、DSpark K=5、`prefill_context_kv_only` | 2K 步时 `128.43 -> 126.37 ms`（约 `16.2K`） |

### `v0.34.0rc1`（`2026-12-03`）相比 `main` 缺失的关键 PR（RFC `#24571`）

对比 `vllm_ascend/models/deepseek_v41/` 目录，`v0.34.0rc1` **缺少** `deepgemm_lmhead.py`、`flashmla_kv/`、`input_projections.py`、`mega_mhc.py`、`mega_mhc_moe.py` 等整套 A5 加速实现：

- `#24151` (`12-07`) + `#25220` (`12-10`)：DeepGEMM-Ascend、BF16 MegaMHC、A5 预编译 `deep-build` wheel 与 JIT cache
- `#24148` (`12-10`)：DeepGEMM MegaMoE & MegaGate
- `#24599` (`12-09`)：`FLASHMLA_MEGA_ATTN_DSV41` 后端、packed KV、融合输入投影
- `#24480` (`12-10`)：Replicated BF16 LMHead
- `#24606` (`12-10`)：Cross-DP HBM Engram
- `#25405` (`12-14`)：FlashMLA Prefill KV indexing / Q quant / Fused SWA writes（将前向窗口内设备 `FREE` 空泡从 `20.23%` 降至 `0.04%`）
- `#26090` (`12-15`)：Prefill index whole-row tile 复用（单算子提速 33x）
- `#25663` (`12-16`)：Prefill MQA + DeepSelect Indexer

---

## 3. 配置差异清单（`colocated` 基线 vs 950DT `prefill` 配置）

| 配置项 | 原 `bench.py`（5.1 混部） | `--profile prefill`（对齐 5.2 节 Prefill 模板） | 说明 |
| :--- | :--- | :--- | :--- |
| `swa_bounded_replay` | `False` | **`True`** | 开启后 L20–L39 Decoder 裁剪到每请求末尾 128 token（对标 DeepInfer 140-token YoCo 裁剪）；关闭会多跑 20 层全量 Decoder |
| `enable_fused_mc2` | `0`（默认） | **`3`** | MegaMoE + 共享专家融合；与 `multistream_overlap_shared_expert: false` 配套 |
| `multistream_engram_overlap` | A5 默认 `True` | **`False`** | 950DT Prefill 模板显式关闭 |
| `enforce_eager` / graph | `FULL_DECODE_ONLY` | **`enforce_eager: True`** | Prefill-only 与 PR `#25663`/`#26103`/`#26128` 保持一致，避免无意义的 decode graph capture |
| `enable_cpu_binding` | 默认 `True` | 显式 `True` | 保持 8 路 DP 绑核 |
| `enable_force_eplb` | `False` | 可选 `--force-eplb` | 对标 DeepInfer 与 `#25663`/`#26128` 的强制专家均衡 |
| `sparse_indexer_topk_backend` | 默认 | 可选 `--sparse-indexer-topk-backend deep_select` | 升级到含 `#25663` 的 `main` 后启用 |

> **关于 `swa_bounded_replay=True` 的调度与统计口径**：
> vLLM 0.34 调度器在 `swa_bounded_replay=True` 且本地命中 `126,976` 时，会将 `num_computed_tokens` 回退 `prefix_replay_tokens = 128` 到 `126,848` 重建 SWA 滑窗状态（`local_hit` 与 `out.num_cached_tokens` 仍为 `126,976`），因此单条请求实际调度 **`4,224`** tokens。
> `bench.py` 在 `--profile prefill` 下会自动校验 `start == 126,848`、`local_hit == 126,976`、单请求总调度 `4,224`，忽略 16K/32K 末尾最后一个不满尾步，并按与 PR `#26090` 一致的公式计算**净新增吞吐**：
>
> $$\text{prefill\_tokens\_per\_s\_per\_gpu} = \frac{\text{scheduled\_window\_tokens}}{\text{window\_seconds}} \times \frac{4096}{4224}$$

---

## 4. 明天上机排查顺序（先定责，再追平）

### Step 0：先检查已有 `rank0.json` 现场指标
确认之前跑出 7,000+ 的结果里：
- `async_scheduling` 是否为 `true`（若为 `false`，说明 host 调度与 NPU 串行，需确认 `--async-scheduling`）；
- 各档 `mnbt`（2K/4K/8K/16K/32K）的 `prefill_step_ms` 是否随 `mnbt` 线性增长，还是小 `mnbt` 被 CPU 同步卡死。

### Step 1：不换镜像，在 `v0.34.0rc1-a5` 上测 `--profile prefill`（隔离“参数配置”贡献）
```bash
# 先预览计划与有效窗口
python offline_prefill/bench.py --profile prefill --dry-run

# 1a. 开启 950DT Prefill 参数（swa_bounded_replay + enable_fused_mc2=3 + enforce_eager）
python -u offline_prefill/bench.py --profile prefill --mnbt 4096 16384 32768

# 1b. 再叠加强制专家均衡，隔离随机输入导致的 EP8 负载不均
python -u offline_prefill/bench.py --profile prefill --force-eplb --mnbt 4096 16384 32768
```
> 若 `v0.34.0rc1-a5` 下 `enable_fused_mc2=3` 报算子/显存异常，可先用 `--profile colocated --swa-bounded-replay` 单独验证开启 Decoder 裁剪的增益。

### Step 2：升级到含 RFC `#24571` 的 `main` / nightly 镜像（隔离“版本算子栈”贡献）
升级到 `2026-12-15` 之后的 `vllm-ascend` `main`（含 DeepGEMM / MegaMoE / MegaMHC / FlashMLA / `#25405` / `#26090` / `#25663`）后，用同一脚本跑：
```bash
# 2a. 对标 PR #26090（不开 forced EPLB）
python -u offline_prefill/bench.py --profile prefill --mnbt 2048 4096 8192 16384 32768

# 2b. 对标 PR #25663 与 DeepInfer（开 forced EPLB + deep_select）
python -u offline_prefill/bench.py --profile prefill --force-eplb \
  --sparse-indexer-topk-backend deep_select \
  --mnbt 2048 4096 8192 16384 32768
```
此时即可在完全一致的 128K/124K 口径下，直接对照 PR `#25663`（`15.8K–25.5K tokens/s/NPU`）与 DeepInfer 原始 `results.jsonl`。
