# DeepSeek-V4.1-Flash 离线 Prefill 和 Decode 基线

默认跑 Prefill。独立 Decode 扫描使用 `--mode decode`。完整跨引擎执行步骤见 [执行说明](RUNBOOK.md)。

适用于单机 8 × 950DT、原版 MXFP 权重和 `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`。引擎配套 vLLM 0.34.0。脚本只依赖镜像自带的包，无需安装 DeepInfer、启动服务或合入优化 PR。只加载可信的本地模型目录。

## 在容器里运行

从仓库根目录执行。容器内应能看到全部 8 张空闲 NPU，Engram 的 CPU 卸载需要足够的主机内存和共享内存。官方 950DT 示例给容器配置了 `--shm-size=512g`。不要再套一层 `torchrun` 或逐进程手动缩窄可见卡。

```bash
# 预览五档请求数和测量窗口，无需加载模型
python offline_prefill/bench.py --dry-run

# 建议先验证 4096 这一档。默认模型路径见下
python -u offline_prefill/bench.py --model /home/models/DeepSeek-V4.1-Flash --mnbt 4096

# 正式扫五档。每档重新启动八个 DP 进程并加载模型
python -u offline_prefill/bench.py
```

只有一个文件也能运行，直接复制 [bench.py](bench.py) 即可。若路径不同，传入 `--model`。用 `--mnbt 16384 32768` 可单独补测。默认每档超时 5400 秒，按需调整 `--timeout`。

**已有 DeepInfer 原始结果时**，可以用下面的命令替代上面的正式扫描。传入的是 DeepInfer 的 Prefill sweep 输出，`--out` 指向一个新目录。

```bash
python -u offline_prefill/bench.py \
  --deepinfer-results /path/to/deepinfer/results.jsonl \
  --out results/vllm-950dt
```

## Decode 扫描

```bash
python offline_prefill/bench.py --mode decode --dry-run
python -u offline_prefill/bench.py --mode decode --decode-batches 8
python -u offline_prefill/bench.py --mode decode --deepinfer-results /path/to/decode/results.jsonl
```

默认每 DP 为 8、16、32、64、128、256 路，MNBT 固定为 32768，`max_num_seqs` 至少等于当前并发数。每档独立加载模型。使用同一 124K 热前缀加不同 4K 后缀，只提交需要持续生成的请求。DeepInfer 为测 Prefill 还会补充短请求，vLLM 在入场阶段可能先为已就绪的请求生成若干 token。这些步骤不计时，两边稳态的实际上下文长度可能略有差异。

所有 DP 收到全部首 token 后，按 [DeepInfer 的两个不计时循环](https://github.com/deepseek-ai/DeepInfer/blob/5393484/examples/benchmark.py#L511-L522) 跑 50 + 60 步，再以 61 个时间戳取 60 个间隔。检查每步请求集合、每条请求的验证位置数和实际增量输出。发生抢占、提前结束、未满并发或投机宽度变化就报错。测量结束后终止本批请求。异步引擎按稳定返回的 DELTA 计数。

- `decode_avg_sps` 是每秒步数。`vllm_actual_tps_npu` 按实际返回的 token 统计，`vllm_actual_tps_user` 为每路平均值。
- 默认 `--nextn 3 --draft-acceptance 0.75`。后者仅用于[曲线换算](https://github.com/deepseek-ai/DeepInfer/blob/5393484/examples/sweep/plot_pareto.py#L58-L68)。两边的 `*_assumed_tps_npu` 均按 SPS × 并发 × 3.25 计算。DeepInfer 的原始满接受吞吐不参与此比值。vLLM 实际拒绝采样、DeepInfer 固定宽度和两边路由策略仍可能影响步时。
- `deepinfer_over_vllm_sps` 为相同宽度和并发下的步速比。需要去掉投机差异时，双方单独跑 `nextn=0`。若 32K 初始预算无法运行，双方统一改用较小的 MNBT 并单独归档。
- 两个模式都支持 `--deepinfer-results a.jsonl b.jsonl`。已有 vLLM 输出时加 `--vllm-results x.jsonl y.jsonl` 只汇总，不加载权重。只传入同一模型、同一引擎配置、同一模式的文件。按顺序保留各点最后一条成功数据，汇总同时记录两侧实际窗口步数。

## Prefill 每个 DP 的实际工作量

每个 rank 独立生成一段 126,976 token 的随机前缀。Prefill 和 Decode 都先用前缀加一个额外的普通 token 预热本地 KV 缓存，预热输入共 126,977 个 token。这个额外 token 与所有正式后缀的首 token 都不同，只用于预热，不进入正式请求或计时窗口。

vLLM 0.34.0 默认的 [稀疏缓存保留策略](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py#L285-L291) 只保留部分滑窗状态。DSpark 下，独立预热请求的 [保留边界](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_coordinator.py#L65-L86) 为输入长度减一，再 [向下对齐](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/single_type_kv_cache_manager.py#L1140-L1151)。按 128 对齐时，直接预热 126,976 会落到 126,848。多输入一个 token 才能保留 126,976 处的滑窗状态。这和调度器的 SWA bounded replay 是两个独立机制。

预热完成后，所有正式请求先入队，随后才开始调用 `engine.step()`。每条正式请求的总长为 131,072，后缀为 4,096 个随机 token，同一 DP 的各个后缀首 token 互不相同。这样即使之前的请求仍在缓存中，也不会额外命中后缀。Prefill 模式只采样 1 个输出 token，不进行下一轮 Decode。

| MNBT / DP | 每 DP 请求数 | 八卡总请求数 | 一个满步处理的工作 | 满步总数 | 计时窗口新增 token / DP |
| ---: | ---: | ---: | --- | ---: | ---: |
| 2,048 | 64 | 512 | 半条请求 | 128 | 20,480 |
| 4,096 | 64 | 512 | 1 条 | 64 | 40,960 |
| 8,192 | 64 | 512 | 2 条 | 32 | 81,920 |
| 16,384 | 124 | 992 | 4 条 | 31 | 163,840 |
| 32,768 | 248 | 1,984 | 8 条 | 31 | 327,680 |

对应 [DeepInfer 的 950 扫点命令](https://github.com/deepseek-ai/DeepInfer/blob/5393484/examples/README.md#L161-L179) 和 [请求数计算](https://github.com/deepseek-ai/DeepInfer/blob/5393484/examples/benchmark.py#L106-L121)。每个 DP 的请求数为 `max(64, min(512, ceil(31 × MNBT / 4096)))`。每卡的 `max_num_seqs=64` 沿用官方单机配置，仅限制同时运行的序列数，等待队列可容纳其余请求。

## 如何读结果

脚本使用 [vLLM 离线 DP 启动方式](https://github.com/vllm-project/vllm/blob/v0.34.0/examples/features/data_parallel/data_parallel_offline.py)，每个 rank 在进程内调用 V1 EngineCore。计时以 `engine.step()` 返回为界，临时包装当前调度器实例的 `schedule` 方法读取真实 token 数，原样返回调度结果。异步模式下按提交的工作计数，结果返回可以滞后。没有逐步额外做 NPU 同步。

按 [DeepInfer PROFILE=0 计时规则](https://github.com/deepseek-ai/DeepInfer/blob/5393484/examples/benchmark.py#L469-L509)，先预热 5 个满步，取末尾 11 个满步的结束时间戳。第一个作为起点，后 10 个间隔内调度的新增 token 总数除以这 10 个间隔的总秒数，得到每卡吞吐。平均步时等于总秒数乘 1000 再除以 10。DeepInfer 会剔除触发负载统计刷新的间隔，原版 vLLM 基线没有对应的 DeepInfer 刷新事件。加载、预埋、请求入队及最后的空调度排空均在窗口外。

默认输出到 `results/prefill-日期-时间/`。

- Prefill 的 `summary.csv` 给出平均步时和单卡吞吐。提供对照文件时，最后一列为 DeepInfer 吞吐除以 vLLM 吞吐，超过 1 代表 DeepInfer 更快。相同档位使用最后一条有吞吐的对照记录，缺失项留空。需自行确认两次使用相同权重和硬件。
- `results.jsonl` 与 DeepInfer 对齐，主值取 DP rank 0 的 `prefill_tokens_per_s_per_gpu`，单位为新增 tokens/s/NPU，另存八个 rank 各自的速率。这里每个 DP 使用一张 NPU，无需再除以 8。
- `config.json` 保存包版本和引擎参数。各档目录下的 `rank0.json` 到 `rank7.json` 保存设备号、实际命中直方图、每步调度量及相对时间戳。

若首次调度起点或最终命中量偏离 126,976、发生抢占、出现非满步或单请求总调度量偏离 4,096，脚本会报错停止。已完成的点保留，失败的点不进入汇总。优先检查首个 rank 的报错、模型版本、可用 KV 空间和 SWA 设置。启动阶段若显存不足，可以把 `--max-model-len` 从默认 1,048,576 降至 135,168 再试，正式对比时所有档位保持同一设置。

## 对比边界

DeepInfer 在 [原生 benchmark](https://github.com/deepseek-ai/DeepInfer/blob/5393484/examples/benchmark.py#L337-L405) 中通过 `fork_seq` 继承前缀，使用相同后缀，前 64 条保留给后续 Decode。这里采用原生前缀缓存和不同后缀，调度包含缓存查询，且随机内容可能影响专家路由。

默认 `--profile colocated` 采用 [vLLM Ascend 的 950DT 单机混部配置](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L212-L261)（DP8/TP1/EP8、Engram CPU 卸载及 DP 共享、DSpark 5、关闭 SWA bounded replay）。该开关也会[关闭后段 Decoder 的裁剪](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/models/deepseek_v41/decoder_replay_layers.py#L153-L158)，而 DeepInfer 开启 140-token YoCo 裁剪和强制负载均衡。

排查 Prefill 性能或对标官方 5.2 节 950DT Prefill 配置 / 近期 `main` PR 时，可改用 `--profile prefill`（开启 `swa_bounded_replay=True`、`enforce_eager=True`、`enable_fused_mc2=3`、`multistream_engram_overlap=False`、`enable_cpu_binding=True`），或在 `nightly-main-a5` 上直接使用 `--profile prefill-max`（默认叠加 `--force-eplb` 与 `--sparse-indexer-topk-backend deep_select`，也支持 `--engram-storage hbm` 对比 HBM Engram）。完整原因分析与排查步骤见 [950DT 性能排查记录](TROUBLESHOOTING_950DT.md)。

## 本地测试

```bash
python -m unittest discover -s tests -p test_offline_prefill.py -v
```

这些测试使用模拟调度和延迟返回验证计数、窗口、命中校验和对照数据检查。实际 NPU 性能需要在上述镜像和硬件上测量。
