# 950DT 单机离线对比执行任务

请在已有的单机八卡 950DT 环境实际完成两组测试并返回数据。使用相同的 DeepSeek-V4.1-Flash 权重、DP8/TP1/EP8、CP1、131072 输入、126976 热前缀、4096 新增。沿用已跑通的 DeepInfer 环境和原版 vLLM Ascend v0.34.0rc1-a5 容器，不加 RFC 补丁。记录机器型号、卡数、权重版本、两侧提交或镜像摘要、内存配置以及实际命令。

仅在八卡空闲时串行运行。不要清理其他任务、覆盖历史结果或改动共享环境。每档保留独立日志和退出码。已成功且配置一致的点可复用，按缺口补跑。先跑小档确认真实命中及稳态统计，再扫其他档位。若失败，保留最早的异常、显存和现场参数。无法完成的点明确标记，不要插值。

## DeepInfer 环境

在源码目录沿用现场模型路径和已验证的必要兼容补丁。先核对原有 Prefill JSONL，缺 32768 时可以仅补这一档。以下命令演示全扫，每次使用新标签。

```bash
tag=$(date +%Y%m%d-%H%M%S)
export DEEPINFER_ACCELERATOR=ascend
export DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32
export DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=0
export DEEPINFER_USE_NEXTN_DECODE=5
bash examples/sweep/run_sweep.sh prefill "prefill-$tag" 131072 \
  --sweep_values 2048 4096 8192 16384 32768 \
  --ep 8 --cp 1 --non_cached_tokens 4096 --decode_num_requests 64

bash examples/sweep/run_sweep.sh decode "decode-$tag" 131072 3 0.75 \
  --sweep_values 8 16 32 64 128 256 \
  --ep 8 --cp 1 --yoco_clip 0 --prefill_batch_size 32768
```

这是单机 EP8 适配，沿用 Prefill 的冗余专家下限 32。记录实际生效数量。官方 Decode 曲线是 EP64，不能替代本机测试。不要把 Prefill 文件附带的 64 路 Decode 当作独立扫描。Decode 核验 `nextn=3`、`mtp_varlen=false`、`profile=false`。如 32768 预算确实不可用，单独建立双方同预算 16384 的 Decode 对照，保留原先失败信息。

## vLLM Ascend 容器

使用同提交的 `offline_prefill/bench.py`。在脚本所在目录运行。默认模型路径为 `/home/models/DeepSeek-V4.1-Flash`，不一致时追加 `--model`。先核对可见卡、空闲 HBM、主机内存及 /dev/shm。无需另启 HTTP 或 torchrun。

```bash
python bench.py --dry-run
python bench.py --mode decode --dry-run

python -u bench.py --mnbt 4096
python -u bench.py --mode decode --decode-batches 8

python -u bench.py --mnbt 2048 8192 16384 32768
python -u bench.py --mode decode --decode-batches 16 32 64 128 256
```

首档先检查 8 个 rank 的日志。应看到 `Priming 126977`、`Prime completed`、`starts at 126976`、`local_hit=126976`、`external_hit=0` 和 `prefix_replay_tokens=0`。若起点为 126848，保留完整诊断行。先看 `local_hit` 是否已经偏小，再看调度器是否回退。此时每条请求还需计算 4224 个 token，不能作为 4096 的结果。

若设备返回 507015，记录最后完成的阶段、最早报错的 rank、设备日志中的首个失败算子、stream ID、task ID 和前后文。核对镜像摘要、CANN、驱动及固件。v0.34.0rc1 的 [950DT 教程](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L150-L154) 使用 [HDK 25.6.RC3.1](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/mkdocs.yml#L185-L190)。同一镜像可以加载不同的宿主机驱动。比较两台机器时，先确认双方实际执行了相同的阶段。

遇到失败时，单独跑剩余点。不要关闭脚本的 cache、抢占和调度校验。若两边无法同时支持 nextn=3，另建双方 nextn=0 的对照，DeepInfer 将 decode 命令中的 `3 0.75` 改为 `0 0`，vLLM 加 `--nextn 0 --draft-acceptance 0`。不同配置分表。

## 汇总与交付

可在任一有 Python 3.10+ 的环境执行。将下列示意路径替换成实际文件，支持多文件，不需手工拼接。补测的文件放最后。不同 MNBT、nextn 的 Decode 组分别传入相应选项。

```bash
python bench.py --vllm-results v-p1.jsonl v-p2.jsonl \
  --deepinfer-results di-p1.jsonl di-p2.jsonl --out report-prefill
python bench.py --mode decode --vllm-results v-d1.jsonl v-d2.jsonl \
  --deepinfer-results di-d.jsonl --out report-decode
```

请返回两张完整对比表、原始 JSONL 和日志路径、失败点与原因。Prefill 报每档两边有效间隔数、步时、单卡新增吞吐、比值。DeepInfer 剔除统计刷新后可能只有 9 个间隔，保留实际分子和秒数。Decode 报每档两边 SPS、步时、按相同假设折算的单用户与单卡吞吐、SPS 比值，并单列 vLLM 实际输出吞吐。75% 只是折算假设，不要写成实测接受率。若要判断差距是否稳定，优先复测差异异常的档位。
