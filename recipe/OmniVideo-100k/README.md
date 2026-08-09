# OmniVideo-100K SFT 复刻流程

在 LlamaFactory-Simple 框架下，复刻 [OmniVideo-100K](https://github.com/MiG-NJU/OmniVideo-100K) 论文的 Qwen-Omni 全量微调（SFT）流程：用 10 万条音视频 QA 数据训练 Qwen2.5-Omni-7B / Qwen3-Omni-30B 的 Thinker，提升音视频理解能力。

本目录是**自包含**的：数据转换脚本、训练 yaml、启动脚本、数据集注册全部在此，不依赖 `recipe/` 下其他子目录。

---

## 目录内容

| 文件 | 作用 |
|------|------|
| `convert_omnivideo_to_openai.py` | 数据转换：HF 扁平 QA jsonl + ffmpeg 抽轨 → LLaMA-Factory OpenAI-messages 格式 |
| `dataset_info.json` | 数据集注册（`omnivideo_7b_sft` / `omnivideo_30b_sft` / `omnivideo_7b_sft_1000`，openai 格式） |
| `qwen_omnivideo_7b_sft.yaml` | Qwen2.5-Omni-7B 训练配置（ZeRO-3 + 冻结视觉塔） |
| `qwen_omnivideo_30b_sft.yaml` | Qwen3-Omni-30B 训练配置 |
| `qwen_omnivideo_7b_sft_1000.yaml` | **ZeRO-3 功能测试配置**（1000 条子集，验证 patch 后全链路） |
| `run_omnivideo_7b_trainer.sh` | 7B 一键启动脚本（训练 + 自动 merge） |
| `run_omnivideo_30b_trainer.sh` | 30B 一键启动脚本 |
| `run_omnivideo_7b_test_1000.sh` | **ZeRO-3 功能测试脚本**（1000 条，快速验证） |
| `README.md` | 本文档 |

> 另需仓库根的 `sitecustomize.py`（patch ZeRO-3 冲突，见下文「已知坑位」）。

---

## 前置条件

### 环境
- conda 环境 `envfactory`（LLaMA-Factory 训练用）：`torch 2.8.0 / transformers 4.57.6 / deepspeed 0.19.4 / flash_attn 2.8.3`
- `ffmpeg` / `ffprobe`（数据转换抽轨用，可借 `torch-base` 环境的：`/opt/conda/envs/torch-base/bin/ffmpeg`）
- 8 × GPU（训练用，实测 H20 95GB × 8）

### 模型（本地路径，避免联网下载）
- Qwen2.5-Omni-7B：`/apdcephfs_sgxy/share_305755691/weiyangguo/models/Qwen2.5-Omni-7B`
- Qwen3-Omni-30B-A3B-Instruct：`/apdcephfs_sgxy/share_305755691/weiyangguo/models/Qwen3-Omni-30B-A3B-Instruct`

> yaml 里 `model_name_or_path` 已填本地路径。若用 HF id（`Qwen/Qwen2.5-Omni-7B`）需联网，不推荐。

### 数据存储
选一个**有足够空间**（>100GB）的共享存储挂载点作为数据根目录 `<DATA_ROOT>`，例如：
```
<DATA_ROOT> = /apdcephfs_hldy/share_304318596/weiyangguo/Datasets/OmniVideo-100K
```
> ⚠️ 避免用已满的挂载点（曾因挂载点 100% 满，merge 写入时报 `SafetensorError: I/O error`）。

---

## 流程总览

```
① 下载数据(HF) → ② 解压视频 → ③ 数据转换(抽轨+组装) → ④ 训练 → ⑤ Merge
   train_*_formatted.jsonl    videos/        omnivideo_openai.jsonl    checkpoint-N/    merged/
   videos.tar.part_a*                        videos_sep/
```

---

## ① 下载数据

从 HuggingFace [MiG-NJU/OmniVideo-100K](https://huggingface.co/datasets/MiG-NJU/OmniVideo-100K) 下载到 `<DATA_ROOT>`（需 corporate proxy）：

```bash
export https_proxy=http://star-proxy.oa.com:3128 http_proxy=http://star-proxy.oa.com:3128
python -c "
from huggingface_hub import hf_hub_download
for f in ['train_oe_70k.jsonl', 'train_mcq_30k.jsonl', 'videos.tar.part_aa', 'videos.tar.part_ab', 'videos.tar.part_ac', 'videos.tar.part_ad', 'videos.tar.part_ae']:
    hf_hub_download('MiG-NJU/OmniVideo-100K', f, repo_type='dataset', local_dir='<DATA_ROOT>')
"
```

下载后 `<DATA_ROOT>` 应包含：
```
train_oe_70k.jsonl              # 7万条开放式 QA（扁平格式）
train_mcq_30k.jsonl             # 3万条选择题 QA（扁平格式）
videos.tar.part_aa ~ part_ae    # 视频分片压缩包（~49GB）
```

> ⚠️ **用未格式化版本**（`train_oe_70k.jsonl`，无 `_formatted` 后缀）。`_formatted` 版本已把选项拼进 question，无法走本流程的 MCQ 拼装逻辑。转换脚本 `convert_omnivideo_to_openai.py` 处理的是未格式化版本。

---

## ② 解压视频

```bash
cd <DATA_ROOT>
cat videos.tar.part_a* | tar -xf - -C .
# 解压后得到 videos/ 目录，含 5214 个 .mp4
ls videos/ | wc -l   # 应为 5214
```

> ceph-fuse 网络存储解压小文件较慢（~5214 个视频约需 1-1.5 小时），耐心等待。

---

## ③ 数据转换

把扁平 QA + 原始视频，转换成 LLaMA-Factory 能直接训练的 OpenAI-messages 格式（`<video><audio>` 占位 + 分离的 videos/audios 路径）。

```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple   # 须在仓库根
# ffmpeg 借 torch-base 环境的（envfactory 无 ffmpeg）
PATH=/opt/conda/envs/torch-base/bin:$PATH \
/opt/conda/envs/envfactory/bin/python recipe/OmniVideo-100k/convert_omnivideo_to_openai.py \
    --root_path <DATA_ROOT> \
    --dataset_name "" \
    --oe_file  <DATA_ROOT>/train_oe_70k.jsonl \
    --mcq_file <DATA_ROOT>/train_mcq_30k.jsonl \
    --output   <DATA_ROOT>/omnivideo_openai.jsonl \
    --max_workers 16
```

**参数说明：**
- `--root_path`：数据根目录（含 `videos/`），转换产物 `videos_sep/` 也在此
- `--dataset_name ""`：空字符串，因为视频直接在 `<root>/videos/`（HF 发布的布局）。若视频在 `<root>/<子目录>/videos/`，则填子目录名
- `--oe_file` / `--mcq_file`：本地已下载的扁平 QA jsonl（不传则从 HF 下载）
- `--max_workers`：ffmpeg 并行抽轨数（默认 16）

**转换做了什么：**
1. 对每个视频用 ffmpeg 分离出 video-only（`.mp4`）和 audio-only（`.aac`/`.opus`，保留原 codec）流，带损坏检测 + 断点续抽（`temp_av_mapping.json`）
2. 把扁平 QA 组装成 OpenAI messages：user 轮 `<video><audio>` + 问题，assistant 轮答案
3. MCQ 题自动拼 `A./B./C./D.` 选项 + 8 种提示词轮换；`event_sequence_ordering` 任务支持 textual/indexed 双问法 + 字母→序号转换
4. 输出 `omnivideo_openai.jsonl`（约 10 万条，80MB）

**产物路径是相对 `--root_path` 的**（如 `videos_sep/xxx.mp4`），训练时配合 yaml 的 `media_dir=<DATA_ROOT>` 用 `os.path.join` 解析成绝对路径。

> 抽轨 5214 个视频约需 10-30 分钟（取决于存储速度），转换脚本支持断点续跑（中断后重跑会跳过已抽轨的视频）。

---

## ④ 训练

```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple   # 须在仓库根
conda activate envfactory
bash recipe/OmniVideo-100k/run_omnivideo_7b_trainer.sh     # 7B
# 或
bash recipe/OmniVideo-100k/run_omnivideo_30b_trainer.sh    # 30B
```

> ⚠️ **必须从仓库根目录运行**（脚本用 `$(pwd)` 拼 PYTHONPATH、用 `./src/...` 和 `scripts/...` 等仓库根相对路径）。

**脚本自动完成：**
1. **数据前置检查**：`omnivideo_openai.jsonl` 不存在则报错退出（含转换命令提示）
2. **断点续训**：`OUTPUT_DIR` 下有 `checkpoint-*` 则自动 `resume_from_checkpoint=true`
3. **分布式训练**：`torch.distributed.run` 8 卡 + DeepSpeed ZeRO-3 + bf16
4. **自动 merge**：训练成功产出 checkpoint 后，把 Thinker checkpoint 装回完整 Omni 模型

**训练配置（7B）：**

| 项 | 值 | 说明 |
|----|-----|------|
| 模型 | Qwen2.5-Omni-7B | 本地路径 |
| 数据 | omnivideo_7b_sft（99983 条） | 全量 |
| template | qwen2_omni | |
| DeepSpeed | **ZeRO-3** | 显存最省，需 sitecustomize patch |
| freeze | 视觉塔 + projector 冻结 | 只训 Thinker/LLM（85% 参数可训练） |
| cutoff_len | 32768 | 长视频序列 |
| video_max_pixels / fps / maxlen | 200704 / 1.0 / 180 | 抽帧参数 |
| use_audio_in_video | true | 音视频交织 |
| lr / epochs | 1e-5 / 1.0 | 沿用 OmniVideo 原配置 |
| batch | 1 × grad_accum 4 × 8 GPU = 32 | |
| save_steps / save_total_limit | 500 / 3 | 留最近 3 个 checkpoint |

**30B 差异：** Qwen3-Omni-30B-A3B-Instruct、template=qwen3_omni_nothink、cutoff_len=65536、lr=5e-6、video_max_pixels=65536、video_maxlen=150、save_steps=250。

**输出目录：**
- 7B：`/apdcephfs_sgxy/share_305755691/weiyangguo/AgentOmni/Qwen2.5-Omni-7B-OmniVideo-SFT`
- 30B：`/apdcephfs_sgxy/share_305755691/weiyangguo/AgentOmni/Qwen3-Omni-30B-OmniVideo-SFT`

> 改 `OUTPUT_DIR` 请编辑启动脚本第 25 行（30B 同理）。

### 训练监控

```bash
# 看 loss（过滤 torchaudio warning 噪声）
grep -aE "'loss'" training.log | tail
# 看 GPU
nvidia-smi
```

> ⚠️ **tokenize 阶段进度条会长时间停在 0%**（`tokenizer on dataset (num_proc=64): 0%`）——这是 `tqdm` + 多进程不实时刷新，**不是卡死**。判断是否真在跑看总 CPU（应 >1000% = 8 rank × 100% + worker），不要看进度条。

### ZeRO-3 功能测试（1000 条，快速验证）

跑全量前建议先用 1000 条子集验证 ZeRO-3 + `sitecustomize.py` patch 全链路（模型加载 → 训练 → checkpoint → merge）是否正常：

```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple
conda activate envfactory
bash recipe/OmniVideo-100k/run_omnivideo_7b_test_1000.sh
```

测试脚本用 1000 条数据（`omnivideo_openai_1000.jsonl`，从全量切前 1000 行），32 步/epoch，`save_steps=10` 确保存 checkpoint 测 merge。验证 4 点：
1. **ZeRO-3 模型加载**不报 `cuda:X and cpu` device 冲突（patch 生效）
2. **训练出 loss**（参考冒烟测试：4 步 loss 1.90→1.10）
3. **存 checkpoint**（`checkpoint-N/` 含 safetensors）
4. **merge 产出完整模型**（`merged/` 含 5 个 safetensors）

预计耗时 ~10 分钟（模型加载 2 分钟 + 训练 ~5 分钟 + merge ~3 分钟）。验证通过后用 `run_omnivideo_7b_trainer.sh` 跑全量。

> 若 1000 条数据文件不存在，脚本会提示生成方法：`head -1000 <全量jsonl> > omnivideo_openai_1000.jsonl`。

---

## ⑤ Merge（训练后自动执行）

训练只保存 Thinker 子模块的权重，merge 把它装回完整 Omni 模型（补上未训练的 talker/code2wav 语音生成模块），得到可直接部署的模型。

脚本训练后自动跑：
```bash
python scripts/qwen_omni_merge.py save_full \
    --model_path=<原始完整模型路径> \
    --thinker_path=<OUTPUT_DIR>/checkpoint-N \   # ⚠️ 指向 checkpoint-N 子目录，不是 OUTPUT_DIR 根
    --save_path=<OUTPUT_DIR>/merged
```

**手动 merge**（若训练后进程卡在退出清理没自动 merge）：
```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple
LAST_CKPT=$(ls -d <OUTPUT_DIR>/checkpoint-* | sort -V | tail -1)
python scripts/qwen_omni_merge.py save_full \
    --model_path /apdcephfs_sgxy/share_305755691/weiyangguo/models/Qwen2.5-Omni-7B \
    --thinker_path ${LAST_CKPT} \
    --save_path <OUTPUT_DIR>/merged
```

merge 产物 `${OUTPUT_DIR}/merged/` 是完整 5-shard safetensors 模型，可直接用 vLLM serve 或 transformers 推理。

> merge 要加载完整模型 + 保存 ~15GB，ceph-fuse 写盘慢约需 15-20 分钟。

---

## 已知坑位（踩坑记录）

### 1. ZeRO-3「cuda:X and cpu」设备冲突 ⭐
**现象：** DeepSpeed ZeRO-3 初始化时报 `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:X and cpu!`，卡在 `kaiser_sinc_filter1d`。

**根因：** DeepSpeed 0.17+ 的 ZeRO-3 用 **eager partition**（hook `nn.Module.__init__`，构造时就把参数/buffer 移到 GPU）。Qwen-Omni 的 `token2wav`（BigVGAN）在 `__init__` 里调 `kaiser_sinc_filter1d()` 计算固定 sinc 滤波器，中间 tensor 被 eager partition 拆到 CPU/GPU → 冲突。OmniVideo 原仓库用的旧 deepspeed 是 lazy partition，不触发。

**修复：** 仓库根 `sitecustomize.py` monkeypatch `kaiser_sinc_filter1d`，用 `with torch.device("cpu")` 强制滤波器全程 CPU 计算（它是固定常量，不参与训练，放 CPU 正确）。启动脚本 `PYTHONPATH` 已含仓库根，确保 `sitecustomize.py` 自动加载。**不要降 deepspeed 版本**（0.16 对 torch 2.8 支持差）。

### 2. 数据预处理死锁
**现象：** `Converting format` 或 `tokenizer on dataset` 卡住不动。

**根因：** `overwrite_cache: true` + `preprocessing_num_workers: 64` + 分布式 8 rank，每个 rank 触发 64 worker 多进程 map，管道在分布式下死锁。

**修复：** yaml 里 `overwrite_cache: false`（复用首次生成的 arrow cache，不让 8 rank 重复预处理）。`preprocessing_num_workers: 64` 保留（全量数据能切 64 分片，多进程提速；冒烟测试小数据会自动降回单进程）。

### 3. ZeRO-2 OOM
**现象：** ZeRO-2 训练第 2 步 `CUDA out of memory`（长视频激活值大，ZeRO-2 不分片参数显存吃紧）。

**修复：** 用 ZeRO-3（参数分片，显存最省）+ 上述 sitecustomize patch。若仍 OOM 可降 `cutoff_len`（32768→16384），但会截断长视频。

### 4. merge 的 thinker_path
**坑：** `--thinker_path` 必须指向 `checkpoint-N/` 子目录（权重在此），不是 `OUTPUT_DIR` 根目录。否则报 `no file named model.safetensors`。启动脚本已用 `LAST_CKPT` 自动处理。

### 5. merge 的 preprocessor_config.json 空文件
**坑：** 若 merge 中途被中断，可能在 `checkpoint-N/preprocessor_config.json` 留下 0 字节空文件，下次 merge 报 `not a valid JSON file`。修复：从原始模型目录 `cp` 一份 `preprocessor_config.json` 覆盖。

### 6. 训练后进程退出卡顿
**现象：** 训练完成、checkpoint 保存后，进程不退出（卡在 NCCL/DeepSpeed 清理的 `futex_wait`），导致脚本里的 merge 不自动执行。

**修复：** 手动杀进程（`cd /apdcephfs/private_weiyangguo/helphub && bash gpu_hold.sh stop` 或 `kill -9`），再手动跑 merge（见 ⑤）。

---

## 验证清单

复刻完成后，确认：
- [ ] `<DATA_ROOT>/videos/` 有 5214 个 mp4
- [ ] `<DATA_ROOT>/videos_sep/` 有 5214 对 mp4 + aac
- [ ] `<DATA_ROOT>/omnivideo_openai.jsonl` 有 99983 行
- [ ] 训练 loss 从 ~1.9 下降（4 步冒烟测试参考：1.90 → 1.10）
- [ ] `${OUTPUT_DIR}/checkpoint-N/` 含 4 个 safetensors + config
- [ ] `${OUTPUT_DIR}/merged/` 含 5 个 safetensors（完整模型）

---

## 参考

- 论文：[OmniVideo-100K: A Dataset for Audio-Visual Reasoning through Structured Scripts and Evidence Chains](https://arxiv.org/abs/2606.14702)
- 原仓库：https://github.com/MiG-NJU/OmniVideo-100K
- 数据集：https://huggingface.co/datasets/MiG-NJU/OmniVideo-100K
- 本流程基于 LlamaFactory-Simple 框架（见仓库根 `CLAUDE.md` / `docs/recipe-convention.md`）
