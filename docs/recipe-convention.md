# LlamaFactory-Simple 训练组织规范

> 本文档描述本仓库（`LlamaFactory-Simple`）内部的训练组织方式：目录布局、训练配置（YAML）、
> 数据配置（`dataset_info.json`）、启动脚本（`.sh`）的统一规范与约束。
>
> **适用对象**：所有在本仓库新增训练任务 / 数据集 / 启动脚本的开发者与智能体（Agent）。
> 新增内容必须遵循本文档约定的目录结构与命名方式，除非有明确理由并在 PR / 提交说明中注明。
>
> 本文档不覆盖 LLaMA-Factory 上游功能本身（完整参数说明见 `docs/zh/` 官方文档镜像），
> 只规定"本仓库如何组织训练资产"这一层规范。

---

## 1. 总体目录结构

所有与"训练任务"相关的资产必须放在 `recipe/` 下，**按任务自包含子目录管理**——每个任务一个目录，内含该任务的 yaml + 启动脚本 + dataset_info.json + README，互不干扰。**不要**把训练配置、数据集注册散落在仓库根目录或 `examples/`（`examples/` 是 LLaMA-Factory 官方示例，仅供参考）。

```
LlamaFactory-Simple/
├── recipe/                           # 【本项目训练资产的唯一入口】
│   ├── Demo-Test/                    # 示例/测试（验证框架用，小型 demo 数据）
│   │   ├── README.md
│   │   ├── yaml/                     # demo 训练配置（qwen_<格式>_<模态>_sft_demo.yaml）
│   │   ├── test_qwen_*_demo.sh       # demo 一键测试脚本（放本目录根）
│   │   └── dataset_info/<format>/dataset_info.json   # demo 数据集注册
│   ├── OmniVideo-100k/               # 正式任务：OmniVideo 音视频 SFT（含数据转换脚本）
│   │   ├── README.md
│   │   ├── qwen_omnivideo_{7b,30b}_sft.yaml
│   │   ├── run_omnivideo_{7b,30b}_trainer.sh
│   │   ├── convert_omnivideo_to_openai.py
│   │   └── dataset_info.json
│   ├── ARPO-SFT/                     # 正式任务：ARPO Agentic SFT（纯文本 ShareGPT）
│   ├── ReTool-SFT/                   # 正式任务：ReTool 工具调用 SFT（openai 格式）
│   └── PyVision-SFT/                 # 正式任务：PyVision 图像 SFT（sharegpt + images）
│
├── data/                              # demo 数据文件本体（小型示例，被 Demo-Test 引用）
├── sitecustomize.py                   # 全局 monkeypatch（如 ZeRO-3 kaiser_sinc_filter 冲突）
├── examples/deepspeed/                # DeepSpeed 配置模板（ds_z0/z2/z3_*.json），直接引用
├── scripts/                           # 通用工具脚本（train_data_show、qwen_omni_merge 等）
├── src/llamafactory/                  # 框架源码，除非改 bug / 加新能力，不在此新增
└── docs/                              # 文档；本文件即位于此
```

**核心原则**：
1. **任务自包含**：每个任务目录内含 yaml + 启动脚本 + `dataset_info.json` + `README.md`，三者通过相对路径互相引用（`dataset_dir: recipe/<任务名>`、`TRAIN_ARGS="recipe/<任务名>/<yaml>"`）。不再按类型（yaml/dataset_info/sh）分层散放。
2. **从仓库根运行**：所有启动脚本用 `$(pwd)` / `./src/...` / `scripts/...` 等仓库根相对路径，**必须从仓库根 `bash recipe/<任务名>/<脚本>.sh` 运行**。脚本 `PYTHONPATH` 须含仓库根（`$(pwd):$(pwd)/src`），确保 `sitecustomize.py` 自动加载。
3. **大体量 / 非 demo 数据不要放进仓库**（`data/` 只放小型 demo 数据），应放在共享存储（如 `/apdcephfs_hldy/share_.../Datasets/...`），在 `dataset_info.json` 里用绝对路径引用。
4. **Demo-Test 的 dataset_info** 按 formatting 分子目录（`Demo-Test/dataset_info/{alpaca,openai,sharegpt}/`），`file_name` 用相对路径 `../../../../data/<file>.json`（向上四级回仓库根）。**正式任务**的 `dataset_info.json` 直接放任务目录根，`file_name` 用绝对路径。
5. 新增任务：在 `recipe/` 下新建 `<任务名>/` 子目录（命名风格 `XX-SFT` 或 `XX-100k`），按上述自包含结构组织。

---

## 2. 训练配置规范（`recipe/<任务名>/*.yaml`）

### 2.1 命名规范

**Demo 配置文件**（数据指向 `data/` 下的本地示例数据）：`qwen_{数据格式}_{模态类型}_demo.yaml`
**正式训练配置文件**：`qwen_{任务名}.yaml`（数据指向共享存储的大规模数据集）

| 文件名 | 含义 |
|---|---|
| `qwen_alpaca_text_sft_demo.yaml` | Qwen + alpaca 格式 + 文本 |
| `qwen_openai_text_sft_demo.yaml` | Qwen + openai 格式 + 文本（含 tool_calls） |
| `qwen_sharegpt_text_sft_demo.yaml` | Qwen + sharegpt 格式 + 文本 |
| `qwen_sharegpt_image_sft_demo.yaml` | Qwen + sharegpt 格式 + 图像（qwen2_vl） |
| `qwen_arpo_sft.yaml` | 正式训练任务：ARPO-SFT（sharegpt + 文本） |
| `qwen_arpo_sft.yaml` | Qwen 系列模型 + ARPO-SFT 具体任务（任务名而非纯格式名） |

新增任务时优先复制一份最接近的已有 yaml（同 stage / 同数据格式）再改，而不是从零手写，
以保证字段顺序和分段风格一致。

### 2.2 强制的五段式结构与顺序

所有 yaml 必须按以下**固定分段顺序**书写，用 `### <段名>` 作为分段注释，段内字段顺序保持
与现有文件一致，方便 diff 和后续智能体解析：

```yaml
### model
model_name_or_path: <绝对路径或 HF repo id>
trust_remote_code: true

### method
stage: sft                          # sft / pt / rm / ppo / dpo / kto ...
do_train: true

# --- 微调模式: full / lora（切换这里即可，lora 相关参数在 full 模式下自动忽略） ---
finetuning_type: full

# deepspeed: 推荐 full 用 z3，lora 用 z2 或注释掉
deepspeed: examples/deepspeed/ds_z3_config.json

# LoRA 参数（仅 finetuning_type=lora 时生效，full 模式下保留但会被忽略，无需删除/注释）
lora_rank: 8
lora_alpha: 16
lora_dropout: 0.0
lora_target: all

# QLoRA 量化参数（LoRA + 显存不足时取消注释）
# quantization_bit: 4
# quantization_method: bnb

### dataset
dataset_dir: recipe/<任务名>   # 指向任务自包含目录（含 dataset_info.json）
dataset: <dataset_info.json 中注册的 key>
template: qwen                                   # 与模型系列匹配的对话模板
cutoff_len: 2048                                 # Agentic/长轨迹数据需要显著调大（如 15000）
preprocessing_num_workers: 16
overwrite_cache: true
mask_history: false               # 只训练最后一轮，history 回答不参与 loss（默认 false）

### output
output_dir: <绝对路径，见 2.3 节>
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-5
num_train_epochs: 3
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
```

### 2.3 ⚠️ `output_dir` 必须以启动脚本的 `OUTPUT_DIR` 为唯一事实来源

**这是本仓库最容易踩的坑，务必遵守：**

- **`.sh` 脚本里的 `OUTPUT_DIR` 变量不会自动传给训练进程**，它默认只用于 `mkdir -p`
  预创建目录；真正决定训练产物保存位置的是 yaml 里的 `output_dir` 字段。如果两处路径
  手动维护，很容易出现"脚本建了一个目录、训练却写到另一个（yaml 里写死的相对/绝对）
  目录"的错位。
- **本仓库已在 各任务的 `recipe/<任务名>/run_*_trainer.sh` 中通过 CLI 覆盖参数解决此问题，务必照此实现**：
  在训练命令末尾追加 `output_dir=${OUTPUT_DIR}`（OmegaConf `key=value` 形式），
  LLaMA-Factory 的 `hparams/parser.py::read_args()` 会用
  `OmegaConf.merge(dict_config, override_config)` 将其合并进 yaml 配置，且
  **命令行值优先级高于 yaml 里的同名字段**，因此 yaml 的 `output_dir` 会被自动覆盖，
  无需手动同步两处：
  ```bash
  python -m torch.distributed.run ... \
           ${TRAIN_SCRIPT} \
           ${TRAIN_ARGS} \
           output_dir=${OUTPUT_DIR} 2>&1 | tee training.log
  ```
- **规范要求**：
  1. 所有新增/修改的 `.sh` 启动脚本，训练命令末尾**必须**追加 `output_dir=${OUTPUT_DIR}`
     这一 CLI 覆盖，让 `OUTPUT_DIR` 变量成为唯一事实来源；
  2. yaml 里的 `output_dir` 字段仍应填写一个合理的绝对路径（作为"直接用
     `llamafactory-cli train xxx.yaml` 手动跑、不经过 `.sh` 脚本"时的默认值），
     但**不需要**再手动保证它与 `.sh` 里的 `OUTPUT_DIR` 完全一致——CLI 覆盖会保证
     实际生效的路径始终以 `OUTPUT_DIR` 为准；
  3. demo/快速实验（跑 `data/` 下的示例数据）允许用相对路径 `checkpoints/<name>`，
     产物落在仓库本地 `checkpoints/` 下即可，不需要额外清理共享存储。

### 2.4 微调模式统一开关

不要为 full / lora / qlora 各写一份 yaml。统一用同一份 yaml，通过修改以下三个字段切换：

```yaml
# full-tuning（7B+ 模型推荐）
finetuning_type: full
deepspeed: examples/deepspeed/ds_z3_config.json

# LoRA 微调（快速实验，小显存）
finetuning_type: lora
# deepspeed 可注释掉或换成 ds_z2_config.json

# QLoRA 4bit 量化（极低显存）
finetuning_type: lora
quantization_bit: 4
quantization_method: bnb
```

DeepSpeed 配置直接引用 `examples/deepspeed/ds_z{0,2,3}_config.json` 现成模板，
**不要**复制一份到 `recipe/` 下再改，除非确实需要自定义 zero 配置（此时新文件放
`recipe/deepspeed/` 并在文档/注释中说明改动点）。

---

## 3. 数据配置规范（`recipe/<任务名>/dataset_info.json`）

### 3.1 三种标准数据格式

本仓库支持三种数据格式（`dataset_info.json` 内可注册多个数据集）：

| formatting | 目录 | 原始字段结构 | 典型场景 |
|---|---|---|---|
| `alpaca` | `recipe/Demo-Test/dataset_info/alpaca/（demo）或 recipe/<任务名>/（正式）` | `instruction` / `input` / `output`（+可选 `history`/`system`） | 单轮指令微调、多轮 history |
| `sharegpt` | `recipe/Demo-Test/dataset_info/sharegpt/（demo）或 recipe/<任务名>/（正式）` | `conversations`（`from`/`value` 列表）+ 可选 `system` | 多轮对话、Agentic 轨迹（RLHF 常用） |
| `openai` | `recipe/Demo-Test/dataset_info/openai/（demo）或 recipe/<任务名>/（正式）` | `messages`（`role`/`content` 列表，含 `tool`） | 对话 + tool_calls |

### 3.2 ShareGPT 格式详细说明（Agentic/RLHF 数据首选）

数据文件（`.json`/`.jsonl`）每条样本结构：

```json
{
  "system": "（可选）系统提示词",
  "conversations": [
    {"from": "human", "value": "用户输入"},
    {"from": "gpt",   "value": "模型回复"},
    {"from": "human", "value": "用户继续提问"},
    {"from": "gpt",   "value": "模型继续回复"}
  ]
}
```

对应 `dataset_info.json` 注册模板：

```json
{
  "<dataset_key>": {
    "file_name": "<相对或绝对路径>",
    "formatting": "sharegpt",
    "columns": { "messages": "conversations", "system": "system" },
    "tags": {
      "role_tag": "from", "content_tag": "value",
      "user_tag": "human", "assistant_tag": "gpt"
    }
  }
}
```

### 3.3 `file_name` 路径规则

- **仓库内小型 demo 数据**：使用相对路径，相对于 `dataset_info.json` 所在目录，统一三级向上
  再指向 `data/`，即 `"../../../data/<file>.json"`（因为 `dataset_info.json` 位于
  `recipe/<任务名>/`，向上三级回到仓库根目录）。
- **大规模 / 生产数据集**：直接写**绝对路径**，指向共享存储（如
  `/apdcephfs_hldy/share_304318596/weiyangguo/Datasets/<name>/xxx.jsonl`），
  **不要**把大文件拷进仓库的 `data/` 目录。
- 支持 `.json` / `.jsonl`，LLaMA-Factory 会自动识别。

### 3.4 新增数据集的标准流程

1. 确定数据格式（alpaca / sharegpt / openai），若是全新格式需先扩展 `mm_plugin` /
   模板支持（涉及源码改动，超出本文档范围，需单独评审）。
2. 数据文件本体：demo 数据放 `data/`；生产数据放共享存储，路径记录清楚。
3. 在对应 `recipe/<任务名>/dataset_info.json` 里新增一个 key（**不要**
   新建整个 json 文件，同格式的数据集共享同一个注册文件）。
4. 复制一份同格式最相近的 yaml，改 `dataset` 字段指向新 key，其余字段按 §2 规范调整。
5. 用 `scripts/train_data_show.py`（见 §5）验证数据被正确解析、loss mask 符合预期后，
   再启动正式训练。

---

## 4. 启动脚本规范（`recipe/<任务名>/*.sh`）

### 4.1 强制的分段结构

```bash
#!/bin/bash

#================== Basic Configuration ==================#
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7      # 唯一需要按机器修改的行
export NUM_GPU=$(expr length "$CUDA_VISIBLE_DEVICES" / 2 + 1)

# Ensure Python can find src/ and the repo-root sitecustomize.py
export PYTHONPATH=$(pwd):$(pwd)/src:$PYTHONPATH

# Disable Weights & Biases（本仓库统一禁用 wandb/swanlab，如需启用需在此显式覆盖并说明理由）
export WANDB_DISABLED=true
export SWANLAB_MODE="disabled"

#================== Training Parameter Configuration ==================#
NNODES=1
NODE_RANK=0
PROC_PER_NODE=${NUM_GPU}
MASTER_ADDR="127.0.0.1"
MASTER_PORT=29501            # 多任务同机并跑时必须改成不同端口，避免冲突

# Output directory（唯一事实来源，训练命令会通过 CLI 覆盖强制生效，见 §2.3/§4.3）
OUTPUT_DIR="<绝对路径>"
mkdir -p ${OUTPUT_DIR}

TRAIN_SCRIPT="./src/llamafactory/launcher.py"
TRAIN_ARGS="recipe/<任务名>/<对应yaml文件>"

python -m torch.distributed.run --nnodes ${NNODES} \
         --node_rank ${NODE_RANK} \
         --nproc_per_node ${PROC_PER_NODE} \
         --master_addr ${MASTER_ADDR} \
         --master_port ${MASTER_PORT} \
         ${TRAIN_SCRIPT} \
         ${TRAIN_ARGS} \
         output_dir=${OUTPUT_DIR} 2>&1 | tee training.log
```

### 4.2 命名与复用

- 通用模板：各任务的 `recipe/<任务名>/run_*_trainer.sh`，改 `TRAIN_ARGS` 指向不同 yaml 即可跑不同任务，
  **优先复用它**，不要每个任务都新建一份几乎相同的脚本。
- 若某任务需要长期保留、区分参数（如 `run_alpaca_sft_demo.sh` 这种示例/演示脚本），
  命名格式：`run_<任务名>.sh` 或 `<任务名>_trainer.sh`，并在脚本头部注释一行说明用途。
- 用 `python -m torch.distributed.run` 而不是直接用 `torchrun` 命令，避免部分环境下
  `torchrun: command not found` 的问题。

### 4.3 强制要求：训练命令末尾必须追加 `output_dir=${OUTPUT_DIR}`

各任务的 `recipe/<任务名>/run_*_trainer.sh` 已实现此写法，**所有新建/复制的启动脚本必须保留这一行**，
不得删除或还原成"只用 `OUTPUT_DIR` 变量 `mkdir -p`、不传给训练进程"的旧写法：

```bash
${TRAIN_ARGS} output_dir=${OUTPUT_DIR} 2>&1 | tee training.log
```

原理：LLaMA-Factory 的 `hparams/parser.py::read_args()` 检测到第一个参数是 `.yaml`
文件时，会用 `OmegaConf.from_cli(sys.argv[2:])` 解析后续所有 `key=value`，再通过
`OmegaConf.merge(dict_config, override_config)` 合并进 yaml 配置，且**命令行值
优先级高于 yaml 字段**。因此只要保留这一行，`OUTPUT_DIR` 变量就是唯一事实来源，
yaml 里 `output_dir` 写什么都会被覆盖，无需再手动同步两处。

同理，其他任何需要"脚本变量驱动、覆盖 yaml 默认值"的场景（如临时改
`per_device_train_batch_size`、`learning_rate` 做快速实验），都可以用同样的
`key=value` 追加方式，不需要为此新建一份 yaml。

### 4.4 断点续训（Resume）：复用 HF Trainer 原生的 `resume_from_checkpoint=True`

各任务的 `recipe/<任务名>/run_*_trainer.sh` 已实现自动续训，只用一行 shell 判断 + 原生框架能力，不重复实现
checkpoint 查找逻辑：

```bash
RESUME_ARGS=""
ls -d ${OUTPUT_DIR}/checkpoint-* >/dev/null 2>&1 && RESUME_ARGS="resume_from_checkpoint=true"
```

原理：`transformers.Trainer.train(resume_from_checkpoint=...)` 原生支持传布尔值
`True`——此时会自动调用 `get_last_checkpoint(output_dir)` 找最新 checkpoint 续训；
若传 `True` 但目录下没有任何 checkpoint 会直接报错，因此 shell 先用
`ls -d ${OUTPUT_DIR}/checkpoint-*` 判断有没有 checkpoint，有才传
`resume_from_checkpoint=true`（CLI 覆盖，OmegaConf 会解析成布尔值），没有则不传，
自然走全新训练。**该机制与 yaml 里 `overwrite_output_dir` 的取值无关**。

新建/复制启动脚本时，保留这两行 + 训练命令末尾的 `${RESUME_ARGS}` 即可。

### 4.5 GPU 占位收尾（可选约定）

部分脚本在训练结束后会 `cd` 到 `helphub` 目录跑 `gpu_hold.sh` 占位防止 GPU 被抢占，
这是团队约定的收尾动作，非必须；若新增脚本需要此行为，直接照抄现有脚本的最后两行即可，
不要新造其他占位方式。

---

## 5. 数据校验工具（`scripts/train_data_show.py`）

任何新数据集 / 新 yaml 在正式训练前，**必须**先用此工具验证数据被正确解析（token 化、
对话模板拼接、loss mask 是否符合预期），再启动训练：

```bash
export PYTHONPATH=$(pwd):$(pwd)/src:$PYTHONPATH

python scripts/train_data_show.py \
    --dataset_dir recipe/Demo-Test/dataset_info/<formatting> \
    --dataset <dataset_key> \
    --model <model_name_or_path> \
    --template <template_name>

# 查看 mask_history 效果
python scripts/train_data_show.py ... --mask_history

# 只查看数据处理流水线的特定阶段
python scripts/train_data_show.py ... --stages 4,5
```

输出展示每条样本的 `input_ids`、`labels`（`-100` = 不参与 loss，其他值 = 参与 loss）、
逐轮 `[src]`/`[tgt]` 文本，用于人工确认多轮对话的 loss mask、system prompt 拼接是否正确。

---

## 6. 新增训练任务 Checklist

新增一个训练任务时，按顺序完成以下步骤，缺一不可：

- [ ] 确定数据格式（alpaca / sharegpt / openai），数据文件放好（demo 进 `data/`，
      生产数据在共享存储，记录绝对路径）
- [ ] 在 `recipe/<任务名>/dataset_info.json` 新增一个 key
- [ ] 复制最相近的 yaml 到 `recipe/<任务名>/<模型>_<任务名>.yaml`，按 §2 五段式规范修改字段
- [ ] `output_dir` 使用绝对路径
- [ ] 复制/复用 `.sh` 启动脚本，确认训练命令末尾保留 `output_dir=${OUTPUT_DIR}` 覆盖（§4.3）
      与 `${RESUME_ARGS}` 断点续训覆盖（§4.4）
- [ ] 用 `scripts/train_data_show.py` 验证数据解析正确
- [ ] 确认 `MASTER_PORT` 与其他正在跑的任务不冲突（多任务同机场景）
- [ ] 训练日志通过 `tee training.log` 落盘，不要静默丢弃输出

---

## 7. 已知坑位速查表

| 现象 | 根因 | 规避方式 |
|---|---|---|
| 训练产物保存到了 `checkpoints/xxx`，而不是共享存储里预期的路径 | yaml 的 `output_dir` 是相对路径，且 `.sh` 里的 `OUTPUT_DIR` 变量没有真正传给训练进程 | **已在 各任务的 `recipe/<任务名>/run_*_trainer.sh` 中修复**：训练命令末尾追加 `output_dir=${OUTPUT_DIR}` CLI 覆盖（见 §2.3/§4.3）。新脚本必须保留此写法 |
| 训练中断后重跑脚本没有自动续训，从 step 0 重新开始 | yaml 里 `overwrite_output_dir: true` 会跳过框架自身的自动续训检测（`hparams/parser.py` 仅在 `overwrite_output_dir=false` 且未显式指定 `resume_from_checkpoint` 时才自动查找） | **已在 各任务的 `recipe/<任务名>/run_*_trainer.sh` 中修复**：`ls` 判断 `OUTPUT_DIR` 下有无 `checkpoint-*`，有则传 `resume_from_checkpoint=true` 触发 HF Trainer 原生自动续训，与 `overwrite_output_dir` 取值无关（见 §4.4） |
| 跨盘 `mv`/`mkdir` 大模型文件非常慢，甚至报 `Disk quota exceeded` | `/apdcephfs*` 类路径为不同挂载点的网络文件系统（ceph-fuse），跨挂载点 `mv` 本质是"整份拷贝+删源"，且部分共享路径有容量配额 | 大文件迁移前先用 `df -h`/`du -sh` 确认目标路径剩余配额；用 `rsync -ah --info=progress2` 观察进度，确认完整后再删源目录 |
| 同机多任务训练互相报端口冲突 | 多个 `.sh` 脚本用了相同的 `MASTER_PORT` | 新任务务必更换 `MASTER_PORT` |
| LoRA/QLoRA 参数写了但没生效 / 报错 | `finetuning_type: full` 时 LoRA 相关字段会被忽略，需要确认 `finetuning_type` 是否为 `lora` | 检查 yaml 中 `finetuning_type` 与预期一致 |

---

## 8. 与官方文档的关系

`docs/zh/`、`docs/en/` 是 LLaMA-Factory 上游官方文档的镜像（Sphinx 构建），描述框架本身
支持的全部参数与能力，**不要**在其中混入本仓库特有的目录规范。本文件（`docs/recipe-convention.md`）
是本仓库（`LlamaFactory-Simple`）的补充规范，二者互补：
- 想知道"某个训练参数是什么意思、支持哪些取值" → 查 `docs/zh/`
- 想知道"本仓库训练任务该怎么组织、放在哪、怎么命名" → 查本文件
