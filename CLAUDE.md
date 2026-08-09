# LlamaFactory-Simple Agent Workflow Guide

> 本文档为智能体（Agent）在 LlamaFactory-Simple 框架中搭建训练任务的标准操作流程（SOP）。
> 每次接到"新增训练任务"的指令时，严格按以下阶段执行，不可跳过。

---

## Phase 1: 理解用户数据

### 1.1 查看数据文件

用户通常会给出数据路径，先用 `head`/`python -c "import json..."` 查看前几条样本，确认：

- 数据文件路径
- 文件格式（`.json` / `.jsonl`）
- 样本总量
- 顶层字段结构（有哪些 key）

```bash
# 如果是 JSON
head -c 3000 <path>
# 如果是 JSONL
head -5 <path>
```

### 1.2 确认数据格式类型

查看数据中的关键字段，判断属于哪种标准格式：

| 格式 | 关键字段 | 判断依据 |
|---|---|---|
| **Alpaca** | `instruction`, `input`, `output`（可选 `system`, `history`） | 有 `instruction` + `output` |
| **ShareGPT** | `conversations`（`from`/`value` 列表），可选 `system` | 有 `conversations` 字段，内含 `from`/`value` |
| **OpenAI** | `messages`（`role`/`content` 列表，含 `tool`），可选 `system` | 有 `messages` 字段，内含 `role`/`content` |

### 1.3 确认多模态字段

如果数据包含图像/视频/音频，检查是否有：
- `images`: 图像文件路径列表
- `videos`: 视频文件路径列表
- `audios`: 音频文件路径列表
- 文本中是否包含 `<image>`、`<video>`、`<audio>` 占位符

---

## Phase 2: 对比 Demo 配置，判断是否需要格式转换

### 2.1 查看已有 demo 配置

`recipe/Demo-Test/yaml/` 下的 demo 配置文件覆盖了以下标准场景：

| Demo 配置 | 数据格式 | 模态 | 对应 dataset_info key |
|---|---|---|---|
| `qwen_alpaca_text_sft_demo.yaml` | alpaca | 文本 | `alpaca_history_demo` |
| `qwen_openai_text_sft_demo.yaml` | openai | 文本 | `openai_sft_demo` |
| `qwen_sharegpt_text_sft_demo.yaml` | sharegpt | 文本 | `sharegpt_sft_demo` |
| `qwen_sharegpt_image_sft_demo.yaml` | sharegpt | 图像 | `sharegpt_image_sft_data` |

### 2.2 对比结论

- **用户数据格式与某个 demo 完全一致** → 直接跳到 Phase 3，复用该 demo 配置骨架
- **用户数据格式近似但不完全一致** → 编写格式转换脚本（Phase 2.3），转换到上述任一标准格式
- **用户数据格式完全不一致** → 评估是否是新格式类型，必要时扩展框架支持

### 2.3 编写数据转换脚本（如需要）

转换脚本放在该任务的**自包含目录** `recipe/<任务名>/` 下，命名规范：`convert_<源格式>_to_<目标格式>.py`
（参考 `recipe/OmniVideo-100k/convert_omnivideo_to_openai.py`）。

常见转换场景：
- **字段名不一致**：映射字段名（如 `role`→`from`, `content`→`value`）
- **多出的无关字段**：删除或忽略
- **嵌套结构不同**：flatten/unwrap 重组
- **文件格式转换**：`.jsonl` ↔ `.json`

转换后的数据文件存放在共享存储（绝对路径），在 `dataset_info.json` 里引用。

---

## Phase 3: 注册数据集

### 3.1 确定注册位置

新建任务时，在**任务自包含目录** `recipe/<任务名>/dataset_info.json` 中新增一个 key（正式任务数据用绝对路径；demo 数据放 `data/` 用相对路径 `../../../../data/<file>.json`，注册在 `recipe/Demo-Test/dataset_info/<format>/dataset_info.json`）：

```
recipe/<任务名>/
├── dataset_info.json        ← 本任务的数据集注册（正式任务，绝对路径）
├── qwen_<任务名>.yaml
├── run_<任务名>_trainer.sh
└── README.md
```

### 3.2 注册模板

```json
"<dataset_key>": {
  "file_name": "<数据文件路径>",
  "formatting": "<sharegpt|alpaca|openai>",
  "columns": {
    "messages": "conversations",
    "system": "system"
  },
  "tags": {
    "role_tag": "from",
    "content_tag": "value",
    "user_tag": "human",
    "assistant_tag": "gpt"
  }
}
```

**路径规则**：
- **仓库内小型 demo 数据**：`"../../../../data/<file>.json"`（Demo-Test 的 dataset_info 向上四级回仓库根；正式任务用绝对路径）
- **大规模/生产数据**：写绝对路径，如 `"/apdcephfs_hldy/.../xxx.json"`

**多模态数据**：有 `images`/`videos`/`audios` 字段时，在 `columns` 中额外声明：
```json
"columns": {
  "messages": "conversations",
  "images": "images"
}
```

---

## Phase 4: 创建训练 YAML 配置

### 4.1 选择基线模板

复制最接近的 demo yaml（`recipe/Demo-Test/yaml/qwen_{format}_{modality}_sft_demo.yaml`），
按 §2.1 表格选择对应格式+模态的配置作为骨架。

### 4.2 必须修改的字段

按 `recipe-convention.md` 规定的五段式结构，逐段修改：

```yaml
### model
model_name_or_path: <用户指定的模型路径或 HF repo id>

### method
stage: sft                                    # 保持 sft
finetuning_type: full                          # full / lora，按用户需求
deepspeed: examples/deepspeed/ds_z3_config.json  # full 用 z3, lora 注释掉

### dataset
dataset_dir: recipe/<任务名>   # 任务自包含目录（含 dataset_info.json）
dataset: <新注册的 key>                        # Phase 3 中注册的 key
template: qwen                                 # 文本用 qwen，图像用 qwen2_vl
cutoff_len: <按数据长度设置，长轨迹需调大>
# ⚠️ 多模态数据（含 images/videos/audios）必须加 media_dir，指向多媒体文件所在目录
# 不设置时默认等于 dataset_dir，会导致路径解析错误
media_dir: <多媒体文件所在目录，绝对路径或相对路径>

### output
output_dir: checkpoints/<name>                 # 占位默认值，实际由脚本 CLI 覆盖

### train
# 按用户需求设置 batch_size / learning_rate / num_train_epochs
```

### 4.3 文件命名规则

正式训练配置：`qwen_{任务名}.yaml`（如 `qwen_arpo_sft.yaml`）
Demo 配置：`qwen_{格式}_{模态}_sft_demo.yaml`（如 `qwen_sharegpt_text_sft_demo.yaml`）

---

## Phase 5: 修改启动脚本

### 5.1 选择或创建启动脚本

- **复用模板**：优先复制已有任务的 `recipe/<任务名>/run_*_trainer.sh` 作为基础
- **仅 demo 验证**：参考 `recipe/Demo-Test/test_*_demo.sh` 改造
- **批量验证 demo**：参考 `recipe/Demo-Test/test_*_demo.sh`

### 5.2 必须修改的变量

主动向用户确认以下信息（**不可自己臆断**）：

1. **`OUTPUT_DIR`**：模型保存到哪里？（建议绝对路径，共享存储）
   - 问法：「模型训练输出保存到哪个路径？建议放在共享存储下，如 `/apdcephfs_hldy/.../xxx`」
2. **`MASTER_PORT`**：避免与其他训练任务冲突
   - 问法：「当前机器是否在跑其他训练？如果是，需要换一个不冲突的端口」
3. **`TRAIN_ARGS`**：指向 Phase 4 创建的 yaml

### 5.3 脚本模板（必须保留的特性）

```bash
OUTPUT_DIR="<用户确认的路径>"
mkdir -p ${OUTPUT_DIR}

# 断点续训（自动检测，有 checkpoint 就续训，没有就全新训练）
RESUME_ARGS=""
ls -d ${OUTPUT_DIR}/checkpoint-* >/dev/null 2>&1 && RESUME_ARGS="resume_from_checkpoint=true"

TRAIN_ARGS="recipe/<任务名>/<新 yaml 文件>"

python -m torch.distributed.run ... \
         ${TRAIN_SCRIPT} \
         ${TRAIN_ARGS} \
         output_dir=${OUTPUT_DIR} \
         ${RESUME_ARGS} 2>&1 | tee training.log
```

**关键**：`output_dir=${OUTPUT_DIR}` 和 `${RESUME_ARGS}` 两处 CLI 覆盖**不可遗漏**，
详情见 `docs/recipe-convention.md` §4.3/§4.4。

### 5.4 脚本命名规范

- 正式训练：`recipe/<任务名>/run_<任务名>_trainer.sh`
- Demo/测试：`recipe/Demo-Test/test_qwen_{格式}_{模态}_sft_demo.sh`

---

## Phase 6: 验证

在向用户报告"完成"之前，必须执行以下验证：

### 6.1 数据解析验证

```bash
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
python scripts/train_data_show.py \
    --dataset_dir recipe/Demo-Test/dataset_info/<formatting> \
    --dataset <新注册的 key> \
    --model <model_name_or_path> \
    --template <template>
```

检查输出中：
- `[src]` / `[tgt]` 文本是否正确修剪
- `labels` 中 `-100` mask 的位置是否符合预期（多轮对话场景下，历史轮次的 assistant 回答不应参与 loss）
- 多模态数据：确认 `<image>` 等 token 被正确替换

### 6.2 配置一致性检查

- [ ] yaml 的 `dataset` 字段与 `dataset_info.json` 中注册的 key 一致
- [ ] yaml 的 `template` 与数据集模态匹配（文本→`qwen`，图像→`qwen2_vl`，音频→`qwen2_omni`）
- [ ] 多模态时 yaml 的 `columns` 包含 `images`/`videos`/`audios` 映射
- [ ] `.sh` 脚本的 `TRAIN_ARGS` 指向正确的 yaml 文件
- [ ] `.sh` 脚本的 `OUTPUT_DIR` 与用户确认的路径一致
- [ ] `.sh` 脚本保留 `output_dir=${OUTPUT_DIR}` + `${RESUME_ARGS}` 两处 CLI 覆盖

---

## Phase 7: 向用户报告并说明启动方式

报告的内容必须包含：

1. **新增/修改的文件清单**（一目了然）
2. **训练启动命令**（精确可执行）
3. **数据验证结果摘要**（至少说明样本数量、字段结构）

示例报告格式：

```
## 文件变更
- 新增: recipe/<任务名>/qwen_xxx.yaml
- 新增: recipe/<任务名>/run_xxx_trainer.sh
- 新增/修改: recipe/<任务名>/dataset_info.json（新增 key: xxx）
- 新增: recipe/<任务名>/convert_xxx.py（格式转换脚本）

## 启动命令
cd /apdcephfs/private_weiyangguo/Agent-RL/LlamaFactory-Simple
bash recipe/<任务名>/run_xxx_trainer.sh

## 数据概况
- 格式: ShareGPT，6880 条样本
- 模态: 文本（使用 qwen 模板）
- 多轮对话，平均 6 轮/条
```

---

## 关键决策清单（何时需要问用户）

以下事项 Agent **不可自行决定**，必须询问用户：

| 决策项 | 问法示例 |
|---|---|
| 基座模型路径 | 「使用哪个基座模型？本地路径还是 HF repo id？」 |
| 输出路径 | 「模型训练产物保存到哪里？建议共享存储绝对路径」 |
| 微调模式 | 「用 full（全量微调）还是 lora（低显存）？」 |
| 数据路径 | 「原始数据放在哪个目录？是仓库内的 demo 还是外部大规模数据？」 |
| 超参数 | 「learning_rate / batch_size / num_epochs 使用默认值还是自定义？」 |
| 端口冲突 | 「当前机器是否在跑其他训练？MASTER_PORT 需要避开已经占用的端口」 |
