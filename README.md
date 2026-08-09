# LLaMA Factory (Customized)

基于 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) **v0.9.5** 的定制增强版本，提供一键训练脚本、多格式数据范例和训练数据可视化工具。

> **上游版本要求**：`LLaMA-Factory == v0.9.5`（[release 链接](https://github.com/hiyouga/LLaMA-Factory/releases/tag/v0.9.5)）。
> v0.9.5 支持 Qwen 系列完整模板（`qwen`/`qwen2_vl`/`qwen2_omni`）、`media_dir` 多模态路径、`full/lora/qlora` 三种微调模式及 DeepSpeed Z3 等本仓库所需的关键特性。

## 快速开始

```bash
# 安装依赖
pip install -e .
pip install -r requirements/metrics.txt

# 下载模型（示例: Qwen2.5-1.5B）
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct

# 一键训练
cd LlamaFactory
bash recipe/sft_trainer.sh
```

## 目录结构

```
recipe/
├── sft_trainer.sh                    # 一键训练脚本（改 GPU 即可用）
├── yaml/
│   ├── qwen_alpaca_text_sft_demo.yaml    # Alpaca 格式 + 文本模态（含 history 多轮）
│   ├── qwen_openai_text_sft_demo.yaml    # OpenAI 格式 + 文本模态（含 tool_calls）
│   ├── qwen_sharegpt_text_sft_demo.yaml  # ShareGPT 格式 + 文本模态（from/value 多轮对话）
│   ├── qwen_sharegpt_image_sft_demo.yaml # ShareGPT 格式 + 图像模态（qwen2_vl）
│   └── qwen_arpo_sft.yaml            # 正式训练任务: ARPO-SFT
└── dataset_info/
    ├── alpaca/dataset_info.json      # Alpaca 格式数据集注册
    ├── openai/dataset_info.json      # OpenAI 格式数据集注册
    └── sharegpt/dataset_info.json    # ShareGPT 格式数据集注册

data/
├── alpaca_en_demo.json               # Alpaca 示例：~52k SFT 数据
├── alpaca_history_demo.json          # Alpaca 示例：多轮历史对话数据
├── openai_sft_demo.json              # OpenAI 示例：对话 + 工具调用数据
├── sharegpt_sft_demo.json            # ShareGPT 示例：多轮对话数据（from/value 格式）
└── identity.json                     # 身份认知数据

scripts/
└── train_data_show.py                # 训练数据格式可视化工具
```

## 主要增强

### 1. 一键训练脚本

`recipe/sft_trainer.sh` 封装了环境配置、分布式参数和训练命令，只需修改 GPU ID：

```bash
# 修改 recipe/sft_trainer.sh 第 4 行
export CUDA_VISIBLE_DEVICES=0,1,2,3   # 改为你的 GPU
```

### 2. 智能 YAML 配置

一套配置覆盖三种微调模式，只需切换 `finetuning_type`：

```yaml
# full-tuning（7B+ 模型推荐）
finetuning_type: full
deepspeed: examples/deepspeed/ds_z3_config.json

# LoRA 微调（快速实验，小显存）
finetuning_type: lora

# QLoRA 4bit 量化（极低显存，RTX4090 可跑 7B）
finetuning_type: lora
quantization_bit: 4
```

LoRA 参数在 `full` 模式下自动忽略，无需来回注释。

### 3. 多格式数据范例

| 格式 | 配置文件 | 示例数据 | 适用场景 |
|------|---------|---------|---------|
| Alpaca (SFT) | `recipe/yaml/qwen_alpaca_text_sft_demo.yaml` | `data/alpaca_en_demo.json` | 单轮指令微调 |
| Alpaca (History) | 同上 | `data/alpaca_history_demo.json` | 多轮对话训练 |
| OpenAI (SFT) | `recipe/yaml/qwen_openai_text_sft_demo.yaml` | `data/openai_sft_demo.json` | 对话 + tool_call |
| ShareGPT (SFT, text) | `recipe/yaml/qwen_sharegpt_text_sft_demo.yaml` | `data/sharegpt_sft_demo.json` | 多轮对话（RLHF 数据常用格式） |
| ShareGPT (SFT, image) | `recipe/yaml/qwen_sharegpt_image_sft_demo.yaml` | — | 多模态视觉对话 |

数据集注册与数据文件分离，注册信息在 `recipe/dataset_info/`，数据文件统一放在 `data/`。

#### ShareGPT 格式说明

ShareGPT 是 RLHF 和 Agentic 训练数据最常用的格式（如 ARPO-SFT-54K 数据集），每条数据结构如下：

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

对应的 `dataset_info.json` 注册方式：

```json
{
  "your_dataset": {
    "file_name": "path/to/data.json",
    "formatting": "sharegpt",
    "columns": { "messages": "conversations", "system": "system" },
    "tags": {
      "role_tag": "from", "content_tag": "value",
      "user_tag": "human", "assistant_tag": "gpt"
    }
  }
}
```

### 4. 训练数据可视化

查看数据在训练时的真实格式（token ids + labels + loss mask）：

```bash
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
python scripts/train_data_show.py \
    --dataset_dir recipe/dataset_info/alpaca \
    --dataset alpaca_history_demo \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --template qwen

# 查看 ShareGPT 格式数据
python scripts/train_data_show.py \
    --dataset_dir recipe/dataset_info/sharegpt \
    --dataset sharegpt_sft_demo \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --template qwen

# 查看 mask_history 效果
python scripts/train_data_show.py ... --mask_history

# 只查看特定阶段
python scripts/train_data_show.py ... --stages 4,5
```

输出示例：展示每条样本的 input_ids、labels（-100 = mask, 其他 = 参与 loss）、逐轮 [src]/[tgt] 文本。

## 训练参数速查

| 参数 | full-tuning | LoRA | QLoRA |
|------|:-------:|:----:|:-----:|
| `finetuning_type` | `full` | `lora` | `lora` |
| `deepspeed` | `ds_z3_config.json` | 可不配 | 可不配 |
| `learning_rate` | `1e-6 ~ 1e-5` | `5e-5 ~ 1e-4` | `5e-5 ~ 1e-4` |
| `lora_rank` | — | `8` | `8` |
| `quantization_bit` | — | — | `4` |
| 7B 显存 (单卡) | ~60GB | ~16GB | ~6GB |
