# Demo & Test 示例

LlamaFactory-Simple 框架的**示例配置**集合：覆盖三种标准数据格式（alpaca / openai / sharegpt）× 多种模态（文本 / 图像 / 音频 / 视频）的最小可运行 demo，用于验证框架安装、数据格式、训练流程是否正常。

> 正式训练任务（ARPO / ReTool / PyVision / OmniVideo）不在本目录，分别在 `recipe/ARPO-SFT/`、`recipe/ReTool-SFT/`、`recipe/PyVision-SFT/` 和 `recipe/OmniVideo-100k/`。

---

## 目录结构

```
recipe/Demo-Test/
├── README.md                    # 本文档
├── dataset_info/                # demo 数据集注册（按格式分子目录）
│   ├── alpaca/dataset_info.json
│   ├── openai/dataset_info.json
│   └── sharegpt/dataset_info.json
├── yaml/                        # 5 个 demo 训练配置
│   ├── qwen_alpaca_text_sft_demo.yaml       # alpaca + 文本（含 history 多轮）
│   ├── qwen_openai_text_sft_demo.yaml       # openai + 文本（含 tool_calls）
│   ├── qwen_sharegpt_text_sft_demo.yaml     # sharegpt + 文本（from/value 多轮）
│   ├── qwen_sharegpt_image_sft_demo.yaml    # sharegpt + 图像（qwen2_vl）
│   └── qwen_omni_audio_sft_demo.yaml        # openai + 视频+音频（qwen2_omni）
├── test_qwen_alpaca_text_sft_demo.sh        # 5 个一键测试脚本（直接放本目录根）
├── test_qwen_openai_text_sft_demo.sh
├── test_qwen_sharegpt_text_sft_demo.sh
├── test_qwen_sharegpt_image_sft_demo.sh
└── test_qwen_omni_audio_sft_demo.sh
```

demo 用的小型示例数据在仓库根 `data/`（如 `alpaca_history_demo.json`、`mllm_video_audio_demo.json`），dataset_info 里用相对路径 `../../../../data/<file>.json` 引用（从 `recipe/Demo-Test/dataset_info/<fmt>/` 向上四级回仓库根）。

---

## Demo 一览

| Demo | 数据格式 | 模态 | dataset key | template | 模型 |
|------|---------|------|------------|----------|------|
| `qwen_alpaca_text_sft_demo` | alpaca | 文本（多轮 history） | `alpaca_history_demo` | qwen | Qwen2.5-1.5B |
| `qwen_openai_text_sft_demo` | openai | 文本（tool_calls） | `openai_sft_demo` | qwen | Qwen2.5-1.5B |
| `qwen_sharegpt_text_sft_demo` | sharegpt | 文本（from/value） | `sharegpt_sft_demo` | qwen | Qwen2.5-1.5B |
| `qwen_sharegpt_image_sft_demo` | sharegpt | 图像 | `sharegpt_image_sft_data` | qwen2_vl | Qwen2-VL |
| `qwen_omni_audio_sft_demo` | openai | 视频+音频 | `mllm_video_audio_demo` | qwen2_omni | Qwen2.5-Omni-3B |

> 文本 demo 用小模型 Qwen2.5-1.5B（快速验证）；图像/omni demo 需对应多模态模型。模型路径在各自 yaml 的 `model_name_or_path`，按需改成本地路径或 HF id。

---

## 快速运行

> ⚠️ **所有脚本须从仓库根目录运行**（脚本用 `$(pwd)` 拼 PYTHONPATH、用 `./src/...` 仓库根相对路径）。

```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple
conda activate envfactory       # 或任意装了 llamafactory 依赖的环境

# 任选一个 demo 测试（文本类，1.5B 小模型，CPU/单卡即可）
bash recipe/Demo-Test/test_qwen_alpaca_text_sft_demo.sh
bash recipe/Demo-Test/test_qwen_openai_text_sft_demo.sh
bash recipe/Demo-Test/test_qwen_sharegpt_text_sft_demo.sh

# 多模态 demo（需对应模型 + GPU）
bash recipe/Demo-Test/test_qwen_sharegpt_image_sft_demo.sh
bash recipe/Demo-Test/test_qwen_omni_audio_sft_demo.sh
```

每个 `test_*.sh` 封装了：分布式配置（默认 8 卡，按需改 `CUDA_VISIBLE_DEVICES`）+ `PYTHONPATH`（含仓库根，确保 `sitecustomize.py` 加载）+ `torch.distributed.run` 启动 + `output_dir=${OUTPUT_DIR}` CLI 覆盖 + 断点续训。产物默认落在仓库本地 `checkpoints/test_<name>`（demo 不写共享存储）。

---

## 验证什么

demo 用于在正式训练前确认：

1. **环境**：llamafactory 依赖（torch / transformers / deepspeed / peft / flash_attn）版本匹配、能 import
2. **数据格式**：alpaca / openai / sharegpt 三种格式的字段映射、columns/tags 注册正确
3. **多模态**：`<image>` / `<video><audio>` 占位符被正确替换、media 路径解析正确
4. **训练流程**：tokenizer 编码、template 拼接、loss mask（user 轮不参与 loss，assistant 轮参与）正确
5. **DeepSpeed**：ZeRO 配置加载、分布式初始化正常

### 数据解析验证（不跑训练，只看 tokenize 结果）

```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
python scripts/train_data_show.py \
    --dataset_dir recipe/Demo-Test/dataset_info/alpaca \
    --dataset alpaca_history_demo \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --template qwen
```

输出每条样本的 `input_ids`、`labels`（-100 = 不参与 loss）、逐轮 `[src]`/`[tgt]` 文本。多模态 demo 加 `--stages 2,3,4,5,6` 跳过 Stage 1（该阶段对 jsonl 有解析 bug）。

> ⚠️ `train_data_show.py` 对多模态数据的 Stage 3+ 因没绑 processor 会报 `Processor was not found`，这是工具短板，不影响真实训练（launcher 会正确初始化 processor）。看 Stage 2（Converter 统一格式）即可确认数据结构。

---

## 新增 demo 的规范

参考 `docs/recipe-convention.md`。在本目录下：
1. demo 数据文件放仓库根 `data/`（小型示例）
2. 在 `recipe/Demo-Test/dataset_info/<format>/dataset_info.json` 新增 key（`file_name` 用 `../../../../data/<file>.json`）
3. 复制最相近的 yaml 到 `recipe/Demo-Test/yaml/`，改 `dataset` / `template` / `model_name_or_path`
4. 复制一个 `test_*.sh` 到 `recipe/Demo-Test/`（本目录根），改 `TRAIN_ARGS` 指向新 yaml

命名：`qwen_<格式>_<模态>_sft_demo.yaml` / `test_qwen_<格式>_<模态>_sft_demo.sh`。

---

## 已知坑位

- **omni demo 的 ZeRO-3 冲突**：若 demo yaml 改用 `ds_z3_config.json`，会触发 `kaiser_sinc_filter1d` device 冲突（同 OmniVideo-100k 的坑）。test sh 已把仓库根加入 `PYTHONPATH`，`sitecustomize.py` 的 patch 会自动生效。demo 默认配置已避开此问题。
- **`train_data_show.py` 的 jsonl/多模态短板**：Stage 1 用 `json.load` 读 jsonl 会报 `Extra data`；多模态 Stage 3+ 报 `Processor was not found`。均不影响真实训练。
- **端口冲突**：多个 demo 同机并跑要改各自 `MASTER_PORT`（test sh 里默认 29501-29508）。

---

## 参考
- 框架规范：`docs/recipe-convention.md`、仓库根 `CLAUDE.md`
- 正式训练示例：`recipe/OmniVideo-100k/README.md`（完整 SFT 流程）、`recipe/ARPO-SFT/qwen_arpo_sft.yaml`
