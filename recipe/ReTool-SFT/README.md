# ReTool-SFT

基于 [ReTool](https://github.com/) 的工具调用 SFT 数据集（2000 条，含 tool_calls 的 OpenAI messages 格式）微调 Qwen3-4B-Instruct-2507。纯文本，cutoff_len 32768。

## 目录内容

| 文件 | 作用 |
|------|------|
| `qwen_retool_sft.yaml` | 训练配置（full + ZeRO-3，Qwen3-4B-Instruct-2507） |
| `run_retool_sft_trainer.sh` | 一键启动脚本 |
| `dataset_info.json` | 数据集注册（`retool_sft`，openai 格式） |

## 前置条件

- 模型：`/apdcephfs_hldy/share_304318596/weiyangguo/models/Qwen3-4B-Instruct-2507`
- 数据：`/apdcephfs/private_weiyangguo/Agent-RL/Datasets/ReTool-SFT/train_2000.parquet`（openai 格式，含 tool_calls）
- 环境：`envfactory`
- GPU：8 × GPU

## 运行

> ⚠️ 须从仓库根目录运行。

```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple
conda activate envfactory
bash recipe/ReTool-SFT/run_retool_sft_trainer.sh
```

**训练配置：**

| 项 | 值 |
|----|-----|
| 模型 | Qwen3-4B-Instruct-2507 |
| 数据 | retool_sft（openai 格式，2000 条，含 tool_calls） |
| template | qwen |
| 微调 | full + ZeRO-3 |
| cutoff_len | 32768 |
| lr / epochs | 1e-5 / 3.0 |
| batch | 1 × grad_accum 8 × 8 GPU = 64 |
| save_steps | 500 |
| 输出 | `/apdcephfs_hldy/share_304318596/weiyangguo/ARLSystem/ReTool-Qwen3-4B-Instruct-SFT` |
| 端口 | 29507 |

## 注意

- 纯文本任务（含 tool_calls），ZeRO-3 不触发 `kaiser_sinc_filter` 冲突（Qwen3-**Instruct** 非 Omni）。
- 若预处理卡住，改 `overwrite_cache: false`。

## 参考
- 框架规范：`docs/recipe-convention.md`
- 多模态 SFT 完整流程：`recipe/OmniVideo-100k/README.md`
