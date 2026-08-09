# ARPO-SFT

基于 [ARPO](https://github.com/) 的 Agentic SFT 数据集（ARPO-SFT-54K，5.4 万条多轮工具调用轨迹）微调 Qwen2.5-7B-Instruct。纯文本 ShareGPT 格式，cutoff_len 15000（Agentic 轨迹较长）。

## 目录内容

| 文件 | 作用 |
|------|------|
| `qwen_arpo_sft.yaml` | 训练配置（full + ZeRO-3，Qwen2.5-7B-Instruct） |
| `run_arpo_sft_trainer.sh` | 一键启动脚本（训练 + 断点续训） |
| `dataset_info.json` | 数据集注册（`arpo_sft_54k` + `adatooler_v_sft`） |

## 前置条件

- 模型：`/apdcephfs_hldy/share_304318596/weiyangguo/models/Qwen2.5-7B-Instruct`
- 数据：`/apdcephfs_hldy/share_304318596/weiyangguo/Datasets/ARPO-SFT-54K/final_5w4_still.jsonl`（ShareGPT 格式，`conversations` + `system`）
- 环境：`envfactory`（torch 2.8 / transformers 4.57 / deepspeed 0.19）
- GPU：8 × GPU（full 微调 7B + ZeRO-3）

## 运行

> ⚠️ 须从仓库根目录运行。

```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple
conda activate envfactory
bash recipe/ARPO-SFT/run_arpo_sft_trainer.sh
```

**训练配置：**

| 项 | 值 |
|----|-----|
| 模型 | Qwen2.5-7B-Instruct |
| 数据 | arpo_sft_54k（ShareGPT，5.4 万条） |
| template | qwen |
| 微调 | full + ZeRO-3 |
| cutoff_len | 15000（Agentic 长轨迹） |
| lr / epochs | 7e-6 / 3.0 |
| batch | 1 × grad_accum 2 × 8 GPU = 16 |
| save_steps | 2000 |
| 输出 | `/apdcephfs_hldy/share_304318596/weiyangguo/ARLSystem/Qwen2.5-7B-Instruct-ARPO-SFT-52K` |
| 端口 | 29501 |

脚本自动：数据加载 → 分布式训练 → 断点续训（`OUTPUT_DIR` 有 `checkpoint-*` 则 resume）。

## 注意

- ARPO 是**纯文本**任务（无音视频），`overwrite_cache: true` + `preprocessing_num_workers: 16` 在纯文本下通常不死锁（死锁主要发生在 OmniVideo 那类音视频解码的 tokenize 阶段）。若遇预处理卡住，改 `overwrite_cache: false`。
- ZeRO-3 用于 Qwen2.5-**Instruct**（非 Omni）不触发 `kaiser_sinc_filter` 冲突（那是 Qwen-Omni BigVGAN 独有），无需 `sitecustomize.py` patch。
- 切 LoRA：改 `finetuning_type: lora`，deepspeed 换 `ds_z2_config.json`。

## 参考
- 框架规范：`docs/recipe-convention.md`
- 多模态 SFT 完整流程：`recipe/OmniVideo-100k/README.md`
