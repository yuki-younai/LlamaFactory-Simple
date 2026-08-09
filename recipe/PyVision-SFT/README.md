# PyVision-SFT

基于 PyVision 的图像理解 SFT 数据集微调 Qwen2.5-VL-7B-Instruct。多模态（图像）ShareGPT 格式，含 `<image>` 占位符。

## 目录内容

| 文件 | 作用 |
|------|------|
| `qwen_pyvision_image_sft.yaml` | 训练配置（full + ZeRO-3，Qwen2.5-VL-7B-Instruct） |
| `run_pyvision_image_sft_trainer.sh` | 一键启动脚本 |
| `dataset_info.json` | 数据集注册（`pyvision_image_sft`，sharegpt 格式 + images） |

## 前置条件

- 模型：`/apdcephfs_hldy/share_304318596/weiyangguo/models/Qwen2.5-VL-7B-Instruct`
- 数据：`/apdcephfs/private_weiyangguo/Agent-RL/Datasets/PyVision-Image-SFT-Data/pyvision_image_sft_data.json`（ShareGPT + images）
- 图像：`/apdcephfs/private_weiyangguo/Agent-RL/Datasets/PyVision-Image-SFT-Data/images/`（`media_dir` 指向此）
- 环境：`envfactory`
- GPU：8 × GPU

## 运行

> ⚠️ 须从仓库根目录运行。

```bash
cd /apdcephfs/private_weiyangguo/Agent-Omni/LlamaFactory-Simple
conda activate envfactory
bash recipe/PyVision-SFT/run_pyvision_image_sft_trainer.sh
```

**训练配置：**

| 项 | 值 |
|----|-----|
| 模型 | Qwen2.5-VL-7B-Instruct |
| 数据 | pyvision_image_sft（ShareGPT + images） |
| template | qwen2_vl |
| 微调 | full + ZeRO-3 |
| cutoff_len | 32768 |
| image_max_pixels | 2000000 |
| lr / epochs | 1e-5 / 1.0 |
| batch | 1 × grad_accum 2 × 8 GPU = 16 |
| save_steps | 500 |
| 输出 | `/apdcephfs_hldy/share_304318596/weiyangguo/ARLSystem/PyVsion-Image-Qwen2.5-VL-7B-SFT` |
| 端口 | 29506 |

## 注意

- ⚠️ **`media_dir` 必须设**（多模态），指向图像所在目录，否则图像路径解析错误。yaml 已设。
- Qwen2.5-**VL**（非 Omni）的 ZeRO-3 不触发 `kaiser_sinc_filter` 冲突，无需 `sitecustomize.py` patch。
- 若预处理（图像解码 tokenize）卡住，改 `overwrite_cache: false`（同 OmniVideo 的坑，图像解码多进程易死锁）。

## 参考
- 框架规范：`docs/recipe-convention.md`
- 多模态 SFT 完整流程（含 ZeRO-3 patch）：`recipe/OmniVideo-100k/README.md`
