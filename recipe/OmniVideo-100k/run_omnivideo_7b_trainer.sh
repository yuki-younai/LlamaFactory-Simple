#!/bin/bash
# OmniVideo-100K SFT on Qwen2.5-Omni-7B (full + deepspeed z3, video+audio interleaved).
# 配置: recipe/OmniVideo-100k/qwen_omnivideo_7b_sft.yaml
# ⚠️ 须从仓库根目录运行: bash recipe/OmniVideo-100k/run_omnivideo_7b_trainer.sh

#================== Basic Configuration ==================#
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7   # 按机器改
export NUM_GPU=$(expr length "$CUDA_VISIBLE_DEVICES" / 2 + 1)

# Ensure Python can find the package under src/ and the repo-root sitecustomize.py
# (sitecustomize patches kaiser_sinc_filter1d to CPU so ZeRO-3 eager partition works, see sitecustomize.py)
export PYTHONPATH=$(pwd):$(pwd)/src:$PYTHONPATH

# Disable Weights & Biases
export WANDB_DISABLED=true
export SWANLAB_MODE="disabled"
#================== Training Parameter Configuration ==================#
# Distributed training configuration
NNODES=1                 # Total number of nodes
NODE_RANK=0              # Rank of the current node
PROC_PER_NODE=${NUM_GPU}          # Number of processes per node
MASTER_ADDR="127.0.0.1"  # Address of the master node
MASTER_PORT=29520        # Port of the master node（避开已占用的 29501-29511、29510）

# Output directory（唯一事实来源，训练命令通过 CLI 覆盖强制生效，见 recipe-convention §2.3/§4.3）
OUTPUT_DIR="/apdcephfs_sgxy/share_305755691/weiyangguo/AgentOmni/Qwen2.5-Omni-7B-OmniVideo-SFT"
# Create output directory if it doesn't exist
mkdir -p ${OUTPUT_DIR}

#================== Data Pre-check ==================#
# 训练依赖转换后的 OpenAI-messages jsonl（recipe/OmniVideo-100k/convert_omnivideo_to_openai.py 的产物）。
# 若不存在则提前报错，避免训练进程启动后才在数据加载阶段失败（日志难定位）。
DATA_FILE="/apdcephfs_hldy/share_304318596/weiyangguo/Datasets/OmniVideo-100K/omnivideo_openai.jsonl"
if [ ! -f "${DATA_FILE}" ]; then
  echo "[ERROR] 训练数据未就绪: ${DATA_FILE} 不存在。"
  echo "        请先跑数据转换（需先解压 videos.tar，见 README）:"
  echo "        PATH=/opt/conda/envs/torch-base/bin:\$PATH \\"
  echo "        /opt/conda/envs/envfactory/bin/python recipe/OmniVideo-100k/convert_omnivideo_to_openai.py \\"
  echo "          --root_path /apdcephfs_hldy/share_304318596/weiyangguo/Datasets/OmniVideo-100K \\"
  echo "          --dataset_name \"\" \\"
  echo "          --output ${DATA_FILE}"
  exit 1
fi
echo "[INFO] 训练数据就绪: ${DATA_FILE} ($(wc -l < ${DATA_FILE}) samples)"

# Auto-resume: if OUTPUT_DIR already has a checkpoint, let HF Trainer resume from it natively
RESUME_ARGS=""
ls -d ${OUTPUT_DIR}/checkpoint-* >/dev/null 2>&1 && RESUME_ARGS="resume_from_checkpoint=true"

# Path to the training script
TRAIN_SCRIPT="./src/llamafactory/launcher.py"

# Path to the training argument configuration file
TRAIN_ARGS="recipe/OmniVideo-100k/qwen_omnivideo_7b_sft.yaml"

# Command to launch training
# 末尾 output_dir=${OUTPUT_DIR} + ${RESUME_ARGS} 两处 CLI 覆盖不可遗漏（§4.3/§4.4）
python -m torch.distributed.run --nnodes ${NNODES} \
         --node_rank ${NODE_RANK} \
         --nproc_per_node ${PROC_PER_NODE} \
         --master_addr ${MASTER_ADDR} \
         --master_port ${MASTER_PORT} \
         ${TRAIN_SCRIPT} \
         ${TRAIN_ARGS} \
         output_dir=${OUTPUT_DIR} \
         ${RESUME_ARGS} 2>&1 | tee training.log

#================== Merge thinker checkpoint into full model ================#
# 仅当训练成功产出 checkpoint 时才 merge（训练失败/中断时 ${OUTPUT_DIR} 下无 checkpoint-*，
# 跳过 merge 避免报 "no model.safetensors" 错误）。
# Simple 自带 scripts/qwen_omni_merge.py 的 save_full 子命令，已支持 qwen2_5_omni / qwen3_omni_moe
# ⚠️ thinker_path 必须指向 checkpoint-N 子目录（权重在该目录下），不是 OUTPUT_DIR 根目录。
# 合并后保存到 ${OUTPUT_DIR}/merged
MERGE_MODEL_PATH="/apdcephfs_sgxy/share_305755691/weiyangguo/models/Qwen2.5-Omni-7B"
MERGE_SAVE_PATH="${OUTPUT_DIR}/merged"
LAST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -z "${LAST_CKPT}" ]; then
  echo "[SKIP] 训练未产出 checkpoint（${OUTPUT_DIR} 下无 checkpoint-*），跳过 merge。请检查 training.log。"
else
  mkdir -p ${MERGE_SAVE_PATH}
  echo "Merging thinker checkpoint (${LAST_CKPT}) into full model -> ${MERGE_SAVE_PATH}"
  python scripts/qwen_omni_merge.py save_full \
    --model_path="${MERGE_MODEL_PATH}" \
    --thinker_path="${LAST_CKPT}" \
    --save_path="${MERGE_SAVE_PATH}" 2>&1 | tee -a training.log
fi

# Optionally enable logging redirection
# exec >> ${OUTPUT_DIR}/training.log 2>&1
cd /apdcephfs/private_weiyangguo/helphub
bash gpu_hold.sh
