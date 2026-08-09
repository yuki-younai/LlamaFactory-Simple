#!/bin/bash

#================== Basic Configuration ==================#
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUM_GPU=$(expr length "$CUDA_VISIBLE_DEVICES" / 2 + 1)

# Ensure Python can find the package under src/
export PYTHONPATH=$(pwd):$(pwd)/src:$PYTHONPATH

# Disable Weights & Biases
export WANDB_DISABLED=true
export SWANLAB_MODE="disabled"
#================== Training Parameter Configuration ==================#
NNODES=1
NODE_RANK=0
PROC_PER_NODE=${NUM_GPU}
MASTER_ADDR="127.0.0.1"
MASTER_PORT=29506

OUTPUT_DIR="/apdcephfs_hldy/share_304318596/weiyangguo/ARLSystem/PyVsion-Image-Qwen2.5-VL-7B-SFT"
mkdir -p ${OUTPUT_DIR}

RESUME_ARGS=""
ls -d ${OUTPUT_DIR}/checkpoint-* >/dev/null 2>&1 && RESUME_ARGS="resume_from_checkpoint=true"

TRAIN_SCRIPT="./src/llamafactory/launcher.py"
TRAIN_ARGS="recipe/PyVision-SFT/qwen_pyvision_image_sft.yaml"

python -m torch.distributed.run --nnodes ${NNODES} \
         --node_rank ${NODE_RANK} \
         --nproc_per_node ${PROC_PER_NODE} \
         --master_addr ${MASTER_ADDR} \
         --master_port ${MASTER_PORT} \
         ${TRAIN_SCRIPT} \
         ${TRAIN_ARGS} \
         output_dir=${OUTPUT_DIR} \
         ${RESUME_ARGS} 2>&1 | tee training.log

cd /apdcephfs/private_weiyangguo/helphub
bash gpu_hold.sh
