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
# Distributed training configuration
NNODES=1                 # Total number of nodes
NODE_RANK=0              # Rank of the current node
PROC_PER_NODE=${NUM_GPU}          # Number of processes per node
MASTER_ADDR="127.0.0.1"  # Address of the master node
MASTER_PORT=29501        # Port of the master node

# Output directory
OUTPUT_DIR="/apdcephfs_hldy/share_304318596/weiyangguo/ARLSystem/Qwen2.5-7B-Instruct-ARPO-SFT-52K"
# Create output directory if it doesn't exist
mkdir -p ${OUTPUT_DIR}

# Auto-resume: if OUTPUT_DIR already has a checkpoint, let HF Trainer resume from it natively
RESUME_ARGS=""
ls -d ${OUTPUT_DIR}/checkpoint-* >/dev/null 2>&1 && RESUME_ARGS="resume_from_checkpoint=true"

# Path to the training script
TRAIN_SCRIPT="./src/llamafactory/launcher.py"

# Path to the training argument configuration file
TRAIN_ARGS="recipe/ARPO-SFT/qwen_arpo_sft.yaml"

# Command to launch training
# Use python -m to avoid 'torchrun: command not found' issues
#screen -S test3 nohup 
python -m torch.distributed.run --nnodes ${NNODES} \
         --node_rank ${NODE_RANK} \
         --nproc_per_node ${PROC_PER_NODE} \
         --master_addr ${MASTER_ADDR} \
         --master_port ${MASTER_PORT} \
         ${TRAIN_SCRIPT} \
         ${TRAIN_ARGS} \
         output_dir=${OUTPUT_DIR} \
         ${RESUME_ARGS} 2>&1 | tee training.log

# Optionally enable logging redirection
# exec >> ${OUTPUT_DIR}/training.log 2>&1
cd /apdcephfs/private_weiyangguo/helphub
bash gpu_hold.sh


