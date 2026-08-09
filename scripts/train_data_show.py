#!/usr/bin/env python3
"""
展示 LLaMA Factory 训练数据的完整处理流程。

对 dataset_info.json 中注册的数据集，逐阶段展示：
  1) 原始数据  2) Converter 统一格式  3) Template 编码  4) 训练格式  5) Loss Mask  6) 统计摘要

用法:
    export PYTHONPATH=$(pwd)/src:$PYTHONPATH
    python scripts/train_data_show.py \
        --dataset_dir recipe/Demo-Test/dataset_info/alpaca \
        --dataset alpaca_history_demo \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --template qwen \
        --index 0
"""

import argparse
import json
import os
import sys
from collections import defaultdict

# Make sure src/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from datasets import Dataset
from transformers import Seq2SeqTrainingArguments

from llamafactory.data.data_utils import Role
from llamafactory.data.loader import _load_single_dataset
from llamafactory.data.parser import DatasetAttr, get_dataset_list
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.hparams.data_args import DataArguments
from llamafactory.hparams.finetuning_args import FinetuningArguments
from llamafactory.hparams.model_args import ModelArguments
from llamafactory.model.loader import load_tokenizer

# ────────────────────────────────────────────────────────────────────
# 颜色工具
# ────────────────────────────────────────────────────────────────────
USE_COLOR = True


def _color(code: int, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def c_section(text: str) -> str:
    return _color(1, _color(36, text))  # bold cyan


def c_label(text: str) -> str:
    return _color(33, text)  # yellow


def c_value(text: str) -> str:
    return _color(32, text)  # green


def c_loss(text: str) -> str:
    return _color(31, text)  # red


def c_mask(text: str) -> str:
    return _color(90, text)  # gray


def c_dim(text: str) -> str:
    return _color(90, text)  # dim


def print_sep(title: str) -> None:
    print(f"\n{'='*70}")
    print(f" {title}")
    print(f"{'='*70}\n")


# ────────────────────────────────────────────────────────────────────
# Step 1: 原始数据展示
# ────────────────────────────────────────────────────────────────────
def show_stage1_raw(dataset_name: str, dataset_attr: DatasetAttr, data_args: DataArguments, index: int) -> None:
    """直接从原始 JSON 文件读取并打印指定的那条记录。"""
    print_sep(f"Stage 1: 原始数据 ({dataset_name}[{index}])")

    local_path = os.path.join(data_args.dataset_dir, dataset_attr.dataset_name)
    abs_path = os.path.normpath(local_path)

    if os.path.isfile(abs_path):
        with open(abs_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        item = raw[min(index, len(raw) - 1)]
        print(json.dumps(item, ensure_ascii=False, indent=2))
    else:
        print(c_dim(f"  (raw file path: {abs_path} — not found, loaded from aligned dataset below)"))


# ────────────────────────────────────────────────────────────────────
# Step 2: Converter 统一格式展示
# ────────────────────────────────────────────────────────────────────
def show_stage2_aligned(sample: dict) -> None:
    """展示 AlpacaDatasetConverter 转换后的统一格式。"""
    print_sep("Stage 2: Converter 统一格式")

    system = sample.get("_system", "")
    tools = sample.get("_tools", "")
    prompt = sample.get("_prompt", [])
    response = sample.get("_response", [])

    if system:
        print(f"{c_label('_system')}: {c_value(json.dumps(system, ensure_ascii=False))}")
    if tools:
        print(f"{c_label('_tools')}: {c_value(json.dumps(tools, ensure_ascii=False))}")

    role_names = {
        Role.USER.value: "user ",
        Role.ASSISTANT.value: "assis",
        Role.OBSERVATION.value: "obsrv",
        Role.FUNCTION.value: "func ",
        Role.SYSTEM.value: "systm",
    }

    if prompt or response:
        print(f"\n{c_label('_prompt')} ({len(prompt)}条消息):")
        for i, msg in enumerate(prompt):
            role = role_names.get(msg["role"], msg["role"][:5])
            content = msg.get("content") or ""
            if isinstance(content, str):
                content = content.replace("\n", "\\n")
            else:
                content = str(content)
            if len(content) > 100:
                content = content[:97] + "..."
            print(f"  [{i+1}] {c_dim(role):>5}: {c_value(content)}")

        print(f"\n{c_label('_response')} ({len(response)}条消息):")
        for i, msg in enumerate(response):
            role = role_names.get(msg["role"], msg["role"][:5])
            content = msg.get("content") or ""
            if isinstance(content, str):
                content = content.replace("\n", "\\n")
            else:
                content = str(content)
            if len(content) > 100:
                content = content[:97] + "..."
            print(f"  [{i+1}] {c_dim(role):>5}: {c_value(content)}")

    # 展示完整对话结构
    print(f"\n{c_label('完整对话结构 (prompt+response)')}:")
    all_msgs = prompt + response
    for i, msg in enumerate(all_msgs):
        role = role_names.get(msg["role"], msg["role"][:5])
        is_last_turn = (i == len(all_msgs) - 1)
        marker = c_loss(" ← CURRENT OUTPUT (参与 loss)") if is_last_turn else ""
        content = msg.get("content") or ""
        if isinstance(content, str):
            content_preview = content.replace("\n", "\\n")
        else:
            content_preview = str(content)
        if len(content_preview) > 80:
            content_preview = content_preview[:77] + "..."
        print(f"  [{i+1}] {c_dim(role):>5}: {c_value(content_preview)}{marker}")


# ────────────────────────────────────────────────────────────────────
# Step 3: Template 逐轮编码展示
# ────────────────────────────────────────────────────────────────────
def show_stage3_template_encode(template, tokenizer, sample: dict) -> None:
    """展示 encode_multiturn 的结果：每轮 source/target token ids + 解码。"""
    print_sep("Stage 3: Template 编码 (encode_multiturn)")

    prompt = sample["_prompt"]
    response = sample["_response"]
    system = sample.get("_system", "")
    tools = sample.get("_tools", "")
    images = sample.get("_images", []) or []
    videos = sample.get("_videos", []) or []
    audios = sample.get("_audios", []) or []

    messages = template.mm_plugin.process_messages(
        prompt + response, images, videos, audios, None
    )

    # 修复: 确保 content 不是 None（tool_call 消息可能 content=null）
    for msg in messages:
        if msg.get("content") is None:
            msg["content"] = ""

    encoded_pairs = template.encode_multiturn(tokenizer, messages, system, tools)

    print(f"共 {len(encoded_pairs)} 轮对话 (source→target 配对)\n")

    for turn_idx, (source_ids, target_ids) in enumerate(encoded_pairs):
        is_last = turn_idx == len(encoded_pairs) - 1
        turn_label = f"Turn {turn_idx} {'(当前轮)' if is_last else '(history)'}"

        print(f"  {c_section('───────── ' + turn_label + ' ─────────')}")
        print(f"  {c_label('source_ids')} ({len(source_ids)}): {source_ids[:30]}{'...' if len(source_ids)>30 else ''}")
        print(f"  {c_label('source_str')} : {c_dim(json.dumps(tokenizer.decode(source_ids, skip_special_tokens=False), ensure_ascii=False))}")
        print()
        print(f"  {c_label('target_ids')} ({len(target_ids)}): {target_ids[:30]}{'...' if len(target_ids)>30 else ''}")
        print(f"  {c_label('target_str')} : {c_value(json.dumps(tokenizer.decode(target_ids, skip_special_tokens=False), ensure_ascii=False))}")
        print()


# ────────────────────────────────────────────────────────────────────
# Step 4: 训练格式展示 (input_ids / labels / attention_mask)
# ────────────────────────────────────────────────────────────────────
def show_stage4_training_format(template, tokenizer, sample: dict,
                                 cutoff_len: int, data_args: DataArguments) -> tuple:
    """构建训练格式并逐 token 展示 input_ids, labels, attention_mask。"""
    print_sep("Stage 4: 训练数据 (input_ids / labels / attention_mask)")

    # 复用 SupervisedDatasetProcessor._encode_data_example
    processor = SupervisedDatasetProcessor(
        template=template, tokenizer=tokenizer, processor=None, data_args=data_args
    )

    input_ids, labels = processor._encode_data_example(
        prompt=sample["_prompt"],
        response=sample["_response"],
        system=sample.get("_system", ""),
        tools=sample.get("_tools", ""),
        images=sample.get("_images", []) or [],
        videos=sample.get("_videos", []) or [],
        audios=sample.get("_audios", []) or [],
    )
    attention_mask = [1] * len(input_ids)

    # 截断到 cutoff_len
    input_ids = input_ids[:cutoff_len]
    labels = labels[:cutoff_len]
    attention_mask = attention_mask[:cutoff_len]

    # 逐 token 表格展示
    header = f" {'idx':>4} │ {'token_id':>8} │ {'decoded_token':<32} │ {'label_id':>8} │ {'type':<6}"
    sep_line = f" {'────':>4}─┼─{'────────':>8}─┼─{'─'*32}─┼─{'────────':>8}─┼─{'─'*6}"
    print(header)
    print(sep_line)

    # 显示前 N 和后 N
    head = 25
    tail = 10
    total = len(input_ids)
    show_indices = list(range(min(head, total)))
    if total > head + tail:
        show_indices += list(range(max(head, total - tail), total))
        show_ellipsis = True
    else:
        show_indices = list(range(total))
        show_ellipsis = False

    for idx in show_indices:
        tid = input_ids[idx]
        lid = labels[idx]
        decoded = tokenizer.decode([tid], skip_special_tokens=False)
        # Truncate and clean display
        decoded_display = decoded.replace("\n", "\\n")
        if len(decoded_display) > 30:
            decoded_display = decoded_display[:27] + "..."
        if decoded_display == "":
            decoded_display = c_dim("(empty)")

        is_loss = lid != IGNORE_INDEX
        type_str = c_loss("LOSS ") if is_loss else c_mask("MASK ")
        label_display = c_loss(f"{lid:>8}") if is_loss else c_mask(f"{lid:>8}")
        tid_display = c_loss(f"{tid:>8}") if is_loss else c_mask(f"{tid:>8}")
        decoded_display = c_loss(decoded_display) if is_loss else c_mask(decoded_display)

        print(f" {idx:>4} │ {tid_display} │ {decoded_display:<32} │ {label_display} │ {type_str}")

    if show_ellipsis:
        print(f" {'...':>4} │ {'...':>8} │ {'...':<32} │ {'...':>8} │ {'...'}")

    print()
    print(f" 总 token: {total}, LOSS token: {sum(1 for l in labels if l != IGNORE_INDEX)}, "
          f"MASK token: {sum(1 for l in labels if l == IGNORE_INDEX)}")

    return input_ids, labels, attention_mask


# ────────────────────────────────────────────────────────────────────
# Step 5: Loss Mask 可视化
# ────────────────────────────────────────────────────────────────────
def show_stage5_loss_mask(template, tokenizer, sample: dict,
                           cutoff_len: int, data_args: DataArguments) -> None:
    """按轮次展示 [src]/[tgt] + ← LOSS 标注。"""
    print_sep("Stage 5: Loss Mask 可视化")

    prompt = sample["_prompt"]
    response = sample["_response"]
    system = sample.get("_system", "")
    tools = sample.get("_tools", "")
    images = sample.get("_images", []) or []
    videos = sample.get("_videos", []) or []
    audios = sample.get("_audios", []) or []

    messages = template.mm_plugin.process_messages(
        prompt + response, images, videos, audios, None
    )

    discarding_history_cot = data_args.mask_history and not template.preserve_thinking
    encoded_pairs = template.encode_multiturn(
        tokenizer, messages, system, tools, discarding_history_cot
    )

    for turn_idx, (source_ids, target_ids) in enumerate(encoded_pairs):
        is_last = turn_idx == len(encoded_pairs) - 1

        is_masked_target = (
            data_args.mask_history and not is_last
        )

        src_str = tokenizer.decode(source_ids, skip_special_tokens=False)
        tgt_str = tokenizer.decode(target_ids, skip_special_tokens=False)

        print(f" {c_section('── Turn ' + str(turn_idx) + ' ──')}")
        print(f" {c_dim('[src]')} {src_str}")
        if is_masked_target:
            print(f" {c_mask('[tgt]')} {c_mask(tgt_str + ' ← MASK (history)')}")
        else:
            print(f" {c_loss('[tgt]')} {c_loss(tgt_str + ' ← LOSS')}")
        print()


# ────────────────────────────────────────────────────────────────────
# Step 6: 统计摘要
# ────────────────────────────────────────────────────────────────────
def show_stage6_summary(input_ids: list, labels: list, attention_mask: list) -> None:
    """打印统计信息。"""
    print_sep("Stage 6: 统计摘要")

    total = len(input_ids)
    loss_count = sum(1 for l in labels if l != IGNORE_INDEX)
    mask_count = total - loss_count

    print(f" 总 token 数:       {total}")
    print(f" 有效 token 数:     {loss_count}  (参与 loss 计算)")
    print(f" Mask token 数:     {mask_count}  (IGNORE_INDEX = {IGNORE_INDEX})")
    print(f" Mask 比例:         {mask_count / total * 100:.1f}%")


# ────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="展示 LLaMA Factory 训练数据的处理流程")
    parser.add_argument("--dataset_dir", required=True, help="dataset_info.json 所在目录")
    parser.add_argument("--dataset", required=True, help="数据集名称 (逗号分隔)")
    parser.add_argument("--model", required=True, help="模型名或路径")
    parser.add_argument("--template", required=True, help="对话模板名")
    parser.add_argument("--index", type=int, default=0, help="展示第几条样本")
    parser.add_argument("--cutoff_len", type=int, default=2048, help="截断长度")
    parser.add_argument("--stages", default="all", help="展示哪些阶段 (1-6, 逗号分隔, 或 all)")
    parser.add_argument("--mask_history", action="store_true", default=False,
                        help="设置 mask_history=True")
    parser.add_argument("--no_color", action="store_true", help="禁用颜色输出")
    args = parser.parse_args()

    global USE_COLOR
    if args.no_color:
        USE_COLOR = False

    # 阶段解析
    if args.stages == "all":
        stages = set(range(1, 7))
    else:
        stages = {int(s.strip()) for s in args.stages.split(",")}

    # ── 构造 fake args ──
    model_args = ModelArguments(
        model_name_or_path=args.model,
        trust_remote_code=True,
    )
    data_args = DataArguments(
        template=args.template,
        cutoff_len=args.cutoff_len,
        dataset_dir=args.dataset_dir,
        dataset=args.dataset.split(","),
        preprocessing_num_workers=1,
        mask_history=args.mask_history,
    )
    training_args = Seq2SeqTrainingArguments(
        output_dir="/tmp/test_output",
        do_train=True,
        per_device_train_batch_size=1,
        dataloader_num_workers=0,
        logging_steps=1,
        save_steps=500,
    )

    # ── 加载 tokenizer + template ──
    print_sep("初始化: 加载 Tokenizer 和 Template")
    print(f"  model:   {c_value(args.model)}")
    print(f"  template: {c_value(args.template)}")

    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)

    print(f"  tokenizer: {c_value(tokenizer.__class__.__name__)}")
    print(f"  vocab_size: {c_value(str(len(tokenizer)))}")
    print(f"  template: {c_value(template.__class__.__name__)}")

    # ── 加载数据集 ──
    dataset_names = args.dataset.split(",")
    dataset_list = get_dataset_list(dataset_names, args.dataset_dir)

    for dataset_name, dataset_attr in zip(dataset_names, dataset_list):
        print(f"\n{c_section(f'── 数据集: {dataset_name} ──')}\n")

        # 阶段 1: 原始数据
        if 1 in stages:
            show_stage1_raw(dataset_name, dataset_attr, data_args, args.index)

        # 加载并转换数据
        dataset = _load_single_dataset(dataset_attr, model_args, data_args, training_args)
        idx = min(args.index, len(dataset) - 1)
        sample = dataset[idx]

        # 阶段 2: 统一格式
        if 2 in stages:
            show_stage2_aligned(sample)

        # 阶段 3: Template 编码
        if 3 in stages:
            show_stage3_template_encode(template, tokenizer, sample)

        # 阶段 4: 训练格式
        if 4 in stages or 6 in stages:
            input_ids, labels, attention_mask = show_stage4_training_format(
                template, tokenizer, sample, args.cutoff_len, data_args
            )

        # 阶段 5: Loss Mask
        if 5 in stages:
            show_stage5_loss_mask(template, tokenizer, sample, args.cutoff_len, data_args)

        # 阶段 6: 统计摘要
        if 6 in stages:
            show_stage6_summary(input_ids, labels, attention_mask)

    print_sep("完成")


if __name__ == "__main__":
    main()
