#!/usr/bin/env python3
"""Convert OmniVideo-100K flat-QA data into LLaMA-Factory OpenAI-messages format.

This script is a CLI-parameterized port of
``OmniVideo-100K/finetune/format_data_for_llama-factory.py``. The original hard-codes
``root_path`` / ``datasets`` / ``save_file`` at the top; this version exposes them as
arguments so it fits the LlamaFactory-Simple recipe convention (``recipe/convert_*.py``).

What it does
------------
1. Read the flat-QA jsonl files released on HuggingFace
   (``MiG-NJU/OmniVideo-100K``: ``train_oe_70k_formatted.jsonl`` +
   ``train_mcq_30k_formatted.jsonl``). Each line has fields like
   ``video_id / question / answer / video_path="videos/xxx.mp4" / task / subtask``.
   These are *not* OpenAI-messages format and carry no separated audio track.
2. For each video, separate the video-only and audio-only streams with ffmpeg
   (preserving the original codec: opus / aac), with corruption detection and
   resumable extraction (``temp_av_mapping.json``).
3. Assemble each QA into an OpenAI-messages sample with ``<video><audio>`` placeholders
   and ``videos`` / ``audios`` relative paths (relative to ``--root_path`` so that
   LLaMA-Factory's ``media_dir`` resolves them via ``os.path.join(media_dir, relpath)``).
4. Shuffle and dump a single ``.jsonl`` ready to be registered in
   ``recipe/OmniVideo-100k/dataset_info.json``.

Dependencies: ``ffmpeg`` / ``ffprobe`` on PATH, ``tqdm``, ``huggingface_hub`` (only if
downloading the formatted jsonl from HF instead of passing a local path).

Usage
-----
    python recipe/convert_omnivideo_to_openai.py \
        --root_path /apdcephfs_hldy/.../OmniVideo-100K \
        --output /apdcephfs_hldy/.../OmniVideo-100K/omnivideo_openai.jsonl \
        --dataset_name OmniVideo-100K

The corporate proxy is used for HF access::

    export https_proxy=http://star-proxy.oa.com:3128 http_proxy=http://star-proxy.oa.com:3128
"""

import argparse
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

HF_REPO = "MiG-NJU/OmniVideo-100K"
HF_OE_FILE = "train_oe_70k_formatted.jsonl"
HF_MCQ_FILE = "train_mcq_30k_formatted.jsonl"

# Multiple-choice question prompt variants (8). Applied cyclically across MCQ samples.
# Ported verbatim from the original format_data_for_llama-factory.py.
MCQ_PROMPT = [
    ["\nSelect from the following choices.", ""],
    ["\nChoose between the following options.", ""],
    ["\nAnswer with the option's letter from the given choices directly.", ""],
    ["", "\nPlease select the correct answer from the options above."],
    ["", "\nAnswer with the option's letter from the given choices directly."],
    ["", "\nAnswer with the option's letter directly (e.g., A, B, C, or D)."],
    ["", "\nAnswer with the option's letter (A, B, C, or D) from the given choices directly."],
    ["", "\nRespond with only the letter (A, B, C, or D) of the correct option."],
]
EVENT_SEQUENCE_ORDERING_OE_PROMPT = "\nPlease directly answer with the correct order of all events' indices, separated by commas."
MIX_EVENT_SEQUENCE_ORDERING_MCQ = True


def resolve_input_file(path_or_none: str, hf_filename: str) -> str:
    """Return a local path to the formatted jsonl.

    If ``path_or_none`` is given and exists, use it directly; otherwise download from
    the HF dataset repo (via the corporate proxy, which the caller is expected to have
    exported).
    """
    if path_or_none and os.path.exists(path_or_none):
        return path_or_none
    from huggingface_hub import hf_hub_download

    return hf_hub_download(HF_REPO, hf_filename, repo_type="dataset")


def seprate_av(item, root_path):
    """Separate audio/video streams of one video with ffmpeg (resumable, corruption-aware).

    Returns ``(id, video_relpath, audio_relpath)`` relative to ``root_path``, or
    ``(id, None, None)`` on failure. Ported from the original script.
    """
    vid = item["id"]
    video_file = os.path.join(root_path, item["video_path"])
    sep_folder = os.path.join(root_path, "videos_sep")

    v_path = os.path.join(sep_folder, f"{vid}.mp4")

    # Probe audio codec to pick the right extension (preserve codec, no re-encode).
    result = subprocess.run(
        ["ffprobe", "-print_format", "json", "-show_streams", video_file],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(result.stderr)
    info = json.loads(result.stdout)
    audio_codec = None
    for stream in info["streams"]:
        if stream["codec_type"] == "audio":
            audio_codec = stream["codec_name"]
            break
    if audio_codec == "opus":
        a_path = os.path.join(sep_folder, f"{vid}.opus")
    elif audio_codec == "aac":
        a_path = os.path.join(sep_folder, f"{vid}.aac")
    else:
        print(f"different acodec: {audio_codec}")
        return vid, None, None

    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", video_file,
                "-map", "0:v", "-c:v", "copy", v_path,  # video stream only
                "-map", "0:a", "-c:a", "copy", a_path,  # audio stream only
                "-hide_banner", "-loglevel", "error",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        log = result.stderr.lower()

        bad_keywords = [
            "missing picture in access unit",
            "no frame",
            "invalid data",
            "corrupt",
        ]
        for keyword in bad_keywords:
            if keyword in log:
                print(f"Found corruption: {keyword}")
                return vid, None, None

        if result.returncode != 0:
            print(f"FFmpeg exited with error code {result.returncode}")
            return vid, None, None

        return vid, os.path.relpath(v_path, root_path), os.path.relpath(a_path, root_path)
    except Exception as e:
        print(f"error: {e}")
        return vid, None, None


def build_samples(data, av_mapping, dataset_name, root_path, qa_type, mcq_idx_start=0):
    """Turn flat-QA records into OpenAI-messages samples for one (qa_type) split.

    ``qa_type`` is ``"oe"`` (open-ended) or ``"mcq"`` (multiple-choice). Returns a list
    of message samples and the next mcq prompt index (state threaded across splits).
    """
    samples = []
    event_sequence_ordering_question_type = ["textual", "indexed"]
    event_sequence_ordering_question_idx = 0
    mcq_idx = mcq_idx_start

    for item in tqdm(data, desc=f"building {qa_type}", mininterval=1.0):
        if item["id"] in av_mapping:
            v_path = av_mapping[item["id"]]["v_path"]
            a_path = av_mapping[item["id"]]["a_path"]
        else:
            print(f"skip {item['id']}")
            continue

        if qa_type == "oe":
            question = item["Q"]
            if item["task"] == "event_sequence_ordering":
                for no, option in enumerate(item["Options"]):
                    question += f"\n({no + 1}) {option}"
                question += EVENT_SEQUENCE_ORDERING_OE_PROMPT

            if isinstance(item["A"], list):
                if item["task"] == "event_sequence_ordering":
                    answer = ",".join([str(ord(char) - 64) for char in item["A"]])
                else:
                    answer = "\n".join(str(x) for x in item["A"])
            else:
                answer = item["A"]
        elif qa_type == "mcq":
            pmt1, pmt2 = MCQ_PROMPT[mcq_idx % len(MCQ_PROMPT)]
            mcq_idx += 1

            if item["task"] == "event_sequence_ordering":
                format_type = event_sequence_ordering_question_type[event_sequence_ordering_question_idx]
                question = item[f"Q_{format_type}"] + pmt1
                for no, option in enumerate(item[f"Options_{format_type}"]):
                    question += f"\n{chr(65 + no)}. {option}"
                if MIX_EVENT_SEQUENCE_ORDERING_MCQ:
                    event_sequence_ordering_question_idx = (event_sequence_ordering_question_idx + 1) % 2
            else:
                question = item["Q"] + pmt1
                for no, option in enumerate(item["Options"]):
                    question += f"\n{chr(65 + no)}. {option}"
            question += pmt2
            answer = item["A"]
        else:
            raise ValueError(f"unknown qa_type: {qa_type}")

        samples.append(
            {
                "messages": [
                    {"content": f"<video><audio>{question}", "role": "user"},
                    {"content": answer, "role": "assistant"},
                ],
                "videos": [os.path.join(dataset_name, v_path)],
                "audios": [os.path.join(dataset_name, a_path)],
                "question_id": item["question_id"],
            }
        )

    return samples, mcq_idx


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_record(item):
    """Normalize one HF released jsonl record to the field names ``build_samples`` expects.

    The HF dataset (``MiG-NJU/OmniVideo-100K``) ships flat-QA records with fields
    ``video_id / question / answer / options / question_textual / options_textual /
    question_indexed / options_indexed / events``, while ``build_samples`` (ported from
    the upstream ``format_data_for_llama-factory.py``) expects ``id / Q / A / Options /
    Q_textual / Options_textual / Q_indexed / Options_indexed``. This maps one to the other
    without touching the assembly logic. For OE event_sequence_ordering, the HF record
    carries ``events`` (not ``Options``); we surface it as ``Options`` so the OE ordering
    prompt (listing events as numbered options) keeps working.
    """
    out = dict(item)  # keep original fields (question_id, task, ...)
    out["id"] = item["video_id"]
    # ESO records carry question_textual/question_indexed (no plain `question`); other
    # tasks carry `question`. Fall back so normalize never crashes on ESO. `Q` is only
    # used by non-ESO branches in build_samples, so the fallback value is never read there.
    out["Q"] = item.get("question") or item.get("question_textual") or ""
    out["A"] = item["answer"]
    # OE event_sequence_ordering has no `options`; use `events` as the option list.
    out["Options"] = item.get("options") or item.get("events")
    # MCQ event_sequence_ordering dual-form fields.
    if "question_textual" in item:
        out["Q_textual"] = item["question_textual"]
    if "options_textual" in item:
        out["Options_textual"] = item["options_textual"]
    if "question_indexed" in item:
        out["Q_indexed"] = item["question_indexed"]
    if "options_indexed" in item:
        out["Options_indexed"] = item["options_indexed"]
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Convert OmniVideo-100K flat-QA data to LLaMA-Factory OpenAI-messages format.",
    )
    parser.add_argument(
        "--root_path",
        required=True,
        help="Root directory holding <dataset_name>/videos/. Separated streams go to "
        "<root_path>/<dataset_name>/videos_sep/. Output paths are relative to this root, "
        "so set LLaMA-Factory's `media_dir` to this value.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .jsonl path (the file registered in dataset_info.json).",
    )
    parser.add_argument(
        "--dataset_name",
        default="",
        help="Sub-directory under --root_path holding the videos/ folder. Pass an empty "
        "string (default) when videos sit directly at <root_path>/videos/ (e.g. the "
        "HF-released layout where videos.tar extracts to <root>/videos/). When non-empty, "
        "videos are expected at <root_path>/<dataset_name>/videos/ and output paths are "
        "prefixed with <dataset_name>.",
    )
    parser.add_argument(
        "--oe_file",
        default=None,
        help="Local path to train_oe_70k_formatted.jsonl. If omitted, downloaded from HF.",
    )
    parser.add_argument(
        "--mcq_file",
        default=None,
        help="Local path to train_mcq_30k_formatted.jsonl. If omitted, downloaded from HF.",
    )
    parser.add_argument(
        "--skip_oe",
        action="store_true",
        help="Skip the open-ended (70k) split.",
    )
    parser.add_argument(
        "--skip_mcq",
        action="store_true",
        help="Skip the multiple-choice (30k) split.",
    )
    parser.add_argument("--max_workers", type=int, default=16, help="ffmpeg parallel workers.")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed.")
    args = parser.parse_args()

    random.seed(args.seed)

    sub_root = os.path.join(args.root_path, args.dataset_name)
    sep_folder = os.path.join(sub_root, "videos_sep")
    os.makedirs(sep_folder, exist_ok=True)

    # Collect the splits to process: (qa_type, hf_filename, local-or-None, items).
    splits = []
    if not args.skip_oe:
        oe_path = resolve_input_file(args.oe_file, HF_OE_FILE)
        splits.append(("oe", oe_path, [normalize_record(r) for r in load_jsonl(oe_path)]))
    if not args.skip_mcq:
        mcq_path = resolve_input_file(args.mcq_file, HF_MCQ_FILE)
        splits.append(("mcq", mcq_path, [normalize_record(r) for r in load_jsonl(mcq_path)]))

    if not splits:
        raise SystemExit("Nothing to do: both --skip_oe and --skip_mcq are set.")

    total = sum(len(items) for _, _, items in splits)
    print(f"Total QA records: {total} across {len(splits)} split(s)")

    # ---- ffmpeg stream separation (resumable across all splits) ----
    # The flat-QA records use "video_id" / "video_path"; seprate_av() expects "id" /
    # "video_path", so normalize. Dedup videos by id to avoid re-extracting.
    temp_mapping_file = os.path.join(sub_root, "temp_av_mapping.json")
    av_data = []
    if os.path.exists(temp_mapping_file):
        av_data = load_jsonl(temp_mapping_file)
    av_mapping = {item["id"]: item for item in av_data}

    pending = {}
    for _, _, items in splits:
        for item in items:
            vid = item["video_id"]
            if vid not in av_mapping and vid not in pending:
                pending[vid] = {"id": vid, "video_path": item["video_path"]}

    print(f"Videos to separate: {len(pending)} (already done: {len(av_mapping)})")
    if pending:
        max_workers = min(args.max_workers, os.cpu_count() or 1)
        with open(temp_mapping_file, "a", encoding="utf-8") as f:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(seprate_av, item, sub_root)
                    for item in pending.values()
                ]
                for future in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Extracting AV",
                    mininterval=1.0,
                ):
                    vid, v_path, a_path = future.result()
                    if v_path and a_path:
                        av_mapping[vid] = {"id": vid, "v_path": v_path, "a_path": a_path}
                        f.write(json.dumps(av_mapping[vid]) + "\n")
                        f.flush()

    # ---- Assemble OpenAI-messages samples ----
    all_samples = []
    mcq_idx = 0
    for qa_type, _, items in splits:
        samples, mcq_idx = build_samples(
            items, av_mapping, args.dataset_name, sub_root, qa_type, mcq_idx_start=mcq_idx
        )
        print(f"  {qa_type}: {len(samples)} samples assembled")
        all_samples.extend(samples)

    print(f"Total assembled samples: {len(all_samples)}")
    random.shuffle(all_samples)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Written {len(all_samples)} samples to {args.output}")


if __name__ == "__main__":
    main()
