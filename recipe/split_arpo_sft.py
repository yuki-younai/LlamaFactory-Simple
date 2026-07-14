#!/usr/bin/env python3
"""
Split ARPO-SFT-54K dataset into search-only and math-only subsets.
Criterion: if any assistant (gpt) message contains <search>, it's search data;
           otherwise if it contains <python>, it's math data.
"""
import json
import os

INPUT_FILE = "/apdcephfs_hldy/share_304318596/weiyangguo/Datasets/ARPO-SFT-54K/final_5w4_still.jsonl"
OUTPUT_DIR = "/apdcephfs/private_weiyangguo/Agent-RL/LlamaFactory-Simple/data"

SEARCH_OUT = os.path.join(OUTPUT_DIR, "arpo_sft_search.jsonl")
MATH_OUT = os.path.join(OUTPUT_DIR, "arpo_sft_math.jsonl")

search_count = 0
math_count = 0
neither_count = 0

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(INPUT_FILE, "r") as fin, \
     open(SEARCH_OUT, "w") as f_search, \
     open(MATH_OUT, "w") as f_math:

    for line in fin:
        data = json.loads(line)
        convs = data.get("conversations", [])
        
        is_search = False
        is_math = False
        
        for msg in convs:
            if msg.get("from") == "gpt":
                val = msg.get("value", "")
                if "<search>" in val:
                    is_search = True
                if "<python>" in val:
                    is_math = True
                break
        
        if is_search:
            f_search.write(line)
            search_count += 1
        elif is_math:
            f_math.write(line)
            math_count += 1
        else:
            neither_count += 1

print(f"Split complete:")
print(f"  Search: {search_count} -> {SEARCH_OUT}")
print(f"  Math:   {math_count} -> {MATH_OUT}")
print(f"  Neither (skipped): {neither_count}")
print(f"  Total: {search_count + math_count + neither_count}")
