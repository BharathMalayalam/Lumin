"""
Dataset Preparation Script for dmitva/human_ai_generated_text
--------------------------------------------------------------
Downloads and formats the Hugging Face dataset 'dmitva/human_ai_generated_text'
into JSONL format suitable for LLM fine-tuning in Lumin.

Supports:
1. Fast HF Datasets Server REST API (resilient against large CSV download timeouts)
2. Standard Hugging Face `load_dataset`
"""

import os
import sys

# Force all Hugging Face datasets and cache to store strictly on D: drive
os.environ["HF_HOME"] = "D:/Lumin/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "D:/Lumin/hf_cache"
os.environ["HF_DATASETS_CACHE"] = "D:/Lumin/hf_cache/datasets"

import argparse
import json
import urllib.request
import urllib.parse
from pathlib import Path

def fetch_via_rest_api(repo_id, limit=5000, split="train"):
    print(f"Fetching dataset via HF Datasets Server REST API (limit: {limit})...")
    examples = []
    offset = 0
    batch_size = 100
    encoded_repo = urllib.parse.quote(repo_id, safe='')
    
    while len(examples) < limit:
        current_batch = min(batch_size, limit - len(examples))
        url = f"https://datasets-server.huggingface.co/rows?dataset={encoded_repo}&config=default&split={split}&offset={offset}&length={current_batch}"
        req = urllib.request.Request(url, headers={"User-Agent": "LuminDatasetFetcher/1.0"})
        
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                data = json.loads(response.read().decode('utf-8'))
                rows = data.get("rows", [])
                if not rows:
                    print("No more rows returned from HF REST API.")
                    break
                    
                for r in rows:
                    row_data = r.get("row", {})
                    instructions = row_data.get("instructions", "").strip()
                    ai_text = row_data.get("ai_text", "").strip()
                    human_text = row_data.get("human_text", "").strip()
                    
                    if not ai_text or not human_text:
                        continue
                        
                    if not instructions:
                        instructions = "Rewrite the following AI-generated draft into organic, human-written text."

                    examples.append({
                        "instruction": instructions,
                        "input": ai_text,
                        "output": human_text
                    })
                    
                offset += len(rows)
                print(f"Fetched {len(examples)}/{limit} examples...")
        except Exception as e:
            print(f"REST API fetch error at offset {offset}: {e}. Retrying with next batch...")
            offset += current_batch
            if offset > limit * 2:
                break
                
    return examples

def prepare_dataset(repo_id="dmitva/human_ai_generated_text", limit=5000, output_path="dataset.jsonl", split="train"):
    print(f"Preparing dataset '{repo_id}' (split: {split}, target limit: {limit})...")
    examples = []
    
    # Primary fast method: HF Datasets Server REST API
    try:
        examples = fetch_via_rest_api(repo_id, limit=limit, split=split)
    except Exception as e:
        print(f"REST API method failed: {e}. Falling back to standard load_dataset...")

    if not examples:
        from datasets import load_dataset
        print("Using standard load_dataset with streaming...")
        dataset = load_dataset(repo_id, split=split, streaming=True)
        count = 0
        for item in dataset:
            instructions = item.get("instructions", "").strip()
            ai_text = item.get("ai_text", "").strip()
            human_text = item.get("human_text", "").strip()
            
            if not ai_text or not human_text:
                continue
                
            if not instructions:
                instructions = "Rewrite the following AI-generated draft into organic, human-written text."

            examples.append({
                "instruction": instructions,
                "input": ai_text,
                "output": human_text
            })
            count += 1
            if count >= limit:
                break

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Writing {len(examples)} examples to {out_file.resolve()}...")
    with open(out_file, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Dataset preparation complete! File saved to {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare dmitva/human_ai_generated_text for LLM fine-tuning")
    parser.add_argument("--repo_id", type=str, default="dmitva/human_ai_generated_text", help="Hugging Face dataset repository ID")
    parser.add_argument("--limit", type=int, default=5000, help="Maximum examples to process")
    parser.add_argument("--output", type=str, default="dataset.jsonl", help="Output JSONL file path")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to use")
    
    args = parser.parse_args()
    prepare_dataset(repo_id=args.repo_id, limit=args.limit, output_path=args.output, split=args.split)
