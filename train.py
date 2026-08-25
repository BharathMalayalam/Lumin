"""
Fine-tuning Script for LLMs on 'dmitva/human_ai_generated_text' using QLoRA / PEFT
----------------------------------------------------------------------------------
NOTE: This script fine-tunes a Qwen base model (Qwen2.5-0.5B-Instruct by default),
NOT Mistral. It is kept as 'train.py' for clarity.

Requirements:
    pip install trl peft transformers datasets accelerate bitsandbytes

Usage:
    python train.py --model_path Qwen/Qwen2.5-0.5B-Instruct --dataset dataset.jsonl --output_dir D:/Lumin/fine_tuned_model
"""

import os
import sys

# Force all Hugging Face models, cache, and datasets to store strictly on D: drive
os.environ["HF_HOME"] = "D:/Lumin/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "D:/Lumin/hf_cache"
os.environ["HF_DATASETS_CACHE"] = "D:/Lumin/hf_cache/datasets"

import shutil
import argparse
from pathlib import Path
from datasets import load_dataset
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import LoraConfig, prepare_model_for_kbit_training
try:
    from trl import SFTTrainer, SFTConfig
    HAS_SFT_CONFIG = True
except ImportError:
    from trl import SFTTrainer
    from transformers import TrainingArguments
    HAS_SFT_CONFIG = False

def get_free_disk_space_gb(path_str):
    try:
        total, used, free = shutil.disk_usage(path_str)
        return free / (1024 ** 3)
    except Exception:
        return 50.0

def prepare_local_weights(local_dir):
    local_path = Path(local_dir)
    if local_path.exists():
        safetensors = local_path / "consolidated.safetensors"
        model_safetensors = local_path / "model.safetensors"
        if safetensors.exists() and not model_safetensors.exists():
            print("Creating symlink/alias model.safetensors -> consolidated.safetensors...")
            try:
                os.symlink(safetensors, model_safetensors)
            except Exception:
                import shutil
                shutil.copyfile(safetensors, model_safetensors)

def train():
    parser = argparse.ArgumentParser(description="Fine-tune LLM for Human Rewriting")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-0.5B-Instruct", help="Base model path or HF model ID")
    parser.add_argument("--hf_dataset", type=str, default="dmitva/human_ai_generated_text", help="Hugging Face dataset repository ID")
    parser.add_argument("--dataset", type=str, default="dataset.jsonl", help="Local JSONL dataset path")
    parser.add_argument("--limit", type=int, default=5000, help="Limit number of dataset rows for training (0 for all)")
    parser.add_argument("--output_dir", type=str, default="D:/Lumin/fine_tuned_model", help="Output directory for fine-tuned weights")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Per device train batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    args = parser.parse_args()

    # Load dataset
    if Path(args.dataset).exists():
        print(f"Loading local dataset from {args.dataset}...")
        raw_dataset = load_dataset("json", data_files=args.dataset)
        train_data = raw_dataset["train"]
        if args.limit > 0 and args.limit < len(train_data):
            train_data = train_data.select(range(args.limit))
    else:
        print(f"Loading Hugging Face dataset '{args.hf_dataset}'...")
        raw_dataset = load_dataset(args.hf_dataset, split="train")
        if args.limit > 0:
            raw_dataset = raw_dataset.select(range(min(args.limit, len(raw_dataset))))
        train_data = raw_dataset

    print(f"Dataset loaded with {len(train_data)} examples.")

    # Base model source selection
    model_source = args.model_path
    local_path = Path(args.model_path)
    if local_path.exists():
        weights_exist = (local_path / "model.safetensors").exists() or (local_path / "consolidated.safetensors").exists()
        if weights_exist:
            prepare_local_weights(args.model_path)
            model_source = str(local_path)
    
    # Check disk space if pulling 7B model
    if "7B" in model_source or "7b" in model_source:
        free_space = get_free_disk_space_gb("C:/")
        print(f"Available disk space: {free_space:.2f} GB")
        if free_space < 14.0:
            print("[!] Insufficient disk space for 7B model (~14GB required).")
            print("Switching base model to lightweight 'Qwen/Qwen2.5-0.5B-Instruct' (~900MB required)...")
            model_source = "Qwen/Qwen2.5-0.5B-Instruct"

    is_cuda_available = torch.cuda.is_available()
    print(f"Training device: {'CUDA GPU' if is_cuda_available else 'CPU'}")
    print(f"Base model: {model_source}")

    # Quantization & Model Loading Setup
    load_kwargs = {}
    if is_cuda_available:
        print("Configuring 4-bit QLoRA quantization for GPU...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
        load_kwargs["quantization_config"] = bnb_config
        load_kwargs["device_map"] = "auto"
    else:
        print("Running in CPU mode...")
        load_kwargs["dtype"] = torch.float32
        load_kwargs["device_map"] = "cpu"

    print(f"Loading tokenizer for {model_source}...")
    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)

    if tokenizer.pad_token_id is None or tokenizer.pad_token_id < 0:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 2

    print(f"Loading model architecture from {model_source}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        trust_remote_code=True,
        **load_kwargs
    )

    if is_cuda_available:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    def formatting_prompts_func(example):
        inst = example.get('instructions') or example.get('instruction') or ''
        draft = example.get('ai_text') or example.get('input') or ''
        target = example.get('human_text') or example.get('output') or ''

        if isinstance(inst, list):
            output_texts = []
            for i in range(len(inst)):
                i_inst = inst[i] if inst[i] else "Rewrite the following AI-generated text to be organic and human."
                i_draft = draft[i] if isinstance(draft, list) else draft
                i_target = target[i] if isinstance(target, list) else target
                formatted = f"<|im_start|>user\n{i_inst}\n\nDraft:\n{i_draft}<|im_end|>\n<|im_start|>assistant\n{i_target}<|im_end|>"
                output_texts.append(formatted)
            return output_texts
        else:
            i_inst = inst if inst else "Rewrite the following AI-generated text to be organic and human."
            return f"<|im_start|>user\n{i_inst}\n\nDraft:\n{draft}<|im_end|>\n<|im_start|>assistant\n{target}<|im_end|>"

    if HAS_SFT_CONFIG:
        training_args = SFTConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=4 if is_cuda_available else 1,
            optim="paged_adamw_8bit" if is_cuda_available else "adamw_torch",
            save_steps=50,
            logging_steps=10,
            learning_rate=args.learning_rate,
            weight_decay=0.001,
            fp16=is_cuda_available,
            max_grad_norm=0.3,
            max_steps=-1,
            warmup_ratio=0.03,
            group_by_length=True,
            lr_scheduler_type="constant",
            use_cpu=not is_cuda_available,
            max_length=1024,
            dataset_text_field="text"
        )

        trainer = SFTTrainer(
            model=model,
            train_dataset=train_data,
            peft_config=peft_config,
            formatting_func=formatting_prompts_func,
            processing_class=tokenizer,
            args=training_args
        )
    else:
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=4 if is_cuda_available else 1,
            optim="paged_adamw_8bit" if is_cuda_available else "adamw_torch",
            save_steps=50,
            logging_steps=10,
            learning_rate=args.learning_rate,
            weight_decay=0.001,
            fp16=is_cuda_available,
            max_grad_norm=0.3,
            max_steps=-1,
            warmup_ratio=0.03,
            group_by_length=True,
            lr_scheduler_type="constant",
            use_cpu=not is_cuda_available
        )

        trainer = SFTTrainer(
            model=model,
            train_dataset=train_data,
            peft_config=peft_config,
            formatting_func=formatting_prompts_func,
            tokenizer=tokenizer,
            args=training_args
        )

    print("Starting fine-tuning training loop...")
    trainer.train()

    print(f"Saving fine-tuned model checkpoint and tokenizer to {args.output_dir}...")
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Fine-tuning completed successfully!")

if __name__ == "__main__":
    train()
