"""Core QLoRA training pipeline for instruction-tuned language models."""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Tuple

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

from .config import TrainingConfig
from .data_utils import load_jsonl_dataset


def create_qlora_model(model_name: str, config: TrainingConfig) -> Any:
    """Create a 4-bit quantized causal LM with LoRA adapters."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        use_safetensors=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=target_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    return get_peft_model(model, lora_config)


def _build_training_args(config: TrainingConfig) -> TrainingArguments:
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16
    return TrainingArguments(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        logging_steps=config.logging_steps,
        save_strategy="epoch",
        save_total_limit=2,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="paged_adamw_32bit",
        bf16=bf16,
        fp16=fp16,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        report_to=[]
    )


def run_training_pipeline(config: TrainingConfig) -> Dict[str, Any]:
    """Run a full fine-tuning pipeline for a local instruction dataset."""
    os.makedirs(config.output_dir, exist_ok=True)

    dataset = load_jsonl_dataset(config.dataset_path)
    if len(dataset) == 0:
        raise ValueError(f"Dataset at {config.dataset_path} is empty.")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = create_qlora_model(config.model_name, config)

    training_args = _build_training_args(config)
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        packing=False,
    )

    trainer.train()
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)

    return {
        "model_dir": config.output_dir,
        "train_samples": len(dataset),
        "status": "training_complete",
    }


__all__ = [
    "TrainingConfig",
    "create_qlora_model",
    "run_training_pipeline",
]
