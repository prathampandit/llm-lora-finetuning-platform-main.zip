"""Training configuration for the QLoRA fine-tuning pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    model_name: str = "mistralai/Mistral-3.1-3B-Instruct"
    dataset_path: str = "data/sample_dataset.jsonl"
    output_dir: str = "outputs/mistral_qlora"
    max_seq_length: int = 1024
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    logging_steps: int = 10
    warmup_ratio: float = 0.03
