"""Train a QLoRA-tuned language model from a JSONL instruction dataset."""

from __future__ import annotations

import argparse

from training.config import TrainingConfig
from training.qlora_trainer import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LLM with QLoRA using PEFT and TRL.")
    parser.add_argument("--model-name", type=str, default="mistralai/Mistral-3.1-3B-Instruct")
    parser.add_argument("--dataset-path", type=str, default="data/sample_dataset.jsonl")
    parser.add_argument("--output-dir", type=str, default="outputs/mistral_qlora")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        model_name=args.model_name,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
    )

    print(f"Starting training for model: {config.model_name}")
    result = run_training_pipeline(config)
    print(f"Training finished successfully: {result}")


if __name__ == "__main__":
    main()
