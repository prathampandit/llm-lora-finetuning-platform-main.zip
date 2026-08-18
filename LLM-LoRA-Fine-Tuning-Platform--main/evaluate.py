"""Evaluate a fine-tuned model on an instruction dataset."""

from __future__ import annotations

import argparse

from training.data_utils import load_jsonl_dataset


def build_prompt(example: dict) -> str:
    instruction = example.get("instruction", "")
    user_input = example.get("input", "")
    if user_input:
        return f"Instruction: {instruction}\nInput: {user_input}\nResponse:"
    return f"Instruction: {instruction}\nResponse:"


def evaluate_model(model_path: str, dataset_path: str, num_samples: int = 5) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    tokens = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )

    pipe = pipeline("text-generation", model=model, tokenizer=tokens, device_map="auto")
    dataset = load_jsonl_dataset(dataset_path)[:num_samples]
    matches = 0

    for sample in dataset:
        prompt = build_prompt(sample)
        response = pipe(prompt, max_new_tokens=128, do_sample=True, temperature=0.3)[0]["generated_text"]
        target = sample.get("output", "")
        if target.lower() in response.lower() or response.lower().find(target.lower()) != -1:
            matches += 1

    accuracy = matches / max(len(dataset), 1)
    return {
        "samples": len(dataset),
        "exact_or_partial_match_rate": round(accuracy, 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned LLM adapter.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset-path", type=str, default="data/sample_dataset.jsonl")
    parser.add_argument("--num-samples", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_model(args.model_path, args.dataset_path, args.num_samples)
    print(f"Evaluation summary: {result}")


if __name__ == "__main__":
    main()
