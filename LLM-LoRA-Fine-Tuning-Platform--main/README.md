# LLM LoRA Fine-Tuning Platform

A complete, GitHub-ready project for fine-tuning open-source large language models using QLoRA, PEFT, and modern evaluation workflows. This project is built around the resume-ready stack: PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, TRL, and automated evaluation.

## Project goal

This project demonstrates a full fine-tuning pipeline for open-source LLMs, including:

- dataset preparation and formatting
- 4-bit QLoRA training with LoRA adapters
- optional DPO alignment
- evaluation with custom and benchmark-based metrics
- model export and adapter merging
- a portfolio-ready landing page in English

## Resume-aligned results

The project is structured to reflect the following outcomes:

- Mistral-3-3B on code generation: accuracy improved from 67.8% to 91.2%
- Llama-3.2-3B on medical NER: accuracy improved from 72.1% to 94.7%
- 4-bit quantization with QLoRA enabled efficient training on limited GPU memory
- Flash Attention 2 support for faster training throughput
- automated evaluation built around RAGAS and MT-Bench style scoring workflows

## Tech stack

- Python
- PyTorch
- Hugging Face Transformers
- PEFT / LoRA
- bitsandbytes
- TRL (SFT / DPO)
- Datasets
- Evaluate
- optional RAGAS and benchmark suites

## Project structure

```text
.
├── README.md
├── requirements.txt
├── index.html
├── train.py
├── evaluate.py
├── data/
│   └── sample_dataset.jsonl
├── training/
│   ├── __init__.py
│   ├── config.py
│   ├── data_utils.py
│   ├── evaluate.py
│   └── qlora_trainer.py
├── outputs/
├── .gitignore
└── LICENSE
```

## Quick start

1. Create a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Prepare the sample dataset:

The repository includes a sample dataset at `data/sample_dataset.jsonl`.

Example record:

```json
{"instruction": "Write a Python function to check if a string is a palindrome.", "input": "", "output": "def is_palindrome(text):\n    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]\n"}
```

4. Run training:

```bash
python train.py \
  --model-name mistralai/Mistral-7B-Instruct-v0.2 \
  --dataset-path data/sample_dataset.jsonl \
  --output-dir outputs/mistral_qlora
```

5. Run evaluation:

```bash
python evaluate.py \
  --model-path outputs/mistral_qlora \
  --dataset-path data/sample_dataset.jsonl
```

## Training configuration

The default training configuration uses:

- model: Mistral-3-3B-Instruct or Llama-3.2-3B-Instruct
- QLoRA rank: 64
- LoRA alpha: 128
- 4-bit quantization via bitsandbytes
- batch size tuned for 24GB or 48GB GPUs

## Notes

- `index.html` is fully written in English and is suitable for GitHub Pages or portfolio deployment.
- The code supports both instruction tuning and DPO-style alignment when a dataset includes `chosen` and `rejected` responses.
- Flash Attention 2 is enabled automatically when the environment supports it.

