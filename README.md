# Mini-DeepSeekMath

A lightweight implementation of Group Relative Policy Optimization
(GRPO) for mathematical reasoning in small language models.

Built using PyTorch and LoRA, inspired by DeepSeekMath and designed
to run locally on consumer hardware without expensive GPU infrastructure.

## Features

- GRPO implemented from scratch without `GRPOTrainer`
- Parameter-efficient fine-tuning using LoRA
- Rule-based mathematical reward function
- Group-relative advantage estimation
- Token-level policy optimization
- KL divergence regularization
- Automatic checkpoint saving
- Baseline and fine-tuned model evaluation
- Apple Silicon GPU acceleration

## Architecture

```text
Qwen2.5-0.5B-Instruct
          |
      LoRA Adapters
          |
    Response Sampling
          |
    Reward Computation
          |
   Relative Advantages
          |
      GRPO Loss
          |
    Policy Optimization
```

## Configuration

| Parameter | Value |
|---|---|
| Model | Qwen2.5-0.5B-Instruct |
| Dataset | GSM8K |
| Training Samples | 20 |
| Evaluation Samples | 50 |
| Group Size | 4 |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| Learning Rate | 1e-5 |
| KL Coefficient | 0.04 |
| Clipping Threshold | 0.2 |
| Maximum Completion Length | 512 |
| Epochs | 1 |
| Optimizer | AdamW |

## Getting Started

### Clone the repository

```bash
git clone https://github.com/namitlakhchowra/Mini-DeepSeekMath.git
cd Mini-DeepSeekMath
```

### Install dependencies

```bash
uv sync
```

### Run

```bash
uv run main.py
```

The model and dataset are downloaded automatically.

## Project Structure

```text
Mini-DeepSeekMath/
├── main.py
├── pyproject.toml
├── uv.lock
└── mini_deepseekmath_run/
    └── 20261129_005741/
```

Each training run stores evaluation results, sampled responses,
training statistics and model checkpoints in a timestamped directory.

## Hardware

- MacBook Air M5
- 16 GB Unified Memory
- PyTorch MPS Backend
- FP16 base model weights
- FP32 LoRA adapters

The original model weights remain frozen throughout training.
Only the LoRA parameters are updated.

The implementation also supports CUDA and CPU execution.

## Tech Stack

Python · PyTorch · Hugging Face Transformers · PEFT ·
Hugging Face Datasets · Pandas · Matplotlib · uv

