
# ==========================================================
# MINI-DEEPSEEKMATH
# GRPO FROM SCRATCH + LoRA + Apple Silicon MPS
# ==========================================================

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn.functional as F
import platform
import time
import re
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from tqdm.auto import tqdm
from decimal import Decimal, InvalidOperation
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig
)
from peft import LoraConfig, get_peft_model, TaskType


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

SEED = 42

TRAIN_DATASET_SIZE = 200
NUM_TRAIN_SAMPLES = 20
NUM_TEST_SAMPLES = 50

MAX_NEW_TOKENS = 512
MAX_COMPLETION_LENGTH = 512

GROUP_SIZE = 4
NUM_EPOCHS = 1
GRPO_UPDATES = 2

LEARNING_RATE = 1e-5
BETA = 0.04
EPSILON = 0.2

LORA_RANK = 8
LORA_ALPHA = 16

RUN_NAME = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = Path("mini_deepseekmath_run") / RUN_NAME
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional: reuse previously generated baseline responses.
# Set to the CSV path only if model, prompts, test questions
# and generation settings were identical.
BASELINE_CACHE = None

torch.manual_seed(SEED)


# ==========================================================
# STEP 1: ENVIRONMENT SETUP
# ==========================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")

elif torch.cuda.is_available():
    device = torch.device("cuda")

else:
    device = torch.device("cpu")


print("Processor:", platform.machine())
print("PyTorch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
print("Using device:", device)


def synchronize():

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


def gpu_memory():

    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 1024**3

    elif device.type == "cuda":
        return torch.cuda.memory_allocated() / 1024**3

    return 0.0


# ==========================================================
# STEP 2: LOAD MODEL AND TOKENIZER
# ==========================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


dtype = (
    torch.float16
    if device.type in ["mps", "cuda"]
    else torch.float32
)


model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=dtype
)

model = model.to(device)

model.eval()


total_params = sum(
    p.numel() for p in model.parameters()
)

synchronize()

print("\nMODEL INFORMATION")

print("Model:", MODEL_NAME)
print("Vocabulary size:", len(tokenizer))
print("Padding token:", tokenizer.pad_token)
print("EOS token:", tokenizer.eos_token)
print("Total parameters:", total_params)
print("Precision:", model.dtype)
print("Device:", model.device)
print(f"GPU memory: {gpu_memory():.2f} GiB")


# ==========================================================
# STEP 3: TEXT GENERATION
# ==========================================================

def prepare_inputs(prompt):

    messages = [
        {"role": "user", "content": prompt}
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(device)

    return inputs


# Preserve the original model's stopping tokens
eos_token_id = model.generation_config.eos_token_id

if eos_token_id is None:
    eos_token_id = tokenizer.eos_token_id


# Deterministic evaluation configuration
eval_generation_config = GenerationConfig(
    max_new_tokens=MAX_NEW_TOKENS,
    do_sample=False,
    num_beams=1,
    use_cache=True,
    eos_token_id=eos_token_id,
    pad_token_id=tokenizer.pad_token_id
)


# Unrestricted sampling for GRPO
train_generation_config = GenerationConfig(
    max_new_tokens=MAX_COMPLETION_LENGTH,
    do_sample=True,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    repetition_penalty=1.0,
    num_beams=1,
    use_cache=True,
    eos_token_id=eos_token_id,
    pad_token_id=tokenizer.pad_token_id
)


@torch.no_grad()
def generate_response(prompt):

    inputs = prepare_inputs(prompt)

    outputs = model.generate(
        **inputs,
        generation_config=eval_generation_config
    )

    input_length = inputs.input_ids.shape[1]

    generated_tokens = outputs[0, input_length:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response, len(generated_tokens)


# ==========================================================
# STEP 4: DATASET PREPARATION
# ==========================================================

dataset = load_dataset(
    "openai/gsm8k",
    "main"
)


def extract_answer(answer):

    return (
        answer.split("####")[-1]
        .strip()
        .replace(",", "")
    )


def format_sample(sample):

    return {
        "prompt": (
            "Solve the following mathematical problem "
            "step by step.\n"
            "Your final line must be in the format "
            "#### number.\n"
            "Do not include units or extra text "
            "on the final line.\n\n"
            + sample["question"]
        ),

        "answer": extract_answer(sample["answer"])
    }


train_dataset = (
    dataset["train"]
    .shuffle(seed=SEED)
    .select(range(TRAIN_DATASET_SIZE))
)

test_dataset = (
    dataset["test"]
    .shuffle(seed=SEED)
    .select(range(NUM_TEST_SAMPLES))
)


train_dataset = train_dataset.map(
    format_sample,
    remove_columns=train_dataset.column_names
)

test_dataset = test_dataset.map(
    format_sample,
    remove_columns=test_dataset.column_names
)


print("\nDATASET INFORMATION")

print("Available training samples:", len(train_dataset))
print("Selected training samples:", NUM_TRAIN_SAMPLES)
print("Testing samples:", len(test_dataset))


# ==========================================================
# STEP 5: CORRECTED ANSWER EXTRACTION
# ==========================================================

def extract_prediction(response):

    number = (
        r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d+)?"
    )

    # Normalize escaped dollar signs
    response = response.replace(r"\$", "$")

    # Focus on the end of the response
    lines = [
        line.strip()
        for line in response.splitlines()
        if line.strip()
    ]

    if not lines:
        return None

    tail = "\n".join(lines[-4:])

    plain_tail = (
        tail.replace("**", "")
        .replace("__", "")
    )

    # ------------------------------------------------------
    # Format 1: #### 42
    # ------------------------------------------------------

    matches = re.findall(
        r"(?m)^[ \t]*####[ \t]*\$?(" +
        number +
        r")[ \t]*\.?[ \t]*$",
        plain_tail
    )

    if matches:
        return matches[-1].replace(",", "")

    # ------------------------------------------------------
    # Format 2: LaTeX boxed numerical answers
    # ------------------------------------------------------

    matches = re.findall(
        r"\\boxed\s*\{\s*\$?\s*(" +
        number +
        r")\s*\}",
        tail
    )

    if matches:
        return matches[-1].replace(",", "")

    # ------------------------------------------------------
    # Format 3: Bold numerical answers
    # ------------------------------------------------------

    matches = re.findall(
        r"\*\*\s*\$?\s*(" +
        number +
        r")\s*\*\*\s*[.!]?\s*$",
        tail
    )

    if matches:
        return matches[-1].replace(",", "")

    # ------------------------------------------------------
    # Format 4: Final answer: 42
    # ------------------------------------------------------

    matches = re.findall(
        r"(?i)(?:final\s+answer|answer)\s*"
        r"(?:is\s*:?\s*|:\s*)\$?\s*(" +
        number +
        r")\s*[.!]?\s*$",
        plain_tail
    )

    if matches:
        return matches[-1].replace(",", "")

    # ------------------------------------------------------
    # Format 5: Standalone numerical final line
    # ------------------------------------------------------

    last_line = (
        lines[-1]
        .replace("**", "")
        .replace("$", "")
        .strip()
        .removesuffix(".")
    )

    match = re.fullmatch(
        number,
        last_line
    )

    if match:
        return match.group(0).replace(",", "")

    # No identifiable final numerical answer
    return None


# ==========================================================
# COMPARE PREDICTED AND ACTUAL ANSWERS
# ==========================================================

def is_correct(predicted, actual):

    if predicted is None:
        return False

    try:

        predicted_number = Decimal(str(predicted))
        actual_number = Decimal(str(actual))

        return (
            predicted_number.is_finite()
            and actual_number.is_finite()
            and predicted_number == actual_number
        )

    except (InvalidOperation, ValueError, TypeError):

        return False


# ==========================================================
# REUSABLE EVALUATION FUNCTION
# ==========================================================

def evaluate(eval_dataset, label, cached_csv=None):

    model.eval()

    results = []

    correct_count = 0
    valid_count = 0
    total_tokens = 0

    cached_rows = None

    if cached_csv is not None:

        cached_rows = pd.read_csv(
            cached_csv,
            dtype={
                "prompt": str,
                "response": str,
                "actual": str
            },
            keep_default_na=False
        )

        # Verify that the cached questions match our test set
        if len(cached_rows) != len(eval_dataset):

            raise ValueError(
                "Cached baseline has a different sample count."
            )

        for i, sample in enumerate(eval_dataset):

            if cached_rows.iloc[i]["prompt"] != sample["prompt"]:

                raise ValueError(
                    "Cached baseline questions do not match."
                )

            if not is_correct(
                cached_rows.iloc[i]["actual"],
                sample["answer"]
            ):

                raise ValueError(
                    "Cached baseline ground truth does not match."
                )

    synchronize()

    start_time = time.perf_counter()

    for i, sample in enumerate(
        tqdm(eval_dataset, desc=label)
    ):

        prompt = sample["prompt"]
        actual = sample["answer"]

        if cached_rows is None:

            response, num_tokens = generate_response(prompt)

        else:

            response = cached_rows.iloc[i]["response"]

            num_tokens = int(
                cached_rows.iloc[i]["generated_tokens"]
            )

        predicted = extract_prediction(response)

        correct = is_correct(
            predicted,
            actual
        )

        correct_count += int(correct)
        valid_count += int(predicted is not None)
        total_tokens += num_tokens

        results.append({
            "prompt": prompt,
            "response": response,
            "predicted": predicted,
            "actual": actual,
            "correct": correct,
            "generated_tokens": num_tokens
        })

    synchronize()

    end_time = time.perf_counter()

    total = len(eval_dataset)

    metrics = {
        "model": label,
        "questions": total,
        "correct": correct_count,
        "accuracy": correct_count / total * 100,
        "extraction_rate": valid_count / total * 100,
        "average_tokens": total_tokens / total,
        "evaluation_time": (
            end_time - start_time
            if cached_rows is None
            else None
        ),
        "gpu_memory_gib": gpu_memory()
    }

    df = pd.DataFrame(results)

    filename = OUTPUT_DIR / f"{label}_results.csv"

    df.to_csv(
        filename,
        index=False
    )

    print(f"\n{label.upper()} EVALUATION")

    print("Questions:", total)
    print("Correct answers:", correct_count)
    print("Incorrect answers:", total - correct_count)
    print("Extraction failures:", total - valid_count)

    print(
        f"Accuracy: {metrics['accuracy']:.2f}%"
    )

    print(
        f"Extraction rate: "
        f"{metrics['extraction_rate']:.2f}%"
    )

    print(
        f"Average response length: "
        f"{metrics['average_tokens']:.2f} tokens"
    )

    if cached_rows is None:

        print(
            f"Evaluation time: "
            f"{metrics['evaluation_time']:.2f} seconds"
        )

    else:

        print("Evaluation used cached responses.")

    print(f"Current GPU memory: {gpu_memory():.2f} GiB")

    print("Results saved to:", filename)

    return metrics


# Evaluate original pretrained model
baseline_metrics = evaluate(
    test_dataset,
    "baseline",
    cached_csv=BASELINE_CACHE
)


if baseline_metrics["extraction_rate"] == 0:

    raise RuntimeError(
        "No baseline answers could be extracted. "
        "Inspect the saved responses before training."
    )


# ==========================================================
# STEP 6: APPLY LoRA
# ==========================================================

synchronize()

memory_before = gpu_memory()


lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0.0,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False
)


model = get_peft_model(
    model,
    lora_config,
    autocast_adapter_dtype=True
)


trainable_parameters = [
    p for p in model.parameters()
    if p.requires_grad
]


total_params = sum(
    p.numel()
    for p in model.parameters()
)


trainable_params = sum(
    p.numel()
    for p in trainable_parameters
)


frozen_params = total_params - trainable_params


assert trainable_params > 0

assert all(
    p.dtype == torch.float32
    for p in trainable_parameters
)


synchronize()

memory_after = gpu_memory()


print("\nLORA CONFIGURATION")

model.print_trainable_parameters()

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)
print("Frozen parameters:", frozen_params)

print(f"Memory before LoRA: {memory_before:.4f} GiB")
print(f"Memory after LoRA: {memory_after:.4f} GiB")


# ==========================================================
# STEP 7: REWARD FUNCTION
# ==========================================================

def compute_reward(response, actual):

    predicted = extract_prediction(response)

    return float(
        is_correct(predicted, actual)
    )


def compute_group_rewards(responses, actual):

    rewards = [
        compute_reward(response, actual)
        for response in responses
    ]

    return torch.tensor(
        rewards,
        dtype=torch.float32,
        device=device
    )


# ==========================================================
# STEP 8: GRPO IMPLEMENTATION FROM SCRATCH
# ==========================================================


# ----------------------------------------------------------
# 8.1: Generate group of responses
# ----------------------------------------------------------

@torch.no_grad()
def generate_group(prompt):

    inputs = prepare_inputs(prompt)

    prompt_length = inputs.input_ids.shape[1]

    sequences = []
    responses = []

    # Sequential generation to reduce memory consumption
    for _ in range(GROUP_SIZE):

        output = model.generate(
            **inputs,
            generation_config=train_generation_config
        )

        completion = output[0, prompt_length:]

        response = tokenizer.decode(
            completion,
            skip_special_tokens=True
        )

        sequences.append(output)
        responses.append(response)

    return sequences, responses, prompt_length


# ----------------------------------------------------------
# 8.2: Calculate relative advantages
# ----------------------------------------------------------

def compute_advantages(rewards):

    mean_reward = rewards.mean()

    std_reward = rewards.std(
        unbiased=False
    )

    advantages = (
        rewards - mean_reward
    ) / (std_reward + 1e-8)

    return advantages


# ----------------------------------------------------------
# 8.3: Calculate token log probabilities
# ----------------------------------------------------------

def get_log_probs(sequence, prompt_length):

    outputs = model(
        input_ids=sequence,
        use_cache=False
    )

    # Logits that predict generated completion tokens
    logits = outputs.logits[
        0, prompt_length - 1:-1, :
    ].float()

    target_tokens = sequence[
        0, prompt_length:
    ]

    if target_tokens.numel() == 0:

        raise RuntimeError(
            "Model generated an empty completion."
        )

    token_log_probs = -F.cross_entropy(
        logits,
        target_tokens,
        reduction="none"
    )

    return token_log_probs


# ----------------------------------------------------------
# 8.4: Old policy and reference policy probabilities
# ----------------------------------------------------------

@torch.no_grad()
def get_old_and_reference_log_probs(
    sequences,
    prompt_length
):

    # Calculate old policy probabilities before optimization
    old_log_probs = [
        get_log_probs(
            seq,
            prompt_length
        ).detach()

        for seq in sequences
    ]

    # Disable LoRA to recover the original reference policy
    with model.disable_adapter():

        reference_log_probs = [
            get_log_probs(
                seq,
                prompt_length
            ).detach()

            for seq in sequences
        ]

    return old_log_probs, reference_log_probs


# ----------------------------------------------------------
# 8.5: GRPO loss function
# ----------------------------------------------------------

def grpo_loss(
    current_log_probs,
    old_log_probs,
    reference_log_probs,
    advantage
):

    # Probability ratio
    ratio = torch.exp(
        current_log_probs - old_log_probs
    )

    # Unclipped policy objective
    objective1 = ratio * advantage

    # Clipped policy objective
    objective2 = torch.clamp(
        ratio,
        1 - EPSILON,
        1 + EPSILON
    ) * advantage

    # PPO-style clipped objective
    policy_objective = torch.minimum(
        objective1,
        objective2
    )

    # KL divergence estimator
    log_ratio = (
        reference_log_probs - current_log_probs
    )

    kl_divergence = (
        torch.expm1(log_ratio) - log_ratio
    )

    # Negative because the optimizer minimizes loss
    loss = -(
        policy_objective - BETA * kl_divergence
    ).mean()

    return loss


# ==========================================================
# STEP 9: GRPO TRAINING
# ==========================================================

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=0.0,
    foreach=False
)


small_train_dataset = train_dataset.select(
    range(NUM_TRAIN_SAMPLES)
)


training_history = []
rollout_history = []

informative_groups = 0

global_step = 0


# Evaluation mode disables dropout, not gradients
model.eval()

torch.manual_seed(SEED)

synchronize()

training_start = time.perf_counter()


print("\nSTARTING GRPO TRAINING")


for epoch in range(NUM_EPOCHS):

    progress = tqdm(
        small_train_dataset,
        desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}"
    )

    for step, sample in enumerate(progress):

        global_step += 1

        prompt = sample["prompt"]
        actual = sample["answer"]

        # --------------------------------------------------
        # 1. Generate group of responses
        # --------------------------------------------------

        sequences, responses, prompt_length = (
            generate_group(prompt)
        )

        # --------------------------------------------------
        # 2. Calculate rewards
        # --------------------------------------------------

        rewards = compute_group_rewards(
            responses,
            actual
        )

        # --------------------------------------------------
        # 3. Calculate relative advantages
        # --------------------------------------------------

        advantages = compute_advantages(
            rewards
        )

        reward_std = rewards.std(
            unbiased=False
        ).item()

        if reward_std > 0:

            informative_groups += 1

        # Save sampled responses for later analysis
        for i, response in enumerate(responses):

            rollout_history.append({
                "step": global_step,
                "response_id": i,
                "prompt": prompt,
                "response": response,
                "predicted": extract_prediction(response),
                "actual": actual,
                "reward": rewards[i].item(),
                "advantage": advantages[i].item()
            })

        # --------------------------------------------------
        # 4. Calculate old and reference probabilities
        # --------------------------------------------------

        old_log_probs, reference_log_probs = (
            get_old_and_reference_log_probs(
                sequences,
                prompt_length
            )
        )

        total_loss = 0.0

        # --------------------------------------------------
        # 5. Optimize policy
        # --------------------------------------------------

        for update in range(GRPO_UPDATES):

            optimizer.zero_grad(
                set_to_none=True
            )

            update_loss = 0.0

            # Process one completion at a time
            for i in range(GROUP_SIZE):

                current_log_probs = get_log_probs(
                    sequences[i],
                    prompt_length
                )

                loss = grpo_loss(
                    current_log_probs,
                    old_log_probs[i],
                    reference_log_probs[i],
                    advantages[i]
                )

                # Average loss across response group
                loss = loss / GROUP_SIZE

                if not torch.isfinite(loss).item():

                    raise RuntimeError(
                        "Non-finite GRPO loss detected."
                    )

                # Backpropagation
                loss.backward()

                update_loss += loss.item()

                del current_log_probs, loss

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                max_norm=1.0,
                error_if_nonfinite=True
            )

            # Update LoRA parameters
            optimizer.step()

            total_loss += update_loss

        optimizer.zero_grad(set_to_none=True)

        # --------------------------------------------------
        # 6. Calculate training statistics
        # --------------------------------------------------

        average_loss = total_loss / GRPO_UPDATES

        mean_reward = rewards.mean().item()

        extraction_rate = sum(
            extract_prediction(response) is not None
            for response in responses
        ) / GROUP_SIZE * 100

        training_history.append({
            "epoch": epoch + 1,
            "step": global_step,
            "loss": average_loss,
            "mean_reward": mean_reward,
            "reward_std": reward_std,
            "extraction_rate": extraction_rate,
            "gradient_norm": grad_norm.item(),
            "gpu_memory_gib": gpu_memory()
        })

        progress.set_postfix({
            "loss": f"{average_loss:.4f}",
            "reward": f"{mean_reward:.2f}",
            "reward_std": f"{reward_std:.2f}",
            "extracted": f"{extraction_rate:.0f}%",
            "memory": f"{gpu_memory():.2f} GiB"
        })

        # --------------------------------------------------
        # 7. Save training statistics
        # --------------------------------------------------

        pd.DataFrame(training_history).to_csv(
            OUTPUT_DIR / "grpo_training_history.csv",
            index=False
        )

        pd.DataFrame(rollout_history).to_csv(
            OUTPUT_DIR / "grpo_rollouts.csv",
            index=False
        )

        # --------------------------------------------------
        # 8. Save periodic LoRA checkpoints
        # --------------------------------------------------

        if global_step % 5 == 0:

            checkpoint_path = (
                OUTPUT_DIR
                / "checkpoints"
                / f"step_{global_step}"
            )

            model.save_pretrained(
                checkpoint_path
            )

        # Release unnecessary tensors
        del sequences
        del responses
        del old_log_probs
        del reference_log_probs
        del rewards
        del advantages

    print(f"\nEpoch {epoch + 1} completed.")


synchronize()

training_end = time.perf_counter()

training_time = training_end - training_start


print("\nGRPO TRAINING COMPLETED")

print(
    f"Training time: "
    f"{training_time / 60:.2f} minutes"
)

print(
    "Informative reward groups:",
    informative_groups
)

print(
    "Total reward groups:",
    global_step
)


if informative_groups == 0:

    print(
        "WARNING: All groups had identical rewards. "
        "No reward-based relative learning signal "
        "was available."
    )


# ==========================================================
# SAVE TRAINED MODEL
# ==========================================================

model_path = OUTPUT_DIR / "mini-deepseekmath-grpo"

model.save_pretrained(model_path)

tokenizer.save_pretrained(model_path)


history_df = pd.DataFrame(training_history)

history_df.to_csv(
    OUTPUT_DIR / "grpo_training_history.csv",
    index=False
)

print("\nTrained adapters saved to:", model_path)


# ==========================================================
# STEP 10: FINAL EVALUATION
# ==========================================================

grpo_metrics = evaluate(
    test_dataset,
    "grpo"
)


# ==========================================================
# COMPARE BASELINE VS GRPO
# ==========================================================

comparison_df = pd.DataFrame([
    baseline_metrics,
    grpo_metrics
])


comparison_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)


improvement = (
    grpo_metrics["accuracy"]
    - baseline_metrics["accuracy"]
)


print("\nFINAL MODEL COMPARISON")

print(
    comparison_df.to_string(
        index=False
    )
)

print(
    f"\nBaseline accuracy: "
    f"{baseline_metrics['accuracy']:.2f}%"
)

print(
    f"GRPO accuracy: "
    f"{grpo_metrics['accuracy']:.2f}%"
)

print(
    f"Accuracy change: "
    f"{improvement:+.2f} percentage points"
)

print(
    f"Training time: "
    f"{training_time / 60:.2f} minutes"
)


# ==========================================================
# VISUALIZE TRAINING LOSS
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history_df["step"],
    history_df["loss"],
    marker="o"
)

plt.xlabel("Training step")
plt.ylabel("GRPO loss")
plt.title("GRPO Training Loss")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_loss.png",
    dpi=200
)

plt.close()


# ==========================================================
# VISUALIZE MEAN REWARD
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history_df["step"],
    history_df["mean_reward"],
    marker="o",
    label="Mean reward"
)

plt.plot(
    history_df["step"],
    history_df["mean_reward"].rolling(
        window=5,
        min_periods=1
    ).mean(),
    label="Moving average"
)

plt.xlabel("Training step")
plt.ylabel("Mean reward")
plt.title("GRPO Training Reward")
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_reward.png",
    dpi=200
)

plt.close()


# ==========================================================
# VISUALIZE ACCURACY COMPARISON
# ==========================================================

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Baseline", "GRPO"],
    [
        baseline_metrics["accuracy"],
        grpo_metrics["accuracy"]
    ]
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

plt.ylabel("Accuracy (%)")
plt.title("Baseline vs GRPO Accuracy")
plt.ylim(0, 110)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "accuracy_comparison.png",
    dpi=200
)

plt.close()


# ==========================================================
# VISUALIZE ANSWER EXTRACTION RATE
# ==========================================================

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Baseline", "GRPO"],
    [
        baseline_metrics["extraction_rate"],
        grpo_metrics["extraction_rate"]
    ]
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

plt.ylabel("Extraction rate (%)")
plt.title("Answer Extraction Rate")
plt.ylim(0, 110)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "extraction_comparison.png",
    dpi=200
)

plt.close()


print("\nALL STEPS COMPLETED")

print(
    "Results directory:",
    OUTPUT_DIR.resolve()
)
