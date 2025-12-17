import gc
import re
from typing import Dict, List

import matplotlib.pyplot as plt
import scienceplots
import torch
from datasets import Dataset, load_dataset
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)

BIG_BENCH_HARD_ID = "lukaemon/bbh"

MODEL_IDS = [
    "ByteDance/Ouro-2.6B",
]
RECURSION_DEPTH = [1, 2, 4, 8]

BBH_SUBSETS = [
    "boolean_expressions",
    "web_of_lies",
]


def prepare_model(model_id: str, depth: int):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if getattr(config, "total_ut_steps", 0) > 0:
        config.total_ut_steps = depth

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.generation_config = GenerationConfig.from_model_config(model.config)
    model.generation_config.use_cache = False

    if torch.cuda.is_available():
        model.to("cuda")

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def prepare_dataset(subset: str) -> Dataset:
    dataset: Dataset = load_dataset(BIG_BENCH_HARD_ID, subset, split="test")  # type: ignore

    def format_row(row: Dict[str, str]) -> Dict[str, str]:
        row["formatted_input"] = row["input"] + "\nAnswer:"
        return row

    dataset = dataset.map(format_row)
    return dataset


def extract_answer(text: str, subset: str) -> str:
    text = text.split("Answer:")[-1].strip()

    text = text.lower()

    text = text.replace(".", " ").replace(",", " ")
    words = text.split()
    for word in reversed(words):
        if word in ["true", "yes"]:
            return "true"
        if word in ["false", "no"]:
            return "false"
    return "n/a"


def main():
    print("Loading datasets...")
    datasets = {subset: prepare_dataset(subset) for subset in BBH_SUBSETS}

    # results[model_id][depth] = average_accuracy
    final_results = {}

    for model_id in MODEL_IDS:
        final_results[model_id] = {}

        for depth in RECURSION_DEPTH:
            print(f"Evaluating {model_id} with depth {depth}...")
            model, tokenizer = prepare_model(model_id=model_id, depth=depth)

            subset_accuracies = []

            for subset_name, dataset in datasets.items():
                correct = 0
                total = 0

                for row in tqdm(dataset, desc=f"{subset_name}", leave=False):
                    prompt = row["formatted_input"]
                    target = row["target"]

                    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=5,
                            pad_token_id=tokenizer.pad_token_id,
                            do_sample=False,
                        )

                    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

                    prediction = extract_answer(output_text, subset_name)
                    normalized_target = extract_answer("Answer: " + target, subset_name)

                    if prediction == normalized_target:
                        correct += 1
                    total += 1

                acc = correct / total if total > 0 else 0
                subset_accuracies.append(acc)
                print(f"  -> {subset_name}: {acc:.2%}")

            avg_acc = sum(subset_accuracies) / len(subset_accuracies)
            final_results[model_id][depth] = avg_acc
            print(f"Model {model_id} Depth {depth} AVG: {avg_acc:.2%}\n")

            del model
            del tokenizer
            torch.cuda.empty_cache()

    plot_results(final_results)


def plot_results(results: Dict[str, Dict[int, float]]):
    plt.style.use("science")

    plt.figure(figsize=(8, 6), dpi=150)

    markers = ["o", "s", "^", "D"]

    for i, (model_id, depths_data) in enumerate(results.items()):
        depths = sorted(depths_data.keys())
        accuracies = [depths_data[d] for d in depths]

        short_name = model_id.split("/")[-1]
        plt.plot(
            depths,
            accuracies,
            label=short_name,
            marker=markers[i],
            linewidth=2,
        )

    plt.title("BBH Performance vs Recursion Depth")
    plt.xlabel("Recursion Depth")
    plt.ylabel("Average Accuracy")
    plt.xticks(RECURSION_DEPTH)
    plt.legend()
    plt.grid(True, which="major", linestyle="--", alpha=0.7)

    output_filename = "assets/ouro_bbh_results.png"
    plt.savefig(output_filename)
    print(f"Plot saved to {output_filename}")
    plt.show()


if __name__ == "__main__":
    main()
