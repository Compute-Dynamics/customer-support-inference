"""Run the paired Response Generation pilot."""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from customer_support_inference.benchmarks.output_length_scaling import MODEL_ID, inter_token_stats
from customer_support_inference.benchmarks.response_generation_data import CASES
from customer_support_inference.benchmarks.runner import PlannedRequest, measured, run_experiment, write_json

ROOT = Path("experiments/level-2-real-world-workloads/response-generation")
MAX_TOKENS = 512
REPS = 5
SEED = 41
GRADING_SEED = 62
INSTRUCTION = (
    "Write a customer-facing reply that addresses the issue, explains what support did, "
    "and gives all applicable next steps and time limits. Use only the ticket, case record, "
    "and policy below. Keep all relevant constraints and do not invent facts or promises. "
    "Return only the reply."
)
STYLES = {
    "detailed": "Write a detailed reply. Explain each relevant step and policy in full sentences.",
    "concise": "Write a concise reply. Use the fewest words that preserve every required fact and next step.",
}


def build_plan():
    rng = random.Random(SEED)
    plan = []
    for phase, reps in (("warmup", 1), ("measured", REPS)):
        for rep in range(reps):
            tickets = list(CASES)
            rng.shuffle(tickets)
            for position, ticket in enumerate(tickets):
                variants = list(STYLES)
                if (position + rep) % 2:
                    variants.reverse()
                plan.extend(
                    PlannedRequest(phase, {"ticket": ticket, "variant": variant, "rep": rep})
                    for variant in variants
                )
    return plan


def write_grading_packet(run_dir, rows):
    groups = {}
    for row in measured(rows):
        if "error" not in row:
            groups.setdefault((row["ticket"], row["text"]), []).append(
                {k: row[k] for k in ("ticket", "variant", "rep")}
            )
    entries = list(groups.items())
    random.Random(GRADING_SEED).shuffle(entries)
    packet = []
    key = {}
    for index, ((ticket, reply), requests) in enumerate(entries, 1):
        blind_id = f"R{index:02}"
        packet.append({"id": blind_id, "reply": reply, **CASES[ticket]})
        key[blind_id] = requests
    write_json(run_dir / "grading-packet.json", packet)
    write_json(run_dir / "grading-key.json", key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    from customer_support_inference.backends.mlx_backend import MLXBackend
    from customer_support_inference.benchmarks.input_length_scaling import encode

    backend = MLXBackend(MODEL_ID)
    backend.load()
    inputs = {}
    for ticket, case in CASES.items():
        inputs[ticket] = {}
        context = "\n".join(f"{source.title()}: {text}" for source, text in case["sources"].items())
        for variant, style in STYLES.items():
            prompt = backend.build_prompt([{"role": "user", "content": f"{INSTRUCTION}\n{style}\n\n{context}"}])
            inputs[ticket][variant] = {
                "prompt": prompt, "prompt_tokens": len(encode(backend.tokenizer, prompt)),
            }

    def execute(request):
        item = inputs[request.params["ticket"]][request.params["variant"]]
        try:
            result = backend.generate(item["prompt"], MAX_TOKENS)
        except RuntimeError as error:
            return {"error": str(error)}
        if result.prompt_tokens != item["prompt_tokens"]:
            raise ValueError("MLX prompt token count differs from the manifest")
        return {**result.to_dict(), **inter_token_stats(result.token_times_ms)}

    def progress(index, total, row):
        print(f"{row['phase']} {index + 1}/{total}", flush=True)

    source = Path(__file__)
    config = {
        "benchmark": "response_generation", "model_id": MODEL_ID, "backend": backend.name,
        "max_tokens": MAX_TOKENS, "sampling": "mlx-lm default (greedy)", "enable_thinking": False,
        "concurrency": 1, "warmup_per_cell": 1, "reps": REPS, "seed": SEED,
        "grading_seed": GRADING_SEED, "instruction": INSTRUCTION, "styles": STYLES,
        "cases": CASES, "inputs": inputs,
        "sources_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (source, source.with_name("response_generation_data.py"),
                         source.with_name("output_length_scaling.py"))
        },
    }
    run_dir, rows = run_experiment(backend, config, build_plan(), execute, args.out, progress)
    write_grading_packet(run_dir, rows)
    print(run_dir, flush=True)


if __name__ == "__main__":
    main()
