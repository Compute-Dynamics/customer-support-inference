"""Run the WL-03 paired support-conversation pilot."""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from customer_support_inference.benchmarks.output_length_scaling import MODEL_ID
from customer_support_inference.benchmarks.runner import (
    PlannedRequest,
    interleaved_cells,
    measured,
    run_experiment,
    write_json,
)
from customer_support_inference.benchmarks.summarization_data import CASES, NEUTRAL_EXCHANGES

ROOT = Path("experiments/level-2-real-world-workloads/summarization")
VARIANTS = ("short", "prefix", "distributed")
MAX_TOKENS = 96
REPS = 5
SEED = 31
GRADING_SEED = 73
INSTRUCTION = (
    "Summarize this customer support conversation in at most three sentences. "
    "Include the issue, what support verified or did, and any remaining customer actions or deadlines. "
    "Use only facts stated in the conversation. Return only the summary."
)


def build_inputs(backend, encode):
    neutral = [f"Customer: {question}\nAgent: {reply}" for question, reply in NEUTRAL_EXCHANGES]
    inputs = []
    for case, evidence in CASES.items():
        evidence_turns = [turn for turn, _ in evidence]
        for variant in VARIANTS:
            if variant == "short":
                turns = evidence_turns
            elif variant == "prefix":
                turns = neutral + evidence_turns
            else:
                block = len(neutral) // len(evidence_turns)
                turns = [
                    turn
                    for i, evidence_turn in enumerate(evidence_turns)
                    for turn in [*neutral[i * block : (i + 1) * block], evidence_turn]
                ]
            if [turn for turn in turns if turn in evidence_turns] != evidence_turns:
                raise ValueError(f"{case}/{variant}: evidence changed")
            if variant != "short" and [turn for turn in turns if turn not in evidence_turns] != neutral:
                raise ValueError(f"{case}/{variant}: neutral exchanges changed")
            transcript = "\n".join(turns)
            prompt = backend.build_prompt([{"role": "user", "content": INSTRUCTION + "\n\n" + transcript}])
            prompt_tokens = len(encode(backend.tokenizer, prompt))
            spans = []
            for index, (turn, fact) in enumerate(evidence, 1):
                if prompt.count(turn) != 1:
                    raise ValueError(f"{case}/{variant}: expected one occurrence of evidence {index}")
                start = prompt.index(turn)
                stop = start + len(turn)
                spans.append({
                    "id": f"F{index}", "fact": fact, "turn": turn,
                    "start_token": len(encode(backend.tokenizer, prompt[:start])),
                    "end_token_exclusive": len(encode(backend.tokenizer, prompt[:stop])),
                })
            inputs.append({
                "case": case, "variant": variant, "prompt": prompt, "transcript": transcript,
                "prompt_tokens": prompt_tokens, "evidence": spans,
            })
    return inputs


def write_grading_packet(run_dir, inputs, rows):
    selected = [row for row in measured(rows) if row["rep"] == 0]
    random.Random(GRADING_SEED).shuffle(selected)
    packet = []
    key = {}
    evidence = {item["case"]: item["evidence"] for item in inputs if item["variant"] == "short"}
    for index, row in enumerate(selected, 1):
        blind_id = f"S{index:02}"
        packet.append({
            "id": blind_id, "summary": row["text"],
            "rubric": [{k: fact[k] for k in ("id", "fact", "turn")} for fact in evidence[row["case"]]],
        })
        key[blind_id] = {k: row[k] for k in ("case", "variant", "rep")}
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
    inputs = build_inputs(backend, encode)
    by_cell = {(item["case"], item["variant"]): item for item in inputs}
    cells = [{"case": case, "variant": variant} for case, variant in by_cell]
    plan = [
        PlannedRequest(phase, cell)
        for phase, reps in (("warmup", 1), ("measured", REPS))
        for cell in interleaved_cells(cells, reps, SEED)
    ]
    config = {
        "benchmark": "summarization", "model_id": MODEL_ID, "backend": backend.name,
        "max_tokens": MAX_TOKENS, "sampling": "mlx-lm default (greedy, temp=0)",
        "enable_thinking": False, "concurrency": 1, "warmup_per_cell": 1,
        "reps": REPS, "seed": SEED, "grading_seed": GRADING_SEED, "instruction": INSTRUCTION,
        "sources_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(__file__).with_name("summarization_data.py"))
        },
        "inputs": inputs,
    }

    def execute(request):
        item = by_cell[request.params["case"], request.params["variant"]]
        result = backend.generate(item["prompt"], MAX_TOKENS)
        if result.prompt_tokens != item["prompt_tokens"]:
            raise ValueError("MLX prompt token count differs from the manifest")
        return result.to_dict()

    def progress(index, total, row):
        if (index + 1) % len(cells) == 0:
            print(f"{row['phase']}: {index + 1}/{total}", flush=True)

    run_dir, rows = run_experiment(backend, config, plan, execute, args.out, progress)
    write_grading_packet(run_dir, inputs, rows)
    print(run_dir, flush=True)


if __name__ == "__main__":
    main()
