"""Measure label quality and local time to a usable routing decision."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from customer_support_inference.benchmarks.classification_data import SOURCES, digest, group_rows, read_rows, words
from customer_support_inference.benchmarks.runner import PlannedRequest, measured, run_experiment, write_json

ROOT = Path("experiments/level-2-real-world-workloads/ticket-classification")
MODEL_ID = "mlx-community/Qwen3-4B-4bit"
QUALITY_MARGIN = 0.02
MAX_TOKENS = 24
VARIANTS = ("reference", "compact")
BOUNDARY_VARIANTS = ("reference", "boundary")
BOUNDARIES = (
    " CANCEL: ask about fees or penalties for cancelling or ending a service. "
    "FEEDBACK: submit a complaint or review. "
    "DELIVERY: ask about delivery methods, options, or arrival times. "
    "SHIPPING: add or change a shipping address."
)


def messages(ticket, labels, variant):
    choices = ", ".join(labels)
    if variant in BOUNDARY_VARIANTS:
        instruction = (
            "You are a customer support ticket router. Read the customer message and identify "
            "the single category that best matches the customer's request. Select exactly one "
            f"label from the allowed categories: {choices}. Return only the category name "
            "exactly as listed. Do not write an explanation or any additional text."
        )
    else:
        instruction = f"Classify the customer ticket. Return one label only: {choices}."
    if variant == "boundary":
        instruction += BOUNDARIES
    return [{"role": "system", "content": instruction}, {"role": "user", "content": ticket}]


def parse_label(text, labels, finish_reason):
    if finish_reason != "stop":
        return None
    return next((label for label in labels if label.casefold() == text.strip().casefold()), None)


def stratified_pairs(indexes, variants, seed):
    indexes = list(indexes)
    rng = random.Random(seed)
    rng.shuffle(indexes)
    for position, index in enumerate(indexes):
        order = variants if position % 2 == 0 else variants[::-1]
        yield from (PlannedRequest("measured", {"row": index, "variant": variant}) for variant in order)


def score(rows, labels):
    actual = Counter(row["gold"] for row in rows)
    predicted = Counter(row["prediction"] for row in rows)
    correct = Counter(row["gold"] for row in rows if row["gold"] == row["prediction"])
    confusion = {label: Counter() for label in labels}
    for row in rows:
        confusion[row["gold"]][row["prediction"] or "<invalid>"] += 1
    per_label = {
        label: {
            "support": actual[label],
            "recall": correct[label] / actual[label] if actual[label] else 0,
            "f1": 2 * correct[label] / (actual[label] + predicted[label])
            if actual[label] + predicted[label] else 0,
        }
        for label in labels
    }
    return {
        "n": len(rows),
        "accuracy": sum(correct.values()) / len(rows),
        "macro_f1": sum(row["f1"] for row in per_label.values()) / len(labels),
        "invalid_rate": predicted[None] / len(rows),
        "per_label": per_label,
        "confusion": confusion,
    }


def describe(rows):
    return {
        key: dict(zip(("p50", "p95"), np.percentile([row[key] for row in rows], [50, 95]).tolist()))
        for key in ("decision_ms", "ttft_ms", "prefill_ms", "generation_tokens", "prompt_tokens")
    }


def compare(reference, compact, labels, seed, candidate="compact"):
    """Resample near-duplicate clusters using the same draw for both variants."""
    reference = sorted(reference, key=lambda row: row["row"])
    compact = sorted(compact, key=lambda row: row["row"])
    if [(r["row"], r["gold"]) for r in reference] != [(r["row"], r["gold"]) for r in compact]:
        raise ValueError("Variants do not cover the same cases")
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for index, row in enumerate(reference):
        clusters[row["group"]].append(index)
    groups = list(clusters.values())
    f1_deltas = []
    latency_deltas = []
    ref_ms = np.array([row["decision_ms"] for row in reference])
    compact_ms = np.array([row["decision_ms"] for row in compact])
    for _ in range(2000):
        draw = np.concatenate([groups[index] for index in rng.integers(len(groups), size=len(groups))])
        f1_deltas.append(
            score([compact[i] for i in draw], labels)["macro_f1"]
            - score([reference[i] for i in draw], labels)["macro_f1"]
        )
        latency_deltas.append(np.percentile(compact_ms[draw], 95) - np.percentile(ref_ms[draw], 95))
    quality = np.percentile(f1_deltas, [2.5, 97.5]).tolist()
    latency = np.percentile(latency_deltas, [2.5, 97.5]).tolist()
    result = {
        "bootstrap_resamples": 2000,
        "bootstrap_groups": len(groups),
        f"{candidate}_minus_reference": {
            "macro_f1": score(compact, labels)["macro_f1"] - score(reference, labels)["macro_f1"],
            "macro_f1_ci95": quality,
            "decision_p95_ms": float(np.percentile(compact_ms, 95) - np.percentile(ref_ms, 95)),
            "decision_p95_ms_ci95": latency,
        },
    }
    if candidate == "compact":
        result["quality_margin_macro_f1"] = QUALITY_MARGIN
        result["compact_accepted"] = bool(quality[0] >= -QUALITY_MARGIN and latency[1] < 0)
    return result


def summarize(rows, labels, majority, seed):
    by_variant = {}
    for variant in dict.fromkeys(row["variant"] for row in rows):
        selected = [row for row in rows if row["variant"] == variant]
        buckets = {}
        for bucket, low, high in (("short", 0, 7), ("medium", 8, 14), ("long", 15, float("inf"))):
            subset = [row for row in selected if low <= row["ticket_words"] <= high]
            if subset:
                buckets[bucket] = {"n": len(subset), **describe(subset)}
        by_variant[variant] = {**score(selected, labels), "latency": describe(selected), "by_length": buckets}
    summary = {"status": "complete", "variants": by_variant}
    if majority is not None:
        selected = [row for row in rows if row["variant"] == "reference"]
        summary["majority_baseline"] = {
            "prediction": majority,
            "accuracy": sum(row["gold"] == majority for row in selected) / len(selected),
        }
    for variants in (VARIANTS, BOUNDARY_VARIANTS):
        if set(by_variant) == set(variants):
            reference, candidate = variants
            summary["paired"] = compare(
                [row for row in rows if row["variant"] == reference],
                [row for row in rows if row["variant"] == candidate], labels, seed, candidate,
            )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirmation", "external", "boundary"))
    parser.add_argument("data", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--prior-manifest", type=Path, default=ROOT / "bitext-manifest.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--seed", type=int, default=516)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    kind = "banking77" if args.stage == "external" else "bitext"
    if manifest["dataset"] != kind or manifest["source"] != SOURCES[kind]:
        parser.error(f"{args.stage} requires the pinned {kind} manifest")
    if manifest["sha256"] != digest(args.data):
        parser.error("Dataset digest differs from the manifest")
    rows = read_rows(kind, args.data)
    labels = manifest["labels"]
    split = "dev" if args.stage == "pilot" else "test"
    indexes = manifest["split_indexes"][split]
    variants = {
        "confirmation": VARIANTS,
        "boundary": BOUNDARY_VARIANTS,
    }.get(args.stage, ("reference",))
    if (any(type(i) is not int or not 0 <= i < len(rows) for i in indexes)
            or len(set(indexes)) != len(indexes)
            or {rows[i]["label"] for i in indexes} != set(labels)):
        parser.error("Manifest contains duplicate cases or missing labels")
    groups = {i: min(group) for group in group_rows(rows) for i in group}
    if args.stage == "boundary":
        prior_bytes = args.prior_manifest.read_bytes()
        if hashlib.sha256(prior_bytes).hexdigest() != manifest.get("previous_manifest_sha256"):
            parser.error("Boundary confirmation requires the original Bitext manifest")
        prior = json.loads(prior_bytes)
        used = {groups[i] for indexes in prior["split_indexes"].values() for i in indexes}
        selected_groups = {groups[i] for i in indexes}
        if len(selected_groups) != len(indexes) or used & selected_groups:
            parser.error("Boundary confirmation reuses a Bitext group")
    elif kind == "bitext":
        development = {groups[i] for i in manifest["split_indexes"]["dev"]}
        test = {groups[i] for i in manifest["split_indexes"]["test"]}
        if development & test:
            parser.error("Near-duplicate group appears in development and test")
    warmup = "Hello, I need assistance with my account."
    plan = [PlannedRequest("warmup", {"row": None, "variant": variant}) for variant in variants]
    plan.extend(stratified_pairs(indexes, variants, args.seed))

    from customer_support_inference.backends.mlx_backend import MLXBackend

    backend = MLXBackend(MODEL_ID)
    backend.load()
    config = {
        "experiment": "ticket_classification", "stage": args.stage, "split": split,
        "dataset": kind, "snapshot": manifest["source"], "data_sha256": manifest["sha256"],
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "labels": labels, "max_tokens": MAX_TOKENS, "model": MODEL_ID,
        "concurrency": 1, "thinking": False, "seed": args.seed, "planned_measured_requests": len(indexes) * len(variants),
        "quality_margin_macro_f1": QUALITY_MARGIN,
        "templates": {variant: messages("<ticket>", labels, variant)[0]["content"] for variant in variants},
    }

    def execute(entry):
        index, variant = entry.params["row"], entry.params["variant"]
        case = rows[index] if index is not None else {"text": warmup, "label": None}
        ticket = case["text"]
        start = time.perf_counter_ns()
        prompt = backend.build_prompt(messages(ticket, labels, variant), enable_thinking=False)
        result = backend.generate(prompt, MAX_TOKENS)
        prediction = parse_label(result.text, labels, result.finish_reason)
        decision = (time.perf_counter_ns() - start) / 1e6
        return {
            **result.to_dict(), "gold": case["label"], "prediction": prediction,
            "decision_ms": decision, "ticket_words": len(words(ticket)), "intent": case.get("intent"),
            "group": groups.get(index),
        }

    def progress(index, total, row):
        if index % 50 == 0 or index + 1 == total:
            print(f"{args.stage} {index + 1}/{total}", flush=True)

    folder, records = run_experiment(backend, config, plan, execute, args.out, progress)
    write_json(folder / "summary.json", summarize(measured(records), labels, manifest["majority_dev"], args.seed))
    print(folder)


if __name__ == "__main__":
    main()
