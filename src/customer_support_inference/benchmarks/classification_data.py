"""Build reproducible evaluation selections from pinned public datasets."""

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

BITEXT = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
BANKING = "PolyAI/banking77"
SOURCES = {
    "bitext": {
        "repository": BITEXT,
        "revision": "430d1a89bd93bd1fa23c16f29dd53e73f0087443",
        "file": "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
        "split": "train",
        "license": "CDLA-Sharing-1.0",
    },
    "banking77": {
        "repository": BANKING,
        "revision": "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
        "file": "data/test-00000-of-00001.parquet",
        "split": "test",
        "license": "CC-BY-4.0",
    },
}


def read_rows(kind, path):
    if kind == "bitext":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return [
                {"text": row["instruction"], "label": row["category"], "intent": row["intent"]}
                for row in csv.DictReader(stream)
            ]
    from pyarrow.parquet import read_table

    table = read_table(path, columns=["text", "label"])
    feature = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]
    names = feature["names"]
    return [{"text": row["text"], "label": names[row["label"]]} for row in table.to_pylist()]


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"\w+", re.sub(r"\{\{[^}]+\}\}", " slot ", text)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_rows(rows):
    """Connect exact normalizations and near-duplicates sharing a one-word deletion."""
    parent = list(range(len(rows)))
    seen = {}

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, row in enumerate(rows):
        tokens = words(row["text"])
        signatures = [tokens]
        if len(tokens) >= 5:
            signatures.extend(tokens[:i] + tokens[i + 1:] for i in range(len(tokens)))
        for signature in signatures:
            other = seen.setdefault(signature, index)
            parent[root(index)] = root(other)
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)
    return list(groups.values())


def sample_by_label(rows, indexes, quota, seed):
    strata = defaultdict(lambda: defaultdict(list))
    for index in indexes:
        text = rows[index]["text"]
        size = len(words(text))
        bucket = 0 if size <= 7 else 1 if size <= 14 else 2
        strata[rows[index]["label"]][bucket].append(index)
    rng = random.Random(seed)
    selection = []
    for label, buckets in sorted(strata.items()):
        pools = [buckets[key] for key in sorted(buckets)]
        for pool in pools:
            rng.shuffle(pool)
        rng.shuffle(pools)
        if sum(map(len, pools)) < quota:
            raise ValueError(f"{label} has fewer than {quota} available examples")
        for _ in range(quota):
            pool = pools.pop(0)
            selection.append(pool.pop())
            if pool:
                pools.append(pool)
    rng.shuffle(selection)
    return selection


def prepare(kind, path, seed):
    rows = read_rows(kind, path)
    labels = sorted({row["label"] for row in rows})
    groups = group_rows(rows)
    splits = {}
    if kind == "bitext":
        candidates = {"dev": [], "test": []}
        rng = random.Random(seed)
        for group in groups:
            split = "dev" if rng.random() < 0.5 else "test"
            candidates[split].extend(group)
        splits = {
            split: sample_by_label(rows, indexes, quota, seed + offset)
            for offset, (split, indexes, quota) in enumerate((
                ("dev", candidates["dev"], 28), ("test", candidates["test"], 20),
            ))
        }
        dev_counts = Counter(rows[index]["label"] for index in candidates["dev"])
        majority = min(dev_counts, key=lambda label: (-dev_counts[label], label))
    else:
        splits["test"] = sample_by_label(rows, range(len(rows)), 2, seed)
        majority = None
    if any({rows[i]["label"] for i in indexes} != set(labels) for indexes in splits.values()):
        raise ValueError("A selection lost one or more labels")
    return {
        "dataset": kind,
        "source": SOURCES[kind],
        "sha256": digest(path),
        "seed": seed,
        "labels": labels,
        "split_indexes": splits,
        "source_rows": len(rows),
        "group_count": len(groups),
        "largest_group": max(map(len, groups)),
        "majority_dev": majority,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(SOURCES))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prepare(args.dataset, args.data, args.seed), indent=2) + "\n")


if __name__ == "__main__":
    main()
