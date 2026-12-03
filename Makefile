viz:
	uv run marimo edit experiments/inference-baseline/baseline-a/analysis.py

bench:
	uv run python -m customer_support_inference.benchmarks.baseline_a
