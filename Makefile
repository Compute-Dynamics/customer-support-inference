viz:
	uv run marimo edit analysis/explorer.py

bench:
	uv run python -m customer_support_inference.benchmarks.baseline_a

figures:
	uv run python analysis/figures_baseline_a.py
	uv run python analysis/figures_output_length_scaling.py
	uv run python analysis/figures_pipelining_ablation.py

bench-length:
	uv run python -m customer_support_inference.benchmarks.output_length_scaling

test:
	uv run pytest -q

bench-ablation:
	uv run python -m customer_support_inference.benchmarks.pipelining_ablation
