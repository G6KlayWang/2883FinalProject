# Figure sources

The workflow diagram is editable in `figures/src/workflow.py`. It shows the frozen-encoder study, known-action prediction, fixed-candidate ranking, and closed-loop planning with DF guided diffusion or LeWM CEM.

The selection figure uses `figures/data/selection-summary.json`, a compact excerpt of the completed evaluation results. Counts refer to the same 54 validation tasks across nine families. The experiment identifier G is labeled F (Uniform) in the final report.

All three horizons and all six arms are retained in the data excerpt. The DF series uses eight-draw averaging; LeWM is deterministic. These predictors have different training recipes, and their closed-loop planners also differ. D is included with its failed moment-gate exception.

Regenerate figures from this directory:

```bash
python figures/src/fixed_pool_selection.py
python figures/src/workflow.py
```

Python dependencies: NumPy and Matplotlib. Source code for the experiments is in the repository `scripts/` directory.
