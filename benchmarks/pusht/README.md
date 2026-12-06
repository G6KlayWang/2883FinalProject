# Frozen PushT evaluation inputs

These small input files define the exact validation tasks and candidate action sequences used for the reported experiments. They contain no model weights or image dataset.

- `tasks.json`: 54 tasks across nine validation families, including episode IDs, start offsets, saved physical start/goal states, and train-derived action bounds. State fields are for simulator replay and measurement only.
- `candidates.json`: 68 candidate sequences per task: the recorded expert, 63 recorded distractors, three noise controls, and a hold control. Each sequence contains 25 two-dimensional environment actions in the stored order.

Use the task preparation command with `--definitions benchmarks/pusht/tasks.json` to replay the provided definitions and render goal images. Use ranking preparation with `--candidates benchmarks/pusht/candidates.json` to retain the original pool. Both require the original local HDF5 dataset and compatible simulator.

Generate a fresh task/candidate set only for a new experiment, and label its results separately. The report labels Uniform as F while the experiment code calls it G. These files use the original task IDs so all arms share the same starts, goals, and candidate order.
