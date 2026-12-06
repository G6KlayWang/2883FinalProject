# Reproduce the pipeline

Run commands from the repository root after [setup](setup.md). The bundled result tables describe the completed experiments; the reorganized entrypoints provide the scientific pipeline with local paths and ordinary configuration files. Full training/evaluation was not rerun merely to reorganize the submission.

## 1. Prepare data

```bash
python -m scripts.data.prepare --hdf5 data/pusht_expert_train.h5 --output prepared
```

Edit `configs/data.example.json` to point to the HDF5 file and the generated `prepared/splits.json` and `prepared/action-normalizer.json`. Train/validation/test families stay disjoint. The test split is not used in this study.

## 2. Train and inspect an encoder

Example for the selected Gaussian arm:

```bash
python -m scripts.encoders.train --data-config configs/data.example.json --config configs/encoder.json --arm A --rho 10 --output outputs/A/encoder --device cuda
python -m scripts.encoders.extract --data-config configs/data.example.json --checkpoint outputs/A/encoder/step-030000.pt --split train --output outputs/A/features/train --device cuda
python -m scripts.encoders.extract --data-config configs/data.example.json --checkpoint outputs/A/encoder/step-030000.pt --split validation --output outputs/A/features/validation --device cuda
python -m scripts.encoders.evaluate --data-config configs/data.example.json --config outputs/A/encoder/config.json --train-cache outputs/A/features/train --validation-cache outputs/A/features/validation --output outputs/A/probes --device cuda
python -m scripts.encoders.measure --features outputs/A/features/validation/features.npy --output outputs/A/feature-statistics.json
```

Repeat with B/C/D/E/G and separate output directories. The original A/B weight grid was 2.5, 10, 40; C used 0.25, 1, 4. The six-arm downstream comparison uses A/B/D/E/G at weight 10 and C at 0.25. A′ is available as `--arm Aprime` for its encoder-only control. Choose weights from validation probe readouts rather than planning success. Keep the seed in the configuration explicit.

For C, encoder evaluation fits a ZCA transform on training features when the configured moment conditions require it. Use the resulting `C-transform.npz` consistently for predictor training and evaluation. The commands above extract raw features; apply the saved transform once downstream, never a second time to already transformed caches. D stays raw and its failed gate remains reported.

## 3. Train the predictors

Use the same raw feature-cache root for both models:

```bash
python -m scripts.df.train --data-config configs/data.example.json --features outputs/A/features --config configs/df.json --output outputs/A/df --device cuda
python -m scripts.lewm.train --data-config configs/data.example.json --features outputs/A/features --config configs/lewm.json --output outputs/A/lewm --device cuda
```

For arm C, append `--transform outputs/C/probes/C-transform.npz` to the appropriate arm-specific command. Other arms use raw features. Neither trainer updates the encoder.

The DF experiment first trained 50,000 updates and extended the selected checkpoint to 200,000 updates without restarting the optimizer or learning-rate warmup:

```bash
python -m scripts.df.train --data-config configs/data.example.json --features outputs/A/features --config configs/df.json --resume outputs/A/df/step-050000.pt --updates 200000 --output outputs/A/df-200k --device cuda
```

The deterministic predictor trains 100 epochs with three-position teacher forcing, saving its default final checkpoint as `outputs/A/lewm/step-299400.pt`. Encoder, DF and LeWM checkpoints use `step-NNNNNN.pt` filenames in this portable layout. The original archived LeWM run named the same final update `epoch-100.pt`. Do not reinterpret a partial checkpoint as a final reported model.

Features are stored as `features.npy`, frame IDs as `ids.npy`, and readable metadata as `config.json` under each split directory. Probe evaluation writes `linear-probe/probe.pt`, `mlp-probe/probe.pt`, and `report.json`; downstream pose scores use the MLP probe.

## 4. Known-action prediction

Evaluate the final predictor checkpoint with the matching frozen MLP probe:

```bash
python -m scripts.df.validate --checkpoint outputs/A/df-200k/step-200000.pt --data-config configs/data.example.json --features outputs/A/features --probe outputs/A/probes/mlp-probe --output outputs/A/df-prediction.json --device cuda
python -m scripts.lewm.evaluate --checkpoint outputs/A/lewm/step-299400.pt --data-config configs/data.example.json --features outputs/A/features --probe outputs/A/probes/mlp-probe --output outputs/A/lewm-prediction.json --device cuda
```

These outputs include copy-last and true-feature probe baselines as well as prediction at 1/2/4/8 blocks. Append the saved transform option for C.

## 5. Prepare the same benchmark and rank candidates

Install the simulator dependencies and download its small upstream namespace:

```bash
python -m pip install -r requirements-simulator.txt
python -m scripts.planning.setup_simulator --output outputs/simulator-source
python -m scripts.planning.tasks --data-config configs/data.example.json --simulator-source outputs/simulator-source --definitions benchmarks/pusht/tasks.json --output outputs/tasks
python -m scripts.ranking.prepare --data-config configs/data.example.json --tasks outputs/tasks/tasks.json --simulator-source outputs/simulator-source --candidates benchmarks/pusht/candidates.json --output outputs/ranking-inputs
```

The saved benchmark definitions retain the original 54 tasks and candidate order. Task preparation replays the recorded prefix and 25-action expert future, checks the saved start/goal states, and renders goal images. If simulator replay disagrees, resolve the dataset/simulator version mismatch instead of changing the saved targets. The simulator downloader accepts `--ref` for an explicit upstream version. Physics dependencies are pinned in `requirements-simulator.txt`.

Evaluate both predictors on that fixed pool:

```bash
python -m scripts.ranking.evaluate --checkpoint outputs/A/df-200k/step-200000.pt --encoder-checkpoint outputs/A/encoder/step-030000.pt --data-config configs/data.example.json --features outputs/A/features --tasks outputs/tasks/tasks.json --prepared outputs/ranking-inputs --simulator-source outputs/simulator-source --draws 8 --output outputs/A/df-ranking --device cuda
python -m scripts.ranking.evaluate --checkpoint outputs/A/lewm/step-299400.pt --encoder-checkpoint outputs/A/encoder/step-030000.pt --data-config configs/data.example.json --features outputs/A/features --tasks outputs/tasks/tasks.json --prepared outputs/ranking-inputs --simulator-source outputs/simulator-source --draws 1 --output outputs/A/lewm-ranking --device cuda
```

The ranking evaluator reports the 5/10/25-action horizons, real versus predicted features, expert ranking among 64 recorded candidates, and selection among 63 distractors. Repeated DF draws support the sampler-noise investigation; LeWM is deterministic. Omitting the provided benchmark definitions/pool generates a new experiment and should not be labeled as the original benchmark.

## 6. Closed-loop and open-loop planning

```bash
python -m scripts.planning.evaluate --checkpoint outputs/A/df-200k/step-200000.pt --encoder-checkpoint outputs/A/encoder/step-030000.pt --data-config configs/data.example.json --features outputs/A/features --tasks outputs/tasks/tasks.json --simulator-source outputs/simulator-source --output outputs/A/df-planning --device cuda
python -m scripts.lewm.planning.evaluate --checkpoint outputs/A/lewm/step-299400.pt --encoder-checkpoint outputs/A/encoder/step-030000.pt --data-config configs/data.example.json --features outputs/A/features --tasks outputs/tasks/tasks.json --simulator-source outputs/simulator-source --output outputs/A/lewm-planning --device cuda
```

The shared evaluator dispatches guided diffusion for DF and CEM for LeWM. The same task manifest, action bounds, and success scoring apply. Every task executes ten five-action blocks. Optional `--shard-index I --shard-count N` distributes distinct tasks; all arms still need complete task coverage for a final comparison.

For the open-loop diagnostic, use `python -m scripts.planning.open_loop` with the same required path arguments and a fresh output directory. It executes all five blocks of a proposed plan without replanning, then compares imagined and observed endpoint features and physical errors. Its output is distinct from closed-loop success. `--task-ids` selects explicit tasks for a diagnostic cohort.

Repeat with the arm-specific encoders, features, probes and predictors; use the C transform consistently. Keep each output directory separate.

## 7. Read the recorded tables and rebuild figures

```bash
python tools/summarize_results.py
python tools/summarize_results.py --output outputs/result-overview.md
python report/v3/latex/figures/src/fixed_pool_selection.py
python report/v3/latex/figures/src/workflow.py
```

The first two commands use only bundled CSV data and Python's standard library. The figure scripts use the compact plotting-data excerpt in the report and need NumPy/Matplotlib. Neither requires trained checkpoints.

## Reproduction scope

The numerical model, target-loss, diffusion, CEM, and metric implementations are retained from the study. The grading entrypoints replace server orchestration and use a simpler local file layout. Recorded family membership and fixed experimental random seeds are retained as explicit values. Per-image augmentation and arbitrary epoch-key derivation use a documented arithmetic seed rule in the cleaned pipeline; therefore new training is not claimed to be bit-for-bit identical to the archived runs.

The result CSV/JSON files are exports of the actual completed runs, not output from a new grading-branch training run. Training a fresh model should be assessed with the same protocol and controls, rather than expecting identical stochastic measurements. Original large datasets and model weights are not included in Git.
