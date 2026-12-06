# Setup

## Read the submission without training

Open [report v3](../report/v3/pdf/final-report-v3.pdf), [the experiment map](experiments.md), or [the result tables](../results/overview.md). The small result files are bundled. A CPU-only standard-library command prints the main comparison tables:

```bash
python tools/summarize_results.py
```

## Python environment

The original experiments used Python 3.12 and PyTorch 2.8. Create an isolated environment from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a CUDA-enabled PyTorch installation for full training and GPU evaluation. Each run uses one device; six arms can be launched as separate processes on separate devices. CPU is sufficient for reading results, preparing metadata, and the small included tests. Full training is substantially more expensive.

Closed-loop evaluation additionally needs the simulator dependencies:

```bash
python -m pip install -r requirements-simulator.txt
```

The reproduction guide downloads the external stable-worldmodel PushT simulator namespace to a local path. Downloaded source and assets belong outside tracked code.

## Dataset

The study uses `pusht_expert_train.h5.zst` from the public [LeWorldModel PushT dataset](https://huggingface.co/datasets/quentinll/lewm-pusht). Download and unpack it locally:

```bash
mkdir -p data
python -m scripts.data.download_pusht --output data
python -m scripts.data.extract_pusht --archive data/pusht_expert_train.h5.zst --output data/pusht_expert_train.h5
python -m scripts.data.prepare --hdf5 data/pusht_expert_train.h5 --output prepared
```

The compressed archive is about 12 GB and the HDF5 file about 46 GB; feature caches and checkpoints need additional space. The extraction helper uses the Python `zstandard` dependency.

Edit `configs/data.example.json` for your HDF5, split, and action-normalizer locations. Paths are local parameters rather than a particular server's directory layout.

The observed dataset has 18,685 episodes and 185 families of 101 noisy replays. The family split is 167/9/9 families (16,867/909/909 episodes) for train/validation/test. Reported evaluations use validation only. Train-only statistics are fitted after splitting.

## Small local tests

After installing the Python requirements:

```bash
python -m unittest discover -s scripts/tests -v
```

These tests use small CPU fixtures for alignment, target losses, model/scorer interfaces, and planning logic. They do not train the six study models or reproduce GPU benchmark results.

## Build the report

Install a TeX distribution containing `acmart` and `latexmk`, then:

```bash
cd report/v3/latex
latexmk -pdf main.tex
```

The checked-in PDF can be read without TeX. Figure scripts use NumPy and Matplotlib and include their small numerical input file.

## Hardware used for recorded results

Training used rented RTX PRO 6000 GPUs; four were available, with three used concurrently for the two rounds of LeWM predictor training. The final LeWM+CEM closed-loop evaluation ran on four A800 80 GB GPUs. These are descriptions of the completed runs, not requirements for inspecting the submission.
