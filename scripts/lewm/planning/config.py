"""One shared CEM recipe for the six arms."""

RECIPE = {
    "horizon_blocks": 5,
    "replans": 10,
    "history_frames": 3,
    "population": 300,
    "iterations": 30,
    "elites": 30,
    "initial_std": 1.0,
    "std_ddof": 1,
    "warm_start": "shift previous mean, zero-pad last, reset std",
    "objective": "terminal sum of squared feature errors",
    "candidate_clipping": False,
    "early_stop": False,
    "seed": 20261130,
}
