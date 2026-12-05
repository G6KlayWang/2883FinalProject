"""One fixed upstream-informed CEM adaptation for every LEWM arm."""

from scripts.encoders.artifacts import identity_digest

RECIPE = {
    'version': 1, 'protocol_sha256': '9f104b6bd2118274e47adb4a4038b3cab271c0f12e32cfe51e65e8fe96c22a0a', 'horizon_blocks': 5, 'actions_per_block': 5, 'replans': 10,
    'history_frames': 3, 'population': 300, 'iterations': 30, 'elites': 30,
    'initial_mean': 'zero', 'initial_std': 1.0, 'std_ddof': 1,
    'warm_start': 'previous-final-mean-shift-one-zero-pad-last;std-reset-one',
    'candidate_zero': 'current-mean', 'tie_rule': 'stable-ascending-argsort',
    'candidate_clipping': False, 'std_floor': None, 'smoothing': None,
    'objective': 'terminal-squared-feature-distance-sum128',
    'return': 'final-mean-not-best-sample', 'precision': 'FP32-eval-inference-no-autocast',
    'execution_clip': 'frozen-training-minmax', 'early_stop': False,
    'seed': 20261130, 'seed_key': 'lewm-cem-population,task_index,replan',
    'noise': 'numpy-default_rng-standard_normal((30,300,5,10))-one-call-cast-float32',
    'expert_guard_rtol': 1e-4, 'expert_guard_atol': 1e-6,
    'lewm_upstream': '8edfeb336732b5f3ce7b8b210d0ba370a09e2cac',
    'solver_upstream': '64673b0bceffb3787c5fb1bdc17a4ebb2c9bcc9b',
    'solver_sha256': 'a6662e7f1f2c6ecaf0a8527255d531aa05ed583339aabdf2798d0206382ef51b',
}


def digest():
    return identity_digest(RECIPE)
