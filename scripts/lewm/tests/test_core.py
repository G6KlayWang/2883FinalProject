import torch

from types import SimpleNamespace

import numpy as np

from scripts.lewm.data import pack_sequence_dataset, teacher_forced_batch
from scripts.lewm.model import Predictor
from scripts.lewm.rollout import sliding_rollout
from scripts.lewm.training import restore_checkpoint, save_checkpoint


def test_teacher_forcing_alignment_and_causality_with_open_adaln_gates():
    e0 = torch.arange(128, dtype=torch.float32)
    tokens = torch.zeros(3, 138, dtype=torch.float32)
    for step in range(3):
        tokens[step, :10] = 100 + step
        tokens[step, 10:] = (step + 1) * 1000 + torch.arange(128)

    features, actions, targets = teacher_forced_batch(e0, tokens)
    assert features.shape == (1, 3, 128)
    assert actions.shape == (1, 3, 10)
    assert targets.shape == (1, 3, 128)
    torch.testing.assert_close(features[0, 0], e0)
    torch.testing.assert_close(features[0, 1], tokens[0, 10:])
    torch.testing.assert_close(features[0, 2], tokens[1, 10:])
    torch.testing.assert_close(actions[0], tokens[:, :10])
    torch.testing.assert_close(targets[0], tokens[:, 10:])

    torch.manual_seed(9)
    model = Predictor(depth=1, dropout=0.0).eval()
    with torch.no_grad():
        for block in model.predictor.layers:
            block.adaLN_modulation[-1].weight.normal_(std=0.02)
            block.adaLN_modulation[-1].bias.normal_(std=0.02)
    baseline = model(features, actions)
    changed = features.clone()
    changed[:, 2] += 100
    changed_actions = actions.clone()
    changed_actions[:, 2] -= 100
    altered = model(changed, changed_actions)
    torch.testing.assert_close(baseline[:, :2], altered[:, :2], rtol=0, atol=0)

    class SyntheticSequence:
        horizon = 3
        stride = 1
        split = "train"

        def __init__(self):
            self.episodes = [{"length": 21}, {"length": 16}]
            self.cumulative = [0, 2, 3]
            self.row_offsets = [0, 5, 9]
            self.action_offsets = [0, 4, 7]
            self.features = np.arange(9 * 128, dtype=np.float32).reshape(9, 128)
            self.actions = np.arange(7 * 10, dtype=np.float32).reshape(7, 10)
            self.identity = {"split": "train", "windows": 3}
            self.cache = SimpleNamespace(identity={"frame_identity": {"split": "train"}})

        def __len__(self):
            return 3

        def __getitem__(self, index):
            start = (0, 1, 5)[index]
            action_start = (0, 1, 4)[index]
            return {
                "e0": self.features[start],
                "tokens": np.column_stack(
                    (self.actions[action_start : action_start + 3],
                     self.features[start + 1 : start + 4])
                ),
            }

    dataset = SyntheticSequence()
    packed = pack_sequence_dataset(dataset)
    for index in (0, 1, 2):  # first/last window on each episode boundary
        sample = dataset[index]
        expected_batch = teacher_forced_batch(
            torch.from_numpy(sample["e0"]), torch.from_numpy(sample["tokens"])
        )
        actual_batch = packed.batch([index])
        for actual, expected in zip(actual_batch, expected_batch):
            torch.testing.assert_close(actual, expected)


def test_checkpoint_resume_matches_uninterrupted_update(tmp_path):
    torch.manual_seed(21)
    uninterrupted = torch.nn.Sequential(torch.nn.Linear(4, 12), torch.nn.Dropout(0.2), torch.nn.Linear(12, 2))
    uninterrupted_optimizer = torch.optim.AdamW(uninterrupted.parameters(), lr=5e-5, weight_decay=1e-3)
    uninterrupted_scheduler = torch.optim.lr_scheduler.LambdaLR(uninterrupted_optimizer, lambda _: 1.0)
    identity = {"run_id": "fixture", "seed": 0}
    x = torch.arange(24, dtype=torch.float32).reshape(6, 4) / 10
    y = torch.arange(12, dtype=torch.float32).reshape(6, 2) / 7

    def update(model, optimizer, scheduler, rows):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(model(x[rows]), y[rows]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    update(uninterrupted, uninterrupted_optimizer, uninterrupted_scheduler, slice(0, 3))
    path = tmp_path / "resume.pt"
    save_checkpoint(
        path,
        uninterrupted,
        uninterrupted_optimizer,
        uninterrupted_scheduler,
        identity=identity,
        completed_updates=1,
        epoch=0,
        batch_cursor=1,
        permutation=torch.tensor([0, 1, 2, 3, 4, 5]),
    )
    update(uninterrupted, uninterrupted_optimizer, uninterrupted_scheduler, slice(3, 6))
    expected = {key: value.detach().clone() for key, value in uninterrupted.state_dict().items()}

    resumed = torch.nn.Sequential(torch.nn.Linear(4, 12), torch.nn.Dropout(0.2), torch.nn.Linear(12, 2))
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=5e-5, weight_decay=1e-3)
    resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(resumed_optimizer, lambda _: 1.0)
    restored = restore_checkpoint(
        path,
        resumed,
        resumed_optimizer,
        resumed_scheduler,
        expected_identity=identity,
        device=torch.device("cpu"),
    )
    assert restored["completed_updates"] == 1
    update(resumed, resumed_optimizer, resumed_scheduler, slice(3, 6))
    for key, value in resumed.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


def test_sliding_rollout_is_deterministic_and_slides_three_frames():
    class AddAction:
        def __call__(self, features, actions):
            assert features.shape[1] == min(3, features.shape[1])
            return features + actions[..., :1]

    model = AddAction()
    initial = torch.zeros(1, 2, 128)
    observed_actions = torch.ones(1, 1, 10)
    future_actions = torch.arange(2, 7, dtype=torch.float32).reshape(1, 5, 1).expand(-1, -1, 10)
    first = sliding_rollout(model, initial, observed_actions, future_actions)
    second = sliding_rollout(model, initial, observed_actions, future_actions)
    assert first.shape == (1, 5, 128)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(first[0, :, 0], torch.tensor([2, 5, 9, 14, 20], dtype=torch.float32))
