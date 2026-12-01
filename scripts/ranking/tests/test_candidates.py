import hashlib

import numpy as np

from scripts.ranking.candidates import build_candidate_manifest, candidate_bytes


def test_candidate_manifest_is_deterministic_and_uses_distinct_validation_episodes(
    tmp_path,
):
    validation_ids = list(range(64))
    actions = {
        episode_id: np.full((30, 2), episode_id / 10, dtype=np.float64)
        for episode_id in validation_ids
    }
    actions[0] = np.zeros((30, 2), dtype=np.float64)
    task = {"task_id": "matched-000", "task_index": 0, "episode_id": 0, "offset": 0}

    first = candidate_bytes(
        build_candidate_manifest(
            [task],
            validation_ids,
            actions,
            action_std=[1.0, 1.0],
            bounds={"min": [-1, -1], "max": [1, 1]},
        )
    )
    second = candidate_bytes(
        build_candidate_manifest(
            [task],
            validation_ids,
            actions,
            action_std=[1.0, 1.0],
            bounds={"min": [-1, -1], "max": [1, 1]},
        )
    )
    first_path, second_path = tmp_path / "first.json", tmp_path / "second.json"
    first_path.write_bytes(first)
    second_path.write_bytes(second)
    record = __import__("json").loads(first)
    candidates = record["tasks"][0]["candidates"]

    assert (
        hashlib.sha256(first_path.read_bytes()).digest()
        == hashlib.sha256(second_path.read_bytes()).digest()
    )
    assert len(candidates) == 68
    distractors = candidates[1:64]
    assert len({row["episode_id"] for row in distractors}) == 63
    assert all(row["episode_id"] != 0 for row in distractors)
    noisy = candidates[64:67]
    assert [row["label"] for row in noisy] == ["N-0.1", "N-0.3", "N-1.0"]
    assert all(
        row["clipped_components"]
        == int(
            np.count_nonzero(
                (np.asarray(row["proposed_actions"]) < [-1, -1])
                | (np.asarray(row["proposed_actions"]) > [1, 1])
            )
        )
        for row in noisy
    )
    assert noisy[-1]["clipped_components"] > 0
    expert = np.asarray(candidates[0]["actions"])
    proposed = [np.asarray(row["proposed_actions"]) for row in noisy]
    np.testing.assert_allclose(proposed[1] - expert, 3 * (proposed[0] - expert))
    np.testing.assert_allclose(proposed[2] - expert, 10 * (proposed[0] - expert))
