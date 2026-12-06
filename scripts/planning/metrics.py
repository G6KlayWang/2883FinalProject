import numpy as np


def state_errors(state: np.ndarray, goal: np.ndarray) -> dict:
    position = float(np.linalg.norm(state[2:4] - goal[2:4]))
    angle = float(abs((state[4] - goal[4] + np.pi) % (2 * np.pi) - np.pi))
    pusher = float(np.linalg.norm(state[:2] - goal[:2]))
    return {
        "T_position_px": position,
        "T_angle_rad": angle,
        "pusher_position_px": pusher,
        "native_position_distance": float(np.linalg.norm(state[:4] - goal[:4])),
        "native_state_distance": float(np.linalg.norm(state - goal)),
        "native_success": bool(
            np.linalg.norm(state[:4] - goal[:4]) < 20 and angle < np.pi / 9
        ),
    }
