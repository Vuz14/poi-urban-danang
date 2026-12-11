from __future__ import annotations

import math

import numpy as np


def bridson_pds(width: float, height: float, r: float, k: int = 30, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid_size = r / math.sqrt(2)
    cols = int(math.ceil(width / grid_size))
    rows = int(math.ceil(height / grid_size))
    grid = [None] * (cols * rows)
    active_list: list[np.ndarray] = []
    points: list[np.ndarray] = []

    start_pt = np.array([rng.uniform(0, width), rng.uniform(0, height)])
    points.append(start_pt)
    active_list.append(start_pt)
    grid[int(start_pt[0] / grid_size) + int(start_pt[1] / grid_size) * cols] = start_pt

    while active_list:
        idx = int(rng.integers(len(active_list)))
        anchor = active_list[idx]
        found = False
        for _ in range(k):
            angle = 2 * math.pi * rng.random()
            dist = rng.uniform(r, 2 * r)
            new_pt = anchor + np.array([dist * math.cos(angle), dist * math.sin(angle)])

            if 0 <= new_pt[0] < width and 0 <= new_pt[1] < height:
                col, row = int(new_pt[0] / grid_size), int(new_pt[1] / grid_size)
                too_close = False
                for row_off in range(max(0, row - 1), min(rows, row + 2)):
                    for col_off in range(max(0, col - 1), min(cols, col + 2)):
                        neighbor = grid[col_off + row_off * cols]
                        if neighbor is not None and np.linalg.norm(new_pt - neighbor) < r:
                            too_close = True
                            break
                    if too_close:
                        break

                if not too_close:
                    points.append(new_pt)
                    active_list.append(new_pt)
                    grid[col + row * cols] = new_pt
                    found = True
                    break
        if not found:
            active_list.pop(idx)
    return np.array(points)

