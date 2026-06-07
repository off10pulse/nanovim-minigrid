from __future__ import annotations

from collections import deque

from minigrid.core.constants import DIR_TO_VEC

LEFT, RIGHT, FORWARD = 0, 1, 2


def _can_overlap(grid, x: int, y: int, w: int, h: int) -> bool:
    if not (0 <= x < w and 0 <= y < h):
        return False
    cell = grid.get(x, y)
    return cell is None or cell.can_overlap()


def _neighbors(grid, x, y, d, w, h):
    yield LEFT, (x, y, (d - 1) % 4)
    yield RIGHT, (x, y, (d + 1) % 4)
    dx, dy = DIR_TO_VEC[d]
    nx, ny = x + int(dx), y + int(dy)
    if _can_overlap(grid, nx, ny, w, h):
        yield FORWARD, (nx, ny, d)


def shortest_path_actions(env, goal_xy=None) -> list[int]:
    from env.make_env import goal_position

    u = env.unwrapped
    grid, w, h = u.grid, u.width, u.height
    sx, sy = int(u.agent_pos[0]), int(u.agent_pos[1])
    sd = int(u.agent_dir)
    gx, gy = goal_xy if goal_xy is not None else goal_position(env)

    start = (sx, sy, sd)
    if (sx, sy) == (gx, gy):
        return []

    seen = {start}
    q = deque([(start, [])])
    while q:
        (x, y, d), path = q.popleft()
        for a, (nx, ny, nd) in _neighbors(grid, x, y, d, w, h):
            if (nx, ny) == (gx, gy):
                return path + [a]
            if (nx, ny, nd) not in seen:
                seen.add((nx, ny, nd))
                q.append(((nx, ny, nd), path + [a]))
    return []


def expert_action(env, goal_xy=None) -> int:
    path = shortest_path_actions(env, goal_xy=goal_xy)
    return path[0] if path else FORWARD
