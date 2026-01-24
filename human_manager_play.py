# human_manager_play.py
import argparse
import os
import time
import gymnasium as gym
import numpy as np
import minigrid  # noqa: F401
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor

import train_ppo_basic_nlp as base
from gymnasium.wrappers import RecordVideo

# ------------------------------------------------------------
# Your option-success + OptionManagerEnv from train_manager_ppo.py
# (kept minimal: no subtitles, no gif, just execute options)
# ------------------------------------------------------------

from minigrid.core.constants import OBJECT_TO_IDX

def raw_image(env_unwrapped):
    return env_unwrapped.gen_obs()["image"]

def visible_object(env_unwrapped, obj_name: str) -> bool:
    img0 = raw_image(env_unwrapped)[:, :, 0]
    return bool((img0 == OBJECT_TO_IDX[obj_name]).any())

def visible_any(env_unwrapped, names=("key", "ball", "door", "box")) -> bool:
    img0 = raw_image(env_unwrapped)[:, :, 0]
    ids = [OBJECT_TO_IDX[n] for n in names]
    return bool(np.isin(img0, ids).any())

def has_key(env_unwrapped) -> bool:
    car = env_unwrapped.carrying
    return car is not None and getattr(car, "type", None) == "key"

def door_unlocked(env_unwrapped) -> bool:
    grid = env_unwrapped.grid
    for y in range(grid.height):
        for x in range(grid.width):
            o = grid.get(x, y)
            if o and getattr(o, "type", None) == "door":
                return not bool(getattr(o, "is_locked", False))
    return False

def door_open(env_unwrapped) -> bool:
    grid = env_unwrapped.grid
    for y in range(grid.height):
        for x in range(grid.width):
            o = grid.get(x, y)
            if o and getattr(o, "type", None) == "door":
                return bool(getattr(o, "is_open", False))
    return False

def find_barrier_column(u, barrier_types=("lava", "wall")):
    """
    Find a column x that contains lots of barrier tiles (lava/wall), i.e. the divider.
    Returns x or None.
    """
    grid = u.grid
    W, H = grid.width, grid.height

    best_x, best_cnt = None, 0
    for x in range(W):
        cnt = 0
        for y in range(H):
            obj = grid.get(x, y)
            if obj is not None and getattr(obj, "type", None) in barrier_types:
                cnt += 1
        if cnt > best_cnt:
            best_cnt = cnt
            best_x = x

    # require it to look like a real divider (tune threshold if needed)
    if best_cnt >= max(3, H // 2):
        return best_x
    return None


def crossed_barrier(u, start_pos, barrier_x):
    """
    If barrier column is barrier_x, success means agent is on the other side vs start.
    """
    if barrier_x is None or start_pos is None:
        return False
    ax, ay = u.agent_pos
    sx, sy = start_pos

    # barrier_x is a column; "other side" means x < barrier_x vs x > barrier_x
    return (sx < barrier_x and ax > barrier_x) or (sx > barrier_x and ax < barrier_x)

def _is_obstacle_for_gap(obj):
    if obj is None:
        return False
    t = getattr(obj, "type", None)
    if t in ("wall", "lava"):
        return True
    if t == "door":
        return not bool(getattr(obj, "is_open", False))
    return False

def _is_open_for_gap(obj):
    if obj is None:
        return True
    t = getattr(obj, "type", None)
    if t in ("floor", "goal"):
        return True
    if t == "door":
        return bool(getattr(obj, "is_open", False))
    return False

def compute_gap_cells(u):
    """
    Same choke-point definition as in your SkillWrapper._compute_gap_cells().
    Returns a set of (x, y) cells that are "gaps".
    """
    gaps = set()
    grid = u.grid
    W, H = grid.width, grid.height

    for y in range(1, H - 1):
        for x in range(1, W - 1):
            c = grid.get(x, y)
            if not _is_open_for_gap(c):
                continue

            left  = grid.get(x - 1, y)
            right = grid.get(x + 1, y)
            up    = grid.get(x, y - 1)
            down  = grid.get(x, y + 1)

            lr_barrier = _is_obstacle_for_gap(left) and _is_obstacle_for_gap(right)
            ud_open    = _is_open_for_gap(up) and _is_open_for_gap(down)

            ud_barrier = _is_obstacle_for_gap(up) and _is_obstacle_for_gap(down)
            lr_open    = _is_open_for_gap(left) and _is_open_for_gap(right)

            if (lr_barrier and ud_open) or (ud_barrier and lr_open):
                gaps.add((x, y))

    return gaps

def find_first_door(u):
    grid = u.grid
    for y in range(grid.height):
        for x in range(grid.width):
            o = grid.get(x, y)
            if o and getattr(o, "type", None) == "door":
                return (x, y)
    return None

def in_bounds(u, x, y):
    return 0 <= x < u.grid.width and 0 <= y < u.grid.height

def get_block_xy_from_obstacle(u, obstacle_types=("ball", "box")):
    """
    Same as SkillWrapper._get_block_xy_from_obstacle:
    door-adjacent tile that currently contains an obstacle.
    """
    door_xy = find_first_door(u)
    if door_xy is None:
        return None, None

    dx, dy = door_xy
    for nx, ny in ((dx + 1, dy), (dx - 1, dy), (dx, dy + 1), (dx, dy - 1)):
        if not in_bounds(u, nx, ny):
            continue
        obj = u.grid.get(nx, ny)
        t = getattr(obj, "type", None) if obj is not None else None
        if t in obstacle_types:
            return (nx, ny), door_xy

    return None, door_xy

def obstacle_on_block_tile(u, block_xy, obstacle_types=("ball", "box")):
    if block_xy is None:
        return False
    bx, by = block_xy
    obj = u.grid.get(bx, by)
    return (obj is not None) and (getattr(obj, "type", None) in obstacle_types)




def option_success(env_unwrapped, option_name: str) -> bool:
    if option_name == "explore_find_ball":
        return visible_object(env_unwrapped, "ball")
    if option_name == "explore_find_key":
        return visible_object(env_unwrapped, "key")
    if option_name == "explore_find_door":
        return visible_object(env_unwrapped, "door")
    if option_name == "explore_find_box":
        return visible_object(env_unwrapped, "box")
    if option_name == "explore_find_any":
        return visible_any(env_unwrapped)
    if option_name == "cross_gap":
        gaps = compute_gap_cells(env_unwrapped)
        pos = tuple(getattr(env_unwrapped, "agent_pos", (None, None)))
        return pos in gaps



    if option_name == "get_key":
        return has_key(env_unwrapped)
    if option_name == "unlock_door":
        return door_unlocked(env_unwrapped)
    if option_name == "open_door":
        return door_open(env_unwrapped)
    if option_name == "drop_item":
        return getattr(env_unwrapped, "carrying", None) is None

        

    if option_name.startswith("approach_"):
        tgt = option_name.replace("approach_", "")
        u = env_unwrapped
        fx, fy = u.front_pos
        obj = u.grid.get(fx, fy)
        return (obj is not None) and (getattr(obj, "type", None) == tgt)

    if option_name.startswith("find_and_approach_"):
        tgt = option_name.replace("find_and_approach_", "")
        u = env_unwrapped
        fx, fy = u.front_pos
        obj = u.grid.get(fx, fy)
        return (obj is not None) and (getattr(obj, "type", None) == tgt)

    return False






class OptionManagerEnv(gym.Wrapper):
    """
    Takes a macro-option (Discrete) and runs a worker for up to macro_steps.
    """

    def __init__(
        self,
        env,
        workers,
        options,
        macro_steps=40,
        deterministic_worker=True,
        reset_worker_state_each_option=True,
        stop_on_option_success=True,
    ):
        super().__init__(env)
        assert len(workers) == len(options)

        self.workers = workers
        self.options = options
        self.macro_steps = int(macro_steps)
        self.deterministic_worker = bool(deterministic_worker)
        self.reset_worker_state_each_option = bool(reset_worker_state_each_option)
        self.stop_on_option_success = bool(stop_on_option_success)

        self.action_space = gym.spaces.Discrete(len(options))
        self.observation_space = env.observation_space

        self._states = [None] * len(options)
        self._episode_starts = [True] * len(options)
        self._last_obs = None

        # for UI/debug
        self.last_option_name = None
        self.last_option_steps = 0
        self.last_option_success = False

        # clear_obstacle tracking
        self._clear_started_blocked = False
        self._clear_block_xy = None
        self._clear_dropped_obstacle = False
        self._clear_obstacle_types = ("ball", "box")
        self._prev_carry_type = None


    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        self._states = [None] * len(self.options)
        self._episode_starts = [True] * len(self.options)

        self.last_option_name = None
        self.last_option_steps = 0
        self.last_option_success = False
        u = self.env.unwrapped
        self._start_pos = tuple(getattr(u, "agent_pos", (None, None)))
        self._barrier_x = find_barrier_column(u)
        self._clear_block_xy, _ = get_block_xy_from_obstacle(u, obstacle_types=self._clear_obstacle_types)
        self._clear_started_blocked = (self._clear_block_xy is not None)
        self._clear_dropped_obstacle = False
        car = getattr(u, "carrying", None)
        self._prev_carry_type = getattr(car, "type", None) if car is not None else None

        return obs, info

    def step(self, option_idx):
        option_idx = int(option_idx)
        worker = self.workers[option_idx]
        option_name = self.options[option_idx]

        if self.reset_worker_state_each_option:
            self._states[option_idx] = None
            self._episode_starts[option_idx] = True

        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        obs = self._last_obs
        steps = 0
        success = False

        for _ in range(self.macro_steps):
            steps += 1

            action, new_state = worker.predict(
                obs,
                state=self._states[option_idx],
                episode_start=np.array([self._episode_starts[option_idx]]),
                deterministic=self.deterministic_worker,
            )
            self._states[option_idx] = new_state
            self._episode_starts[option_idx] = False

            obs, r, terminated, truncated, info = self.env.step(action)
            
            # ---- clear_obstacle tracking (episode-level) ----
            u = self.env.unwrapped
            car = getattr(u, "carrying", None)
            carry_type = getattr(car, "type", None) if car is not None else None
            prev_type = self._prev_carry_type
            self._prev_carry_type = carry_type

            # Detect a "dropped obstacle" transition (ball/box -> not ball/box)
            if prev_type in self._clear_obstacle_types and carry_type not in self._clear_obstacle_types:
                self._clear_dropped_obstacle = True

            
            self._last_obs = obs
            total_reward += float(r)

            if self.stop_on_option_success:
                if option_name == "cross_gap":
                    u = self.env.unwrapped
                    if crossed_barrier(u, self._start_pos, self._barrier_x):
                        success = True
                        break

                elif option_name == "clear_obstacle":
                    # match worker success definition
                    if self._clear_started_blocked:
                        cleared = not obstacle_on_block_tile(
                            self.env.unwrapped,
                            self._clear_block_xy,
                            obstacle_types=self._clear_obstacle_types,
                        )
                        car = getattr(self.env.unwrapped, "carrying", None)
                        carry_type = getattr(car, "type", None) if car is not None else None
                        not_carrying_obstacle = (carry_type not in self._clear_obstacle_types)

                        if cleared and self._clear_dropped_obstacle and not_carrying_obstacle:
                            success = True
                            break
                else:
                    if option_success(self.env.unwrapped, option_name):
                        success = True
                        break

            if terminated or truncated:
                break

            if self.stop_on_option_success and option_success(self.env.unwrapped, option_name):
                success = True
                break

        self.last_option_name = option_name
        self.last_option_steps = steps
        self.last_option_success = success

        info = dict(info) if info is not None else {}
        info.update(
            manager_option=option_name,
            manager_option_idx=option_idx,
            manager_option_primitive_steps=steps,
            manager_option_success=success,
        )
        return obs, total_reward, bool(terminated), bool(truncated), info


# ------------------------------------------------------------
# Human manager controller
# ------------------------------------------------------------

KEYMAP_DEFAULT = {
    "1": 0,
    "2": 1,
    "3": 2,
    "4": 3,
    "5": 4,
    "6": 5,
    "7": 6,
    "8": 7,
    "9": 8,
}

def get_keypress():
    """
    Cross-platform-ish simple keypress:
    - On Windows: msvcrt
    - Else: fall back to input() (press Enter each time)
    """
    try:
        import msvcrt
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            return ch
        return None
    except Exception:
        # No msvcrt: use blocking input
        return input("Pick option number: ").strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--mission_dim", type=int, default=64)
    p.add_argument("--macro_steps", type=int, default=40)
    p.add_argument("--seed", type=int) #default=125)

    # recording
    p.add_argument("--record", action="store_true")
    p.add_argument("--video_dir", type=str, default="videos/human_manager")
    p.add_argument("--render_fps", type=int, default=12)

    # worker behavior
    p.add_argument("--deterministic_worker", action="store_true")
    p.add_argument("--reset_worker_state_each_option", action="store_true")

    args = p.parse_args()

    options = [
        "get_box",
        "cross_gap",
        "find_and_approach_box",
        "clear_obstacle",
        "get_key",
        "unlock_door",
        "drop_item",
    ]
    worker_paths = [
        "workers/GET_BOX.zip",
        "workers/CROSS_GAP.zip",
        "workers/FIND_BOX.zip",
        "workers/CLEAR_OBSTACLE.zip",
        "workers/GET_KEY.zip",
        "workers/UNLOCK_DOOR.zip",
        "workers/DROP_ITEM.zip",
    ]

    workers = [RecurrentPPO.load(pth, device=args.device) for pth in worker_paths]

    # Render mode needs "human" to see window, "rgb_array" for video
    render_mode = "rgb_array" if args.record else "human"
    env = gym.make(args.grid, render_mode=render_mode)
    env.reset(seed=args.seed)

    # Ensure fps for RecordVideo
    if not hasattr(env, "metadata") or env.metadata is None:
        env.metadata = {}
    env.metadata["render_fps"] = int(args.render_fps)

    if args.record:
        os.makedirs(args.video_dir, exist_ok=True)
        env = RecordVideo(
            env,
            video_folder=args.video_dir,
            name_prefix=f"human_manager_{args.grid.replace(':','_')}",
            episode_trigger=lambda ep: True,
        )

    # same wrappers as training (must match workers)
    env = base.StateLoggerWrapper(env, log_path="state_logs/human_manager_states.jsonl")
    env = base.MissionToVecWrapper(env, mission_dim=args.mission_dim)
    env = Monitor(env)

    env = OptionManagerEnv(
        env,
        workers=workers,
        options=options,
        macro_steps=args.macro_steps,
        deterministic_worker=bool(args.deterministic_worker),
        reset_worker_state_each_option=bool(args.reset_worker_state_each_option),
        stop_on_option_success=True,
    )

    obs, _ = env.reset()

    print("\n=== HUMAN MANAGER CONTROL ===")
    for i, name in enumerate(options, start=1):
        print(f"  [{i}] {name}")
    print("Press number keys to select option. (On non-Windows, you may need Enter each time.)")
    print("================================\n")

    done = False
    last_print = time.time()

    chosen = None
    while not done:
        # For 'human' render mode: many envs need render() call each loop
        try:
            env.render()
        except Exception:
            pass

        # non-blocking poll on windows, blocking on others
        ch = get_keypress()
        if ch is not None and ch in KEYMAP_DEFAULT:
            idx = KEYMAP_DEFAULT[ch]
            if idx < len(options):
                chosen = idx

        # If we have a selection, execute one macro-step (one option)
        if chosen is not None:
            obs, rew, terminated, truncated, info = env.step(chosen)
            done = bool(terminated) or bool(truncated)

            print(
                f"Option={info.get('manager_option')}  "
                f"prim_steps={info.get('manager_option_primitive_steps')}  "
                f"success={info.get('manager_option_success')}  "
                f"reward={rew:.3f}"
            )
            chosen = None

        # slow down printing if nothing happens
        if time.time() - last_print > 5.0:
            last_print = time.time()
            print("(waiting for option input...)")

    env.close()
    print("Episode done.")

if __name__ == "__main__":
    main()
