# train_manager_ppo.py
import argparse
import os
import gymnasium as gym
import numpy as np
import minigrid  # registers envs

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

import train_ppo_basic_nlp as base
from minigrid.core.constants import OBJECT_TO_IDX

from gymnasium.wrappers import RecordVideo
from PIL import Image

# RUN example:
# python train_manager_ppo_2.py --grid MiniGrid-BlockedUnlockPickup-v0 --total_timesteps 100000 --save_ego_gif --eval_freq 2000

# ============================================================
# ---- Option success detectors (ground truth, no wrappers)
# ============================================================

def raw_image(env_unwrapped):
    # Raw MiniGrid obs (H, W, 3) uint8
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
    # explore/find-style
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


    # state-change-style
    if option_name == "get_key":
        return has_key(env_unwrapped)
    if option_name == "unlock_door":
        return door_unlocked(env_unwrapped)
    if option_name == "open_door":
        return door_open(env_unwrapped)
    if option_name == "drop_item":
        return getattr(env_unwrapped, "carrying", None) is None


    # approach_* workers: success when target is in FRONT cell (grid-based, not obs-based)
    if option_name.startswith("approach_"):
        tgt = option_name.replace("approach_", "")
        u = env_unwrapped
        fx, fy = u.front_pos
        obj = u.grid.get(fx, fy)
        return (obj is not None) and (getattr(obj, "type", None) == tgt)

    return False


# ============================================================
# ---- Wrapper finder (for deep wrapper stacks)
# ============================================================

def find_wrapper(env, cls):
    """
    Walk down .env chain to find the first wrapper instance of type cls.
    Useful when RecordVideo/Monitor stack hides your wrapper.
    """
    e = env
    while True:
        if isinstance(e, cls):
            return e
        if not hasattr(e, "env"):
            break
        e = e.env
    return None


# ============================================================
# ---- Option Manager Environment (macro-actions)
# ============================================================

class OptionManagerEnv(gym.Wrapper):
    """
    Manager chooses an OPTION (Discrete).
    Worker PPO executes primitive actions internally.

    IMPORTANT: No extra reward shaping here.
    Reward returned is ONLY the env reward accumulated during primitive steps.

    Ego recording:
      - If collect_ego=True, we capture egocentric frames for EVERY primitive step
        executed inside a manager option.
      - Callback can later retrieve frames via pop_ego_frames().
    """

    def __init__(
        self,
        env,
        workers,                     # list[RecurrentPPO]
        options,                     # list[str]
        macro_steps=40,
        deterministic_worker=False,
        reset_worker_state_each_option=False,
        stop_on_option_success=True,  # control returns to manager when option succeeds

        # egocentric collection
        collect_ego: bool = True,
        ego_tile_size: int = 48,
    ):
        super().__init__(env)

        assert len(workers) == len(options), "workers and options must align"

        self.workers = workers
        self.options = options
        self.macro_steps = int(macro_steps)
        self.deterministic_worker = bool(deterministic_worker)
        self.reset_worker_state_each_option = bool(reset_worker_state_each_option)
        self.stop_on_option_success = bool(stop_on_option_success)

        self.action_space = gym.spaces.Discrete(len(options))
        self.observation_space = env.observation_space

        # per-worker LSTM state
        self._states = [None] * len(options)
        self._episode_starts = [True] * len(options)
        self._last_obs = None

        # clear_obstacle tracking
        self._clear_started_blocked = False
        self._clear_block_xy = None
        self._clear_dropped_obstacle = False
        self._clear_obstacle_types = ("ball", "box")
        self._prev_carry_type = None

        # egocentric frames
        self.collect_ego = bool(collect_ego)
        self.ego_tile_size = int(ego_tile_size)
        self._ego_frames = []

    def pop_ego_frames(self):
        frames = self._ego_frames
        self._ego_frames = []
        return frames

    def _maybe_capture_ego(self):
        if not self.collect_ego:
            return
        ego_rgb = base.render_egocentric_rgb_rotating(self.env, tile_size=self.ego_tile_size)
        self._ego_frames.append(Image.fromarray(ego_rgb))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        self._states = [None] * len(self.options)
        self._episode_starts = [True] * len(self.options)

        u = self.env.unwrapped
        self._start_pos = tuple(getattr(u, "agent_pos", (None, None)))
        self._barrier_x = find_barrier_column(u)

        # clear_obstacle episode init
        self._clear_block_xy, _ = get_block_xy_from_obstacle(u, obstacle_types=self._clear_obstacle_types)
        self._clear_started_blocked = (self._clear_block_xy is not None)
        self._clear_dropped_obstacle = False
        car = getattr(u, "carrying", None)
        self._prev_carry_type = getattr(car, "type", None) if car is not None else None


        self._ego_frames = []
        self._maybe_capture_ego()  # capture initial frame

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
        primitive_steps = 0
        success = False

        for _ in range(self.macro_steps):
            primitive_steps += 1

            action, new_state = worker.predict(
                obs,
                state=self._states[option_idx],
                episode_start=np.array([self._episode_starts[option_idx]]),
                deterministic=self.deterministic_worker,
            )
            self._states[option_idx] = new_state
            self._episode_starts[option_idx] = False

            # IMPORTANT: This self.env.step(action) will now pass through RecordVideo
            # because RecordVideo is wrapped BELOW OptionManagerEnv in eval.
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

            # capture ego AFTER each primitive step
            self._maybe_capture_ego()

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

        info = dict(info) if info is not None else {}
        info.update(
            manager_option=option_name,
            manager_option_idx=option_idx,
            manager_option_primitive_steps=primitive_steps,
            manager_option_success=success,
        )

        return obs, total_reward, bool(terminated), bool(truncated), info


# ============================================================
# ---- Video eval callback
# ============================================================

class ManagerVideoEvalCallback(base.BaseCallback):
    """
    Periodically runs 1 eval episode using the current manager policy.

    MP4 smoothness fix:
      - RecordVideo must be BELOW OptionManagerEnv so it is stepped at primitive-step
        granularity (inside OptionManagerEnv.step()).
      - Therefore, we wrap RecordVideo inside _make_eval_env(), BEFORE OptionManagerEnv.

    Also saves an egocentric GIF that matches primitive steps (not just macro option steps).
    """

    def __init__(
        self,
        grid_name: str,
        options: list[str],
        worker_paths: list[str],
        eval_freq: int,
        video_dir: str,
        seed: int,
        mission_dim: int = 64,
        macro_steps: int = 20,
        deterministic_manager: bool = False,
        deterministic_worker: bool = False,
        reset_worker_state_each_option: bool = False,
        ego_tile_size: int = 48,
        ego_gif_fps: int = 12,
        save_ego_gif: bool = True,
        verbose: int = 1,
        device: str = "cpu",
    ):
        super().__init__(verbose)
        self.grid_name = grid_name
        self.options = options
        self.worker_paths = worker_paths
        self.eval_freq = int(eval_freq)
        self.video_dir = video_dir
        self.seed = int(seed)
        self.mission_dim = int(mission_dim)
        self.macro_steps = int(macro_steps)
        self.deterministic_manager = bool(deterministic_manager)
        self.deterministic_worker = bool(deterministic_worker)
        self.reset_worker_state_each_option = bool(reset_worker_state_each_option)
        self.ego_tile_size = int(ego_tile_size)
        self.ego_gif_fps = int(ego_gif_fps)
        self.save_ego_gif = bool(save_ego_gif)
        self.device = device

        os.makedirs(self.video_dir, exist_ok=True)

        # Load workers once for eval
        self._workers = [RecurrentPPO.load(p, device=self.device) for p in self.worker_paths]

        # used to name video files per eval
        self._video_name_prefix = "manager_eval"

    def _make_eval_env(self, render_mode="rgb_array", seed=None):
        # Base env must render rgb_array for RecordVideo
        env = gym.make(self.grid_name, render_mode=render_mode)
        env.reset(seed=int(seed) if seed is not None else None)

        # ---- IMPORTANT: RecordVideo BELOW OptionManagerEnv ----
        # We wrap RecordVideo NOW, so that primitive env.step(action) calls inside
        # OptionManagerEnv.step() pass through this wrapper => smooth MP4.
        env = RecordVideo(
            env,
            video_folder=self.video_dir,
            name_prefix=getattr(self, "_video_name_prefix", "manager_eval"),
            episode_trigger=lambda ep: True,
        )

        # your normal wrappers
        env = base.StateLoggerWrapper(env, log_path="state_logs/manager_eval_states.jsonl")
        env = base.MissionToVecWrapper(env, mission_dim=self.mission_dim)
        env = Monitor(env)

        env = OptionManagerEnv(
            env,
            workers=self._workers,
            options=self.options,
            macro_steps=self.macro_steps,
            deterministic_worker=self.deterministic_worker,
            reset_worker_state_each_option=self.reset_worker_state_each_option,
            stop_on_option_success=True,

            # collect ego at primitive-step granularity
            collect_ego=self.save_ego_gif,
            ego_tile_size=self.ego_tile_size,
        )

        env = Monitor(env)
        return env

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        step = int(self.num_timesteps)
        eval_seed = self.seed + step

        # Set a per-eval video name prefix BEFORE building env
        self._video_name_prefix = f"manager_step_{step}"

        env = self._make_eval_env(render_mode="rgb_array", seed=eval_seed)

        obs, _ = env.reset()
        done = False

        while not done:
            # Manager picks option (macro action)
            option, _ = self.model.predict(obs, deterministic=self.deterministic_manager)
            obs, _, terminated, truncated, _ = env.step(option)
            done = bool(terminated) or bool(truncated)

        # Save egocentric gif (primitive-step frames)
        if self.save_ego_gif:
            mgr = find_wrapper(env, OptionManagerEnv)
            ego_frames = mgr.pop_ego_frames() if mgr is not None else []
            if ego_frames:
                gif_path = os.path.join(self.video_dir, f"manager_ego_step_{step}.gif")
                duration_ms = int(1000 / max(1, self.ego_gif_fps))
                ego_frames[0].save(
                    gif_path,
                    save_all=True,
                    append_images=ego_frames[1:],
                    duration=duration_ms,
                    loop=0,
                )

        env.close()
        return True


# ============================================================
# ---- Main
# ============================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", type=str, required=True)
    p.add_argument("--total_timesteps", type=int, default=200_000)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--mission_dim", type=int, default=64)
    p.add_argument("--macro_steps", type=int, default=40)
    p.add_argument("--load_model", type=str, default=None,
                   help="Path to a pretrained manager .zip model")

    # video/eval
    p.add_argument("--eval_freq", type=int, default=10_000)
    p.add_argument("--video_dir", type=str, default=None)
    p.add_argument("--save_ego_gif", action="store_true")

    args = p.parse_args()

    # -------- OPTIONS (must align with worker training) --------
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


    # Load workers ONCE (training wrapper uses these same objects)
    workers = [RecurrentPPO.load(pth, device=args.device) for pth in worker_paths]

    def _init():
        env = gym.make(args.grid, render_mode=None)
        env.reset(seed=base.SEED)

        env = base.StateLoggerWrapper(env, log_path="state_logs/manager_states.jsonl")
        env = base.MissionToVecWrapper(env, mission_dim=args.mission_dim)
        env = Monitor(env)

        # No reward shaping here: only env reward
        env = OptionManagerEnv(
            env,
            workers=workers,
            options=options,
            macro_steps=args.macro_steps,
            deterministic_worker=False,
            reset_worker_state_each_option=False,
            stop_on_option_success=True,

            # training doesn't need ego frames, but harmless
            collect_ego=False,
        )

        env = Monitor(env)
        return env

    env = DummyVecEnv([_init])

    if args.load_model is not None:
        print(f"[INFO] Loading manager model from {args.load_model}")
        manager = RecurrentPPO.load(
            args.load_model,
            env=env,
            device=args.device,
        )
        manager.ent_coef = 0.0001
        manager.learning_rate = 1e-5
        manager._setup_lr_schedule()

        reset_num_timesteps = False
        mode_tag = "from_pretrained"
    else:
        manager = RecurrentPPO(
            "MultiInputLstmPolicy",
            env,
            seed=base.SEED,
            device=args.device,
            verbose=1,
            learning_rate=1e-5,
            n_steps=256,
            batch_size=256,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            vf_coef=0.5,
            n_epochs=4,
            tensorboard_log="./tb_logs",
        )

        reset_num_timesteps = True
        mode_tag = "scratch"

    # Video callback
    if args.video_dir is None:
        safe = args.grid.replace(":", "_").replace("/", "_")
        video_dir = f"videos/manager_{safe}"
    else:
        video_dir = args.video_dir

    cb = ManagerVideoEvalCallback(
        grid_name=args.grid,
        options=options,
        worker_paths=worker_paths,
        eval_freq=args.eval_freq,
        video_dir=video_dir,
        seed=base.SEED,
        mission_dim=args.mission_dim,
        macro_steps=args.macro_steps,
        deterministic_manager=False,
        deterministic_worker=False,
        reset_worker_state_each_option=False,
        save_ego_gif=bool(args.save_ego_gif),
        verbose=1,
        device=args.device,
    )

    manager.learn(
        total_timesteps=args.total_timesteps,
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name=f"{args.grid}_manager_{mode_tag}",
        callback=cb,
    )

    os.makedirs("models", exist_ok=True)
    safe = args.grid.replace(":", "_").replace("/", "_")
    manager.save(f"models/manager_{safe}_{mode_tag}.zip")

    env.close()


if __name__ == "__main__":
    main()
