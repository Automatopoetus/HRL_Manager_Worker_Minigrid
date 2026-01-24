import gymnasium as gym
import minigrid
import json
import argparse
import os
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from gymnasium.wrappers import RecordVideo

import torch as th
import torch.nn as nn

from lr_scheduler import (
    constant_lr,
    linear_lr,
    linear_lr_with_floor,
    cosine_lr,
)

# ------------------ config ------------------
os.makedirs("models", exist_ok=True)
os.makedirs("videos", exist_ok=True)

SEED = 0

# NEW: number of parallel envs for training
# DummyVecEnv is Windows-safe; SubprocVecEnv is faster but can be finicky on Windows.
N_ENVS = 8

DEFAULTS = {
    "learning_rate": 3e-4,
    "lr_schedule": "constant",
    "lr_floor": 1e-5,
    "n_steps": 128,        # per-env steps (with N_ENVS=8 => rollout = 1024)
    "batch_size": 256,     # good minibatching for rollout 1024
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.05,
    "vf_coef": 0.5,
    "clip_range": 0.1,
    "max_grad_norm": 0.5,
    "n_epochs": 4,         # fewer epochs helps stability with on-policy updates
    "features_dim": 128,
}

# ------------------ helpers ------------------
def make_lr(schedule_name: str, lr: float, params: dict):
    if schedule_name in (None, "", "constant"):
        return lr
    if schedule_name == "linear":
        return linear_lr(lr)
    if schedule_name in ("linear_floor", "linear_with_floor", "linear-floor"):
        floor = float(params.get("lr_floor", 1e-5))
        floor = min(floor, lr)  # safety: floor must not exceed lr
        return linear_lr_with_floor(lr, floor)
    if schedule_name == "cosine":
        return cosine_lr(lr)
    raise ValueError(f"Unknown lr_schedule: {schedule_name}")


def load_params(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ------------------ custom grids -------------------

from minigrid.core.grid import Grid
from minigrid.core.world_object import Ball, Box
from minigrid.core.mission import MissionSpace
from minigrid.minigrid_env import MiniGridEnv
import random


class RandomPickup16x16Env(MiniGridEnv):
    def __init__(
        self,
        size=16,
        num_objects=5,
        max_steps=256,
        **kwargs,
    ):
        self.num_objects = num_objects

        super().__init__(
            mission_space=MissionSpace(
                mission_func=lambda: "pick up an object"
            ),
            width=size,
            height=size,
            max_steps=max_steps,
            **kwargs,
        )

    def _gen_grid(self, width, height):
        # empty grid
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        # place agent
        self.place_agent()

        # randomly place objects
        for _ in range(self.num_objects):
            obj_type = random.choice(["ball", "box"])
            color = random.choice(["red", "green", "blue", "yellow"])

            if obj_type == "ball":
                obj = Ball(color)
            else:
                obj = Box(color)

            self.place_obj(obj)

        self.mission = "pick up an object"







# ------------------ wrappers ------------------

class ShapingWrapper(gym.Wrapper):
    """
    Minimal shaping for MiniGrid-BlockedUnlockPickup:

    + key_bonus     : once when GREEN key is first picked up
    + obstacle_bonus: once when BLUE ball leaves its ORIGINAL blocking cell
    + unlock_bonus  : once when GREEN door becomes unlocked
    + progress_bonus: while carrying key, reward each time you set a NEW minimum distance
                     to the GREEN door, measured from the position where the key was picked up.
                     (non-farmable: only new best distances get rewarded)
    """

    def __init__(
        self,
        env,
        key_bonus=0.4,
        obstacle_bonus=0.3,
        unlock_bonus=0.5,
        progress_bonus=0.02,   # small, since it can happen multiple times
    ):
        super().__init__(env)

        self.key_bonus = float(key_bonus)
        self.obstacle_bonus = float(obstacle_bonus)
        self.unlock_bonus = float(unlock_bonus)
        self.progress_bonus = float(progress_bonus)

        self._key_rewarded = False
        self._obstacle_rewarded = False
        self._unlock_rewarded = False

        self._door_pos = None
        self._door_was_locked = None
        self._block_pos = None

        # NEW: progress tracking
        self._key_pick_pos = None
        self._best_progress_dist = None  # track best (lowest) distance achieved while holding key

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self._key_rewarded = False
        self._obstacle_rewarded = False
        self._unlock_rewarded = False

        self._door_pos = self._find_green_door()
        self._door_was_locked = self._is_door_locked()
        self._block_pos = self._find_blue_blocking_ball()

        # NEW
        self._key_pick_pos = None
        self._best_progress_dist = None

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # 1) GREEN key pickup (once)
        if (not self._key_rewarded) and self._holding_green_key():
            reward += self.key_bonus
            self._key_rewarded = True

            # NEW: initialize progress baseline at the moment of key pickup
            self._key_pick_pos = self._agent_pos()
            if self._door_pos is not None and self._key_pick_pos is not None:
                self._best_progress_dist = self._manhattan(self._key_pick_pos, self._door_pos)

        # 2) Progress reward while holding key:
        # Reward when you reach a NEW minimum distance to the door (non-farmable).
        if self._holding_green_key() and self._door_pos is not None and self._best_progress_dist is not None:
            cur_pos = self._agent_pos()
            if cur_pos is not None:
                d = self._manhattan(cur_pos, self._door_pos)
                if d < self._best_progress_dist:
                    reward += self.progress_bonus
                    self._best_progress_dist = d

        # 3) BLUE ball moved away from original block cell (once)
        if (
            (not self._obstacle_rewarded)
            and self._block_pos is not None
            and not self._block_cell_has_blue_ball()
        ):
            reward += self.obstacle_bonus
            self._obstacle_rewarded = True

        # 4) GREEN door unlocked (once)
        locked_now = self._is_door_locked()
        if (
            (not self._unlock_rewarded)
            and (self._door_was_locked is True)
            and (locked_now is False)
        ):
            reward += self.unlock_bonus
            self._unlock_rewarded = True

        self._door_was_locked = locked_now

        return obs, reward, terminated, truncated, info

    # ---------------- helpers ----------------

    def _grid(self):
        return getattr(self.env.unwrapped, "grid", None)

    def _agent_pos(self):
        pos = getattr(self.env.unwrapped, "agent_pos", None)
        if pos is None:
            return None
        # agent_pos can be np.array or tuple
        return (int(pos[0]), int(pos[1]))

    @staticmethod
    def _manhattan(a, b):
        return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))

    def _holding_green_key(self):
        carry = getattr(self.env.unwrapped, "carrying", None)
        return (
            carry is not None
            and getattr(carry, "type", None) == "key"
            and getattr(carry, "color", None) == "green"
        )

    def _find_green_door(self):
        grid = self._grid()
        if grid is None:
            return None
        for j in range(grid.height):
            for i in range(grid.width):
                cell = grid.get(i, j)
                if (
                    cell is not None
                    and getattr(cell, "type", None) == "door"
                    and getattr(cell, "color", None) == "green"
                ):
                    return (i, j)
        return None

    def _is_door_locked(self):
        if self._door_pos is None:
            return None
        grid = self._grid()
        door = grid.get(*self._door_pos)
        if door is None:
            return None
        return bool(getattr(door, "is_locked", False))

    def _find_blue_blocking_ball(self):
        """
        Lock onto the ORIGINAL blocking BLUE ball adjacent to the door.
        """
        if self._door_pos is None:
            return None
        grid = self._grid()
        x, y = self._door_pos

        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < grid.width and 0 <= ny < grid.height:
                obj = grid.get(nx, ny)
                if (
                    obj is not None
                    and getattr(obj, "type", None) == "ball"
                    and getattr(obj, "color", None) == "blue"
                ):
                    return (nx, ny)
        return None

    def _block_cell_has_blue_ball(self):
        if self._block_pos is None:
            return False
        grid = self._grid()
        obj = grid.get(*self._block_pos)
        return (
            obj is not None
            and getattr(obj, "type", None) == "ball"
            and getattr(obj, "color", None) == "blue"
        )


class MissionToVecWrapper(gym.ObservationWrapper):
    """
    Keeps MiniGrid dict obs BUT converts mission (string) into a fixed-size numeric vector
    so SB3 can consume it.

    Output obs:
      {
        "image": (C, H, W) float32 in [0,1],
        "mission_vec": (mission_dim,) float32
      }
    """

    def __init__(self, env, mission_dim: int = 64):
        super().__init__(env)
        self.mission_dim = int(mission_dim)

        base_space = env.observation_space
        if not isinstance(base_space, gym.spaces.Dict) or "image" not in base_space.spaces:
            raise TypeError(
                "Expected MiniGrid Dict observation with key 'image'. "
                "Are you wrapping with something that removed it?"
            )

        img_space = base_space.spaces["image"]  # (H,W,3)
        if len(img_space.shape) != 3:
            raise ValueError(f"Expected image shape (H,W,C). Got: {img_space.shape}")

        H, W, C = img_space.shape

        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(low=0.0, high=1.0, shape=(C, H, W), dtype=np.float32),
                "mission_vec": gym.spaces.Box(low=-1.0, high=1.0, shape=(self.mission_dim,), dtype=np.float32),
            }
        )

    def _encode_mission(self, mission: str) -> np.ndarray:
        vec = np.zeros((self.mission_dim,), dtype=np.float32)
        if mission is None:
            return vec

        words = mission.lower().strip().split()
        for w in words:
            vec[hash(w) % self.mission_dim] += 1.0

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def observation(self, obs):
        img = obs["image"].astype(np.float32) / 255.0  # (H,W,C)
        img = np.transpose(img, (2, 0, 1))            # (C,H,W)
        mission_vec = self._encode_mission(obs.get("mission", ""))
        return {"image": img, "mission_vec": mission_vec}


def make_single_env(grid_name: str, seed: int, mission_dim: int = 64, render_mode: str | None = None):
    """
    Build ONE env with consistent wrappers.
    Supports either standard gym IDs or the custom RandomPickup env.
    """
    if grid_name == "RandomPickup16x16":
        env = RandomPickup16x16Env(render_mode=render_mode, size=16, num_objects=6, max_steps=256)
    else:
        env = gym.make(grid_name, render_mode=render_mode)

        # Only apply shaping to the BlockedUnlockPickup task
        if "BlockedUnlockPickup" in grid_name:
            env = ShapingWrapper(env)

    env = MissionToVecWrapper(env, mission_dim=mission_dim)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def make_vec_env(grid_name: str, seed: int, n_envs: int, mission_dim: int = 64):
    """
    Vectorized env for training (Windows-safe).
    """
    def _thunk(rank: int):
        def _init():
            # Stagger seeds across envs for decorrelated rollouts
            return make_single_env(grid_name, seed=seed + rank, mission_dim=mission_dim, render_mode=None)
        return _init

    return DummyVecEnv([_thunk(i) for i in range(int(n_envs))])


# ------------------ callbacks ------------------
class VideoEvalCallback(BaseCallback):
    """
    Records a short evaluation episode every eval_freq steps while training continues.
    Produces mp4 files under video_dir.
    """

    def __init__(
        self,
        eval_env_id: str,
        eval_freq: int = 5000,
        video_dir: str = "videos",
        mission_dim: int = 64,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env_id = eval_env_id
        self.eval_freq = int(eval_freq)
        self.video_dir = video_dir
        self.mission_dim = int(mission_dim)
        os.makedirs(video_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        step = self.num_timesteps

        env = make_single_env(
            self.eval_env_id,
            seed=SEED,
            mission_dim=self.mission_dim,
            render_mode="rgb_array",
        )
        env = RecordVideo(
            env,
            video_folder=self.video_dir,
            name_prefix=f"step_{step}",
            episode_trigger=lambda _: True,
        )

        obs, _ = env.reset(seed=SEED)
        done = False
        while not done:
            action, _ = self.model.predict(obs, deterministic=False)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        env.close()
        return True


# ------------------ model ------------------
class MiniGridMultiInputExtractor(BaseFeaturesExtractor):
    """
    Extractor for Dict obs:
      - image: CNN
      - mission_vec: small MLP
    """

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 128):
        super().__init__(observation_space, features_dim)

        img_space = observation_space.spaces["image"]
        mission_space = observation_space.spaces["mission_vec"]

        n_channels = img_space.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with th.no_grad():
            sample_img = th.as_tensor(img_space.sample()[None]).float()
            n_img = self.cnn(sample_img).shape[1]

        self.mission_mlp = nn.Sequential(
            nn.Linear(mission_space.shape[0], 64),
            nn.ReLU(),
        )

        self.linear = nn.Sequential(
            nn.Linear(n_img + 64, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        img_feat = self.cnn(obs["image"])
        mission_feat = self.mission_mlp(obs["mission_vec"])
        fused = th.cat([img_feat, mission_feat], dim=1)
        return self.linear(fused)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=str, default="MiniGrid-Empty-16x16-v0", help="MiniGrid env id")
    parser.add_argument("--use_best", action="store_true", help="Load hyperparams from best_ppo_parameters.json")
    parser.add_argument("--best_path", type=str, default=DEFAULTS)
    parser.add_argument(
        "--load_model",
        type=str,
        default=None,
        help="Path to existing PPO model (without .zip), e.g. models/MiniGrid-Empty-8x8-v0_default",
    )
    parser.add_argument("--total_timesteps", type=int, default=50_000)
    parser.add_argument("--eval_freq", type=int, default=5000)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--mission_dim", type=int, default=64)
    parser.add_argument("--n_envs", type=int, default=N_ENVS, help="Number of parallel envs for training")
    args = parser.parse_args()

    grid_name = args.grid

    params = DEFAULTS.copy()
    if args.use_best:
        best = load_params(args.best_path)
        params.update(best)

    # training vec env (no render_mode)
    vec_env = make_vec_env(
        grid_name,
        seed=SEED,
        n_envs=args.n_envs,
        mission_dim=args.mission_dim,
    )

    policy_kwargs = dict(
        features_extractor_class=MiniGridMultiInputExtractor,
        features_extractor_kwargs=dict(features_dim=int(params["features_dim"])),
    )

    learning_rate = make_lr(
        schedule_name=params.get("lr_schedule", "constant"),
        lr=float(params.get("learning_rate", params.get("lr", 3e-4))),
        params=params,
    )

    video_cb = VideoEvalCallback(
        eval_env_id=grid_name,
        eval_freq=args.eval_freq,
        video_dir="videos",
        mission_dim=args.mission_dim,
    )

    if args.load_model is None:
        model = PPO(
            "MultiInputPolicy",
            vec_env,
            seed=SEED,
            device=args.device,
            verbose=1,
            learning_rate=learning_rate,
            n_steps=int(params["n_steps"]),
            batch_size=int(params["batch_size"]),
            gamma=float(params["gamma"]),
            gae_lambda=float(params["gae_lambda"]),
            ent_coef=float(params["ent_coef"]),
            vf_coef=float(params["vf_coef"]),
            clip_range=float(params["clip_range"]),
            max_grad_norm=float(params["max_grad_norm"]),
            n_epochs=int(params["n_epochs"]),
            policy_kwargs=policy_kwargs,
            tensorboard_log="./tb_logs",
        )
        reset_num_timesteps = True
        mode_tag = "scratch"
    else:
        model = PPO.load(args.load_model, env=vec_env, device=args.device)
        model.learning_rate = learning_rate
        reset_num_timesteps = False
        mode_tag = "from_pretrained"

    model.learn(
        total_timesteps=args.total_timesteps,
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name=grid_name,
        callback=video_cb,
    )

    run_tag = "best" if args.use_best else "default"
    safe_name = grid_name.replace(":", "_").replace("/", "_")
    model.save(f"models/{safe_name}_{run_tag}_{mode_tag}")

    vec_env.close()


if __name__ == "__main__":
    main()
