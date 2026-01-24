# train_ppo_basic.py
#
# Full script with:
#  1) Correct MiniGrid symbolic observation normalization (NOT /255)
#  2) Evaluation MP4 recording (RecordVideo)
#  3) Egocentric GIF that ROTATES with agent_dir so the visible area "turns"
#
# Requires:
#   pip install pillow
#

import gymnasium as gym
import minigrid  # noqa: F401  (registers envs)
import json
import argparse
import os
import numpy as np

from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from gymnasium.wrappers import RecordVideo

import torch as th
import torch.nn as nn
from minigrid.utils.state_logger import StateLoggerWrapper

from lr_scheduler import (
    constant_lr,
    linear_lr,
    linear_lr_with_floor,
    cosine_lr,
)

from typing import Optional
from PIL import Image

from minigrid.core.constants import OBJECT_TO_IDX, COLOR_TO_IDX, STATE_TO_IDX

# ------------------ config ------------------
os.makedirs("models", exist_ok=True)
os.makedirs("videos", exist_ok=True)

SEED = 0
N_ENVS = 1

DEFAULTS = {
    "learning_rate": 3e-4,
    "lr_schedule": "constant",
    "lr_floor": 1e-5,
    "n_steps": 512,
    "batch_size": 256,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.002,
    "vf_coef": 0.5,
    "clip_range": 0.1,
    "max_grad_norm": 0.5,
    "n_epochs": 10,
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
        floor = min(floor, lr)
        return linear_lr_with_floor(lr, floor)
    if schedule_name == "cosine":
        return cosine_lr(lr)
    raise ValueError(f"Unknown lr_schedule: {schedule_name}")


def load_params(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_egocentric_rgb_rotating(env: gym.Env, tile_size: int = 48) -> np.ndarray:
    """
    Render the agent's egocentric (partial) view as RGB, then ROTATE the final image
    so it appears world-aligned (i.e., the visible area turns with the agent).

    Why needed:
    - MiniGrid gen_obs_grid() returns an agent-centric grid with "forward" aligned to UP.
      This makes the view look like it's always pointing north.
    - For human visualization, we rotate the rendered RGB to match u.agent_dir.

    MiniGrid convention: agent_dir: 0=right(E), 1=down(S), 2=left(W), 3=up(N)
    """
    u = env.unwrapped
    grid, vis_mask = u.gen_obs_grid()

    view_size = getattr(u, "agent_view_size", 7)
    # In agent-centric coordinates, agent is bottom-center
    agent_pos = (view_size // 2, view_size - 1)

    # Render the agent-centric grid (forward is UP in this view).
    # Draw arrow UP as well (for consistency before rotation).
    img = grid.render(
        tile_size=tile_size,
        agent_pos=agent_pos,
        agent_dir=3,  # draw arrow pointing up in the egocentric frame
        highlight_mask=vis_mask,
    )

    # Rotate to world-aligned orientation according to actual agent_dir.
    d = int(u.agent_dir)
    if d == 0:      # east
        img = np.rot90(img, k=3)  # 90° clockwise
    elif d == 1:    # south
        img = np.rot90(img, k=2)
    elif d == 2:    # west
        img = np.rot90(img, k=1)  # 90° counterclockwise
    elif d == 3:    # north
        pass

    return img


# ------------------ wrappers ------------------
class MissionToVecWrapper(gym.ObservationWrapper):
    """
    Keeps MiniGrid dict obs BUT:
      - Converts mission (string) into a fixed-size numeric vector
      - Converts MiniGrid symbolic image into float CHW

    IMPORTANT:
    MiniGrid obs["image"] is NOT RGB. It's symbolic IDs:
      channel 0: object_id, channel 1: color_id, channel 2: state_id
    So dividing by 255 makes everything ~0 and hurts learning.
    We normalize each channel by its max ID to get ~[0,1].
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

        img_space = base_space.spaces["image"]  # (H,W,3) uint8 symbolic IDs
        if len(img_space.shape) != 3 or img_space.shape[2] != 3:
            raise ValueError(f"Expected image shape (H,W,3). Got: {img_space.shape}")

        H, W, C = img_space.shape

        self.obj_max = max(OBJECT_TO_IDX.values()) if OBJECT_TO_IDX else 1
        self.col_max = max(COLOR_TO_IDX.values()) if COLOR_TO_IDX else 1
        self.sta_max = max(STATE_TO_IDX.values()) if STATE_TO_IDX else 1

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
        img = obs["image"].astype(np.float32)  # (H,W,3) IDs

        img[:, :, 0] = img[:, :, 0] / float(max(1, self.obj_max))
        img[:, :, 1] = img[:, :, 1] / float(max(1, self.col_max))
        img[:, :, 2] = img[:, :, 2] / float(max(1, self.sta_max))

        img = np.transpose(img, (2, 0, 1))  # (C,H,W)
        mission_vec = self._encode_mission(obs.get("mission", ""))
        return {"image": img, "mission_vec": mission_vec}


def make_single_env(
    grid_name: str,
    seed: int,
    mission_dim: int = 64,
    render_mode: Optional[str] = None,
):
    env = gym.make(grid_name, render_mode=render_mode)
    env = StateLoggerWrapper(env, log_path="state_logs/run_states.jsonl")
    env = MissionToVecWrapper(env, mission_dim=mission_dim)
    env = Monitor(env)
    env.reset(seed=SEED) #blank-out if dynamic
    return env


def make_vec_env(grid_name: str, seed: int, n_envs: int, mission_dim: int = 64):
    def _thunk(rank: int):
        def _init():
            return make_single_env(
                grid_name,
                seed=seed + rank,
                mission_dim=mission_dim,
                render_mode=None,
            )
        return _init

    return DummyVecEnv([_thunk(i) for i in range(int(n_envs))])


# ------------------ callbacks ------------------
class VideoEvalCallback(BaseCallback):
    """
    Every eval_freq steps:
      - saves an env camera MP4 (RecordVideo)
      - saves an egocentric GIF that rotates with agent_dir
    """

    def __init__(
        self,
        eval_env_id: str,
        eval_freq: int = 5000,
        video_dir: str = "videos",
        mission_dim: int = 64,
        ego_tile_size: int = 48,
        ego_gif_fps: int = 12,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env_id = eval_env_id
        self.eval_freq = int(eval_freq)
        self.video_dir = video_dir
        self.mission_dim = int(mission_dim)
        self.ego_tile_size = int(ego_tile_size)
        self.ego_gif_fps = int(ego_gif_fps)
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
        #obs, _ = env.reset()

        ego_frames = []
        done = False
        while not done:
            ego_rgb = render_egocentric_rgb_rotating(env, tile_size=self.ego_tile_size)
            ego_frames.append(Image.fromarray(ego_rgb))

            action, _ = self.model.predict(obs, deterministic=False)
            obs, _, terminated, truncated, _ = env.step(action)
            done = bool(terminated) or bool(truncated)

        gif_path = os.path.join(self.video_dir, f"ego_step_{step}.gif")
        if ego_frames:
            duration_ms = int(1000 / max(1, self.ego_gif_fps))
            ego_frames[0].save(
                gif_path,
                save_all=True,
                append_images=ego_frames[1:],
                duration=duration_ms,
                loop=0,
            )
            if self.verbose:
                print(f"[VideoEvalCallback] Saved egocentric GIF: {gif_path}")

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

class OptionManagerWrapper(gym.Wrapper):
    """
    Wraps a primitive-action env into a manager env:
      - Manager action: option_id (Discrete)
      - Wrapper executes that option policy for up to option_horizon primitive steps
      - Returns: last obs, sum reward, terminated/truncated, merged info
    """

    def __init__(
        self,
        env: gym.Env,
        option_models: list,
        option_names: list[str] | None = None,
        option_horizon: int = 15,
        deterministic_options: bool = False,
        terminate_on_success: bool = True,
        option_terminators: list | None = None,  # list of callables: (env, obs, info)->bool
    ):
        super().__init__(env)
        assert len(option_models) >= 1
        self.option_models = option_models
        self.n_options = len(option_models)
        self.option_names = option_names or [f"opt_{i}" for i in range(self.n_options)]
        self.option_horizon = int(option_horizon)
        self.deterministic_options = bool(deterministic_options)
        self.terminate_on_success = bool(terminate_on_success)
        self.option_terminators = option_terminators or [None] * self.n_options

        # Manager's action space is options
        self.action_space = gym.spaces.Discrete(self.n_options)

        # Observation space stays the same as base env (manager sees same obs)
        self.observation_space = env.observation_space

        # Recurrent state per option (for RecurrentPPO skills)
        self._opt_states = [None] * self.n_options
        self._opt_episode_start = [np.array([True], dtype=bool)] * self.n_options

        # Track last chosen option for debugging
        self.last_option = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        # Reset option recurrent states at episode start
        self._opt_states = [None] * self.n_options
        self._opt_episode_start = [np.array([True], dtype=bool)] * self.n_options
        self.last_option = None

        info = dict(info)
        info["manager_last_option"] = None
        return obs, info

    def step(self, option_id: int):
        option_id = int(option_id)
        assert 0 <= option_id < self.n_options
        self.last_option = option_id

        total_reward = 0.0
        terminated = False
        truncated = False
        info_accum = {}

        # Execute primitive steps under the chosen option
        for k in range(self.option_horizon):
            model = self.option_models[option_id]

            # Handle recurrent skills if present (RecurrentPPO.predict accepts state + episode_start)
            action, new_state = model.predict(
                self._last_obs if hasattr(self, "_last_obs") else None,
                state=self._opt_states[option_id],
                episode_start=self._opt_episode_start[option_id],
                deterministic=self.deterministic_options,
            )

            obs, reward, term, trunc, info = self.env.step(action)

            # update stored obs for next predict
            self._last_obs = obs

            # update recurrent buffers
            self._opt_states[option_id] = new_state
            done = bool(term) or bool(trunc)
            self._opt_episode_start[option_id] = np.array([done], dtype=bool)

            total_reward += float(reward)

            # merge info (keep latest + counters)
            info_accum.update(info)
            info_accum["option_id"] = option_id
            info_accum["option_name"] = self.option_names[option_id]
            info_accum["option_steps"] = k + 1

            # Option-specific termination
            term_fn = self.option_terminators[option_id]
            if term_fn is not None and term_fn(self.env, obs, info):
                break

            terminated = bool(term)
            truncated = bool(trunc)

            if done and self.terminate_on_success:
                break

        return obs, total_reward, terminated, truncated, info_accum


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
    parser.add_argument("--total_timesteps", type=int, default=200_000)
    parser.add_argument("--eval_freq", type=int, default=5000)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--mission_dim", type=int, default=64)
    parser.add_argument("--n_envs", type=int, default=N_ENVS, help="Number of parallel envs for training")
    parser.add_argument("--ego_tile_size", type=int, default=48, help="Tile pixel size for egocentric GIF rendering")
    parser.add_argument("--ego_gif_fps", type=int, default=12, help="FPS for egocentric GIF")

    args = parser.parse_args()

    grid_name = args.grid

    params = DEFAULTS.copy()
    if args.use_best:
        best = load_params(args.best_path)
        params.update(best)

    vec_env = make_vec_env(
        grid_name,
        seed=SEED,
        n_envs=args.n_envs,
        mission_dim=args.mission_dim,
    )

    policy_kwargs = dict(
        features_extractor_class=MiniGridMultiInputExtractor,
        features_extractor_kwargs=dict(features_dim=int(params["features_dim"])),
        lstm_hidden_size=256,      #for RecurrentPPO
        n_lstm_layers=1,           #for RecurrentPPO
        shared_lstm=True,          #for RecurrentPPO
        enable_critic_lstm=False,  #for RecurrentPPO
    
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
        ego_tile_size=args.ego_tile_size,
        ego_gif_fps=args.ego_gif_fps,
        verbose=1,
    )

    if args.load_model is None:
        model = RecurrentPPO(
            "MultiInputLstmPolicy",
            vec_env,
            seed=SEED,
            device=args.device,
            verbose=1,
            learning_rate=learning_rate,
            n_steps=int(params["n_steps"]),
            batch_size=int(params["batch_size"]),
            gamma=float(params["gamma"]),
            gae_lambda=float(params["gae_lambda"]), #generalized advantage estimation or lambda
            ent_coef=float(params["ent_coef"]), #entropy coefficient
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
        model = RecurrentPPO.load(args.load_model, env=vec_env, device=args.device)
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
