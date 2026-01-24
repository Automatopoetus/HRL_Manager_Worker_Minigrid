# train_manager_ppo.py
#
# Manager training (RecurrentPPO) over macro-options, using pretrained worker RecurrentPPOs.
#
# Included:
# 1) Smooth MP4 recording (primitive-step granularity):
#    - RecordVideo wraps the base env BEFORE OptionManagerEnv so every primitive step is recorded.
#
# 2) Egocentric GIF recording at primitive-step granularity.
#
# 3) Option visualization while video plays via SRT subtitles:
#    - OptionManagerEnv tracks option segments (frame ranges).
#    - After each eval episode, we locate the ACTUAL recorded MP4 path from RecordVideo and write .srt next to it.
#
# 4) --load_model support to continue training from a saved manager .zip.
#
# Example:
#   python train_manager_ppo.py --grid MiniGrid-BlockedUnlockPickup-v0 --total_timesteps 100000 --save_ego_gif --eval_freq 2000
#   python train_manager_ppo.py --grid MiniGrid-BlockedUnlockPickup-v0 --load_model models/manager_MiniGrid-BlockedUnlockPickup-v0_scratch.zip --total_timesteps 50000 --save_ego_gif
#
# NOTE:
# - Requires your existing train_ppo_basic_nlp.py providing:
#     - base.StateLoggerWrapper
#     - base.MissionToVecWrapper
#     - base.render_egocentric_rgb_rotating(env, tile_size=...)
#     - base.BaseCallback
#
# - Worker models must match the wrapper stack (mission vec, obs shapes, etc.)

import argparse
import os
from dataclasses import dataclass

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import train_ppo_basic_nlp as base
from minigrid.core.constants import OBJECT_TO_IDX

from gymnasium.wrappers import RecordVideo
from PIL import Image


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


def has_box(env_unwrapped) -> bool:
    car = env_unwrapped.carrying
    return car is not None and getattr(car, "type", None) == "box"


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

    # state-change-style
    if option_name == "get_key":
        return has_key(env_unwrapped)
    if option_name == "get_box":
        return has_box(env_unwrapped)
    if option_name == "unlock_door":
        return door_unlocked(env_unwrapped)
    if option_name == "open_door":
        return door_open(env_unwrapped)

    # approach_*: success when target is in FRONT cell
    if option_name.startswith("approach_"):
        tgt = option_name.replace("approach_", "")
        u = env_unwrapped
        fx, fy = u.front_pos
        obj = u.grid.get(fx, fy)
        return (obj is not None) and (getattr(obj, "type", None) == tgt)

    # find_and_approach_*: success when target is in FRONT cell
    if option_name.startswith("find_and_approach_"):
        tgt = option_name.replace("find_and_approach_", "")
        u = env_unwrapped
        fx, fy = u.front_pos
        obj = u.grid.get(fx, fy)
        return (obj is not None) and (getattr(obj, "type", None) == tgt)

    return False


# ============================================================
# ---- Wrapper finders (deep wrapper stacks)
# ============================================================

def find_wrapper(env, cls):
    """Walk down .env chain to find the first wrapper instance of type cls."""
    e = env
    while True:
        if isinstance(e, cls):
            return e
        if not hasattr(e, "env"):
            break
        e = e.env
    return None


def find_recordvideo(env):
    """Find the RecordVideo wrapper so we can read the ACTUAL recorded mp4 path."""
    e = env
    while True:
        if isinstance(e, RecordVideo):
            return e
        if not hasattr(e, "env"):
            break
        e = e.env
    return None


# ============================================================
# ---- Subtitles (SRT) utilities
# ============================================================

@dataclass
class OptionSegment:
    name: str
    start_frame: int  # inclusive-ish (we align to render_fps)
    end_frame: int    # inclusive-ish


def _frame_to_timestamp(frame_idx: int, fps: int) -> str:
    # SRT wants HH:MM:SS,mmm
    t = frame_idx / float(max(1, fps))
    hh = int(t // 3600)
    t -= hh * 3600
    mm = int(t // 60)
    t -= mm * 60
    ss = int(t)
    ms = int(round((t - ss) * 1000.0))
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def write_srt(path: str, segments: list[OptionSegment], fps: int):
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = _frame_to_timestamp(seg.start_frame, fps)
        end = _frame_to_timestamp(seg.end_frame, fps)
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(f"OPTION: {seg.name}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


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
      - If collect_ego=True, we capture egocentric frames for EVERY primitive step.

    Option visualization:
      - We track option segments in frame indices to write an .srt aligned to MP4 playback.
    """

    def __init__(
        self,
        env,
        workers,                     # list[RecurrentPPO]
        options,                     # list[str]
        macro_steps=20,
        deterministic_worker=False,
        reset_worker_state_each_option=False,
        stop_on_option_success=True,

        # egocentric collection
        collect_ego: bool = True,
        ego_tile_size: int = 48,

        # fps for subtitle alignment
        render_fps: int = 12,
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

        # egocentric frames
        self.collect_ego = bool(collect_ego)
        self.ego_tile_size = int(ego_tile_size)
        self._ego_frames = []

        # option segments
        self._frame_idx = 0
        self._option_segments: list[OptionSegment] = []
        self._current_option_name: str | None = None

        # Ensure base env advertises fps (RecordVideo uses env.metadata["render_fps"])
        if not hasattr(self.env, "metadata") or self.env.metadata is None:
            self.env.metadata = {}
        self.env.metadata["render_fps"] = int(render_fps)

    # ----- ego -----

    def pop_ego_frames(self):
        frames = self._ego_frames
        self._ego_frames = []
        return frames

    def _maybe_capture_ego(self):
        if not self.collect_ego:
            return
        ego_rgb = base.render_egocentric_rgb_rotating(self.env, tile_size=self.ego_tile_size)
        self._ego_frames.append(Image.fromarray(ego_rgb))

    # ----- option timeline -----

    def pop_option_segments(self):
        segs = self._option_segments
        self._option_segments = []
        return segs

    def _start_option_segment(self, option_name: str):
        # close previous segment
        if self._current_option_name is not None and self._option_segments:
            self._option_segments[-1].end_frame = max(
                self._option_segments[-1].start_frame,
                self._frame_idx
            )

        self._current_option_name = option_name
        self._option_segments.append(
            OptionSegment(name=option_name, start_frame=self._frame_idx, end_frame=self._frame_idx)
        )

    def _advance_frame(self):
        # one primitive step -> advance "frame slot"
        self._frame_idx += 1
        if self._option_segments:
            self._option_segments[-1].end_frame = self._frame_idx

    # ----- gym API -----

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self._last_obs = obs
        self._states = [None] * len(self.options)
        self._episode_starts = [True] * len(self.options)

        self._ego_frames = []
        self._frame_idx = 0
        self._option_segments = []
        self._current_option_name = None

        # capture initial frame
        self._maybe_capture_ego()

        return obs, info

    def step(self, option_idx):
        option_idx = int(option_idx)
        worker = self.workers[option_idx]
        option_name = self.options[option_idx]

        self._start_option_segment(option_name)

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

            obs, r, terminated, truncated, info = self.env.step(action)
            self._last_obs = obs
            total_reward += float(r)

            self._maybe_capture_ego()
            self._advance_frame()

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

    Smooth MP4:
      - RecordVideo wraps the base env BEFORE OptionManagerEnv, so that each
        primitive env.step(action) inside OptionManagerEnv is captured.

    Saves:
      - Egocentric GIF (primitive-step frames)
      - SRT subtitles showing manager options over time

    IMPORTANT FIX:
      - We DO NOT guess MP4 filename with glob.
      - We find the RecordVideo wrapper and read video_recorder.path.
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
        render_fps: int = 12,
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
        self.render_fps = int(render_fps)
        self.device = device

        os.makedirs(self.video_dir, exist_ok=True)

        # Load workers once for eval
        self._workers = [RecurrentPPO.load(p, device=self.device) for p in self.worker_paths]

        # used to name video files per eval
        self._video_name_prefix = "manager_eval"

    def _make_eval_env(self, render_mode="rgb_array", seed=None):
        env = gym.make(self.grid_name, render_mode=render_mode)
        env.reset(seed=int(seed) if seed is not None else None)

        # Ensure fps is stable for RecordVideo and subtitle alignment
        if not hasattr(env, "metadata") or env.metadata is None:
            env.metadata = {}
        env.metadata["render_fps"] = int(self.render_fps)

        # ---- IMPORTANT: RecordVideo wraps base env BEFORE OptionManagerEnv ----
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

            # collect ego + option timeline at primitive-step granularity
            collect_ego=self.save_ego_gif,
            ego_tile_size=self.ego_tile_size,
            render_fps=self.render_fps,
        )

        env = Monitor(env)
        return env

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        step = int(self.num_timesteps)
        eval_seed = self.seed + step

        # per-eval video prefix (for the file naming inside RecordVideo)
        self._video_name_prefix = f"manager_step_{step}"

        env = self._make_eval_env(render_mode="rgb_array", seed=eval_seed)

        obs, _ = env.reset()
        done = False

        while not done:
            option, _ = self.model.predict(obs, deterministic=self.deterministic_manager)
            obs, _, terminated, truncated, _ = env.step(option)
            done = bool(terminated) or bool(truncated)

        mgr = find_wrapper(env, OptionManagerEnv)

        # ---- Egocentric GIF ----
        if self.save_ego_gif and mgr is not None:
            ego_frames = mgr.pop_ego_frames()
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
                if self.verbose:
                    print(f"[INFO] Wrote egocentric GIF: {gif_path}")

        # ---- SRT subtitles ----
        if mgr is not None:
            segments = mgr.pop_option_segments()
            if segments:
                rv = find_recordvideo(env)
                mp4_path = None

                # Gymnasium RecordVideo has .video_recorder.path (most versions)
                if rv is not None and hasattr(rv, "video_recorder") and rv.video_recorder is not None:
                    mp4_path = getattr(rv.video_recorder, "path", None)

                if mp4_path is not None and os.path.exists(mp4_path):
                    srt_path = os.path.splitext(mp4_path)[0] + ".srt"
                    write_srt(srt_path, segments, fps=self.render_fps)
                    if self.verbose:
                        print(f"[INFO] Wrote option subtitles: {srt_path} (fps={self.render_fps})")
                else:
                    if self.verbose:
                        print("[WARN] Could not locate recorded MP4 path from RecordVideo; skipping SRT.")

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
    p.add_argument("--macro_steps", type=int, default=20)
    p.add_argument("--load_model", type=str, default=None, help="Path to a pretrained manager .zip model")

    # video/eval
    p.add_argument("--eval_freq", type=int, default=10_000)
    p.add_argument("--video_dir", type=str, default=None)
    p.add_argument("--save_ego_gif", action="store_true")

    # recording controls
    p.add_argument("--render_fps", type=int, default=12, help="FPS used by RecordVideo and SRT alignment")
    p.add_argument("--ego_gif_fps", type=int, default=12, help="FPS for egocentric GIF playback")
    p.add_argument("--deterministic_manager", action="store_true", help="Use deterministic manager actions during eval")
    p.add_argument("--deterministic_worker", action="store_true", help="Use deterministic worker actions during eval")

    args = p.parse_args()

    # -------- OPTIONS (must align with worker training) --------
    options = [
        "get_box",
        "cross_gap",
        "find_and_approach_box",
        "clear_obstacle",
        "get_key",
        "unlock_door",
    ]

    worker_paths = [
        "workers/GET_BOX.zip",
        "workers/CROSS_GAP.zip",
        "workers/FIND_BOX.zip",
        "workers/CLEAR_OBSTACLE.zip",
        "workers/GET_KEY.zip",
        "workers/UNLOCK_DOOR.zip",
    ]

    # Load workers ONCE (used inside OptionManagerEnv during training)
    workers = [RecurrentPPO.load(pth, device=args.device) for pth in worker_paths]

    def _init():
        env = gym.make(args.grid, render_mode=None)
        env.reset(seed=base.SEED)

        env = base.StateLoggerWrapper(env, log_path="state_logs/manager_states.jsonl")
        env = base.MissionToVecWrapper(env, mission_dim=args.mission_dim)
        env = Monitor(env)

        env = OptionManagerEnv(
            env,
            workers=workers,
            options=options,
            macro_steps=args.macro_steps,
            deterministic_worker=False,              # training: stochastic is fine
            reset_worker_state_each_option=False,
            stop_on_option_success=True,
            collect_ego=False,                       # training doesn't need ego frames
            ego_tile_size=48,
            render_fps=args.render_fps,
        )

        env = Monitor(env)
        return env

    env = DummyVecEnv([_init])

    if args.load_model is not None:
        print(f"[INFO] Loading manager model from {args.load_model}")
        manager = RecurrentPPO.load(args.load_model, env=env, device=args.device)

        # Optionally adjust LR when continuing:
        manager.learning_rate = 3e-4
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
            learning_rate=3e-4,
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

    # Video dir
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
        deterministic_manager=bool(args.deterministic_manager),
        deterministic_worker=bool(args.deterministic_worker),
        reset_worker_state_each_option=False,
        ego_tile_size=48,
        ego_gif_fps=int(args.ego_gif_fps),
        save_ego_gif=bool(args.save_ego_gif),
        render_fps=int(args.render_fps),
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
