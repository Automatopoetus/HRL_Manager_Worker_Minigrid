# train_worker_ppo.py
#
# Skill-specific worker training for MiniGrid using RecurrentPPO,
# WITHOUT refactoring your base training file.
#
# Supports skills:
#   --skill get_key
#   --skill unlock_door   (start holding key, succeed when door becomes unlocked)
#   --skill open_door     (start with door unlocked+closed, succeed when door becomes open)
#
# Key points:
# - We reuse base.make_single_env(), which already applies:
#     StateLoggerWrapper -> MissionToVecWrapper -> Monitor
# - We DO NOT reapply MissionToVecWrapper, or you'll get shape errors.
# - We override the base fixed seeding ONCE per env instance by calling env.reset(seed=seed+rank).
# - For start-state manipulation (hold key / unlock door), we DO NOT recompute obs
#   (recomputing gen_obs() returns HWC and breaks SB3's expected CHW dict obs).
# - We add an OUTER Monitor so SB3 rollout logging reflects shaped reward.
#
# Examples:
#   python train_worker_ppo.py --grid MiniGrid-Unlock-v0 --skill unlock_door --terminate_on_success --success_reward 1.0 --step_penalty 0.001 --total_timesteps 60000
#   python train_worker_ppo.py --grid MiniGrid-Unlock-v0 --skill open_door   --terminate_on_success --success_reward 1.0 --step_penalty 0.001 --total_timesteps 60000

import argparse
import os
import gymnasium as gym
import minigrid  # noqa: F401 (registers envs)

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.core.world_object import Key, Ball, Box

import train_ppo_basic_nlp as base  # <-- your base file (keep as-is)

from gymnasium.wrappers import RecordVideo
from PIL import Image
import numpy as np


class WorkerVideoEvalCallback(base.BaseCallback):
    """
    Eval callback that uses the SAME worker-wrapped env as training,
    so videos/gifs reflect the worker skill setup.
    """
    def __init__(
        self,
        grid_name: str,
        skill: str,
        eval_freq: int,
        video_dir: str,
        seed: int,
        mission_dim: int = 64,
        success_reward: float = 1.0,
        step_penalty: float = 0.001,  #default is 0.001
        terminate_on_success: bool = True,
        ego_tile_size: int = 48,
        ego_gif_fps: int = 12,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.grid_name = grid_name
        self.skill = skill
        self.eval_freq = int(eval_freq)
        self.video_dir = video_dir
        self.seed = int(seed)
        self.mission_dim = int(mission_dim)
        self.success_reward = float(success_reward)
        self.step_penalty = float(step_penalty)
        self.terminate_on_success = bool(terminate_on_success)
        self.ego_tile_size = int(ego_tile_size)
        self.ego_gif_fps = int(ego_gif_fps)
        os.makedirs(video_dir, exist_ok=True)

    def _make_worker_eval_env(self, render_mode="rgb_array", seed=None):
        env = gym.make(self.grid_name, render_mode=render_mode)
        if seed is None:
            env.reset()
        else:
            env.reset(seed=int(seed))

        if self.skill == "unlock_door":
            env = StartHoldingKeyConsistentWrapper(env)
        elif self.skill == "open_door":
            env = StartDoorUnlockedClosedWrapper(env)

        if self.skill == "drop_item":
            env = StartHoldingAnyObjectConsistentWrapper(env, allowed_types=("key","ball"))



        env = base.StateLoggerWrapper(env, log_path="state_logs/eval_states.jsonl")
        env = base.MissionToVecWrapper(env, mission_dim=self.mission_dim)
        env = Monitor(env)

        # Apply skill wrapper so termination/reward match the worker definition
        env = SkillWrapper(
            env,
            skill=self.skill,
            success_reward=self.success_reward,
            step_penalty=self.step_penalty,
            terminate_on_success=self.terminate_on_success,
        )
        env = Monitor(env)
        return env

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        step = self.num_timesteps

        eval_seed = self.seed + step  # or np.random.randint(...)
        env = self._make_worker_eval_env(render_mode="rgb_array", seed=eval_seed)

        env = RecordVideo(
            env,
            video_folder=self.video_dir,
            name_prefix=f"step_{step}",
            episode_trigger=lambda _: True,
        )

        obs, _ = env.reset()  # IMPORTANT: uses wrappers

        ego_frames = []
        done = False
        while not done:
            # use your base rotating egocentric renderer
            ego_rgb = base.render_egocentric_rgb_rotating(env, tile_size=self.ego_tile_size)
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

        env.close()
        return True



def find_first(env_unwrapped, pred):
    """Find first object in the grid that satisfies pred(obj)->bool. Returns (x,y,obj) or None."""
    grid = env_unwrapped.grid
    W, H = grid.width, grid.height
    for y in range(H):
        for x in range(W):
            obj = grid.get(x, y)
            if obj is not None and pred(obj):
                return (x, y, obj)
    return None





class StartHoldingAnyObjectConsistentWrapper(gym.Wrapper):
    """
    Runs BEFORE MissionToVecWrapper.

    After reset(seed=...), agent starts carrying any allowed object.
    Uses env.unwrapped.np_random ONLY (no Python random).
    """

    def __init__(self, env, allowed_types=("key", "ball", "box"), prefer_existing=True):
        super().__init__(env)
        self.allowed_types = tuple(allowed_types)
        self.prefer_existing = bool(prefer_existing)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        u = self.env.unwrapped
        rng = u.np_random

        # already carrying something → leave it
        if getattr(u, "carrying", None) is not None:
            return obs, info

        # choose object type deterministically via np_random
        idx = int(rng.integers(0, len(self.allowed_types)))
        chosen_type = self.allowed_types[idx]

        # --------------------------------------------------
        # 1) Prefer existing objects on the grid
        # --------------------------------------------------
        if self.prefer_existing:
            candidates = []
            grid = u.grid
            for y in range(grid.height):
                for x in range(grid.width):
                    obj = grid.get(x, y)
                    if obj is not None and getattr(obj, "type", None) in self.allowed_types:
                        candidates.append((x, y, obj))

            if candidates:
                cx = int(rng.integers(0, len(candidates)))
                x, y, obj = candidates[cx]
                grid.set(x, y, None)
                u.carrying = obj
                if hasattr(obj, "cur_pos"):
                    obj.cur_pos = None

                if hasattr(u, "gen_obs"):
                    obs = u.gen_obs()
                return obs, info

        # --------------------------------------------------
        # 2) Otherwise spawn a fresh object and carry it
        # --------------------------------------------------
        if chosen_type == "key":
            obj = Key("yellow")
        elif chosen_type == "ball":
            obj = Ball("blue")
        elif chosen_type == "box":
            obj = Box("red")
        else:
            raise ValueError(f"Unsupported object type: {chosen_type}")

        u.carrying = obj
        if hasattr(obj, "cur_pos"):
            obj.cur_pos = None

        if hasattr(u, "gen_obs"):
            obs = u.gen_obs()

        return obs, info



class StartHoldingKeyConsistentWrapper(gym.Wrapper):
    """
    Runs BEFORE MissionToVecWrapper.
    After reset(seed=...), we:
      - remove all keys from grid
      - set u.carrying to one key
      - recompute raw obs using unwrapped gen_obs()
    Returns raw MiniGrid obs (HWC + mission string), which MissionToVecWrapper will convert to CHW.
    """
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        u = self.env.unwrapped

        # collect all keys
        keys = []
        grid = u.grid
        W, H = grid.width, grid.height
        for y in range(H):
            for x in range(W):
                obj = grid.get(x, y)
                if obj is not None and getattr(obj, "type", None) == "key":
                    keys.append((x, y, obj))

        if keys:
            # take first key to carry
            kx, ky, key_obj = keys[0]

            # remove ALL keys from map
            for x, y, _ in keys:
                u.grid.set(x, y, None)

            # carry the key
            u.carrying = key_obj
            if hasattr(key_obj, "cur_pos"):
                key_obj.cur_pos = None

            # recompute obs NOW so reset obs matches new state
            if hasattr(u, "gen_obs"):
                obs = u.gen_obs()

        return obs, info



class StartDoorUnlockedClosedWrapper(gym.Wrapper):
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        u = self.env.unwrapped

        found_door = find_first(u, lambda o: getattr(o, "type", None) == "door")
        if found_door is not None:
            _, _, door = found_door
            if hasattr(door, "is_locked"):
                door.is_locked = False
            if hasattr(door, "is_open"):
                door.is_open = False

            if hasattr(u, "gen_obs"):
                obs = u.gen_obs()

        return obs, info


class SkillWrapper(gym.Wrapper):
    """
    Skill shaping wrapper.

    Supported skills (by string):
      - "get_key"
      - "unlock_door"
      - "open_door"
      - "approach_key" / "approach_ball" / "approach_box" / "approach_door"
      - "clear_obstacle"   (move obstacle off the block tile next to the door)

    Key fixes included:
      1) clear_obstacle does NOT succeed immediately on pickup:
         - requires obstacle to be OFF the block tile AND
         - requires the agent to have DROPPED the obstacle somewhere (not still carrying it)

      2) dropped_key penalty won't instantly terminate clear_obstacle when swapping carry:
         - dropped_key penalty can be limited to key-related skills, OR
         - can ignore "dropped key" events that are actually a swap into an obstacle.
         This implementation limits dropped_key enforcement to key-related skills.
    """

    OBJ_ID = {
        "unseen": 0,
        "empty": 1,
        "wall": 2,
        "floor": 3,
        "door": 4,
        "key": 5,
        "ball": 6,
        "box": 7,
        "goal": 8,
        "lava": 9,
        # "agent": 10  # sometimes present in some encodings; usually not in grid image
    }


    def __init__(
        self,
        env,
        skill: str,
        success_reward: float = 1.0,
        step_penalty: float = 0.0,
        terminate_on_success: bool = True,
        
        # explore intrinsic
        visit_bonus: float = 0.02,
        revisit_penalty: float = 0.0,
        use_visit_bonus: bool = True,
        # stall detection
        stall_steps: int = 10,
        stall_penalty: float = 0.00,
        debug: bool = False,
        # wrong-pickup shaping (for get_box/get_key/etc)
        wrong_pick_penalty: float = 0.0,
        terminate_on_wrong_pick: bool = False,

        # key-drop shaping
        drop_penalty: float = 1.0,
        terminate_on_drop: bool = True,
        # obstacle-drop shaping
        bad_drop_penalty: float = 1.0,
        terminate_on_bad_drop: bool = True,
        obstacle_types=("ball", "box"),
        # optional debug prints
    ):
        super().__init__(env)

        self.skill = str(skill)
        self.success_reward = float(success_reward)
        self.step_penalty = float(step_penalty)
        self.terminate_on_success = bool(terminate_on_success)
        self._started_with_item = False
        self._dropped_once = False



        self.use_visit_bonus = bool(use_visit_bonus)
        self.visit_bonus = float(visit_bonus)
        self.revisit_penalty = float(revisit_penalty)
        self.stall_steps = int(stall_steps)
        self.stall_penalty = float(stall_penalty)
        self.debug = bool(debug)

        self.wrong_pick_penalty = float(wrong_pick_penalty)
        self.terminate_on_wrong_pick = bool(terminate_on_wrong_pick)

        self.drop_penalty = float(drop_penalty)
        self.terminate_on_drop = bool(terminate_on_drop)

        self.bad_drop_penalty = float(bad_drop_penalty)
        self.terminate_on_bad_drop = bool(terminate_on_bad_drop)

        self.obstacle_types = set(obstacle_types)
        self.debug = bool(debug)

        # episode trackers
        self._done_skill = False
        self._visited = set()
        self._prev_pos = None
        self._stuck_count = 0

        self._door_xy = None
        self._block_xy = None

        self._prev_carry_type = None

        # For clear_obstacle: only succeed after a drop occurred
        self._started_blocked = False
        self._dropped_obstacle_somewhere = False

        self._explore_any = (self.skill == "explore_find_any")
        self._explore_any_ids = {
            self.OBJ_ID["key"],
            self.OBJ_ID["ball"],
            self.OBJ_ID["door"],
            self.OBJ_ID["box"],
        }

        self._explore_target_name = None
        if self.skill.startswith("explore_find_"):
            self._explore_target_name = self.skill.replace("explore_find_", "").strip()
            if self._explore_target_name not in self.OBJ_ID:
                raise ValueError(f"Unknown explore target: {self._explore_target_name}")

        # Approach config
        self.approach_target = None
        if self.skill == "approach_key":
            self.approach_target = "key"
        elif self.skill == "approach_ball":
            self.approach_target = "ball"
        elif self.skill == "approach_box":
            self.approach_target = "box"
        elif self.skill == "approach_door":
            self.approach_target = "door"

        # find_and_approach_* config
        self.find_and_approach_target = None
        if self.skill.startswith("find_and_approach_"):
            self.find_and_approach_target = self.skill.replace("find_and_approach_", "").strip()
            if self.find_and_approach_target not in ("key", "ball", "box", "door"):
                raise ValueError(f"Unknown find_and_approach target: {self.find_and_approach_target}")

            # (optional) track if we've ever seen the target this episode
            self._seen_target_once = False
        else:
            self._seen_target_once = False


        # cross_gap skill state
        self._gap_cells = set()




    # ---------------- reset ----------------
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)


        self._done_skill = False

        self._visited = set()
        self._seen_target_once = False

        self._door_xy = None
        self._block_xy = None
        self._started_blocked = False
        self._dropped_obstacle_somewhere = False

        u = self.env.unwrapped

        self._prev_pos = tuple(getattr(u, "agent_pos", (None, None)))
        self._stuck_count = 0


        car = getattr(u, "carrying", None)
        self._prev_carry_type = getattr(car, "type", None) if car is not None else None

        self._started_with_item = (car is not None)
        self._dropped_once = False

        if self.skill == "cross_gap":
            self._gap_cells = self._compute_gap_cells(u)
        else:
            self._gap_cells = set()


        # mark starting cell visited
        if self._prev_pos[0] is not None:
            self._visited.add((self._prev_pos[0], self._prev_pos[1]))

        if self.skill == "clear_obstacle":
            # Identify the obstacle-adjacent-to-door tile that is currently blocked.
            self._block_xy = self._get_block_xy_from_obstacle(u)
            self._started_blocked = (self._block_xy is not None)
            if self.debug:
                print(
                    "[clear_obstacle reset]",
                    "door_xy=", self._door_xy,
                    "block_xy=", self._block_xy,
                    "started_blocked=", self._started_blocked
                )

        return obs, info

    # ---------------- helpers ----------------


    def _target_carry_type(self):
        if self.skill == "get_box":
            return "box"
        if self.skill == "get_key":
            return "key"
        return None

    def _is_door_open(self, obj) -> bool:
        return (obj is not None) and getattr(obj, "type", None) == "door" and bool(getattr(obj, "is_open", False))

    def _is_obstacle_for_gap(self, obj):
        if obj is None:
            return False
        t = getattr(obj, "type", None)
        if t in ("wall", "lava"):
            return True
        if t == "door":
            # obstacle only if NOT open
            return not bool(getattr(obj, "is_open", False))
        return False

    def _is_walkable_cell(self, obj):
        if obj is None:
            return True
        return getattr(obj, "type", None) in ("floor", "goal")

    def _is_open_for_gap(self, obj):
        if obj is None:
            return True
        t = getattr(obj, "type", None)
        if t in ("floor", "goal"):
            return True
        if t == "door":
            return bool(getattr(obj, "is_open", False))
        return False

    def _compute_gap_cells(self, u):
        gaps = set()
        W, H = u.grid.width, u.grid.height

        for y in range(1, H - 1):
            for x in range(1, W - 1):
                c = u.grid.get(x, y)
                if not self._is_open_for_gap(c):
                    continue

                left  = u.grid.get(x - 1, y)
                right = u.grid.get(x + 1, y)
                up    = u.grid.get(x, y - 1)
                down  = u.grid.get(x, y + 1)

                # "choke point" definition:
                # barrier on two opposite sides AND open on the other two
                lr_barrier = self._is_obstacle_for_gap(left) and self._is_obstacle_for_gap(right)
                ud_open    = self._is_open_for_gap(up) and self._is_open_for_gap(down)

                ud_barrier = self._is_obstacle_for_gap(up) and self._is_obstacle_for_gap(down)
                lr_open    = self._is_open_for_gap(left) and self._is_open_for_gap(right)

                if (lr_barrier and ud_open) or (ud_barrier and lr_open):
                    gaps.add((x, y))

        return gaps


    def _target_visible_raw(self) -> bool:
        u = self.env.unwrapped
        raw = u.gen_obs()                 # raw MiniGrid obs
        img = raw["image"]                # HWC uint8 usually
        obj_layer = img[:, :, 0]          # object ids
        target_id = OBJECT_TO_IDX[self._explore_target_name]
        return bool((obj_layer == target_id).any())

    def _any_target_visible_raw(self) -> bool:
        u = self.env.unwrapped
        raw = u.gen_obs()
        obj_layer = raw["image"][:, :, 0]
        ids = [OBJECT_TO_IDX[k] for k in ("key","ball","door","box")]
        return bool(np.isin(obj_layer, ids).any())

    def _raw_visible_obj(self, obj_name: str) -> bool:
        u = self.env.unwrapped
        img0 = u.gen_obs()["image"][:, :, 0]
        return bool((img0 == OBJECT_TO_IDX[obj_name]).any())
     
        
    def _any_target_visible(self, obs) -> bool:
        if not isinstance(obs, dict) or "image" not in obs:
            return False

        img = obs["image"]
        # handle CHW or HWC
        if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
            img0 = img[0]      # CHW
        else:
            img0 = img[:, :, 0]      # HWC

        # ignore unseen/empty/floor to avoid false positives
        return bool(np.isin(img0, list(self._explore_any_ids)).any())

    
    def _target_visible(self, obs) -> bool:
        """
        True if target is anywhere in obs["image"] (channel 0 object-id).
        Works with SB3 MultiInput obs dict.
        """
        if self._explore_target_name is None:
            return False
        if not isinstance(obs, dict) or "image" not in obs:
            return False

        img = obs["image"]
        # handle CHW or HWC just in case
        if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
            # CHW -> HWC
            img0 = img[0, :, :]
        else:
            # HWC
            img0 = img[:, :, 0]

        target_id = OBJECT_TO_IDX[self._explore_target_name]
        
        print("image shape:", img.shape, "dtype:", img.dtype,
            "min/max:", img.min(), img.max(),
            "unique0:", np.unique(img[0])[:20])
        print("OBJECT_TO_IDX['ball'] =", OBJECT_TO_IDX["ball"])


        return bool(np.any(img0 == target_id))

    
    def _front_cell_type(self, u):
        fx, fy = u.front_pos
        obj = u.grid.get(fx, fy)
        return getattr(obj, "type", None)

    def _get_door(self, u):
        if self._door_xy is None:
            found = find_first(u, lambda o: getattr(o, "type", None) == "door")
            if not found:
                return None
            x, y, _ = found
            self._door_xy = (x, y)

        x, y = self._door_xy
        door = u.grid.get(x, y)
        if door is None or getattr(door, "type", None) != "door":
            return None
        return door

    def _in_bounds(self, u, x, y):
        return 0 <= x < u.grid.width and 0 <= y < u.grid.height

    def _get_block_xy_from_obstacle(self, u):
        """
        For clear_obstacle, define the 'block tile' as the door-adjacent tile
        that currently contains an obstacle (ball/box).
        If none contains an obstacle, return None (meaning not started blocked).
        """
        door = self._get_door(u)
        if door is None:
            return None

        dx, dy = self._door_xy
        for nx, ny in ((dx + 1, dy), (dx - 1, dy), (dx, dy + 1), (dx, dy - 1)):
            if not self._in_bounds(u, nx, ny):
                continue
            obj = u.grid.get(nx, ny)
            t = getattr(obj, "type", None) if obj is not None else None
            if t in self.obstacle_types:
                return (nx, ny)

        return None

    def _obstacle_on_block_tile(self, u) -> bool:
        """True if the currently tracked block tile still has an obstacle."""
        if self._block_xy is None:
            return False
        bx, by = self._block_xy
        obj = u.grid.get(bx, by)
        return (obj is not None) and (getattr(obj, "type", None) in self.obstacle_types)

    # ---------------- success conditions ----------------
    def _skill_success(self, obs) -> bool:
        u = self.env.unwrapped
        
        # find_and_approach_* succeeds when target is in FRONT cell.
        # We optionally update a "seen" flag so you can log/debug.
        if self.skill.startswith("find_and_approach_"):
            tgt = self.find_and_approach_target
            if tgt is not None and self._raw_visible_obj(tgt):
                self._seen_target_once = True

            # success == approached (front cell is target)
            return (tgt is not None) and (self._front_cell_type(u) == tgt)

        if self.skill == "cross_gap":
            pos = tuple(getattr(u, "agent_pos", (None, None)))
            return pos in self._gap_cells


        if self.skill == "explore_find_any":
            return self._any_target_visible_raw()

        if self.skill.startswith("explore_find_"):
            return self._target_visible_raw()

        # approach_* succeeds when the target is directly in front
        if self.skill.startswith("approach_"):
            return (self.approach_target is not None) and (self._front_cell_type(u) == self.approach_target)

        if self.skill == "get_key":
            car = u.carrying
            return (car is not None) and (getattr(car, "type", None) == "key")

        if self.skill == "get_box":
            car = u.carrying
            return (car is not None) and (getattr(car, "type", None) == "box")

        if self.skill == "unlock_door":
            door = self._get_door(u)
            return (door is not None) and (not bool(getattr(door, "is_locked", False)))

        if self.skill == "open_door":
            door = self._get_door(u)
            return (door is not None) and bool(getattr(door, "is_open", False))

        if self.skill == "drop_item":
            car = getattr(u, "carrying", None)
            return bool(self._started_with_item) and (car is None)


        if self.skill == "clear_obstacle":
            # Don't auto-succeed if episode didn't start blocked
            if not self._started_blocked:
                return False

            # Must be cleared...
            cleared = (not self._obstacle_on_block_tile(u))

            # ...AND must have DROPPED the obstacle somewhere (prevents "success on pickup")
            car = u.carrying
            carry_type = getattr(car, "type", None) if car is not None else None
            not_carrying_obstacle = (carry_type not in self.obstacle_types)

            return cleared and self._dropped_obstacle_somewhere and not_carrying_obstacle

        return False

    # ---------------- step ----------------
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        u = self.env.unwrapped

        reward = float(reward)
        info = dict(info) if info is not None else {}

        # step penalty
        if self.step_penalty:
            reward -= float(self.step_penalty)

        # optional: first-sight bonus for find_and_approach_* (speeds learning)
        if self.skill.startswith("find_and_approach_"):
            tgt = self.find_and_approach_target
            if tgt is not None:
                now_visible = self._raw_visible_obj(tgt)
                if now_visible and (not self._seen_target_once):
                    self._seen_target_once = True
                    reward += 0.02   # tune: 0.02~0.1
                    info["first_seen_bonus"] = True


        # visitation intrinsic (cheap DIER-lite)
        if (self.skill == "explore_find_any" or self.skill.startswith("find_and_approach_")) and self.use_visit_bonus:
            pos = tuple(getattr(u, "agent_pos", (None, None)))
            if pos[0] is not None:
                key = (pos[0], pos[1])
                if key not in self._visited:
                    self._visited.add(key)
                    reward += self.visit_bonus
                    info["visit_bonus"] = True
                else:
                    if self.revisit_penalty:
                        reward -= self.revisit_penalty

        # stall penalty
        pos = tuple(getattr(u, "agent_pos", (None, None)))
        if pos == self._prev_pos:
            self._stuck_count += 1
            if self._stuck_count >= self.stall_steps:
                reward -= self.stall_penalty
                info["stall_penalty"] = True
        else:
            self._stuck_count = 0
            self._prev_pos = pos

        # track carrying transitions
        car = getattr(u, "carrying", None)
        carry_type = getattr(car, "type", None) if car is not None else None
        prev_type = self._prev_carry_type
        self._prev_carry_type = carry_type

        # if MiniGrid action enum: 4 == drop (or use u.actions.drop)
        try:
            drop_action = (action == self.env.unwrapped.actions.drop)
        except Exception:
            drop_action = False

        if drop_action:
            self._dropped_once = True



        # ---- punish picking up the WRONG object for get_* skills ----
        # Detect a pickup event as: (action==pickup) and (prev None -> now something)
        if action == getattr(u, "actions", u.actions).pickup:
            tgt = self._target_carry_type()
            if tgt is not None:
                picked_something = (prev_type is None) and (carry_type is not None)
                if picked_something and (carry_type != tgt):
                    reward -= float(self.wrong_pick_penalty)
                    info["wrong_pickup"] = True
                    info["picked_type"] = carry_type
                    info["target_type"] = tgt
                    if self.terminate_on_wrong_pick:
                        info["terminated_by_wrong_pickup"] = False
                        return obs, reward, True, bool(truncated), info



        # ---- clear_obstacle: detect dropping obstacle; punish dropping onto the block tile ----
        if self.skill == "clear_obstacle":
            dropped_obstacle = (prev_type in self.obstacle_types) and (carry_type not in self.obstacle_types)
            if dropped_obstacle:
                self._dropped_obstacle_somewhere = True

                # after drop, if the block tile is STILL blocked, you dropped back onto it (or re-blocked it)
                if self._obstacle_on_block_tile(u):
                    reward -= float(self.bad_drop_penalty)
                    info["bad_drop_on_block_tile"] = True
                    if self.terminate_on_bad_drop:
                        info["terminated_by_bad_drop"] = True
                        return obs, reward, True, bool(truncated), info


        # ---- optional: punish dropping key (but only on key-related skills) ----
        # This prevents "clear_obstacle terminates when it swaps from key -> ball"
        if self.skill in {"get_key", "unlock_door", "open_door"}:
            dropped_key = (prev_type == "key") and (carry_type != "key")
            if dropped_key:
                reward -= float(self.drop_penalty)
                info["dropped_key"] = True
                if self.terminate_on_drop:
                    info["terminated_by_drop"] = True
                    return obs, reward, True, bool(truncated), info



        # ---- success bonus ----
        if (not self._done_skill) and self._skill_success(obs):
            self._done_skill = True
            reward += float(self.success_reward)

            info["skill_success"] = True
            info["skill"] = self.skill

            if self.terminate_on_success:
                info["terminated_by_skill"] = True
                return obs, reward, True, bool(truncated), info

        return obs, reward, bool(terminated), bool(truncated), info



def make_skill_vec_env(
    grid_name: str,
    seed: int,
    n_envs: int,
    mission_dim: int,
    skill: str,
    success_reward: float,
    step_penalty: float,
    terminate_on_success: bool,
    drop_penalty: float,
    terminate_on_drop: bool,
    wrong_pick_penalty: float,
    terminate_on_wrong_pick: bool,

    
):
    """
    Builds a DummyVecEnv of skill-shaped envs.

    We reuse base.make_single_env(), then:
      - override base's fixed seed once with env.reset(seed=seed+rank)
      - apply start-state wrappers (for unlock/open skills)
      - apply SkillWrapper for reward+termination
      - apply OUTER Monitor so SB3 ep_rew_mean reflects shaped reward
    """

    def _thunk(rank: int):
        def _init():
            env = gym.make(grid_name, render_mode=None)

            # Seed ONCE per env instance (SB3 will call reset() later without seed)
            env.reset(seed=seed + rank)

            # Your custom start-state wrapper MUST be here (before MissionToVecWrapper)
            if skill == "unlock_door":
                env = StartHoldingKeyConsistentWrapper(env)
            elif skill == "open_door":
                env = StartDoorUnlockedClosedWrapper(env)  # can also be a "consistent" wrapper if you want
            if skill == "drop_item":
                env = StartHoldingAnyObjectConsistentWrapper(env, allowed_types=("key","ball"))


            # Now apply the same wrappers as base.make_single_env does
            env = base.StateLoggerWrapper(env, log_path="state_logs/run_states.jsonl")
            env = base.MissionToVecWrapper(env, mission_dim=mission_dim)
            env = Monitor(env)

            # Skill shaping outside Monitor
            env = SkillWrapper(
                env,
                skill=skill,
                success_reward=success_reward,
                step_penalty=step_penalty,
                terminate_on_success=terminate_on_success,
                drop_penalty=drop_penalty,
                terminate_on_drop=terminate_on_drop,
                wrong_pick_penalty=wrong_pick_penalty,
                terminate_on_wrong_pick=terminate_on_wrong_pick,
                # drop_penalty=..., terminate_on_drop=...  (if you added these)
            )

            # Outer monitor for shaped reward logging
            env = Monitor(env)

            return env

        return _init

    return DummyVecEnv([_thunk(i) for i in range(int(n_envs))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", type=str, default="MiniGrid-Unlock-v0")
    p.add_argument("--skill", type=str, required=True, choices=[
        "get_key", "unlock_door", "open_door", 
        "approach_ball",  "approach_key", "approach_box", 
        "approach_door", "clear_obstacle", "explore_find_any", 
        "explore_find_key", "explore_find_ball", "explore_find_door",
        "explore_find_box", "find_and_approach_ball", "find_and_approach_box",
        "find_and_approach_key", "find_and_approach_door", "cross_gap",
        "get_box", "drop_item"])
    p.add_argument("--total_timesteps", type=int, default=60_000)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    p.add_argument("--mission_dim", type=int, default=64)
    p.add_argument("--n_envs", type=int, default=1)

    p.add_argument("--success_reward", type=float, default=1.0)
    p.add_argument("--step_penalty", type=float, default=0.001)
    p.add_argument("--terminate_on_success", action="store_true")
    p.add_argument("--drop_penalty", type=float, default=0.0)
    p.add_argument("--terminate_on_drop", action="store_true")
    p.add_argument("--wrong_pick_penalty", type=float, default=0.0)
    p.add_argument("--terminate_on_wrong_pick", action="store_true")

    p.add_argument("--learning_rate", type=float,default=3e-4,help="Override learning rate (e.g. 3e-4, 1e-4). "
         "If not set, use value from base.DEFAULTS / best params.")
    p.add_argument("--use_best", action="store_true")
    p.add_argument("--best_path", type=str, default="best_ppo_parameters.json")
    p.add_argument("--eval_freq", type=int, default=5000)
    p.add_argument("--load_model", type=str, default=None)

    args = p.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("videos", exist_ok=True)

    params = base.DEFAULTS.copy()
    if args.use_best:
        params.update(base.load_params(args.best_path))

    if args.learning_rate is not None:
        lr_value = float(args.learning_rate)
    else:
        lr_value = float(params.get("learning_rate", 3e-4))

    lr = base.make_lr(
        schedule_name=params.get("lr_schedule", "constant"),
        lr=lr_value,
        params=params,
    )

    env = make_skill_vec_env(
        grid_name=args.grid,
        seed=base.SEED,
        n_envs=args.n_envs,
        mission_dim=args.mission_dim,
        skill=args.skill,
        success_reward=args.success_reward,
        step_penalty=args.step_penalty,
        terminate_on_success=args.terminate_on_success,
        drop_penalty=args.drop_penalty,
        terminate_on_drop=args.terminate_on_drop,
        wrong_pick_penalty=args.wrong_pick_penalty,
        terminate_on_wrong_pick=args.terminate_on_wrong_pick,
    )

    policy_kwargs = dict(
        features_extractor_class=base.MiniGridMultiInputExtractor,
        features_extractor_kwargs=dict(features_dim=int(params["features_dim"])),
        lstm_hidden_size=256,
        n_lstm_layers=1,
        shared_lstm=True,
        enable_critic_lstm=False,
    )


    # NOTE: base.VideoEvalCallback uses base.make_single_env (no skill wrappers)
    cb = WorkerVideoEvalCallback(
        grid_name=args.grid,
        skill=args.skill,
        eval_freq=args.eval_freq,
        video_dir=f"videos/worker_{args.skill}",
        seed=base.SEED,
        mission_dim=args.mission_dim,
        success_reward=args.success_reward,
        step_penalty=args.step_penalty,
        terminate_on_success=args.terminate_on_success,
        verbose=1,
    )

    if args.load_model:
        model = RecurrentPPO.load(args.load_model, env=env, device=args.device)
        model.learning_rate = lr
        model._setup_lr_schedule()

        new_lr = float(model.lr_schedule(1.0))  # progress_remaining=1.0 at start of (continued) training
        for pg in model.policy.optimizer.param_groups:
            pg["lr"] = new_lr

        print("[INFO] Loaded model. Optimizer LR =", model.policy.optimizer.param_groups[0]["lr"])

        reset_num_timesteps = False
        mode_tag = "from_pretrained"
    else:
        model = RecurrentPPO(
            "MultiInputLstmPolicy",
            env,
            seed=base.SEED,
            device=args.device,
            verbose=1,
            learning_rate=lr,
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

    model.learn(
        total_timesteps=args.total_timesteps,
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name=f"{args.grid}_worker_{args.skill}",
        callback=cb,
    )

    safe = args.grid.replace(":", "_").replace("/", "_")
    model.save(f"models/worker_{safe}_{args.skill}_{mode_tag}.zip")

    env.close()


if __name__ == "__main__":
    main()
