import gymnasium as gym
import json
import os
from typing import Any, Dict, Optional

from minigrid.core.constants import OBJECT_TO_IDX, COLOR_TO_IDX

# Reverse maps for MiniGrid symbolic tile decoding
IDX_TO_OBJECT = {v: k for k, v in OBJECT_TO_IDX.items()}
IDX_TO_COLOR = {v: k for k, v in COLOR_TO_IDX.items()}

# Default MiniGrid action naming (works even if env restricts action_space.n)
ACTION_ID_TO_NAME = {
    0: "left",
    1: "right",
    2: "forward",
    3: "pickup",
    4: "drop",
    5: "toggle",
    6: "done",
}


class StateLoggerWrapper(gym.Wrapper):
    """
    Phi-3 friendly state logger (JSONL).

    Goals:
    - Compact, semantic, stable: logs symbolic MiniGrid tile-encoding (OBJECT_IDX, COLOR_IDX, STATE)
    - Avoids teaching "spin/idle": periodic logging happens ONLY at "decision points"
      (junctions / blocked front / goal/door in view), plus event-based logging.
    - Works with your MissionToVecWrapper pipeline because it pulls raw symbolic obs from env.unwrapped.gen_obs().

    What gets logged per record:
      - episode, step, global_step
      - action_id + action_name
      - reward, terminated, truncated
      - reason (pipe-separated)
      - mission (string)
      - agent_pos, agent_dir
      - carrying {type,color} or None
      - view_tokens: front/front_left/front_right + front_ray (tokens like 'door:green:locked', 'goal:green', etc.)
      - decision_point: True/False

    Logging triggers:
      - ALWAYS on reset
      - episode_end
      - carry_changed
      - door_changed (first door signature change)
      - reward_spike (abs(reward) >= threshold)
      - decision_point + periodic budget (every N global steps)  [prevents overlogging]
      - action change at decision points (optional signal)

    File format:
      - JSON Lines (.jsonl): one JSON dict per line
      - Suitable for later conversion into (prompt -> action) pairs for Phi-3
    """

    def __init__(
        self,
        env,
        log_path: str = "state_logs/run_states.jsonl",
        periodic_every_steps: int = 50,           # coarse periodic budget; only logs if decision point
        reward_event_threshold: float = 0.05,     # log if |reward| >= threshold
        max_steps_per_episode_log: int = 5000,    # safety cap (rarely needed)
        log_mission: bool = True,
        log_front_ray_len: int = 6,
        log_when_action_changes_at_decision: bool = True,
    ):
        super().__init__(env)

        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.f = open(log_path, "a", encoding="utf-8")

        self.periodic_every_steps = int(periodic_every_steps)
        self.reward_event_threshold = float(reward_event_threshold)
        self.max_steps_per_episode_log = int(max_steps_per_episode_log)
        self.log_mission = bool(log_mission)
        self.log_front_ray_len = int(log_front_ray_len)
        self.log_when_action_changes_at_decision = bool(log_when_action_changes_at_decision)

        self.episode_idx = 0
        self.step_idx = 0
        self.global_step = 0

        # previous-step trackers for event detection
        self._prev_carry_sig = None
        self._prev_door_sig = None
        self._prev_action = None

    # ---------------- Gym API ----------------

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self.step_idx = 0
        self.episode_idx += 1

        # init trackers
        self._prev_carry_sig = self._carry_signature()
        self._prev_door_sig = self._door_signature()
        self._prev_action = None

        # Always log reset state
        self._write_record(
            action=None,
            reward=0.0,
            terminated=False,
            truncated=False,
            reason="reset",
        )
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        ended = bool(terminated or truncated)

        # event signals
        carry_sig = self._carry_signature()
        door_sig = self._door_signature()

        carry_changed = (carry_sig != self._prev_carry_sig)
        door_changed = (door_sig != self._prev_door_sig)
        reward_spike = (abs(float(reward)) >= self.reward_event_threshold)

        # decision point detection (egocentric)
        view = self._agent_view_tokens()
        decision_point = self._is_decision_point(view)

        periodic_budget_hit = (self.global_step % self.periodic_every_steps == 0)
        periodic = periodic_budget_hit and decision_point

        action_changed = (self._prev_action is None) or (int(action) != int(self._prev_action))
        action_change_at_decision = decision_point and action_changed and self.log_when_action_changes_at_decision

        # log rule
        should_log = (
            periodic
            or carry_changed
            or door_changed
            or reward_spike
            or action_change_at_decision
            or ended
            or (self.step_idx == 0)  # first step after reset can be helpful
        )

        # safety cap per episode
        if self.step_idx > self.max_steps_per_episode_log:
            should_log = False

        if should_log:
            reasons = []
            if periodic: reasons.append("periodic_decision")
            if carry_changed: reasons.append("carry_changed")
            if door_changed: reasons.append("door_changed")
            if reward_spike: reasons.append("reward_spike")
            if action_change_at_decision: reasons.append("action_change_at_decision")
            if ended: reasons.append("episode_end")
            if self.step_idx == 0: reasons.append("first_step")
            self._write_record(
                action=action,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                reason="|".join(reasons),
            )

        # update trackers
        self._prev_carry_sig = carry_sig
        self._prev_door_sig = door_sig
        self._prev_action = int(action)

        self.step_idx += 1
        self.global_step += 1

        if ended:
            self.f.flush()

        return obs, reward, terminated, truncated, info

    def close(self):
        try:
            if hasattr(self, "f") and self.f and not self.f.closed:
                self.f.flush()
                self.f.close()
        finally:
            super().close()

    # ---------------- Logging ----------------

    def _write_record(self, action, reward, terminated, truncated, reason: str):
        env = self.env.unwrapped

        pos = getattr(env, "agent_pos", None)
        d = getattr(env, "agent_dir", None)

        action_id = None if action is None else int(action)
        action_name = None if action is None else ACTION_ID_TO_NAME.get(int(action), str(int(action)))

        view = self._agent_view_tokens()
        rec: Dict[str, Any] = {
            "episode": int(self.episode_idx),
            "step": int(self.step_idx),
            "global_step": int(self.global_step),
            "action": action_id,
            "action_name": action_name,
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "reason": reason,
            "agent_pos": list(map(int, pos)) if pos is not None else None,
            "agent_dir": int(d) if d is not None else None,
            "carrying": self._carry_dict(),
            "door": self._door_dict(),
            "view_tokens": view,
            "decision_point": bool(self._is_decision_point(view)),
        }

        if self.log_mission:
            rec["mission"] = getattr(env, "mission", None)

        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------------- Signatures / state extraction ----------------

    def _carry_dict(self) -> Optional[Dict[str, Any]]:
        env = self.env.unwrapped
        carry = getattr(env, "carrying", None)
        if carry is None:
            return None
        return {"type": getattr(carry, "type", None), "color": getattr(carry, "color", None)}

    def _carry_signature(self):
        c = self._carry_dict()
        if c is None:
            return None
        return (c.get("type", None), c.get("color", None))

    def _door_dict(self) -> Optional[Dict[str, Any]]:
        """
        Finds the first door in the world grid.
        (Good enough for most MiniGrid tasks; adjust if you have multiple doors.)
        """
        env = self.env.unwrapped
        grid = getattr(env, "grid", None)
        if grid is None:
            return None

        for j in range(grid.height):
            for i in range(grid.width):
                obj = grid.get(i, j)
                if obj is not None and getattr(obj, "type", None) == "door":
                    return {
                        "pos": [i, j],
                        "color": getattr(obj, "color", None),
                        "locked": bool(getattr(obj, "is_locked", False)),
                        "open": bool(getattr(obj, "is_open", False)),
                    }
        return None

    def _door_signature(self):
        d = self._door_dict()
        if d is None:
            return None
        return (tuple(d["pos"]), d["color"], d["locked"], d["open"])

    # ---------------- Agent view (symbolic, egocentric) ----------------

    def _raw_tile_obs(self):
        """
        Pull symbolic MiniGrid observation directly from the base env:
          raw["image"] is (H,W,3) with (OBJECT_IDX, COLOR_IDX, STATE)
        """
        env = self.env.unwrapped
        try:
            raw = env.gen_obs()
            return raw.get("image", None)
        except Exception:
            return None

    def _tile_to_token(self, tile) -> str:
        """
        Convert (obj_idx,color_idx,state) into a compact text token.
        Examples:
          - "wall:gray"
          - "floor:gray"
          - "goal:green"
          - "ball:blue"
          - "door:green:locked"
        """
        if tile is None:
            return "unknown"

        try:
            obj_idx, color_idx, state = int(tile[0]), int(tile[1]), int(tile[2])
        except Exception:
            return "unknown"

        obj = IDX_TO_OBJECT.get(obj_idx, f"obj{obj_idx}")
        color = IDX_TO_COLOR.get(color_idx, f"col{color_idx}")

        if obj == "door":
            door_state = {0: "open", 1: "closed", 2: "locked"}.get(state, str(state))
            return f"door:{color}:{door_state}"

        return f"{obj}:{color}"

    def _agent_view_tokens(self) -> Optional[Dict[str, Any]]:
        """
        Return compact egocentric tokens from the agent's *observed* view.

        In MiniGrid's gen_obs encoding, the agent is at bottom-center of the observed view.
        Moving "forward" corresponds to decreasing y in this egocentric view.
        """
        tile_img = self._raw_tile_obs()
        if tile_img is None:
            return None

        H, W, _ = tile_img.shape
        ax, ay = (W // 2), (H - 1)

        def token(x, y):
            x = max(0, min(W - 1, int(x)))
            y = max(0, min(H - 1, int(y)))
            return self._tile_to_token(tile_img[y, x, :])

        # near neighborhood
        front = token(ax, ay - 1)
        left = token(ax - 1, ay - 1)     # front-left
        right = token(ax + 1, ay - 1)    # front-right

        # forward ray up to log_front_ray_len
        ray_len = max(1, min(self.log_front_ray_len, H - 1))
        ray = [token(ax, ay - k) for k in range(1, ray_len + 1)]

        return {
            "front": front,
            "front_left": left,
            "front_right": right,
            "front_ray": ray,
        }

    # ---------------- Decision point heuristic ----------------

    def _is_decision_point(self, view_tokens: Optional[Dict[str, Any]]) -> bool:
        """
        Try to log only at meaningful junctures.

        Decision points include:
          - front is blocked (wall/lava/ball/closed/locked door)
          - goal is in the forward ray (agent is near success)
          - door is in the forward ray
          - left/right differ significantly (junction-like)
        """
        if not view_tokens:
            return False

        front = view_tokens.get("front", "")
        fl = view_tokens.get("front_left", "")
        fr = view_tokens.get("front_right", "")
        ray = view_tokens.get("front_ray", []) or []

        def is_blocking(tok: str) -> bool:
            # Treat these as “front blocked”
            if tok.startswith("wall:"):
                return True
            if tok.startswith("lava:"):
                return True
            if tok.startswith("ball:"):
                return True
            if tok.startswith("door:") and (":closed" in tok or ":locked" in tok):
                return True
            return False

        # 1) front blocked -> must decide (turn)
        if is_blocking(front):
            return True

        # 2) goal / door visible ahead -> important
        if any(t.startswith("goal:green") for t in ray):
            return True
        if any(t.startswith("door:") for t in ray):
            return True

        # 3) junction-like: left/right differ (one is wall, other is open-ish)
        if fl != fr:
            # avoid triggering on tiny irrelevant differences; require one side looks like wall/door/ball
            if any(is_blocking(t) for t in [fl, fr]):
                return True

        return False
