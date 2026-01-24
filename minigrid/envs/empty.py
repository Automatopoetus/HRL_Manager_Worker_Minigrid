
"""
## Description



## Mission Space

"reach the goal"

## Action Space

| Num | Name         | Action                    |
|-----|--------------|---------------------------|
| 0   | left         | Turn left                 |
| 1   | right        | Turn right                |
| 2   | forward      | Move forward              |
| 3   | pickup       | Pick up an object         |
| 4   | drop         | Drop an object                    |
| 5   | toggle       | Toggle/activate an object |
| 6   | done         | Done completing a task                    |

## Observation Encoding

- Each tile is encoded as a 3 dimensional tuple:
    `(OBJECT_IDX, COLOR_IDX, STATE)`
- `OBJECT_TO_IDX` and `COLOR_TO_IDX` mapping can be found in
    [minigrid/core/constants.py](minigrid/core/constants.py)
- `STATE` refers to the door state with 0=open, 1=closed and 2=locked

## Rewards

A reward of '1 - 0.9 * (step_count / max_steps)' is given for success, and '0' for failure.

## Termination

The episode ends if any one of the following conditions is met:

1. The agent reaches the goal.
2. Timeout (see `max_steps`).

## Registered Configurations
    'MiniGrid-Empty-16x16-v0'
"""

from __future__ import annotations

import random
import numpy as np

from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal, Ball, Box, Key
from minigrid.minigrid_env import MiniGridEnv


class EmptyEnv(MiniGridEnv):
    def __init__(
        self,
        size=8,
        agent_start_pos=None,  #change to (1,1) or None
        agent_start_dir=None,     #change to 0,1,2,3 or None
        max_steps: int | None = None,
        subgoal_reward: float = 0.5,
        subgoal_colors: Sequence[str] = ["yellow","red","blue", "green", "grey", "purple"],
        respawn_subgoal: bool = False,     # NEW: allow multiple pickups in one episode
        **kwargs,
    ):
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir

        self.subgoal_reward = float(subgoal_reward)
        self.subgoal_colors = list(subgoal_colors)
        self.respawn_subgoal = bool(respawn_subgoal)

        self._subgoal_obj = None
        self._subgoal_obj_others = None
        self._subgoal_picked = False
        self._subgoal_picked_count = 0

        mission_space = MissionSpace(mission_func=self._gen_mission)

        if max_steps is None:
            max_steps = 4 * size**2

        super().__init__(
            mission_space=mission_space,
            grid_size=size,
            see_through_walls=True,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return "pick up a ball and get to the green goal square"

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._subgoal_picked_count = 0
        return obs, info

    def _spawn_subgoal(self):
        """Spawn a (new) subgoal object in a random empty cell."""
        # Choose object type (you can simplify to just Ball if you want)
        color = random.choice(self.subgoal_colors)
        obj_choices = [
            #Ball(color),
            Box(color),
            #Key(color),  # enable only if you know it won't interfere with door tasks
        ]
        
        self._subgoal_obj = random.choice(obj_choices)

        # IMPORTANT: actually place it in the grid
        # place_obj finds a random empty position inside walls
        self.place_obj(self._subgoal_obj)

    def _spawn_subgoal_others(self):
        """Spawn another object (Box/Key) in a random empty cell."""
        color = random.choice(self.subgoal_colors)
        obj_choices = [
            Ball(color),
            #Box(color),
            Key(color),
        ]

        # IMPORTANT: actually place it in the grid
        # place_obj finds a random empty position inside walls
        self._subgoal_obj_others = random.choice(obj_choices)
        self.place_obj(self._subgoal_obj_others)

        


    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        # Place goal
        #self.put_obj(Goal(), width - 2, height - 2)

        # Place agent
        if self.agent_start_pos is not None:
            # Fixed start position
            self.agent_pos = self.agent_start_pos
        else:
            # Random start in [1,3] x [1,3]
            while True:
                x = int(self.np_random.integers(1, 4))  # 1,2,3
                y = int(self.np_random.integers(1, 4))
                if self.grid.get(x, y) is None:
                    break

            self.agent_pos = (x, y)

        if self.agent_start_dir is not None:
            self.agent_dir = self.agent_start_dir
        else:
            self.agent_dir = int(self.np_random.integers(0, 4))

        # Spawn subgoal AFTER agent placement (prevents accidental overlap in some configs)
        self._spawn_subgoal()
        self._spawn_subgoal_others()

        self.mission = self._gen_mission()

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        picked = False

        # If we are now carrying exactly the subgoal object instance, pickup just happened
        # (or happened earlier and we're still carrying). To avoid double counting,
        # we require that the carried object == current subgoal AND that pickup action was taken.
        if self.carrying is self._subgoal_obj and action == self.actions.pickup:
            reward += self.subgoal_reward
            picked = True
            self._subgoal_picked_count += 0
            #self.carrying = None

            # If you want multiple subgoal rewards per episode, respawn another object.
            # Common pattern: after rewarding, clear carrying so the agent can pick up again.
            if self.respawn_subgoal:
                # drop the carried item immediately so agent can keep playing
                #self.carrying = None
                self._spawn_subgoal()

        info["subgoal_picked"] = picked
        info["subgoal_picked_count"] = self._subgoal_picked_count

        return obs, reward, terminated, truncated, info
