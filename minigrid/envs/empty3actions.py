from __future__ import annotations

from gymnasium.spaces import Discrete

from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal
from minigrid.minigrid_env import MiniGridEnv

from gymnasium.envs.registration import register

class Empty3ActionsEnv(MiniGridEnv):
    """
    EmptyEnv but restricted to 3 actions:
      0: left
      1: right
      2: forward

    This makes its action space Discrete(3), compatible with DynamicObstaclesEnv.
    """

    def __init__(
        self,
        size=8,
        agent_start_pos=(1, 1),
        agent_start_dir=0,
        max_steps: int | None = None,
        **kwargs,
    ):
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir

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

        # --- IMPORTANT: restrict action space to {left,right,forward} ---
        # In MiniGrid, actions.forward == 2, so Discrete(2+1) = Discrete(3)
        self.action_space = Discrete(self.actions.forward + 1)

    @staticmethod
    def _gen_mission():
        return "get to the green goal square"

    def _gen_grid(self, width, height):
        # Create an empty grid
        self.grid = Grid(width, height)

        # Generate the surrounding walls
        self.grid.wall_rect(0, 0, width, height)

        # Place a goal square in the bottom-right corner
        self.put_obj(Goal(), width - 2, height - 2)

        # Place the agent
        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        else:
            self.place_agent()

        self.mission = "get to the green goal square"

    def step(self, action):
        # Robustness: if something sends invalid action, map to left
        if action >= self.action_space.n:
            action = 0
        return super().step(action)


register(
    id="MiniGrid-Empty3Actions-8x8-v0",
    entry_point="custom_envs:Empty3ActionsEnv",
    kwargs={"size": 8},
)