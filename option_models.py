import gymnasium as gym
import numpy as np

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
