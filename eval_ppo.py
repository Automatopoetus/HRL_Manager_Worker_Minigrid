import gymnasium as gym
import minigrid
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

# import your wrappers from wherever you defined them:
# from train_ppo import MissionToVecWrapper, ShapingWrapper
# If they're in the same file, just ensure they are above this code.
from train_ppo import MissionToVecWrapper, ShapingWrapper  # <-- change this

SEED = 0
MISSION_DIM = 64

def make_eval_env(env_id: str):
    # IMPORTANT: match training wrappers + observation space
    env = gym.make(env_id, render_mode="human")
    env = ShapingWrapper(env)  # same as training (if you used it)
    env = MissionToVecWrapper(env, mission_dim=MISSION_DIM)
    env = Monitor(env)
    return env

if __name__ == "__main__":
    env_id = "MiniGrid-Empty-8x8-v0"
    env = make_eval_env(env_id)

    model = PPO.load(
        "./models/MiniGrid-Empty-8x8-v0_default_scratch",
        env=env,
        device="cpu",
    )

    obs, info = env.reset(seed=SEED)

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            obs, info = env.reset(seed=SEED)
