import os
import math
import random
import numpy as np
import gymnasium as gym
import minigrid
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

import torch as th
import torch.nn as nn
import optuna
from lr_scheduler import constant_lr, linear_lr, linear_lr_with_floor, cosine_lr


# --------- Custom CNN for MiniGrid 7x7 ---------
class MiniGridCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        n_channels = observation_space.shape[0]  # after VecTransposeImage: C,H,W

        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            sample = th.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        return self.linear(self.cnn(obs))


ENV_ID = "MiniGrid-Empty-8x8-v0"  # change to DoorKey later
SEED = 42


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def make_env(env_id: str, seed: int | None = None):
    env = gym.make(env_id)  # headless for speed
    env = ImgObsWrapper(env)
    env = Monitor(env)
    if seed is not None:
        env.reset(seed=seed)
    return env


def objective(trial: optuna.Trial) -> float:
    # ---- sample hyperparameters ----

    lr = trial.suggest_categorical("lr", [3e-4])
    scheduler_type = trial.suggest_categorical(
        "lr_schedule",
        ["constant", "linear", "linear_floor", "cosine"]
    )

    if scheduler_type == "constant":
        learning_rate = lr

    elif scheduler_type == "linear":
        learning_rate = linear_lr(lr)

    elif scheduler_type == "linear_floor":
        floor = trial.suggest_float("lr_floor", 1e-6, 1e-4, log=True)
        learning_rate = linear_lr_with_floor(lr, floor)

    elif scheduler_type == "cosine":
        learning_rate = cosine_lr(lr)

    gamma = trial.suggest_float("gamma", 0.95, 0.999)
    gae_lambda = trial.suggest_float("gae_lambda", 0.85, 0.98)
    ent_coef = trial.suggest_float("ent_coef", 1e-6, 1e-2, log=True)
    vf_coef = trial.suggest_float("vf_coef", 0.1, 1.0)
    clip_range = trial.suggest_float("clip_range", 0.1, 0.3)
    n_steps = trial.suggest_categorical("n_steps", [256, 512, 1024, 2048])
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
    n_epochs = trial.suggest_categorical("n_epochs", [1, 5, 10, 50, 100])
    max_grad_norm = trial.suggest_float("max_grad_norm", 0.3, 1.0)

    # SB3 constraint: batch_size must divide n_steps * n_envs (n_envs=1 here)
    if (n_steps % batch_size) != 0:
        raise optuna.TrialPruned()

    features_dim = trial.suggest_categorical("features_dim", [64, 128, 256])

    # ---- setup ----
    # Vary seed a bit across trials but keep reproducible
    trial_seed = SEED + trial.number
    set_all_seeds(trial_seed)

    env = make_env(ENV_ID, seed=trial_seed)
    eval_env = make_env(ENV_ID, seed=trial_seed + 999)

    policy_kwargs = dict(
        features_extractor_class=MiniGridCNN,
        features_extractor_kwargs=dict(features_dim=features_dim),
    )

    model = PPO(
        "CnnPolicy",
        env,
        seed=trial_seed,
        device="cuda" if th.cuda.is_available() else "cpu",
        verbose=0,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=gae_lambda,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        clip_range=clip_range,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        max_grad_norm=max_grad_norm,
        policy_kwargs=policy_kwargs,
    )

    # ---- train + periodic eval (for pruning) ----
    # Keep this small for tuning; increase later for final run.
    train_steps = 50_000

    # Evaluate every eval_freq steps; report to Optuna
    eval_freq = 10_000

    best_mean = -1e9
    steps_done = 0
    while steps_done < train_steps:
        model.learn(total_timesteps=eval_freq, reset_num_timesteps=False)
        steps_done += eval_freq

        mean_r, _ = evaluate_policy(model, eval_env, n_eval_episodes=5, deterministic=True)
        trial.report(mean_r, step=steps_done)

        best_mean = max(best_mean, mean_r)

        # Prune bad trials early
        if trial.should_prune():
            env.close()
            eval_env.close()
            raise optuna.TrialPruned()

    env.close()
    eval_env.close()
    return best_mean


if __name__ == "__main__":
    # Pruner cuts off trials that underperform early
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)

    study = optuna.create_study(
        direction="maximize",
        pruner=pruner,
        study_name="sb3_minigrid_ppo",
        storage="sqlite:///optuna_minigrid.db",  # comment out if you don't want persistence
        load_if_exists=True,
    )

    study.optimize(objective, n_trials=10)

    print("\nBest trial:")
    print("  value:", study.best_trial.value)
    print("  params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")
