import gymnasium as gym
from gymnasium.vector import SyncVectorEnv

import numpy as np

from typing import List, Dict, Any
import random

from agents.pearl_agent import PEARLAgent
from utils.normalizers import RunningMeanStd1DNormalizer

from train import train_pearl

from ant_v5 import AntEnv, WIND_RANGE  # Ant-v5 with the extra parameters wind_mag and ga

import os

# Environment: Ant with a horizontal wind on the torso.
#   wind_mag < 0 : wind from the right, pushes the ant to the left
#   wind_mag > 0 : wind from the left,  pushes the ant to the right (the direction of the forward reward)
# Observation: 27 values (qpos without x, y + qvel). The contact/external forces `cfrc_ext` are left out, because
# they contain the applied wind force and would reveal the task directly (see ant_v5.py).
# Action: 8 torques in [-1, 1]; episodes end when the ant's torso leaves z in [0.2, 1.0] or after 1000 steps.

ENV_KWARGS = {"include_cfrc_ext_in_observation": False}
OBS_DIM = 27

gym.register(
    'AntWithWind-v1',
    AntEnv,
    max_episode_steps=1000
)


def sample_tasks_train(num_envs: int = 4) -> List[Dict[str, Any]]:
    """
    Generates a list of task configurations for Ant with random wind.
    Each task is a dictionary that can be passed as kwargs to the environment.
    """
    tasks = []
    for _ in range(num_envs):
        # Sample wind_mag uniformly between -5 and 5
        wind = random.uniform(*WIND_RANGE)
        tasks.append({
            "wind_mag": wind
        })
    return tasks


def sample_tasks_eval(num_envs: int = 16) -> List[Dict[str, Any]]:
    """
    Generates a list of task configurations with wind_mag evenly spaced
    between -5 and 5 (end points included).
    """
    wind_values = np.linspace(WIND_RANGE[0], WIND_RANGE[1], num=num_envs)

    tasks = []
    for wind in wind_values:
        tasks.append({
            "wind_mag": float(wind)
        })
    return tasks


def make_envs(task_configs: List[Dict[str, Any]]):
    def make_env(config):
        return lambda: gym.make("AntWithWind-v1", **config, **ENV_KWARGS)
    return SyncVectorEnv([make_env(cfg) for cfg in task_configs])


def ant_model_factory(latent_dim=5, hidden_dims=(256, 256, 256)):
    """
    Create the PEARL agent for this environment (obs_dim=27, action_dim=8, continuous).
    """
    obs_dim, action_dim = OBS_DIM, 8   # action: torques of the 8 hip and ankle hinges
    obs_norm = RunningMeanStd1DNormalizer(shape=(obs_dim,), max_samples=20000)
    rew_norm = RunningMeanStd1DNormalizer(shape=(1,), max_samples=20000)
    return PEARLAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        is_discrete=False,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        obs_norm=obs_norm,
        rew_norm=rew_norm,
    )


if __name__ == "__main__":

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    save_path = os.path.join(project_root, "checkpoints", "ant_wind.pt")

    trained_agent = train_pearl(
        model_factory=ant_model_factory,
        sample_tasks_train=sample_tasks_train,
        make_envs_train=make_envs,
        sample_tasks_eval=sample_tasks_eval,
        make_envs_eval=make_envs,
        action_dim=8,
        is_discrete=False,
        action_low=-1.0,
        action_high=1.0,
        save_path=save_path,
        iterations=500,
        num_train_tasks=20,
        steps_initial=2000,
        steps_prior=1000,
        steps_posterior=1000,
        steps_extra_rl=1000,
        train_steps_per_iter=1000,
        reward_scale=5.0,
        eval_every=20,
        num_eval_tasks=16,      # sample_tasks_eval(16): 16 evenly spaced winds
    )
