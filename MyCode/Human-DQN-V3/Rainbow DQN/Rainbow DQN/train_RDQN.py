import random
import gymnasium as gym
import numpy as np
import torch
from agent import DQNAgent
from envs.test import GridWorldEnv  # 导入自定义环境类

gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境

# Create the environment
env = gym.make('GridWorld-v0', max_episode_steps=5000, render_mode=None)

seed = 777

def seed_torch(seed):
    torch.manual_seed(seed)
    if torch.backends.cudnn.enabled:
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

np.random.seed(seed)
random.seed(seed)
seed_torch(seed)

# parameters
num_frames = 20000000
max_episodes = 100
memory_size = 50000
batch_size = 128
target_update = 100

agent = DQNAgent(env, memory_size, batch_size, target_update, seed)
agent.train(num_frames=num_frames, max_episodes=max_episodes)