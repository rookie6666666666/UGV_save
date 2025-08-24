import random
import gymnasium as gym
import numpy as np
import torch
from agent import DQNAgent
from envs.warehouse1 import GridWorldEnv  # 导入自定义环境类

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
num_frames = 20000
max_episodes = 150
memory_size = 1000
batch_size = 32
target_update = 150
epsilon_decay = 1 / 2000

agent = DQNAgent(env, memory_size, batch_size, target_update, epsilon_decay, seed)
agent.train(num_frames=num_frames, max_episodes=max_episodes)