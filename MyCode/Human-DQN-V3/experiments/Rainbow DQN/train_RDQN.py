import random
import gymnasium as gym
import numpy as np
import torch
from rainbow_agent import DQNAgent
from envs_02.warehouse3 import GridWorldEnv  # 导入自定义环境类
# Register the custom environment
gym.register(id='GridWorld-v0', entry_point=GridWorldEnv)

# Create the environment
env = gym.make('GridWorld-v0', max_episode_steps=30000, render_mode=None)

# Set the seed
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

# Parameters
num_frames = 2000000000
max_episodes = 2000
memory_size = 500000
batch_size = 128
target_update = 100

# Initialize the agent
agent = DQNAgent(env, memory_size, batch_size, target_update, seed)

# Train the agent
agent.train(num_frames=num_frames, max_episodes=max_episodes)
