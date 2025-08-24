import gymnasium as gym
import numpy as np
import torch
from agent import DQNAgent
from envs.random30_50 import GridWorldEnv  # 导入自定义环境类
gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境
# Create the environment
env = gym.make('GridWorld-v0', max_episode_steps=30000, render_mode=None)

seed = 777
def seed_torch(seed):
    torch.manual_seed(seed)
    if torch.backends.cudnn.enabled:
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
np.random.seed(seed)
seed_torch(seed)

# parameters
num_frames = 20000000
max_episodes = 2000
BUFFER_SIZE = int(5e5)
BATCH_SIZE = 64
target_update = 100
epsilon_decay = 1 / 1000

agent = DQNAgent(env, BUFFER_SIZE, BATCH_SIZE, target_update, epsilon_decay, seed)
agent.train(num_frames=num_frames, max_episodes=max_episodes)

