import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from dqn_agent import Agent
from env_50_fixed import GridWorldEnv  # 导入自定义环境类
import time
import os
gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境

# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)

# Initialize the agent
agent = Agent(state_size=2, action_size=5, seed=0)

# DQN Training Loop
num_episodes = 4000
max_timesteps = 30000
eps_start = 1.0
epsilon_end = 0.01
epsilon_decay = 0.999

reward_history = deque(maxlen=100)  # 定义记录奖励的队列
best_average_reward = -1000  # 初始化最佳平均奖励
env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=num_episodes)
for episode in tqdm(range(num_episodes)):
    state, info = env.reset()
    # eps = max(eps_end, eps_start * eps_decay ** episode)
    eps_start = max(epsilon_end, epsilon_decay * eps_start)
    done = False
    reward_episode = 0

    for t in range(max_timesteps):
        action = agent.act(state, eps_start)
        next_state, reward, done, _, _= env.step(action)
        agent.step(state, action, reward, next_state, done)
        state = next_state
        reward_episode += reward

        if done:
            break


result_dir = 'result_01'
model_dir = 'model_01'
os.makedirs(result_dir, exist_ok=True)
os.makedirs(model_dir, exist_ok=True)
timestamp = time.strftime('%Y%m%d%H%M%S')  # 格式化当前时间为字符串，例如：20220423223000
rolling_length = 30
fig, axs = plt.subplots(ncols=3, figsize=(12, 5))
axs[0].set_title("Episode rewards")
# compute and assign a rolling average of the data to provide a smoother graph
reward = (
    np.convolve(
        np.array(env.return_queue).flatten(), np.ones(rolling_length), mode="valid"
    )
    / rolling_length
)
axs[0].plot(range(len(reward)), reward)
file_name = f'result_{timestamp}_reward_DQN.npy'
file_path = os.path.join(result_dir, file_name)
# 保存数据到指定路径
np.save(file_path, reward)

axs[1].set_title("Episode lengths")
length = (
    np.convolve(
        np.array(env.length_queue).flatten(), np.ones(rolling_length), mode="valid"
    )
    / rolling_length
)
axs[1].plot(range(len(length)), length)
file_name = f'result_{timestamp}_length_DQN.npy'
file_path = os.path.join(result_dir, file_name)
# 保存数据到指定路径
np.save(file_path, length)

axs[2].set_title("Training Error")
training_error = (
    np.convolve(np.array(agent.losses), np.ones(rolling_length), mode="valid")
    / rolling_length
)
axs[2].plot(range(len(training_error)), training_error)
plt.tight_layout()
file_name = f'result_{timestamp}_training_error_DQN.npy'
file_path = os.path.join(result_dir, file_name)
# 保存数据到指定路径
np.save(file_path, training_error)
plt.show()
# Save the trained model
file_name = f'model_{timestamp}.pth'
file_path = os.path.join(model_dir, file_name)
torch.save(agent.qnetwork_local.state_dict(), file_path)