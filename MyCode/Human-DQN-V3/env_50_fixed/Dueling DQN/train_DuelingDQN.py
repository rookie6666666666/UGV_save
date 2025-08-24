import os
import time
import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from dueling_dqn_agent import DuelingDQNAgent
from env_50_fixed import GridWorldEnv  # 导入自定义环境类

gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境

# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)

num_episodes = 2000
batch_size = 64
max_timesteps = 3000
env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=num_episodes)


def train_dueling_dqn(env, agent, max_steps_per_episode=max_timesteps, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.999):
    epsilon = epsilon_start

    for episode in tqdm(range(num_episodes)):
        state, info = env.reset()
        total_reward = 0

        for step in range(max_steps_per_episode):
            action = agent.choose_action(state, epsilon)
            next_state, reward, done, _, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.replay()
            state = next_state
            total_reward += reward

            if done:
                break

        epsilon = max(epsilon_end, epsilon_decay * epsilon)


# Initialize the agent
agent = DuelingDQNAgent(state_size=2, action_size=5)
train_dueling_dqn(env, agent)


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
file_name = f'result_{timestamp}_reward_DuDQN.npy'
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
file_name = f'result_{timestamp}_length_DuDQN.npy'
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
file_name = f'result_{timestamp}_training_error_DuDQN.npy'
file_path = os.path.join(result_dir, file_name)
# 保存数据到指定路径
np.save(file_path, training_error)
plt.show()
# Save the trained model
file_name = f'model_{timestamp}.pth'
file_path = os.path.join(model_dir, file_name)
torch.save(agent.model.state_dict(), file_path)