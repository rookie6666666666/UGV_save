import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from ddqn_agent import DDQNAgent
from env_50_fixed import GridWorldEnv  # 导入自定义环境类
import random
import time
import os
gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境

# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)
max_episodes = 4000
max_steps_per_episode = 30000
batch_size = 64
env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=max_episodes)


class ReplayBuffer:
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.buffer = deque(maxlen=buffer_size)  # 使用 deque 来实现循环缓冲区

    def add(self, state, action, next_state, reward, done):
        experience = (state, action, next_state, reward, done)
        self.buffer.append(experience)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state_batch, action_batch, next_state_batch, reward_batch, done_batch = map(list, zip(*batch))
        return state_batch, action_batch, next_state_batch, reward_batch, done_batch

    def __len__(self):
        return len(self.buffer)


replay_buffer = ReplayBuffer(buffer_size=50000)


def train_ddqn(env, agent):
    for episode in tqdm(range(max_episodes)):
        state, info = env.reset()
        total_reward = 0

        for step in range(max_steps_per_episode):
            # 选择动作
            action = agent.select_action(state)

            # 执行动作并观察环境
            next_state, reward, done, _, _ = env.step(action)

            # 将经验存储到经验回放缓冲区
            replay_buffer.add(state, action, next_state, reward, done)

            # 在经验回放缓冲区积累一定量的经验后开始训练
            agent.train(replay_buffer, batch_size)

            # 更新当前状态为下一个状态
            state = next_state
            total_reward += reward

            if done:
                break


# Initialize the agent
agent = DDQNAgent(2, 5)

train_ddqn(env, agent)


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
file_name = f'result_{timestamp}_reward_DDQN.npy'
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
file_name = f'result_{timestamp}_length_DDQN.npy'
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
file_name = f'result_{timestamp}_training_error_DDQN.npy'
file_path = os.path.join(result_dir, file_name)
# 保存数据到指定路径
np.save(file_path, training_error)
plt.show()
# Save the trained model
file_name = f'model_{timestamp}.pth'
file_path = os.path.join(model_dir, file_name)
torch.save(agent.dqn.state_dict(), file_path)