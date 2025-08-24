import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from dqn_agent import Agent
from GridWorldGUI_V1 import GridWorldGUI
from env_35_fixed import GridWorldEnv  # 导入自定义环境类
import time
from datetime import datetime

gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境
# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)
gui = GridWorldGUI(np.zeros((env.size, env.size), dtype=int))
# Initialize the agent
agent = Agent(state_size=2, action_size=5, seed=0)

# DQN Training Loop
num_episodes = 2000
max_timesteps = 30000
eps_start = 1.0
eps_end = 0.01
eps_decay = 0.995
last_reward = 0
step = 0

reward_history = deque(maxlen=100)  # 定义记录奖励的队列
best_average_reward = -100  # 初始化最佳平均奖励

# print(datetime.fromtimestamp(time.time()).strftime("%Y-%m-%d %H:%M:%S.%f"))
env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=num_episodes)
for episode in tqdm(range(num_episodes)):
    state, info = env.reset()
    eps = max(eps_end, eps_start * eps_decay ** episode)
    done = False
    reward_episode = 0
    step = 0

    for t in range(max_timesteps):
        if (last_reward < -9):
            for i in range(20):
                gui.update_state(info["grid"])
                action = gui.get_human_action()
                next_state, reward, done, _, info = env.step(action)
                # 人给的动作奖励大点
                reward = reward+10
                agent.step(state, action, reward, next_state, done)
                state = next_state
                reward_episode += reward
        else:
            action = agent.act(state, eps)
        next_state, reward, done, _, info = env.step(action)
        agent.step(state, action, reward, next_state, done)
        state = next_state
        reward_episode += reward
        last_reward = reward
        step = step + 1
        if step % 10 == 0:
            print(step)
        # print(step)

        if done:
            break


rolling_length = 50
fig, axs = plt.subplots(ncols=3, figsize=(12, 5))
axs[0].set_title("Episode rewards")
# compute and assign a rolling average of the data to provide a smoother graph
reward_moving_average = (
        np.convolve(
            np.array(env.return_queue).flatten(), np.ones(rolling_length), mode="valid"
        )
        / rolling_length
)
axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
axs[1].set_title("Episode lengths")
length_moving_average = (
        np.convolve(
            np.array(env.length_queue).flatten(), np.ones(rolling_length), mode="valid"
        )
        / rolling_length
)
axs[1].plot(range(len(length_moving_average)), length_moving_average)
axs[2].set_title("Training Error")
training_error_moving_average = (
        np.convolve(np.array(agent.losses), np.ones(rolling_length), mode="valid")
        / rolling_length
)
axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
plt.tight_layout()
plt.show()
# Save the trained model
torch.save(agent.qnetwork_local.state_dict(), 'final_model.pth')
