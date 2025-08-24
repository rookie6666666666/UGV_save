import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from dqn_agent import Agent
 # 导入自定义环境类
import time
import os
from envs.warehouse1 import GridWorldEnv

gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境

# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)

# Initialize the agent
agent = Agent(state_size=2, action_size=5, seed=0)
method = "DQN"
# DQN Training Loop
num_episodes = 2000
max_timesteps = 15000
eps_start = 1.0
epsilon_end = 0.01
epsilon_decay = 0.998

reward_history = deque(maxlen=100)  # 定义记录奖励的队列
best_average_reward = -1000  # 初始化最佳平均奖励
env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=num_episodes)
env_name = env.env_name
print(env_name)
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

axs[1].set_title("Episode lengths")
length = (
    np.convolve(
        np.array(env.length_queue).flatten(), np.ones(rolling_length), mode="valid"
    )
    / rolling_length
)
axs[1].plot(range(len(length)), length)

axs[2].set_title("Training Error")
training_error = (
    np.convolve(np.array(agent.losses), np.ones(rolling_length), mode="valid")
    / rolling_length
)
axs[2].plot(range(len(training_error)), training_error)
plt.tight_layout()

plt.show()


grandparent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
target_dir = os.path.join(grandparent_dir,"visual")
os.makedirs(target_dir, exist_ok=True)
os.makedirs(target_dir, exist_ok=True)
os.makedirs(target_dir, exist_ok=True)
timestamp = time.strftime('%m%d%H%M%S')
reward_file_name = f'reward_{env_name}_{method}_{timestamp}.npy'
step_file_name = f'step_{env_name}_{method}_{timestamp}.npy'
loss_file_name = f'loss_{env_name}_{method}_{timestamp}.npy'
model_file_name = f'model_{env_name}_{method}_{timestamp}.pth'
trajectory_file_name = f'trajectory_{env_name}_{method}_{timestamp}.txt'
reward_file_path = os.path.join(target_dir, reward_file_name)
step_file_path = os.path.join(target_dir, step_file_name)
loss_file_path = os.path.join(target_dir, loss_file_name)
model_file_path = os.path.join(target_dir, model_file_name)
trajectory_file_path = os.path.join(target_dir, trajectory_file_name)

# Save the plot data
np.save(reward_file_path, reward)
np.save(step_file_path, length)
np.save(loss_file_path, training_error)
torch.save(agent.qnetwork_local.state_dict(), model_file_path)

# 画出轨迹
qnetwork = agent.qnetwork_local
qnetwork.load_state_dict(torch.load(model_file_path))
qnetwork.eval()
max_timesteps = 200
state, _ = env.reset()
total_reward = 0
trajectory = [state]

for t in range(max_timesteps):
    state_tensor = torch.from_numpy(state).float().unsqueeze(0)
    with torch.no_grad():
        action_values = qnetwork(state_tensor)
    action = np.argmax(action_values.cpu().data.numpy())
    next_state, reward, done, _, _ = env.step(action)
    state = next_state
    total_reward += reward
    trajectory.append(state)
    if done:
        break

with open(trajectory_file_path, 'w') as file:
    for coord in trajectory:
        file.write(f"{coord[0]}, {coord[1]}\n")
print("轨迹保存成功")



