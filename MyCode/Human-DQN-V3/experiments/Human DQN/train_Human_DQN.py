import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from dqn_agent_human import Agent
from GridWorldGUI_V3 import GridWorldGUI
from envs.warehouse1 import GridWorldEnv  # 导入自定义环境类
# from exp import GridWorldEnv
import time
import os

gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境
# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)


# DQN Training Loop
num_episodes = 2000
reward_history = deque(maxlen=num_episodes)  # 定义记录奖励的队列
# Initialize the agent
# agent = Agent(state_size=2, action_size=5, seed=0, total_episodes=num_episodes)
agent = Agent(state_size=2, action_size=5, seed=0)
max_timesteps = 30000
epsilon_start = 1.0
epsilon_end = 0.01
epsilon_decay = 0.999
last_reward = 0
step = 0
path = []
info_global = []
touch_count = 0
human_count = 0
info = []
# todo：调一下主动学习的参数
reward_start = 0.1  # 奖励起始值
reward_end = 2  # 奖励结束值
max_reward = -227
# 值越大，介入次数越少
reward_rate = 1.3
step_reward_history_length = 500
# 值越大，介入次数越少
avg_head_length = 20
# 值越大，介入次数越少
diff_history_length = 100
step_reward_history = deque(maxlen=step_reward_history_length)
diff_history = deque(maxlen=diff_history_length)

env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=num_episodes)
env_name = env.env_name
print(env_name)

def activate_learning_v2(step_reward_history, current_ep, total_ep):
    # if len(step_reward_history) >= step_reward_history_length and current_ep/total_ep<0.8 :
    if len(step_reward_history) >= step_reward_history_length:
        # 将deque转换为列表来使用切片
        reward_list = list(step_reward_history)
        # 计算队列平均值
        avg_step_reward_history = sum(reward_list) / step_reward_history_length
        # 计算队列部分头平均值
        avg_head = sum(reward_list[:avg_head_length]) / avg_head_length
        # 计算差值
        diff = avg_step_reward_history - avg_head

        # 将差值`diff`添加到diff_history队列中
        diff_history.appendleft(diff)
        if len(diff_history) >= diff_history_length and diff >= max(diff_history):
            is_max = True
            # print(f"The difference is: {diff}")
            # 可以选择打印diff_history队列来查看差值的历史记录
            # print(diff_history)
        else:
            is_max = False
        # 触发人介入条件后要重新收录最近的n步动作奖励值
        for _ in range(avg_head_length):
            step_reward_history.pop()

        return is_max
    else:
        return False


def get_human_action(x0, y0, x1, y1):
    if x1 - x0 == 1 and y0 == y1:
        return 0
    elif x1 - x0 == -1 and y0 == y1:
        return 2
    elif y1 - y0 == -1 and x0 == x1:
        return 3
    elif y1 - y0 == 1 and x0 == x1:
        return 1
    elif y1 == y0 and x0 == x1:
        return 4
    else:
        return -1


def stop(reward_history, max_reward, h):
    if h < 1:
        raise ValueError("h必须大于为1。")
    if len(reward_history) == 0: return False
    reward_episode = max(reward_history)
    if max_reward > 0:
        return reward_episode > max_reward / h
    else:
        return reward_episode > max_reward * h

flag=False
for episode in tqdm(range(num_episodes)):
    state, info = env.reset()
    step_reward_history.clear()
    diff_history.clear()
    # eps = max(eps_end, eps_start * eps_decay ** episode)
    epsilon_start = max(epsilon_end, epsilon_decay * epsilon_start)
    done = False
    reward_episode = 0
    step = 0
    touch_count = 0

    for t in range(max_timesteps):
        # todo:调一下人类何时停止介入参数 当前最高奖励-227
        if stop(reward_history, max_reward, reward_rate) and not flag:
            flag=True
            print("人类停止介入")
        if not stop(reward_history, max_reward, reward_rate) and \
                activate_learning_v2(step_reward_history, episode,num_episodes) and human_count < 10:
            # if info["obstacle_touch_count"] - touch_count >= 200 and human_count < 20:
            human_count += 1
            touch_count = info["obstacle_touch_count"]
            gui = GridWorldGUI(info["grid"])
            path = gui.path_human
            if len(path) <= 1:
                continue
            a = (reward_end / reward_start) ** (1 / (len(path) - 1))
            rewards_plus = []
            for i in range(len(path)):
                step_reward = reward_start * (a ** i)
                rewards_plus.append(step_reward)
            for i in range(len(path) - 1):
                x0 = path[i][0]
                y0 = path[i][1]
                x1 = path[i + 1][0]
                y1 = path[i + 1][1]
                action = get_human_action(x0, y0, x1, y1)
                next_state, reward, done, _, info = env.step(action)
                step_reward_history.appendleft(reward)
                # 人给的动作奖励大点
                reward = reward + rewards_plus[i]
                # agent.step(state, action, reward, next_state, done, True, episode)
                agent.step(state, action, reward, next_state, done, True)
                # agent.step(state, action, reward, next_state, done)
                # print(state, action, reward, next_state, done)
                state = next_state
                reward_episode += reward
            print(human_count)

        action = agent.act(state, epsilon_start)
        next_state, reward, done, _, info = env.step(action)
        step_reward_history.appendleft(reward)
        # agent.step(state, action, reward, next_state, done, False, episode)
        agent.step(state, action, reward, next_state, done, False)
        # agent.step(state, action, reward, next_state, done)
        state = next_state
        reward_episode += reward
        last_reward = reward
        step = step + 1
        # if step % 10 == 0:
        #     print(step)
        # print(step)

        if done:
            reward_history.append(reward_episode)
            break
    # 保存最优模型
    # reward_history.append(reward_episode)
    # if len(reward_history) == reward_history.maxlen:
    #     average_reward = sum(reward_history) / reward_history.maxlen
    #     if average_reward > best_average_reward:
    #         best_average_reward = average_reward
    #         torch.save(agent.qnetwork_local.state_dict(), 'best_model.pth')
method="HDQN"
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
