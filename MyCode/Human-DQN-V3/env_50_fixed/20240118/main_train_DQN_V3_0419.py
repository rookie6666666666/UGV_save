import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from dqn_agent import Agent
from GridWorldGUI_V3 import GridWorldGUI
from env_50_fixed import GridWorldEnv  # 导入自定义环境类
# from exp import GridWorldEnv
import time
from datetime import datetime

gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境
# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)

# Initialize the agent
agent = Agent(state_size=2, action_size=5, seed=0)
reward_history = deque(maxlen=100)  # 定义记录奖励的队列
# DQN Training Loop
num_episodes = 2000
max_timesteps = 30000
eps_start = 1.0
eps_end = 0.01
eps_decay = 0.995
last_reward = 0
step = 0
path = []
info_global=[]
touch_count = 0
human_count = 0
info=[]

step_reward_history_length=100
diff_history_length=1000
step_reward_history = deque(maxlen=step_reward_history_length)  # 定义记录最近100步奖励的队列
diff_history = deque(maxlen=diff_history_length)

best_average_reward = -1000  # 初始化最佳平均奖励
# 初始化记录差值的队列
# print(datetime.fromtimestamp(time.time()).strftime("%Y-%m-%d %H:%M:%S.%f"))
env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=num_episodes)
# 人类介入学术表达

def activate_learning_v2(step_reward_history):
    if len(step_reward_history) >= step_reward_history_length:
        # 将deque转换为列表来使用切片
        reward_list = list(step_reward_history)
        # 计算前100个元素的平均值
        avg_first_1000 = sum(reward_list[:100]) / 1000
        # 计算前10个元素的平均值
        avg_first_100 = sum(reward_list[:10]) / 100
        # 计算差值
        diff = avg_first_1000 - avg_first_100

        # 将差值`diff`添加到diff_history队列中
        diff_history.append(diff)
        if len(diff_history) >=diff_history_length and diff == max(diff_history):
            is_max = True
            print(f"The difference is: {diff}")
            # 可以选择打印diff_history队列来查看差值的历史记录
            print(diff_history)
        else:
            is_max = False
        return is_max
    else:
        return False
#  人类介入碰撞表达
def activate_learning_v1():
    if info["obstacle_touch_count"] - touch_count >= 200 and human_count < 20:
        return True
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
        return -1  # 或者返回适合的错误代码或信息


for episode in tqdm(range(num_episodes)):
    state, info = env.reset()
    step_reward_history.clear()
    diff_history.clear()
    eps = max(eps_end, eps_start * eps_decay ** episode)
    done = False
    reward_episode = 0
    step = 0
    touch_count = 0
    reward_start = 0.1  # 奖励起始值
    reward_end = 2  # 奖励结束值

    for t in range(max_timesteps):
        # if activate_learning_v2(step_reward_history):
        if activate_learning_v1():
            human_count += 1
            touch_count = info["obstacle_touch_count"]
            gui = GridWorldGUI(info["grid"])
            path = gui.path_human
            # 计算人类奖励加成
            a = (reward_end / reward_start) ** (1 / (len(path) - 1))
            rewards_plus = []
            for i in range(len(path)):
                # 计算每一步的奖励
                step_reward = reward_start * (a ** i)
                # print(step_reward)
                rewards_plus.append(step_reward)
            for i in range(len(path) - 1):
                x0 = path[i][0]
                y0 = path[i][1]
                x1 = path[i + 1][0]
                y1 = path[i + 1][1]
                # print(x0, y0, x1, y1)
                action = get_human_action(x0, y0, x1, y1)
                next_state, reward, done, _, info = env.step(action)
                step_reward_history.append(reward)
                # 人给的动作奖励大点
                reward = reward + rewards_plus[i]
                agent.step(state, action, reward, next_state, done)
                print(state, action, reward, next_state, done)
                state = next_state
                reward_episode += reward
            print(human_count)

        action = agent.act(state, eps)
        next_state, reward, done, _, info = env.step(action)
        step_reward_history.append(reward)
        agent.step(state, action, reward, next_state, done)
        state = next_state
        reward_episode += reward
        last_reward = reward
        step = step + 1
        # if step % 10 == 0:
        #     print(step)
        # print(step)

        if done:
            break
    # 保存最优模型
    reward_history.append(reward_episode)
    if len(reward_history) == reward_history.maxlen:
        average_reward = sum(reward_history) / reward_history.maxlen
        if average_reward > best_average_reward:
            best_average_reward = average_reward
            torch.save(agent.qnetwork_local.state_dict(), '../best_model.pth')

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
torch.save(agent.qnetwork_local.state_dict(), '../final_model.pth')
