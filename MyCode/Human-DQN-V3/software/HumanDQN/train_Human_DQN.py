import threading
import time

import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from HumanDQN.dqn_agent_human import Agent
from HumanDQN.GridWorldGUI_V3 import GridWorldGUI
from HumanDQN.env import GridWorldEnv
import os
from HumanDQN.qnetwork import QNetwork

class train_HDQN:
    def __init__(self, width, heigth, obstacles, start, end, num_episodes, max_timesteps, replyBuffer_size,
                 epsilon_decay, eps_start, epsilon_end, model_name, end_reward,punish_obstactles,
                 human_count,reward_start ,reward_end,max_reward ,reward_rate
                 ,step_reward_history_length,avg_head_length,diff_history_length):
        self.punish_obstactles = punish_obstactles
        self.end_reward = end_reward
        self.obstacles = obstacles
        self.start = start
        self.end = end
        self.num_episodes = int(num_episodes)
        self.max_timesteps = int(max_timesteps)
        self.replyBuffer_size = replyBuffer_size
        self.epsilon_decay = epsilon_decay
        self.eps_start = eps_start
        self.epsilon_end = epsilon_end
        self.width = width
        self.height = heigth
        self.model_name = model_name
        self.reward_history = deque(maxlen=int(num_episodes))
        self.last_reward = 0
        self.step = 0
        self.path = []
        self.info_global = []
        self.info = []
        # 人机协同参数
        self.human_count_max = int(human_count)
        self.reward_start = float(reward_start)
        self.reward_end = float(reward_end)
        self.max_reward = int(max_reward)
        self.reward_rate = float(reward_rate)
        self.step_reward_history_length = step_reward_history_length
        self.avg_head_length = avg_head_length
        self.diff_history_length = diff_history_length
        self.step_reward_history = deque(maxlen=self.step_reward_history_length)
        self.diff_history = deque(maxlen=self.diff_history_length)
        self.env=None
        self.stop_flag = threading.Event()

    def stop_training(self):
        self.stop_flag.set()

    def train(self, stop_event):
        start_time = time.time()
        orign_time = time.time()
        if 'GridWorld-v0' not in gym.envs.registry:
            gym.register('GridWorld-v0', entry_point=GridWorldEnv)
        self.env = gym.make('GridWorld-v0', render_mode=None, width=self.width, height=self.height,
                       obstacles=self.obstacles,
                       start=self.start, end=self.end,end_reward=self.end_reward,punish_obstactles=self.punish_obstactles)
        self.env = gym.wrappers.RecordEpisodeStatistics(self.env, deque_size=self.num_episodes)
        agent = Agent(state_size=2, action_size=5, seed=0, BUFFER_SIZE=self.replyBuffer_size)
        flag = False
        human_count=0
        for episode in range(self.num_episodes):
            if stop_event.is_set():
                # print("任务被终止")
                return False
            state, info = self.env.reset()
            self.step_reward_history.clear()
            self.diff_history.clear()
            epsilon_start = max(self.epsilon_end, self.epsilon_decay * self.eps_start)
            done = False
            reward_episode = 0
            step = 0
            for t in range(self.max_timesteps):
                if self.stop(self.reward_history, self.max_reward, self.reward_rate) and not flag:
                    flag = True
                    print("人类停止介入")
                if not self.stop(self.reward_history, self.max_reward, self.reward_rate) and \
                        self.activate_learning_v2(self.step_reward_history, episode,
                                                  self.num_episodes) and human_count < self.human_count_max:
                    human_count += 1
                    # print(self.env.width,self.env.height)
                    # print(info["grid"])
                    gui = GridWorldGUI(info["grid"])
                    path = gui.path_human
                    if len(path) <= 1:
                        continue
                    a = (self.reward_end / self.reward_start) ** (1 / (len(path) - 1))
                    rewards_plus = []
                    for i in range(len(path)):
                        step_reward = self.reward_start * (a ** i)
                        rewards_plus.append(step_reward)
                    for i in range(len(path) - 1):
                        x0 = path[i][0]
                        y0 = path[i][1]
                        x1 = path[i + 1][0]
                        y1 = path[i + 1][1]
                        action = self.get_human_action(x0, y0, x1, y1)
                        next_state, reward, done, _, info = self.env.step(action)
                        self.step_reward_history.appendleft(reward)
                        reward = reward + rewards_plus[i]
                        agent.step(state, action, reward, next_state, done, True)
                        state = next_state
                        reward_episode += reward
                    print(f"人类介入次数：{human_count}")

                action = agent.act(state, epsilon_start)
                next_state, reward, done, _, info = self.env.step(action)
                self.step_reward_history.appendleft(reward)
                agent.step(state, action, reward, next_state, done, False)
                state = next_state
                reward_episode += reward
                self.last_reward = reward
                step = step + 1

                if done:
                    self.reward_history.append(reward_episode)
                    break
            if (episode + 1) % 5 == 0 or episode + 1 == self.num_episodes:
                elapsed_time = time.time() - start_time
                start_time = time.time()
                training_speed = 5 / elapsed_time
                remaining_time_seconds = (self.num_episodes - episode) / training_speed
                hours, remainder = divmod(remaining_time_seconds, 3600)
                minutes, seconds = divmod(remainder, 60)
                total_time_seconds = time.time() - orign_time
                hours_t, remainder_t = divmod(total_time_seconds, 3600)
                minutes_t, seconds_t = divmod(remainder_t, 60)
                tqdm.write(f"Episode {episode + 1}/{self.num_episodes} complete | "
                           f"Speed: {training_speed:.2f} episodes/second | "
                           f"Remaining time: {int(hours)}hours {int(minutes)}minutes {int(seconds)}seconds\n"
                           f"Total time: {int(hours_t)}hours {int(minutes_t)}minutes {int(seconds_t)}seconds")
        self.save(self.env, agent, self.model_name)
        return True


    def save(self, env, agent, model_name):
        result_dir = 'result'
        model_dir = 'model'
        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        rolling_length = 30
        fig, axs = plt.subplots(ncols=3, figsize=(12, 5))
        axs[0].set_title("Episode rewards")
        reward = (
                np.convolve(
                    np.array(env.return_queue).flatten(), np.ones(rolling_length), mode="valid"
                )
                / rolling_length
        )
        axs[0].plot(range(len(reward)), reward)
        file_name = f'{model_name}_reward.npy'
        file_path = os.path.join(result_dir, file_name)
        np.save(file_path, reward)
        print("训练奖励保存成功")
        axs[1].set_title("Episode lengths")
        length = (
                np.convolve(
                    np.array(env.length_queue).flatten(), np.ones(rolling_length), mode="valid"
                )
                / rolling_length
        )
        axs[1].plot(range(len(length)), length)
        file_name = f'{model_name}_length.npy'
        file_path = os.path.join(result_dir, file_name)
        np.save(file_path, length)
        print("训练步长保存成功")
        plt.show()
        file_name = f'{model_name}.pth'
        file_path = os.path.join(model_dir, file_name)
        torch.save(agent.qnetwork_local.state_dict(), file_path)
        print("训练模型保存成功")
        self.get_trajectory(model_path=file_path)

    def get_trajectory(self,model_path):
        state_size = 2
        action_size = 5
        seed = 0
        qnetwork = QNetwork(state_size, action_size, seed)
        qnetwork.load_state_dict(torch.load(model_path))
        qnetwork.eval()
        max_timesteps = 200
        state, _ = self.env.reset()
        total_reward = 0
        trajectory = [state]

        for t in range(max_timesteps):
            state_tensor = torch.from_numpy(state).float().unsqueeze(0)
            with torch.no_grad():
                action_values = qnetwork(state_tensor)
            action = np.argmax(action_values.cpu().data.numpy())
            next_state, reward, done, _, _ = self.env.step(action)
            state = next_state
            total_reward += reward
            trajectory.append(state)
            if done:
                break

        model_dir = os.path.join(os.path.dirname(__file__), '..', 'Main', 'model')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'{self.model_name}.txt')
        with open(model_path, 'w') as file:
            file.write(f"{self.width}\n")
            file.write(f"{self.height}\n")
            start = f"[{self.start[0]} {self.start[1]}]"
            end = f"[{self.end[0]} {self.end[1]}]"
            file.write(f"{start}\n")
            file.write(f"{end}\n")
            file.write(f"{self.obstacles}\n")
            for coord in trajectory:
                file.write(f"{coord[0]}, {coord[1]}\n")
        print("训练轨迹保存成功")

    def activate_learning_v2(self, step_reward_history, current_ep, total_ep):
        if len(self.step_reward_history) >= self.step_reward_history_length:
            reward_list = list(step_reward_history)
            avg_step_reward_history = sum(reward_list) / self.step_reward_history_length
            avg_head = sum(reward_list[:self.avg_head_length]) / self.avg_head_length
            diff = avg_step_reward_history - avg_head

            self.diff_history.appendleft(diff)
            if len(self.diff_history) >= self.diff_history_length and diff >= max(self.diff_history):
                is_max = True
            else:
                is_max = False
            for _ in range(self.avg_head_length):
                step_reward_history.pop()

            return is_max
        else:
            return False

    def get_human_action(self, x0, y0, x1, y1):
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

    def stop(self, reward_history, max_reward, h):
        if h < 1:
            raise ValueError("h必须大于为1。")
        if len(reward_history) == 0: return False
        reward_episode = max(reward_history)
        if max_reward > 0:
            return reward_episode > max_reward / h
        else:
            return reward_episode > max_reward * h
