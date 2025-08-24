import os
import threading
import time
from datetime import datetime

import gym
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm
from collections import deque
from DuelingDQN.dueling_dqn_agent import DuelingDQNAgent
from DuelingDQN.env import GridWorldEnv  # 导入自定义环境类
from DuelingDQN.dueling_dqn_network import DuelingDQN
class train_Dueling_DQN:
    def __init__(self, width, heigth, obstacles, start, end, num_episodes, max_timesteps, replyBuffer_size,
                 epsilon_decay, eps_start, epsilon_end, human_count,model_name,end_reward,punish_obstactles):
        self.end_reward=end_reward
        self.punish_obstactles=punish_obstactles
        self.obstacles = obstacles
        self.start = start
        self.end = end
        self.num_episodes = int(num_episodes)
        self.max_timesteps = int(max_timesteps)
        self.replyBuffer_size = int(replyBuffer_size)
        self.human_count = int(human_count)
        self.epsilon_decay = epsilon_decay
        self.eps_start = eps_start
        self.epsilon_end = epsilon_end
        self.width = width
        self.height = heigth
        self.model_name=model_name
        self.env = None
        self.stop_flag = threading.Event()
    def stop_training(self):
        self.stop_flag.set()
    def train(self,stop_event):
        start_time=time.time()
        orign_time = time.time()
        if 'GridWorld-v0' not in gym.envs.registry:
            gym.register('GridWorld-v0', entry_point=GridWorldEnv)
        self.env = gym.make('GridWorld-v0', render_mode=None, width=self.width, height=self.height,
                       obstacles=self.obstacles,
                       start=self.start, end=self.end,end_reward=self.end_reward,punish_obstactles=self.punish_obstactles)
        self.env = gym.wrappers.RecordEpisodeStatistics(self.env, deque_size=self.num_episodes)
        epsilon = self.eps_start
        agent = DuelingDQNAgent(state_size=2, action_size=5, reply_buffer_size=self.replyBuffer_size)
        for episode in range(self.num_episodes):
            if stop_event.is_set():
                # print("任务被终止")
                return False
            state, info = self.env.reset()
            total_reward = 0

            for step in range(self.max_timesteps):
                action = agent.choose_action(state, epsilon)
                next_state, reward, done, _, _ = self.env.step(action)
                agent.remember(state, action, reward, next_state, done)
                agent.replay()
                state = next_state
                total_reward += reward

                if done:
                    break

            epsilon = max(self.epsilon_end, self.epsilon_decay * epsilon)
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
        print("训练步数保存成功")
        plt.show()
        file_name = f'{model_name}.pth'
        file_path = os.path.join(model_dir, file_name)
        torch.save(agent.model.state_dict(), file_path)
        print("模型保存成功")
        self.get_trajectory(file_path)

    def get_trajectory(self,model_path):
        state_size = 2
        action_size = 5
        qnetwork = DuelingDQN(state_size, action_size)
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
        print("轨迹保存成功")