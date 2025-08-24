from gymnasium import spaces
import pygame
import torch.nn as nn
import torch.nn.functional as F
import random
from collections import namedtuple, deque
import torch.optim as optim
import tkinter as tk
import gymnasium as gym
import numpy as np
import torch


class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode="human", size=50):
        self.size = size
        self.repeated_steps = []
        self.repeated_step_count = 0
        self.window_size = 750
        self.obstacles_nums = size * size * 0.2
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)
        self._obstacles_location = [[17, 40], [17, 41], [17, 42], [17, 43], [17, 44], [18, 40], [18, 41], [18, 42],
                                    [18, 43], [18, 44], [19, 40], [19, 41], [19, 42], [19, 43], [19, 44], [20, 40],
                                    [20, 41], [20, 42], [20, 43], [20, 44], [21, 40], [21, 41], [21, 42], [21, 43],
                                    [21, 44], [19, 18], [19, 19], [19, 20], [19, 21], [19, 22], [19, 23], [19, 24],
                                    [20, 18], [20, 19], [20, 20], [20, 21], [20, 22], [20, 23], [20, 24], [21, 18],
                                    [21, 19], [21, 20], [21, 21], [21, 22], [21, 23], [21, 24], [22, 18], [22, 19],
                                    [22, 20], [22, 21], [22, 22], [22, 23], [22, 24], [30, 11], [30, 12], [30, 13],
                                    [30, 14], [30, 15], [30, 16], [30, 17], [30, 18], [31, 11], [31, 12], [31, 13],
                                    [31, 14], [31, 15], [31, 16], [31, 17], [31, 18], [32, 11], [32, 12], [32, 13],
                                    [32, 14], [32, 15], [32, 16], [32, 17], [32, 18], [33, 11], [33, 12], [33, 13],
                                    [33, 14], [33, 15], [33, 16], [33, 17], [33, 18], [34, 11], [34, 12], [34, 13],
                                    [34, 14], [34, 15], [34, 16], [34, 17], [34, 18], [47, 3], [47, 4], [47, 5],
                                    [47, 6], [47, 7], [47, 8], [47, 9], [47, 10], [47, 11], [47, 12], [47, 13],
                                    [47, 14], [47, 15], [47, 16], [47, 17], [48, 3], [48, 4], [48, 5], [48, 6], [48, 7],
                                    [48, 8], [48, 9], [48, 10], [48, 11], [48, 12], [48, 13], [48, 14], [48, 15],
                                    [48, 16], [48, 17], [22, 36], [22, 37], [22, 38], [22, 39], [22, 40], [22, 41],
                                    [22, 42], [23, 36], [23, 37], [23, 38], [23, 39], [23, 40], [23, 41], [23, 42],
                                    [24, 36], [24, 37], [24, 38], [24, 39], [24, 40], [24, 41], [24, 42], [8, 1],
                                    [8, 2], [8, 3], [8, 4], [8, 5], [8, 6], [8, 7], [8, 8], [8, 9], [8, 10], [8, 11],
                                    [8, 12], [8, 13], [8, 14], [8, 15], [8, 16], [8, 17], [8, 18], [8, 19], [8, 20],
                                    [8, 21], [8, 22], [8, 23], [8, 24], [9, 1], [9, 2], [9, 3], [9, 4], [9, 5], [9, 6],
                                    [9, 7], [9, 8], [9, 9], [9, 10], [9, 11], [9, 12], [9, 13], [9, 14], [9, 15],
                                    [9, 16], [9, 17], [9, 18], [9, 19], [9, 20], [9, 21], [9, 22], [9, 23], [9, 24],
                                    [25, 20], [25, 21], [25, 22], [25, 23], [25, 24], [25, 25], [25, 26], [26, 20],
                                    [26, 21], [26, 22], [26, 23], [26, 24], [26, 25], [26, 26], [27, 20], [27, 21],
                                    [27, 22], [27, 23], [27, 24], [27, 25], [27, 26], [28, 20], [28, 21], [28, 22],
                                    [28, 23], [28, 24], [28, 25], [28, 26], [29, 20], [29, 21], [29, 22], [29, 23],
                                    [29, 24], [29, 25], [29, 26], [37, 35], [37, 36], [37, 37], [37, 38], [37, 39],
                                    [37, 40], [37, 41], [37, 42], [37, 43], [37, 44], [37, 45], [38, 35], [38, 36],
                                    [38, 37], [38, 38], [38, 39], [38, 40], [38, 41], [38, 42], [38, 43], [38, 44],
                                    [38, 45], [2, 21], [2, 22], [2, 23], [2, 24], [2, 25], [2, 26], [2, 27], [2, 28],
                                    [2, 29], [2, 30], [2, 31], [2, 32], [3, 21], [3, 22], [3, 23], [3, 24], [3, 25],
                                    [3, 26], [3, 27], [3, 28], [3, 29], [3, 30], [3, 31], [3, 32], [40, 27], [40, 28],
                                    [40, 29], [40, 30], [40, 31], [40, 32], [40, 33], [40, 34], [40, 35], [40, 36],
                                    [41, 27], [41, 28], [41, 29], [41, 30], [41, 31], [41, 32], [41, 33], [41, 34],
                                    [41, 35], [41, 36], [42, 27], [42, 28], [42, 29], [42, 30], [42, 31], [42, 32],
                                    [42, 33], [42, 34], [42, 35], [42, 36], [43, 27], [43, 28], [43, 29], [43, 30],
                                    [43, 31], [43, 32], [43, 33], [43, 34], [43, 35], [43, 36], [44, 27], [44, 28],
                                    [44, 29], [44, 30], [44, 31], [44, 32], [44, 33], [44, 34], [44, 35], [44, 36]]

        self.action_space = spaces.Discrete(5)
        self.step_num = 0
        self._action_to_direction = {
            0: np.array([1, 0]),
            1: np.array([0, 1]),
            2: np.array([-1, 0]),
            3: np.array([0, -1]),
            4: np.array([0, 0]),
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.window = None
        self.clock = None

    def _get_obs(self):
        return np.array([self._agent_location[0], self._agent_location[1]])

    def _get_info(self):
        grid = np.zeros((self.size, self.size), dtype=int)
        grid[self._agent_location[0], self._agent_location[1]] = 2
        grid[self._target_location[0], self._target_location[1]] = 3
        for obstacle_location in self._obstacles_location:
            grid[obstacle_location[0], obstacle_location[1]] = 1
        return {"grid": grid}

    # 修复1：正确的reset方法
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.obstacle_touch_count = 0
        self.step_num = 0

        self._agent_location = np.array([0, 0], dtype=int)
        self._target_location = np.array([self.size - 1, self.size - 1], dtype=int)

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def get_reward(self, agent_location, target_location, touch):
        reward = 0

        # 终极奖励：到达目标点
        if np.array_equal(agent_location, target_location):
            reward += 1.0

        # 死亡惩罚：碰撞障碍物或移出地图
        if touch == 1:
            reward += -1.0

        # 距离惩罚
        distance_to_target = np.abs(agent_location[0] - target_location[0]) + np.abs(
            agent_location[1] - target_location[1])
        reward += -distance_to_target / 20.0

        if self.repeated_step_count > 0:
            reward += -self.repeated_step_count

        return reward

    def step(self, action):
        self.step_num += 1
        touch = 0

        # 计算下一步位置
        direction = self._action_to_direction[action]
        next_agent_location = self._agent_location + direction

        # 检查是否碰撞障碍物或越界
        is_next_location_target = np.array_equal(next_agent_location, self._target_location)
        is_next_location_obstacle = any(
            np.array_equal(next_agent_location, obs_loc) for obs_loc in self._obstacles_location)

        if (next_agent_location[0] < 0 or next_agent_location[0] >= self.size or
                next_agent_location[1] < 0 or next_agent_location[1] >= self.size):
            touch = 1
            next_agent_location = self._agent_location

        if is_next_location_obstacle:
            next_agent_location = self._agent_location
            touch = 1

        if touch == 1:
            self.obstacle_touch_count += 1

        # 记录重复步骤
        self.repeated_steps.append(tuple(next_agent_location))
        self.repeated_steps = self.repeated_steps[-5:]
        self.repeated_step_count = len(self.repeated_steps) - len(set(self.repeated_steps))

        self._agent_location = next_agent_location
        reward = self.get_reward(self._agent_location, self._target_location, touch)
        terminated = is_next_location_target

        # 修复2：更合理的终止条件
        if self.step_num >= 500 or self.obstacle_touch_count >= 50:
            terminated = True

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, False, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        pix_square_size = self.window_size / self.size

        # 绘制目标
        pygame.draw.rect(
            canvas,
            (255, 0, 0),
            pygame.Rect(
                pix_square_size * self._target_location,
                (pix_square_size, pix_square_size),
            ),
        )

        # 绘制智能体
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            (self._agent_location + 0.5) * pix_square_size,
            pix_square_size / 3,
        )

        # 绘制障碍物
        for obstacle_location in self._obstacles_location:
            pygame.draw.rect(
                canvas,
                (0, 0, 0),
                pygame.Rect(
                    pix_square_size * np.array(obstacle_location),
                    (pix_square_size, pix_square_size),
                ),
            )

        # 绘制网格线
        for x in range(self.size + 1):
            pygame.draw.line(
                canvas,
                0,
                (0, pix_square_size * x),
                (self.window_size, pix_square_size * x),
                width=3,
            )
            pygame.draw.line(
                canvas,
                0,
                (pix_square_size * x, 0),
                (pix_square_size * x, self.window_size),
                width=3,
            )

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()


class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, seed):
        super(QNetwork, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


BUFFER_SIZE = int(1e5)
BATCH_SIZE = 64
GAMMA = 0.99
TAU = 1e-3
LR = 5e-4
UPDATE_EVERY = 4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Agent:
    def __init__(self, state_size, action_size, seed):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)

        self.qnetwork_local = QNetwork(state_size, action_size, seed).to(device)
        self.qnetwork_target = QNetwork(state_size, action_size, seed).to(device)
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=LR)

        self.memory = ReplayBuffer(action_size, BUFFER_SIZE, BATCH_SIZE, seed)
        self.t_step = 0
        self.losses = []

    def step(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)
        self.t_step = (self.t_step + 1) % UPDATE_EVERY
        if self.t_step == 0 and len(self.memory) > BATCH_SIZE:
            experiences = self.memory.sample()
            loss = self.learn(experiences, GAMMA)
            self.losses.append(loss)

    def act(self, state, eps=0.):
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train()
        if random.random() > eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))

    def learn(self, experiences, gamma):
        states, actions, rewards, next_states, dones = experiences
        q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)
        q_targets = rewards + (gamma * q_targets_next * (1 - dones))
        q_expected = self.qnetwork_local(states).gather(1, actions)
        loss = F.mse_loss(q_expected, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.soft_update(self.qnetwork_local, self.qnetwork_target, TAU)
        return loss.item()

    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)


class ReplayBuffer:
    def __init__(self, action_size, buffer_size, batch_size, seed):
        self.action_size = action_size
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])
        self.seed = random.seed(seed)

    def add(self, state, action, reward, next_state, done):
        e = self.experience(state, action, reward, next_state, done)
        self.memory.append(e)

    def sample(self):
        experiences = random.sample(self.memory, k=self.batch_size)
        states = torch.from_numpy(np.vstack([e.state for e in experiences if e is not None])).float().to(device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences if e is not None])).long().to(device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences if e is not None])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in experiences if e is not None])).float().to(
            device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences if e is not None]).astype(np.uint8)).float().to(
            device)
        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        return len(self.memory)


# 修改GridWorldGUI类

from tkinter import ttk  # 添加这一行
class GridWorldGUI:
    def __init__(self, grid_size):
        self.grid_size = grid_size
        self.root = tk.Tk()
        self.root.title("Grid World Environment")
        self.root.geometry("800x870")

        # 创建主框架
        self.main_frame = tk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # 创建画布（占80%高度）
        self.canvas = tk.Canvas(self.main_frame, bg="white")
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # 创建进度区域（占20%高度）
        self.progress_frame = tk.Frame(self.main_frame, height=150)
        self.progress_frame.pack(side=tk.BOTTOM, fill=tk.X)

        # 进度标签
        self.progress_var = tk.StringVar(value="准备开始训练...")
        self.progress_label = tk.Label(
            self.progress_frame,
            textvariable=self.progress_var,
            font=("Arial", 12),
            anchor="w"
        )
        self.progress_label.pack(fill=tk.X, padx=10, pady=5)

        # 进度条
        self.progress_bar = ttk.Progressbar(
            self.progress_frame,
            orient="horizontal",
            length=780,
            mode="determinate"
        )
        self.progress_bar.pack(padx=10, pady=5)

        # 初始化为空网格
        self.grid = np.zeros((grid_size, grid_size), dtype=int)
        self.draw_grid()

        # 启动定期更新
        self.root.after(100, self.update_display)

    def update_progress(self, episode, total_episodes, eps, steps, reward):
        """更新进度显示"""
        progress = (episode + 1) / total_episodes * 100
        self.progress_bar["value"] = progress
        self.progress_var.set(
            f"Episode: {episode + 1}/{total_episodes} | "
            f"Epsilon: {eps:.3f} | "
            f"Steps: {steps} | "
            f"Reward: {reward:.2f}"
        )
    def draw_grid(self):
        self.canvas.delete("all")
        cell_size = 800 / self.grid_size

        # 直接使用环境返回的网格状态
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                x1 = j * cell_size
                y1 = i * cell_size
                x2 = (j + 1) * cell_size
                y2 = (i + 1) * cell_size

                # 根据网格值绘制颜色
                if self.grid[i][j] == 1:  # 障碍物
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill="black", outline="gray")
                elif self.grid[i][j] == 2:  # 智能体
                    self.canvas.create_oval(x1, y1, x2, y2, fill="blue", outline="blue")
                elif self.grid[i][j] == 3:  # 目标
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill="red", outline="red")
                else:  # 空地
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill="white", outline="gray")

                # 绘制网格线
                self.canvas.create_line(x1, y1, x2, y1, fill="black")
                self.canvas.create_line(x2, y1, x2, y2, fill="black")
                self.canvas.create_line(x2, y2, x1, y2, fill="black")
                self.canvas.create_line(x1, y2, x1, y1, fill="black")

    def update_state(self, grid_state):
        self.grid = grid_state
        self.draw_grid()  # 立即重绘网格

    def update_display(self):
        self.root.update()
        self.root.after(100, self.update_display)  # 每100ms更新一次显示


# 修改主训练循环
# 修改主训练循环部分
if __name__ == "__main__":
    gym.register('GridWorld-v0', entry_point=GridWorldEnv)
    env = gym.make('GridWorld-v0', render_mode=None)
    gui = GridWorldGUI(env.unwrapped.size)
    agent = Agent(state_size=2, action_size=5, seed=0)

    print(f"Using device: {device}")
    print(f"Model device: {next(agent.qnetwork_local.parameters()).device}")
    # 训练参数
    num_episodes = 100
    max_timesteps = 500
    eps_start = 1.0
    eps_end = 0.01
    eps_decay = 0.995


    # 使用after()方法进行异步训练
    def train(episode=0):
        if episode >= num_episodes:
            env.close()
            gui.update_progress(episode, num_episodes, 0, 0, 0)
            return

        state, info = env.reset()
        eps = max(eps_end, eps_start * (eps_decay ** episode))
        done = False
        total_reward = 0

        # 更新初始进度
        gui.update_progress(episode, num_episodes, eps, 0, 0)
        gui.update_state(info["grid"])

        # 单个episode的训练
        def step(t=0, state=state, done=done, total_reward=total_reward):
            if done or t >= max_timesteps:
                # 完成一个episode后继续下一个
                gui.update_progress(episode, num_episodes, eps, t, total_reward)
                gui.root.after(100, lambda: train(episode + 1))
                return

            action = agent.act(state, eps)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward

            # 每10步更新一次进度（避免更新太频繁）
            if t % 10 == 0:
                gui.update_progress(episode, num_episodes, eps, t, total_reward)

            gui.update_state(info["grid"])
            agent.step(state, action, reward, next_state, done)

            # 安排下一步
            gui.root.after(1, lambda: step(t + 1, next_state, done, total_reward))

        # 开始当前episode
        step()


    # 开始训练
    gui.root.after(100, train)
    gui.root.mainloop()