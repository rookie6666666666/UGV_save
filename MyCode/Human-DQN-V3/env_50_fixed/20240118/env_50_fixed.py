import gym
from gym import spaces
import pygame
import numpy as np



class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode="human", size=50):
        self.obstacle_touch_count = 0
        self.size = size  # The size of the square grid
        self.repeated_steps = []
        self.repeated_step_count = 0
        self.window_size = 850  # The size of the PyGame window
        self.obstacles_nums= size*size*0.2  # The nums of the obstacles
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)
        # 效果时好时坏
        # self._obstacles_location=[[19, 36], [19, 37], [19, 38], [19, 39], [19, 40], [19, 41], [19, 42], [19, 43], [19, 44], [20, 36], [20, 37], [20, 38], [20, 39], [20, 40], [20, 41], [20, 42], [20, 43], [20, 44], [21, 36], [21, 37], [21, 38], [21, 39], [21, 40], [21, 41], [21, 42], [21, 43], [21, 44], [22, 36], [22, 37], [22, 38], [22, 39], [22, 40], [22, 41], [22, 42], [22, 43], [22, 44], [12, 38], [12, 39], [12, 40], [12, 41], [12, 42], [12, 43], [12, 44], [13, 38], [13, 39], [13, 40], [13, 41], [13, 42], [13, 43], [13, 44], [14, 38], [14, 39], [14, 40], [14, 41], [14, 42], [14, 43], [14, 44], [15, 38], [15, 39], [15, 40], [15, 41], [15, 42], [15, 43], [15, 44], [47, 6], [47, 7], [47, 8], [47, 9], [47, 10], [47, 11], [47, 12], [47, 13], [47, 14], [47, 15], [47, 16], [47, 17], [47, 18], [47, 19], [48, 6], [48, 7], [48, 8], [48, 9], [48, 10], [48, 11], [48, 12], [48, 13], [48, 14], [48, 15], [48, 16], [48, 17], [48, 18], [48, 19], [49, 6], [49, 7], [49, 8], [49, 9], [49, 10], [49, 11], [49, 12], [49, 13], [49, 14], [49, 15], [49, 16], [49, 17], [49, 18], [49, 19], [25, 6], [25, 7], [25, 8], [25, 9], [25, 10], [25, 11], [25, 12], [25, 13], [25, 14], [26, 6], [26, 7], [26, 8], [26, 9], [26, 10], [26, 11], [26, 12], [26, 13], [26, 14], [27, 6], [27, 7], [27, 8], [27, 9], [27, 10], [27, 11], [27, 12], [27, 13], [27, 14], [28, 6], [28, 7], [28, 8], [28, 9], [28, 10], [28, 11], [28, 12], [28, 13], [28, 14], [29, 6], [29, 7], [29, 8], [29, 9], [29, 10], [29, 11], [29, 12], [29, 13], [29, 14], [12, 5], [12, 6], [12, 7], [12, 8], [12, 9], [12, 10], [12, 11], [13, 5], [13, 6], [13, 7], [13, 8], [13, 9], [13, 10], [13, 11], [14, 5], [14, 6], [14, 7], [14, 8], [14, 9], [14, 10], [14, 11], [15, 5], [15, 6], [15, 7], [15, 8], [15, 9], [15, 10], [15, 11], [35, 24], [35, 25], [35, 26], [35, 27], [35, 28], [35, 29], [35, 30], [35, 31], [35, 32], [36, 24], [36, 25], [36, 26], [36, 27], [36, 28], [36, 29], [36, 30], [36, 31], [36, 32], [37, 24], [37, 25], [37, 26], [37, 27], [37, 28], [37, 29], [37, 30], [37, 31], [37, 32], [38, 24], [38, 25], [38, 26], [38, 27], [38, 28], [38, 29], [38, 30], [38, 31], [38, 32], [3, 20], [3, 21], [3, 22], [3, 23], [3, 24], [3, 25], [3, 26], [3, 27], [4, 20], [4, 21], [4, 22], [4, 23], [4, 24], [4, 25], [4, 26], [4, 27], [5, 20], [5, 21], [5, 22], [5, 23], [5, 24], [5, 25], [5, 26], [5, 27], [6, 20], [6, 21], [6, 22], [6, 23], [6, 24], [6, 25], [6, 26], [6, 27], [7, 20], [7, 21], [7, 22], [7, 23], [7, 24], [7, 25], [7, 26], [7, 27], [26, 16], [26, 17], [26, 18], [26, 19], [26, 20], [26, 21], [27, 16], [27, 17], [27, 18], [27, 19], [27, 20], [27, 21], [28, 16], [28, 17], [28, 18], [28, 19], [28, 20], [28, 21], [29, 16], [29, 17], [29, 18], [29, 19], [29, 20], [29, 21], [30, 16], [30, 17], [30, 18], [30, 19], [30, 20], [30, 21], [31, 16], [31, 17], [31, 18], [31, 19], [31, 20], [31, 21], [40, 0], [40, 1], [40, 2], [40, 3], [40, 4], [40, 5], [40, 6], [40, 7], [40, 8], [40, 9], [40, 10], [40, 11], [40, 12], [40, 13], [40, 14], [40, 15], [40, 16], [40, 17], [40, 18], [41, 0], [41, 1], [41, 2], [41, 3], [41, 4], [41, 5], [41, 6], [41, 7], [41, 8], [41, 9], [41, 10], [41, 11], [41, 12], [41, 13], [41, 14], [41, 15], [41, 16], [41, 17], [41, 18], [22, 11], [22, 12], [22, 13], [22, 14], [22, 15], [22, 16], [22, 17], [22, 18], [22, 19], [22, 20], [22, 21], [23, 11], [23, 12], [23, 13], [23, 14], [23, 15], [23, 16], [23, 17], [23, 18], [23, 19], [23, 20], [23, 21], [24, 11], [24, 12], [24, 13], [24, 14], [24, 15], [24, 16], [24, 17], [24, 18], [24, 19], [24, 20], [24, 21]]
        #场景过于简单，基本没效果（只实验了一次）
        # self._obstacles_location = [[45, 20], [45, 21], [45, 22], [45, 23], [45, 24], [45, 25], [46, 20], [46, 21], [46, 22], [46, 23], [46, 24], [46, 25], [47, 20], [47, 21], [47, 22], [47, 23], [47, 24], [47, 25], [48, 20], [48, 21], [48, 22], [48, 23], [48, 24], [48, 25], [26, 16], [26, 17], [26, 18], [26, 19], [26, 20], [26, 21], [27, 16], [27, 17], [27, 18], [27, 19], [27, 20], [27, 21], [28, 16], [28, 17], [28, 18], [28, 19], [28, 20], [28, 21], [29, 16], [29, 17], [29, 18], [29, 19], [29, 20], [29, 21], [39, 10], [39, 11], [39, 12], [39, 13], [39, 14], [39, 15], [39, 16], [39, 17], [39, 18], [39, 19], [40, 10], [40, 11], [40, 12], [40, 13], [40, 14], [40, 15], [40, 16], [40, 17], [40, 18], [40, 19], [41, 10], [41, 11], [41, 12], [41, 13], [41, 14], [41, 15], [41, 16], [41, 17], [41, 18], [41, 19], [42, 10], [42, 11], [42, 12], [42, 13], [42, 14], [42, 15], [42, 16], [42, 17], [42, 18], [42, 19], [36, 27], [36, 28], [36, 29], [36, 30], [36, 31], [37, 27], [37, 28], [37, 29], [37, 30], [37, 31], [38, 27], [38, 28], [38, 29], [38, 30], [38, 31], [39, 27], [39, 28], [39, 29], [39, 30], [39, 31], [19, 2], [19, 3], [19, 4], [19, 5], [19, 6], [20, 2], [20, 3], [20, 4], [20, 5], [20, 6], [21, 2], [21, 3], [21, 4], [21, 5], [21, 6], [22, 2], [22, 3], [22, 4], [22, 5], [22, 6], [10, 18], [10, 19], [10, 20], [10, 21], [10, 22], [10, 23], [10, 24], [10, 25], [11, 18], [11, 19], [11, 20], [11, 21], [11, 22], [11, 23], [11, 24], [11, 25], [12, 18], [12, 19], [12, 20], [12, 21], [12, 22], [12, 23], [12, 24], [12, 25], [13, 18], [13, 19], [13, 20], [13, 21], [13, 22], [13, 23], [13, 24], [13, 25], [15, 0], [15, 1], [15, 2], [15, 3], [15, 4], [15, 5], [16, 0], [16, 1], [16, 2], [16, 3], [16, 4], [16, 5], [17, 0], [17, 1], [17, 2], [17, 3], [17, 4], [17, 5], [18, 0], [18, 1], [18, 2], [18, 3], [18, 4], [18, 5], [1, 24], [1, 25], [1, 26], [1, 27], [1, 28], [1, 29], [1, 30], [1, 31], [2, 24], [2, 25], [2, 26], [2, 27], [2, 28], [2, 29], [2, 30], [2, 31], [3, 24], [3, 25], [3, 26], [3, 27], [3, 28], [3, 29], [3, 30], [3, 31], [4, 24], [4, 25], [4, 26], [4, 27], [4, 28], [4, 29], [4, 30], [4, 31], [2, 10], [2, 11], [2, 12], [2, 13], [2, 14], [2, 15], [3, 10], [3, 11], [3, 12], [3, 13], [3, 14], [3, 15], [4, 10], [4, 11], [4, 12], [4, 13], [4, 14], [4, 15], [5, 10], [5, 11], [5, 12], [5, 13], [5, 14], [5, 15], [6, 10], [6, 11], [6, 12], [6, 13], [6, 14], [6, 15], [19, 31], [19, 32], [19, 33], [19, 34], [19, 35], [19, 36], [19, 37], [19, 38], [19, 39], [20, 31], [20, 32], [20, 33], [20, 34], [20, 35], [20, 36], [20, 37], [20, 38], [20, 39], [21, 31], [21, 32], [21, 33], [21, 34], [21, 35], [21, 36], [21, 37], [21, 38], [21, 39], [22, 31], [22, 32], [22, 33], [22, 34], [22, 35], [22, 36], [22, 37], [22, 38], [22, 39]]
        #差异不大
        self._obstacles_location = [[26, 14], [26, 15], [26, 16], [26, 17], [26, 18], [26, 19], [26, 20], [27, 14], [27, 15], [27, 16], [27, 17], [27, 18], [27, 19], [27, 20], [28, 14], [28, 15], [28, 16], [28, 17], [28, 18], [28, 19], [28, 20], [29, 14], [29, 15], [29, 16], [29, 17], [29, 18], [29, 19], [29, 20], [12, 26], [12, 27], [12, 28], [12, 29], [12, 30], [12, 31], [13, 26], [13, 27], [13, 28], [13, 29], [13, 30], [13, 31], [14, 26], [14, 27], [14, 28], [14, 29], [14, 30], [14, 31], [15, 26], [15, 27], [15, 28], [15, 29], [15, 30], [15, 31], [16, 26], [16, 27], [16, 28], [16, 29], [16, 30], [16, 31], [17, 26], [17, 27], [17, 28], [17, 29], [17, 30], [17, 31], [40, 16], [40, 17], [40, 18], [40, 19], [40, 20], [40, 21], [41, 16], [41, 17], [41, 18], [41, 19], [41, 20], [41, 21], [42, 16], [42, 17], [42, 18], [42, 19], [42, 20], [42, 21], [43, 16], [43, 17], [43, 18], [43, 19], [43, 20], [43, 21], [34, 36], [34, 37], [34, 38], [34, 39], [34, 40], [35, 36], [35, 37], [35, 38], [35, 39], [35, 40], [36, 36], [36, 37], [36, 38], [36, 39], [36, 40], [37, 36], [37, 37], [37, 38], [37, 39], [37, 40], [9, 38], [9, 39], [9, 40], [9, 41], [9, 42], [9, 43], [9, 44], [10, 38], [10, 39], [10, 40], [10, 41], [10, 42], [10, 43], [10, 44], [11, 38], [11, 39], [11, 40], [11, 41], [11, 42], [11, 43], [11, 44], [7, 32], [7, 33], [7, 34], [7, 35], [7, 36], [8, 32], [8, 33], [8, 34], [8, 35], [8, 36], [9, 32], [9, 33], [9, 34], [9, 35], [9, 36], [10, 32], [10, 33], [10, 34], [10, 35], [10, 36], [11, 32], [11, 33], [11, 34], [11, 35], [11, 36], [10, 14], [10, 15], [10, 16], [10, 17], [10, 18], [10, 19], [11, 14], [11, 15], [11, 16], [11, 17], [11, 18], [11, 19], [12, 14], [12, 15], [12, 16], [12, 17], [12, 18], [12, 19], [13, 14], [13, 15], [13, 16], [13, 17], [13, 18], [13, 19], [31, 1], [31, 2], [31, 3], [31, 4], [31, 5], [31, 6], [31, 7], [32, 1], [32, 2], [32, 3], [32, 4], [32, 5], [32, 6], [32, 7], [33, 1], [33, 2], [33, 3], [33, 4], [33, 5], [33, 6], [33, 7], [34, 1], [34, 2], [34, 3], [34, 4], [34, 5], [34, 6], [34, 7], [23, 38], [23, 39], [23, 40], [23, 41], [23, 42], [23, 43], [24, 38], [24, 39], [24, 40], [24, 41], [24, 42], [24, 43], [25, 38], [25, 39], [25, 40], [25, 41], [25, 42], [25, 43], [26, 38], [26, 39], [26, 40], [26, 41], [26, 42], [26, 43], [40, 39], [40, 40], [40, 41], [40, 42], [40, 43], [41, 39], [41, 40], [41, 41], [41, 42], [41, 43], [42, 39], [42, 40], [42, 41], [42, 42], [42, 43], [43, 39], [43, 40], [43, 41], [43, 42], [43, 43], [44, 39], [44, 40], [44, 41], [44, 42], [44, 43], [4, 32], [4, 33], [4, 34], [4, 35], [4, 36], [4, 37], [4, 38], [4, 39], [4, 40], [4, 41], [4, 42], [4, 43], [4, 44], [5, 32], [5, 33], [5, 34], [5, 35], [5, 36], [5, 37], [5, 38], [5, 39], [5, 40], [5, 41], [5, 42], [5, 43], [5, 44], [6, 32], [6, 33], [6, 34], [6, 35], [6, 36], [6, 37], [6, 38], [6, 39], [6, 40], [6, 41], [6, 42], [6, 43], [6, 44], [4, 6], [4, 7], [4, 8], [4, 9], [4, 10], [4, 11], [4, 12], [4, 13], [4, 14], [4, 15], [4, 16], [5, 6], [5, 7], [5, 8], [5, 9], [5, 10], [5, 11], [5, 12], [5, 13], [5, 14], [5, 15], [5, 16], [6, 6], [6, 7], [6, 8], [6, 9], [6, 10], [6, 11], [6, 12], [6, 13], [6, 14], [6, 15], [6, 16], [17, 13], [17, 14], [17, 15], [17, 16], [17, 17], [17, 18], [17, 19], [17, 20], [17, 21], [17, 22], [18, 13], [18, 14], [18, 15], [18, 16], [18, 17], [18, 18], [18, 19], [18, 20], [18, 21], [18, 22], [19, 13], [19, 14], [19, 15], [19, 16], [19, 17], [19, 18], [19, 19], [19, 20], [19, 21], [19, 22], [20, 13], [20, 14], [20, 15], [20, 16], [20, 17], [20, 18], [20, 19], [20, 20], [20, 21], [20, 22], [27, 37], [27, 38], [27, 39], [27, 40], [27, 41], [28, 37], [28, 38], [28, 39], [28, 40], [28, 41], [29, 37], [29, 38], [29, 39], [29, 40], [29, 41], [30, 37], [30, 38], [30, 39], [30, 40], [30, 41], [31, 37], [31, 38], [31, 39], [31, 40], [31, 41], [30, 26], [30, 27], [30, 28], [30, 29], [30, 30], [30, 31], [30, 32], [31, 26], [31, 27], [31, 28], [31, 29], [31, 30], [31, 31], [31, 32], [32, 26], [32, 27], [32, 28], [32, 29], [32, 30], [32, 31], [32, 32]]

        # We have 5 actions, corresponding to "right", "up", "left", "down", "right", "stay"
        self.action_space = spaces.Discrete(5)
        self.step_num = 0
        self._action_to_direction = {
            0: np.array([1, 0]),# 右
            1: np.array([0, 1]),# 下
            2: np.array([-1, 0]),# 左
            3: np.array([0, -1]),# 上
            4: np.array([0, 0]),# 不动
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.window = None
        self.clock = None

    def _get_obs(self):
        state = [
            self._agent_location[0],
            self._agent_location[1],
        ]
        return state

    def _get_info(self):
        grid = np.zeros((self.size, self.size), dtype=int)
        grid[self._agent_location[0], self._agent_location[1]] = 2
        grid[self._target_location[0], self._target_location[1]] = 3
        for obstacle_location in self._obstacles_location:
            grid[obstacle_location[0], obstacle_location[1]] = 1

        return {"grid": grid, "obstacle_touch_count": self.obstacle_touch_count}

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        self.obstacle_touch_count = 0

        def reset(self, seed):
            super().reset()

        self.step_num = 0

        self._agent_location = np.array([0, 0], dtype=int)
        self._target_location = np.array([self.size - 1, self.size - 1], dtype=int)

        observation = self._get_obs()
        state = np.array(observation)  # Convert the list to a NumPy array
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return state, info

    def get_reward(self, agent_location, target_location, touch):
        reward = 0

        # 终极奖励：AGV 到达目标点设置 R 值为+1
        if np.array_equal(agent_location, target_location):
            reward += 1.0

        # 死亡惩罚：碰撞障碍物或移出地图设置 R 值为−1
        if touch == 1:
            reward += -1.0

        # 部署惩罚：R 值设置为 R=−d/20  [-2*size/20,0]
        distance_to_target = np.abs(agent_location[0] - target_location[0]) + np.abs(
            agent_location[1] - target_location[1])
        reward += -distance_to_target/20.0

        if self.repeated_step_count > 0:
            reward += -self.repeated_step_count

        return reward

    def step(self, action):
        self.step_num += 1
        touch = 0

        # Map the action to the direction
        direction = self._action_to_direction[action]
        next_agent_location = self._agent_location + direction
        is_next_location_target = np.array_equal(next_agent_location, self._target_location)
        is_next_location_obstacle = any(
            np.array_equal(next_agent_location, obs_loc) for obs_loc in self._obstacles_location)
        if (
                next_agent_location[0] < 0
                or next_agent_location[0] >= self.size
                or next_agent_location[1] < 0
                or next_agent_location[1] >= self.size
        ):
            touch = 1
            next_agent_location = self._agent_location

        if is_next_location_obstacle:
            next_agent_location = self._agent_location
            touch = 1

        if touch == 1:
            self.obstacle_touch_count += 1

        self.repeated_steps.append(tuple(next_agent_location))  # Convert the array to a tuple
        self.repeated_steps = self.repeated_steps[-5:]
        self.repeated_step_count = len(self.repeated_steps) - len(set(self.repeated_steps))

        self._agent_location = next_agent_location
        reward = self.get_reward(self._agent_location, self._target_location, touch)
        terminated = is_next_location_target

        if self.obstacle_touch_count >= 500:
            terminated = True

        observation = self._get_obs()
        state = np.array(observation)
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return state, reward, terminated, False, info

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
        pix_square_size = (
                self.window_size / self.size
        )  # The size of a single grid square in pixels

        # First we draw the target
        pygame.draw.rect(
            canvas,
            (255, 0, 0),
            pygame.Rect(
                pix_square_size * self._target_location,
                (pix_square_size, pix_square_size),
            ),
        )
        # Now we draw the agent
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            (self._agent_location + 0.5) * pix_square_size,
            pix_square_size / 3,
        )

        for obstacle_location in self._obstacles_location:
            obstacle_pixel_location = (
                int(pix_square_size * obstacle_location[0]),
                int(pix_square_size * obstacle_location[1])
            )
            pygame.draw.rect(
                canvas,
                (0, 0, 0),
                pygame.Rect(obstacle_pixel_location, (pix_square_size, pix_square_size))
            )

        # Finally, add some gridlines
        for x in range(self.size + 1):
            pygame.draw.line(
                canvas,
                0,
                (0, pix_square_size * x),
                (self.window_size, pix_square_size * x),
                width=1,
            )
            pygame.draw.line(
                canvas,
                0,
                (pix_square_size * x, 0),
                (pix_square_size * x, self.window_size),
                width=1,
            )

        if self.render_mode == "human":
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # We need to ensure that human-rendering occurs at the predefined framerate.
            # The following line will automatically add a delay to keep the framerate stable.
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()