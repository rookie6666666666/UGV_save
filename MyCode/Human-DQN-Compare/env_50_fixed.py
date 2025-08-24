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
        self.window_size = 750  # The size of the PyGame window
        self.obstacles_nums= size*size*0.2  # The nums of the obstacles
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)
        self._obstacles_location=[[17, 40], [17, 41], [17, 42], [17, 43], [17, 44], [18, 40], [18, 41], [18, 42], [18, 43], [18, 44], [19, 40], [19, 41], [19, 42], [19, 43], [19, 44], [20, 40], [20, 41], [20, 42], [20, 43], [20, 44], [21, 40], [21, 41], [21, 42], [21, 43], [21, 44], [19, 18], [19, 19], [19, 20], [19, 21], [19, 22], [19, 23], [19, 24], [20, 18], [20, 19], [20, 20], [20, 21], [20, 22], [20, 23], [20, 24], [21, 18], [21, 19], [21, 20], [21, 21], [21, 22], [21, 23], [21, 24], [22, 18], [22, 19], [22, 20], [22, 21], [22, 22], [22, 23], [22, 24], [30, 11], [30, 12], [30, 13], [30, 14], [30, 15], [30, 16], [30, 17], [30, 18], [31, 11], [31, 12], [31, 13], [31, 14], [31, 15], [31, 16], [31, 17], [31, 18], [32, 11], [32, 12], [32, 13], [32, 14], [32, 15], [32, 16], [32, 17], [32, 18], [33, 11], [33, 12], [33, 13], [33, 14], [33, 15], [33, 16], [33, 17], [33, 18], [34, 11], [34, 12], [34, 13], [34, 14], [34, 15], [34, 16], [34, 17], [34, 18], [47, 3], [47, 4], [47, 5], [47, 6], [47, 7], [47, 8], [47, 9], [47, 10], [47, 11], [47, 12], [47, 13], [47, 14], [47, 15], [47, 16], [47, 17], [48, 3], [48, 4], [48, 5], [48, 6], [48, 7], [48, 8], [48, 9], [48, 10], [48, 11], [48, 12], [48, 13], [48, 14], [48, 15], [48, 16], [48, 17], [22, 36], [22, 37], [22, 38], [22, 39], [22, 40], [22, 41], [22, 42], [23, 36], [23, 37], [23, 38], [23, 39], [23, 40], [23, 41], [23, 42], [24, 36], [24, 37], [24, 38], [24, 39], [24, 40], [24, 41], [24, 42], [8, 1], [8, 2], [8, 3], [8, 4], [8, 5], [8, 6], [8, 7], [8, 8], [8, 9], [8, 10], [8, 11], [8, 12], [8, 13], [8, 14], [8, 15], [8, 16], [8, 17], [8, 18], [8, 19], [8, 20], [8, 21], [8, 22], [8, 23], [8, 24], [9, 1], [9, 2], [9, 3], [9, 4], [9, 5], [9, 6], [9, 7], [9, 8], [9, 9], [9, 10], [9, 11], [9, 12], [9, 13], [9, 14], [9, 15], [9, 16], [9, 17], [9, 18], [9, 19], [9, 20], [9, 21], [9, 22], [9, 23], [9, 24], [25, 20], [25, 21], [25, 22], [25, 23], [25, 24], [25, 25], [25, 26], [26, 20], [26, 21], [26, 22], [26, 23], [26, 24], [26, 25], [26, 26], [27, 20], [27, 21], [27, 22], [27, 23], [27, 24], [27, 25], [27, 26], [28, 20], [28, 21], [28, 22], [28, 23], [28, 24], [28, 25], [28, 26], [29, 20], [29, 21], [29, 22], [29, 23], [29, 24], [29, 25], [29, 26], [37, 35], [37, 36], [37, 37], [37, 38], [37, 39], [37, 40], [37, 41], [37, 42], [37, 43], [37, 44], [37, 45], [38, 35], [38, 36], [38, 37], [38, 38], [38, 39], [38, 40], [38, 41], [38, 42], [38, 43], [38, 44], [38, 45], [2, 21], [2, 22], [2, 23], [2, 24], [2, 25], [2, 26], [2, 27], [2, 28], [2, 29], [2, 30], [2, 31], [2, 32], [3, 21], [3, 22], [3, 23], [3, 24], [3, 25], [3, 26], [3, 27], [3, 28], [3, 29], [3, 30], [3, 31], [3, 32], [40, 27], [40, 28], [40, 29], [40, 30], [40, 31], [40, 32], [40, 33], [40, 34], [40, 35], [40, 36], [41, 27], [41, 28], [41, 29], [41, 30], [41, 31], [41, 32], [41, 33], [41, 34], [41, 35], [41, 36], [42, 27], [42, 28], [42, 29], [42, 30], [42, 31], [42, 32], [42, 33], [42, 34], [42, 35], [42, 36], [43, 27], [43, 28], [43, 29], [43, 30], [43, 31], [43, 32], [43, 33], [43, 34], [43, 35], [43, 36], [44, 27], [44, 28], [44, 29], [44, 30], [44, 31], [44, 32], [44, 33], [44, 34], [44, 35], [44, 36]]

        # self._obstacles_location=[[30, 13], [16, 29], [5, 28], [7, 6], [30, 15], [33, 28], [15, 3], [13, 2], [25, 14], [6, 23], [0, 8], [20, 19], [33, 16], [31, 18], [10, 0], [11, 5], [19, 24], [3, 21], [10, 16], [31, 3], [19, 22], [13, 25], [0, 1], [29, 27], [31, 20], [26, 20], [21, 16], [9, 30], [16, 2], [14, 32], [13, 3], [28, 32], [4, 28], [15, 0], [23, 21], [0, 31], [16, 15], [20, 12], [10, 22], [7, 32], [7, 27], [16, 30], [10, 9], [24, 0], [25, 34], [0, 21], [14, 19], [25, 16], [12, 16], [16, 26], [2, 22], [15, 29], [1, 13], [4, 0], [22, 0], [28, 23], [1, 11], [25, 31], [30, 27], [1, 21], [13, 22], [3, 12], [32, 33], [12, 15], [29, 23], [6, 0], [31, 31], [23, 12], [31, 15], [23, 27], [2, 3], [28, 16], [6, 28], [17, 13], [1, 29], [3, 19], [19, 12], [33, 8], [16, 6], [30, 8], [23, 28], [24, 30], [0, 6], [7, 7], [30, 30], [8, 8], [13, 32], [13, 14], [8, 24], [23, 20], [25, 11], [19, 9], [21, 8], [12, 7], [21, 3], [31, 14], [23, 3], [2, 16], [32, 4], [29, 10], [34, 5], [24, 28], [11, 14], [27, 0], [33, 1], [26, 34], [10, 23], [15, 27], [34, 1], [18, 18], [5, 24], [17, 34], [32, 25], [10, 4], [1, 6], [9, 14], [15, 17], [10, 10], [10, 21], [26, 0], [27, 24], [19, 1]]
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