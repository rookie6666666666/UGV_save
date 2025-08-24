import gym
from gym import spaces
import pygame
import numpy as np



class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode="human", size=50):
        self.size = size  # The size of the square grid
        self.repeated_steps = []
        self.repeated_step_count = 0
        self.window_size = 750  # The size of the PyGame window
        self.obstacles_nums= size*size*0.2  # The nums of the obstacles
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)
        self._obstacles_location=[[44, 8], [9, 6], [16, 9], [29, 17], [39, 21], [22, 5], [20, 40], [23, 43], [30, 28], [40, 3], [13, 49], [32, 16], [26, 15], [8, 49], [27, 41], [25, 34], [18, 3], [6, 39], [32, 2], [25, 2], [38, 4], [48, 49], [20, 34], [7, 10], [2, 23], [13, 48], [42, 4], [31, 21], [30, 24], [22, 49], [48, 42], [12, 39], [46, 3], [46, 26], [3, 1], [40, 47], [46, 10], [35, 2], [2, 8], [1, 15], [16, 21], [18, 22], [6, 40], [19, 5], [39, 5], [25, 7], [10, 27], [9, 18], [27, 49], [2, 9], [33, 32], [8, 33], [35, 3], [42, 19], [26, 47], [8, 46], [41, 38], [23, 48], [8, 40], [5, 8], [14, 4], [36, 28], [13, 31], [40, 29], [1, 33], [36, 37], [19, 13], [24, 4], [32, 12], [34, 28], [44, 17], [30, 35], [4, 47], [48, 3], [35, 1], [35, 26], [44, 7], [7, 34], [21, 8], [11, 48], [30, 6], [11, 39], [4, 24], [12, 35], [6, 6], [39, 43], [16, 25], [43, 39], [7, 44], [25, 6], [37, 12], [29, 47], [5, 19], [27, 42], [38, 11], [30, 3], [44, 30], [24, 34], [31, 42], [33, 17], [14, 16], [8, 5], [39, 25], [0, 8], [4, 18], [5, 21], [20, 18], [21, 5], [47, 49], [48, 8], [12, 26], [28, 49], [5, 11], [8, 2], [24, 6], [19, 16], [37, 40], [30, 46], [30, 23], [10, 48], [39, 48], [41, 2], [28, 36], [44, 6], [5, 29], [43, 34], [16, 23], [14, 36], [3, 25], [21, 14], [29, 10], [6, 11], [42, 34], [46, 22], [49, 20], [4, 48], [30, 2], [41, 26], [49, 33], [36, 10], [12, 36], [21, 6], [16, 6], [45, 1], [39, 39], [4, 23], [31, 28], [6, 24], [20, 15], [33, 44], [22, 34], [33, 39], [36, 21], [20, 16], [49, 38], [34, 42], [0, 5], [28, 41], [17, 41], [33, 9], [37, 0], [33, 30], [8, 30], [37, 6], [12, 49], [32, 7], [43, 12], [20, 35], [40, 15], [35, 36], [19, 37], [15, 26], [38, 9], [32, 25], [4, 37], [8, 10], [13, 38], [5, 39], [49, 44], [1, 21], [36, 49], [32, 6], [49, 24], [34, 23], [37, 19], [11, 12], [23, 13], [5, 7], [35, 8], [3, 4], [7, 15], [41, 1], [37, 33], [5, 31], [7, 33], [2, 41], [17, 22], [48, 0], [45, 20], [36, 5], [35, 0], [16, 37], [34, 5], [23, 1], [15, 16], [39, 37], [10, 15], [24, 38], [27, 9], [9, 43], [3, 0], [22, 13], [20, 45], [20, 31], [11, 15], [13, 30], [28, 25], [34, 10], [48, 7], [16, 0], [36, 23], [13, 26], [2, 32], [13, 5], [30, 11], [46, 43], [13, 6], [37, 31], [25, 27], [35, 29], [19, 6], [4, 44], [45, 5], [14, 49], [13, 46], [6, 7], [28, 47], [27, 22], [37, 8], [20, 1], [44, 38], [4, 49], [21, 3], [44, 26], [44, 22], [19, 12], [8, 34], [28, 22], [25, 22], [40, 43], [46, 9], [22, 37], [16, 45], [39, 29], [35, 13], [46, 41], [2, 18], [4, 29], [47, 26], [2, 48], [14, 38], [14, 43], [31, 23], [21, 2], [36, 42], [43, 8], [41, 43], [12, 41], [29, 13], [45, 13], [11, 30], [48, 33], [14, 35], [30, 18], [38, 18], [13, 27], [34, 26], [1, 38], [34, 12], [25, 30], [31, 39], [13, 47], [43, 13], [31, 20], [27, 8], [33, 42], [21, 41], [36, 12], [33, 45], [41, 27], [40, 14], [22, 48], [8, 44], [37, 9], [42, 6], [17, 34], [20, 25], [27, 18], [24, 33], [10, 45], [2, 33], [37, 28], [38, 0], [40, 7], [16, 47], [39, 23], [21, 0], [8, 6], [31, 48], [47, 14], [1, 31], [49, 11], [14, 46], [21, 40], [30, 19], [7, 49], [14, 19], [7, 11], [20, 29], [29, 2], [22, 4], [9, 3], [15, 33], [8, 19], [33, 48], [29, 19], [2, 15], [45, 28], [28, 1], [23, 46], [4, 39], [11, 1], [28, 39], [30, 10], [47, 34], [42, 1], [45, 12], [20, 32], [11, 38], [29, 41], [30, 25], [28, 27], [20, 12], [4, 11], [14, 9], [38, 7], [47, 40], [49, 22], [49, 37], [34, 2], [2, 22], [33, 20], [44, 4], [32, 46], [31, 34], [4, 34], [38, 10], [44, 3], [28, 30], [5, 37], [46, 44], [32, 15], [25, 36], [2, 40], [42, 17], [36, 2], [38, 13], [41, 18], [20, 46], [38, 41], [13, 24], [3, 16], [26, 44], [40, 19], [2, 36], [7, 8], [11, 18], [13, 36], [31, 41], [10, 12], [23, 32], [11, 44], [23, 40], [43, 2], [11, 23], [9, 12], [25, 9], [5, 33], [42, 32], [15, 27], [10, 21], [21, 9], [42, 43], [15, 14], [20, 48], [2, 27], [8, 32], [42, 42], [6, 38], [35, 24], [17, 30], [7, 5], [49, 31], [36, 48], [30, 45], [12, 4], [22, 41], [7, 45], [44, 32], [13, 28], [34, 29], [25, 28], [9, 19], [5, 14], [44, 9], [46, 23], [44, 46], [43, 25], [22, 18], [30, 8], [33, 15], [17, 38], [35, 42], [3, 42], [46, 27], [40, 5], [24, 35], [0, 23], [49, 0], [49, 18], [37, 26], [28, 33], [9, 45], [35, 6], [36, 43], [16, 46], [35, 48], [28, 48], [4, 27], [0, 19], [18, 4], [33, 5], [4, 7], [1, 10], [13, 8], [48, 24], [46, 46], [21, 20], [11, 34], [7, 1], [14, 12], [9, 23], [37, 32], [44, 43], [5, 47], [26, 11], [2, 7], [31, 10], [15, 47], [21, 1], [38, 16], [18, 35], [10, 31], [23, 45], [22, 29], [37, 18], [18, 20], [4, 21], [14, 44], [46, 28], [27, 10], [47, 25], [29, 8], [26, 23], [21, 47], [43, 23], [19, 2], [23, 16], [17, 42], [31, 4], [6, 10], [35, 18], [23, 24], [8, 29], [45, 10], [9, 36], [1, 46], [13, 41], [31, 14], [41, 15], [13, 17], [28, 40], [14, 15], [17, 10], [23, 36], [6, 47], [26, 18], [4, 3], [43, 7], [41, 20]]

        # self._obstacles_location=[[30, 13], [16, 29], [5, 28], [7, 6], [30, 15], [33, 28], [15, 3], [13, 2], [25, 14], [6, 23], [0, 8], [20, 19], [33, 16], [31, 18], [10, 0], [11, 5], [19, 24], [3, 21], [10, 16], [31, 3], [19, 22], [13, 25], [0, 1], [29, 27], [31, 20], [26, 20], [21, 16], [9, 30], [16, 2], [14, 32], [13, 3], [28, 32], [4, 28], [15, 0], [23, 21], [0, 31], [16, 15], [20, 12], [10, 22], [7, 32], [7, 27], [16, 30], [10, 9], [24, 0], [25, 34], [0, 21], [14, 19], [25, 16], [12, 16], [16, 26], [2, 22], [15, 29], [1, 13], [4, 0], [22, 0], [28, 23], [1, 11], [25, 31], [30, 27], [1, 21], [13, 22], [3, 12], [32, 33], [12, 15], [29, 23], [6, 0], [31, 31], [23, 12], [31, 15], [23, 27], [2, 3], [28, 16], [6, 28], [17, 13], [1, 29], [3, 19], [19, 12], [33, 8], [16, 6], [30, 8], [23, 28], [24, 30], [0, 6], [7, 7], [30, 30], [8, 8], [13, 32], [13, 14], [8, 24], [23, 20], [25, 11], [19, 9], [21, 8], [12, 7], [21, 3], [31, 14], [23, 3], [2, 16], [32, 4], [29, 10], [34, 5], [24, 28], [11, 14], [27, 0], [33, 1], [26, 34], [10, 23], [15, 27], [34, 1], [18, 18], [5, 24], [17, 34], [32, 25], [10, 4], [1, 6], [9, 14], [15, 17], [10, 10], [10, 21], [26, 0], [27, 24], [19, 1]]
        # We have 5 actions, corresponding to "right", "up", "left", "down", "right", "stay"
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

        return {"grid": grid}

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

        if self.obstacle_touch_count >= 200:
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