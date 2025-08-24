import gym
from gym import spaces
import pygame
import numpy as np



class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode="human", size=35):
        self.obstacle_touch_count = 0
        self.size = size  # The size of the square grid
        self.repeated_steps = []
        self.repeated_step_count = 0
        self.window_size = 850  # The size of the PyGame window
        self.obstacles_nums= size*size*0.2  # The nums of the obstacles
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)
        # self._obstacles_location =[(0, 13), (0, 14), (0, 15), (0, 16), (0, 17), (0, 18), (1, 13), (1, 14), (1, 15), (1, 16), (1, 17), (1, 18), (2, 13), (2, 14), (2, 15), (2, 16), (2, 17), (2, 18), (4, 29), (4, 30), (4, 31), (4, 32), (4, 33), (5, 29), (5, 30), (5, 31), (5, 32), (5, 33), (6, 29), (6, 30), (6, 31), (6, 32), (6, 33), (7, 29), (7, 30), (7, 31), (7, 32), (7, 33), (8, 19), (8, 20), (8, 21), (8, 22), (8, 23), (8, 24), (8, 25), (8, 26), (8, 27), (8, 28), (8, 29), (8, 30), (8, 31), (8, 32), (8, 33), (9, 19), (9, 20), (9, 21), (9, 22), (9, 23), (9, 24), (9, 25), (9, 26), (9, 27), (9, 28), (10, 19), (10, 20), (10, 21), (10, 22), (10, 23), (10, 24), (10, 25), (10, 26), (10, 27), (10, 28), (14, 36), (14, 37), (14, 38), (14, 39), (14, 40), (14, 41), (15, 36), (15, 37), (15, 38), (15, 39), (15, 40), (15, 41), (16, 27), (16, 28), (16, 29), (16, 30), (16, 31), (16, 32), (16, 36), (16, 37), (16, 38), (16, 39), (16, 40), (16, 41), (17, 27), (17, 28), (17, 29), (17, 30), (17, 31), (17, 32), (17, 36), (17, 37), (17, 38), (17, 39), (17, 40), (17, 41), (18, 6), (18, 7), (18, 8), (18, 9), (18, 27), (18, 28), (18, 29), (18, 30), (18, 31), (18, 32), (18, 36), (18, 37), (18, 38), (18, 39), (18, 40), (18, 41), (19, 6), (19, 7), (19, 8), (19, 9), (19, 27), (19, 28), (19, 29), (19, 30), (19, 31), (19, 32), (19, 36), (19, 37), (19, 38), (19, 39), (19, 40), (19, 41), (20, 6), (20, 7), (20, 8), (20, 9), (20, 13), (20, 14), (20, 15), (20, 16), (20, 17), (20, 27), (20, 28), (20, 29), (20, 30), (20, 31), (20, 32), (21, 6), (21, 7), (21, 8), (21, 9), (21, 13), (21, 14), (21, 15), (21, 16), (21, 17), (21, 27), (21, 28), (21, 29), (21, 30), (21, 31), (21, 32), (21, 39), (21, 40), (21, 41), (21, 42), (21, 43), (21, 44), (22, 6), (22, 7), (22, 8), (22, 9), (22, 13), (22, 14), (22, 15), (22, 16), (22, 17), (22, 39), (22, 40), (22, 41), (22, 42), (22, 43), (22, 44), (23, 6), (23, 7), (23, 8), (23, 9), (23, 13), (23, 14), (23, 15), (23, 16), (23, 17), (23, 39), (23, 40), (23, 41), (23, 42), (23, 43), (23, 44), (24, 6), (24, 7), (24, 8), (24, 9), (24, 13), (24, 14), (24, 15), (24, 16), (24, 17), (24, 39), (24, 40), (24, 41), (24, 42), (24, 43), (24, 44), (25, 6), (25, 7), (25, 8), (25, 9), (25, 13), (25, 14), (25, 15), (25, 16), (25, 17), (25, 39), (25, 40), (25, 41), (25, 42), (25, 43), (25, 44), (26, 6), (26, 7), (26, 8), (26, 9), (26, 13), (26, 14), (26, 15), (26, 16), (26, 17), (27, 13), (27, 14), (27, 15), (27, 16), (27, 17), (31, 35), (31, 36), (31, 37), (31, 38), (31, 39), (32, 35), (32, 36), (32, 37), (32, 38), (32, 39), (33, 19), (33, 20), (33, 21), (33, 22), (33, 23), (33, 24), (33, 25), (33, 26), (33, 35), (33, 36), (33, 37), (33, 38), (33, 39), (34, 19), (34, 20), (34, 21), (34, 22), (34, 23), (34, 24), (34, 25), (34, 26), (34, 35), (34, 36), (34, 37), (34, 38), (34, 39), (34, 41), (34, 42), (34, 43), (34, 44), (34, 45), (34, 46), (34, 47), (35, 19), (35, 20), (35, 21), (35, 22), (35, 23), (35, 24), (35, 25), (35, 26), (35, 41), (35, 42), (35, 43), (35, 44), (35, 45), (35, 46), (35, 47), (36, 19), (36, 20), (36, 21), (36, 22), (36, 23), (36, 24), (36, 25), (36, 26), (36, 41), (36, 42), (36, 43), (36, 44), (36, 45), (36, 46), (36, 47), (37, 12), (37, 13), (37, 14), (37, 15), (37, 16), (37, 17), (37, 18), (37, 19), (37, 20), (37, 41), (37, 42), (37, 43), (37, 44), (37, 45), (37, 46), (37, 47), (38, 12), (38, 13), (38, 14), (38, 15), (38, 16), (38, 17), (38, 18), (38, 19), (38, 20), (38, 41), (38, 42), (38, 43), (38, 44), (38, 45), (38, 46), (38, 47), (39, 2), (39, 3), (39, 4), (39, 5), (39, 6), (39, 7), (39, 8), (39, 9), (39, 10), (39, 12), (39, 13), (39, 14), (39, 15), (39, 16), (39, 17), (39, 18), (39, 19), (39, 20), (40, 2), (40, 3), (40, 4), (40, 5), (40, 6), (40, 7), (40, 8), (40, 9), (40, 10), (40, 12), (40, 13), (40, 14), (40, 15), (40, 16), (40, 17), (40, 18), (40, 19), (40, 20), (40, 35), (40, 36), (40, 37), (40, 38), (40, 39), (41, 2), (41, 3), (41, 4), (41, 5), (41, 6), (41, 7), (41, 8), (41, 9), (41, 10), (41, 35), (41, 36), (41, 37), (41, 38), (41, 39), (42, 2), (42, 3), (42, 4), (42, 5), (42, 6), (42, 7), (42, 8), (42, 9), (42, 10), (42, 35), (42, 36), (42, 37), (42, 38), (42, 39), (43, 35), (43, 36), (43, 37), (43, 38), (43, 39), (44, 17), (44, 18), (44, 19), (44, 20), (44, 21), (44, 22), (44, 23), (44, 24), (44, 35), (44, 36), (44, 37), (44, 38), (44, 39), (45, 17), (45, 18), (45, 19), (45, 20), (45, 21), (45, 22), (45, 23), (45, 24), (45, 35), (45, 36), (45, 37), (45, 38), (45, 39), (46, 17), (46, 18), (46, 19), (46, 20), (46, 21), (46, 22), (46, 23), (46, 24), (46, 35), (46, 36), (46, 37), (46, 38), (46, 39), (47, 17), (47, 18), (47, 19), (47, 20), (47, 21), (47, 22), (47, 23), (47, 24), (47, 35), (47, 36), (47, 37), (47, 38), (47, 39)]
        # 35×35 warehouse
        self._obstacles_location = [(0,1),(0,2),(0,3)]
        self.last_action = None  # 添加一个属性来存储上一个动作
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

    def get_obstacles(self):
        return self._obstacles_location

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

    def get_reward(self, agent_location, target_location, touch, action):
        reward = 0

        # 终极奖励：AGV 到达目标点设置 R 值为+1
        if np.array_equal(agent_location, target_location):
            reward += 10.0

        # 死亡惩罚：碰撞障碍物或移出地图设置 R 值为−1
        if touch == 1:
            reward += -1.0
        #  转弯惩罚
        # if self.last_action is not None and self.last_action != action:
        #     reward -= 0.1
        # 部署惩罚：R 值设置为 R=−d/20  [-2*size/20,0]
        distance_to_target = np.abs(agent_location[0] - target_location[0]) + np.abs(
            agent_location[1] - target_location[1])
        reward += -distance_to_target/20.0

        if self.repeated_step_count > 0:
            reward += -self.repeated_step_count
        self.last_action = action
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
        reward = self.get_reward(self._agent_location, self._target_location, touch,action)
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