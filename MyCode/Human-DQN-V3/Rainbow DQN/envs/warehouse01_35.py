import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np

class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 100}

    def __init__(self, render_mode="human", size=35, max_episode_steps=10000):
        self.env_name="warehouse01_35"
        self.obstacle_touch_count = 0
        self.size = size  # The size of the square grid
        self.repeated_steps = []
        self.repeated_step_count = 0
        self.window_size = 850  # The size of the PyGame window
        self.obstacles_nums = size * size * 0.2  # The nums of the obstacles
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)
        self.distance_to_target_last = 2*size
        self._obstacles_location = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0), (17, 0), (18, 0), (19, 0), (20, 0), (21, 0), (24, 0), (25, 0), (26, 0), (27, 0), (28, 0), (29, 0), (30, 0), (31, 0), (32, 0), (33, 0), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1), (11, 1), (12, 1), (13, 1), (14, 1), (15, 1), (16, 1), (17, 1), (18, 1), (19, 1), (20, 1), (21, 1), (24, 1), (25, 1), (26, 1), (27, 1), (28, 1), (29, 1), (30, 1), (31, 1), (32, 1), (33, 1), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2), (9, 2), (10, 2), (11, 2), (12, 2), (13, 2), (14, 2), (15, 2), (16, 2), (17, 2), (18, 2), (19, 2), (20, 2), (21, 2), (24, 2), (25, 2), (26, 2), (27, 2), (28, 2), (29, 2), (30, 2), (31, 2), (32, 2), (33, 2), (1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (7, 4), (8, 4), (10, 4), (11, 4), (13, 4), (14, 4), (16, 4), (17, 4), (18, 4), (19, 4), (20, 4), (21, 4), (24, 4), (25, 4), (26, 4), (27, 4), (28, 4), (29, 4), (30, 4), (31, 4), (32, 4), (33, 4), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5), (7, 5), (8, 5), (10, 5), (11, 5), (13, 5), (14, 5), (16, 5), (17, 5), (18, 5), (19, 5), (20, 5), (21, 5), (24, 5), (25, 5), (26, 5), (27, 5), (28, 5), (29, 5), (30, 5), (31, 5), (32, 5), (33, 5), (1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (7, 6), (8, 6), (10, 6), (11, 6), (13, 6), (14, 6), (16, 6), (17, 6), (18, 6), (19, 6), (20, 6), (21, 6), (24, 6), (25, 6), (26, 6), (27, 6), (28, 6), (29, 6), (30, 6), (31, 6), (32, 6), (33, 6), (1, 7), (2, 7), (3, 7), (4, 7), (5, 7), (7, 7), (8, 7), (10, 7), (11, 7), (13, 7), (14, 7), (16, 7), (17, 7), (18, 7), (19, 7), (20, 7), (21, 7), (24, 7), (25, 7), (26, 7), (27, 7), (28, 7), (29, 7), (30, 7), (31, 7), (32, 7), (33, 7), (7, 8), (8, 8), (10, 8), (11, 8), (13, 8), (14, 8), (16, 8), (17, 8), (18, 8), (19, 8), (20, 8), (21, 8), (24, 8), (25, 8), (26, 8), (27, 8), (28, 8), (29, 8), (30, 8), (31, 8), (32, 8), (33, 8), (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (7, 9), (8, 9), (10, 9), (11, 9), (13, 9), (14, 9), (16, 9), (17, 9), (18, 9), (19, 9), (20, 9), (21, 9), (1, 10), (2, 10), (3, 10), (4, 10), (5, 10), (7, 10), (8, 10), (10, 10), (11, 10), (13, 10), (14, 10), (16, 10), (17, 10), (18, 10), (19, 10), (20, 10), (21, 10), (25, 10), (26, 10), (28, 10), (29, 10), (30, 10), (32, 10), (33, 10), (1, 11), (2, 11), (3, 11), (4, 11), (5, 11), (7, 11), (8, 11), (10, 11), (11, 11), (13, 11), (14, 11), (16, 11), (17, 11), (18, 11), (19, 11), (20, 11), (21, 11), (25, 11), (26, 11), (28, 11), (29, 11), (30, 11), (32, 11), (33, 11), (1, 12), (2, 12), (3, 12), (4, 12), (5, 12), (7, 12), (8, 12), (10, 12), (11, 12), (13, 12), (14, 12), (16, 12), (17, 12), (18, 12), (19, 12), (20, 12), (21, 12), (25, 12), (26, 12), (32, 12), (33, 12), (1, 13), (2, 13), (3, 13), (4, 13), (5, 13), (7, 13), (8, 13), (10, 13), (11, 13), (13, 13), (14, 13), (16, 13), (17, 13), (18, 13), (19, 13), (20, 13), (21, 13), (25, 13), (26, 13), (32, 13), (33, 13), (1, 14), (2, 14), (3, 14), (4, 14), (5, 14), (7, 14), (8, 14), (10, 14), (11, 14), (13, 14), (14, 14), (16, 14), (17, 14), (18, 14), (19, 14), (20, 14), (21, 14), (25, 14), (26, 14), (28, 14), (29, 14), (30, 14), (32, 14), (33, 14), (1, 15), (2, 15), (3, 15), (4, 15), (5, 15), (7, 15), (8, 15), (10, 15), (11, 15), (13, 15), (14, 15), (28, 15), (29, 15), (30, 15), (32, 15), (33, 15), (1, 16), (2, 16), (3, 16), (4, 16), (5, 16), (16, 16), (17, 16), (18, 16), (19, 16), (20, 16), (21, 16), (25, 16), (26, 16), (32, 16), (33, 16), (1, 17), (2, 17), (3, 17), (4, 17), (5, 17), (7, 17), (8, 17), (9, 17), (10, 17), (11, 17), (12, 17), (13, 17), (14, 17), (16, 17), (17, 17), (18, 17), (19, 17), (20, 17), (21, 17), (25, 17), (26, 17), (32, 17), (33, 17), (1, 18), (2, 18), (3, 18), (4, 18), (5, 18), (7, 18), (8, 18), (9, 18), (10, 18), (11, 18), (12, 18), (13, 18), (14, 18), (16, 18), (17, 18), (18, 18), (19, 18), (20, 18), (21, 18), (25, 18), (26, 18), (28, 18), (29, 18), (30, 18), (32, 18), (33, 18), (1, 19), (2, 19), (3, 19), (4, 19), (5, 19), (16, 19), (17, 19), (18, 19), (19, 19), (20, 19), (21, 19), (25, 19), (26, 19), (28, 19), (29, 19), (30, 19), (32, 19), (33, 19), (1, 20), (2, 20), (3, 20), (4, 20), (5, 20), (7, 20), (8, 20), (9, 20), (10, 20), (11, 20), (12, 20), (13, 20), (14, 20), (16, 20), (17, 20), (18, 20), (19, 20), (20, 20), (21, 20), (25, 20), (26, 20), (32, 20), (33, 20), (1, 21), (2, 21), (3, 21), (4, 21), (5, 21), (7, 21), (8, 21), (9, 21), (10, 21), (11, 21), (12, 21), (13, 21), (14, 21), (16, 21), (17, 21), (18, 21), (19, 21), (20, 21), (21, 21), (25, 21), (26, 21), (32, 21), (33, 21), (1, 22), (2, 22), (3, 22), (4, 22), (5, 22), (16, 22), (17, 22), (18, 22), (19, 22), (20, 22), (21, 22), (25, 22), (26, 22), (28, 22), (29, 22), (30, 22), (32, 22), (33, 22), (1, 23), (2, 23), (3, 23), (4, 23), (5, 23), (7, 23), (8, 23), (9, 23), (10, 23), (11, 23), (12, 23), (13, 23), (14, 23), (25, 23), (26, 23), (28, 23), (29, 23), (30, 23), (32, 23), (33, 23), (7, 24), (8, 24), (9, 24), (10, 24), (11, 24), (12, 24), (13, 24), (14, 24), (16, 24), (17, 24), (18, 24), (19, 24), (20, 24), (21, 24), (25, 24), (26, 24), (32, 24), (33, 24), (16, 25), (17, 25), (18, 25), (19, 25), (20, 25), (21, 25), (25, 25), (26, 25), (32, 25), (33, 25), (1, 26), (2, 26), (3, 26), (4, 26), (5, 26), (7, 26), (8, 26), (9, 26), (10, 26), (11, 26), (12, 26), (13, 26), (14, 26), (16, 26), (17, 26), (18, 26), (19, 26), (20, 26), (21, 26), (25, 26), (26, 26), (28, 26), (29, 26), (30, 26), (32, 26), (33, 26), (1, 27), (2, 27), (3, 27), (4, 27), (5, 27), (7, 27), (8, 27), (9, 27), (10, 27), (11, 27), (12, 27), (13, 27), (14, 27), (16, 27), (17, 27), (18, 27), (19, 27), (20, 27), (21, 27), (25, 27), (26, 27), (28, 27), (29, 27), (30, 27), (32, 27), (33, 27), (1, 28), (2, 28), (3, 28), (4, 28), (5, 28), (16, 28), (17, 28), (18, 28), (19, 28), (20, 28), (21, 28), (1, 29), (2, 29), (3, 29), (4, 29), (5, 29), (1, 30), (2, 30), (3, 30), (4, 30), (5, 30), (7, 30), (8, 30), (9, 30), (10, 30), (11, 30), (12, 30), (1, 31), (2, 31), (3, 31), (4, 31), (5, 31), (7, 31), (8, 31), (9, 31), (10, 31), (11, 31), (12, 31), (20, 31), (21, 31), (22, 31), (23, 31), (24, 31), (25, 31), (26, 31), (27, 31), (28, 31), (29, 31), (30, 31), (31, 31), (32, 31), (33, 31), (1, 32), (2, 32), (3, 32), (4, 32), (5, 32), (7, 32), (8, 32), (9, 32), (10, 32), (11, 32), (12, 32), (13, 32), (14, 32), (15, 32), (16, 32), (17, 32), (20, 32), (21, 32), (22, 32), (23, 32), (24, 32), (25, 32), (26, 32), (27, 32), (28, 32), (29, 32), (30, 32), (31, 32), (32, 32), (33, 32), (1, 33), (2, 33), (3, 33), (4, 33), (5, 33), (7, 33), (8, 33), (9, 33), (10, 33), (11, 33), (12, 33), (13, 33), (14, 33), (15, 33), (16, 33), (17, 33), (20, 33), (21, 33), (22, 33), (23, 33), (24, 33), (25, 33), (26, 33), (27, 33), (28, 33), (29, 33), (30, 33), (31, 33), (32, 33), (33, 33), (1, 34), (2, 34), (3, 34), (4, 34), (5, 34), (7, 34), (8, 34), (9, 34), (10, 34), (11, 34), (12, 34), (13, 34), (14, 34), (15, 34), (16, 34), (17, 34), (20, 34), (21, 34), (22, 34), (23, 34), (24, 34), (25, 34), (26, 34), (27, 34), (28, 34), (29, 34), (30, 34), (31, 34), (32, 34), (33, 34)]

        self.last_action = None  # Add an attribute to store the last action
        # We have 5 actions, corresponding to "right", "up", "left", "down", "stay"
        self.action_space = spaces.Discrete(5)
        self.step_num = 0
        self.max_steps = max_episode_steps  # Set the maximum number of steps per episode
        self._action_to_direction = {
            0: np.array([1, 0]),  # right
            1: np.array([0, 1]),  # down
            2: np.array([-1, 0]),  # left
            3: np.array([0, -1]),  # up
            4: np.array([0, 0]),  # stay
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

        # Ultimate reward: AGV reaches the target point, set R value to +1
        if np.array_equal(agent_location, target_location):
            reward += 10.0

        # Death penalty: collision with obstacles or out of map, set R value to −1
        if touch == 1:
            reward += -1.0
        # Turn penalty
        # if self.last_action is not None and self.last_action != action:
        #     reward -= 0.1
        # Deployment penalty: set R value to R=−d/20  [-2*size/20,0]
        distance_to_target = np.abs(agent_location[0] - target_location[0]) + np.abs(
            agent_location[1] - target_location[1])
        reward += -distance_to_target / 20.0

        # if self.distance_to_target_last-distance_to_target>0:
        #     reward += 1
        # self.distance_to_target_last = distance_to_target

        if self.repeated_step_count > 0:
            reward += -self.repeated_step_count
        self.last_action = action


        return reward

    def step(self, action):
        self.step_num += 1
        touch = 0

        # Ensure action is an integer
        action = int(action)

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
        reward = self.get_reward(self._agent_location, self._target_location, touch, action)
        terminated = is_next_location_target

        if self.obstacle_touch_count >= 350 or self.step_num >= self.max_steps:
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
