import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np

class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode="human", size=35, max_episode_steps=10000):
        self.env_name = "test_env"
        self.obstacle_touch_count = 0
        self.size = size  # The size of the square grid
        self.repeated_steps = []
        self.repeated_step_count = 0
        self.window_size = 850  # The size of the PyGame window
        self.obstacles_nums = size * size * 0.2  # The nums of the obstacles
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)
        self.distance_to_target_last = 2*size
        self._obstacles_location = [(1, 0), (2, 0), (3, 0)]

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
            reward += 100.0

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

        if self.obstacle_touch_count >= 500 or self.step_num >= self.max_steps:
            terminated = True
        # if self.step_num >= self.max_steps:
        #     terminated = True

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
