import gym
from gym import spaces
import pygame
import numpy as np

class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode="human", width=40, height=20, obstacles=[],start=[],end=[],end_reward=None,punish_obstactles=None):
        self.obstacle_touch_count = 0
        self.width = width  # The width of the grid
        self.height = height  # The height of the grid
        self.repeated_steps = []
        self.repeated_step_count = 0
        self.window_size = 850  # The size of the PyGame window
        self.obstacles_nums = width * height * 0.2  # The number of obstacles
        self.observation_space = spaces.Box(low=np.array([0, 0]), high=np.array([width - 1, height - 1]), dtype=int)
        self._obstacles_location = obstacles
        self.start = start
        self.end = end
        self.last_action = None  # Store the last action
        self.end_reward=end_reward
        self.punish_obstactles = punish_obstactles

        # We have 5 actions, corresponding to "right", "up", "left", "down", "stay"
        self.action_space = spaces.Discrete(5)
        self.step_num = 0
        self._action_to_direction = {
            0: np.array([1, 0]),   # Right
            1: np.array([0, 1]),   # Down
            2: np.array([-1, 0]),  # Left
            3: np.array([0, -1]),  # Up
            4: np.array([0, 0]),   # Stay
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
        grid = np.zeros((self.height, self.width), dtype=int)
        grid[self._agent_location[1], self._agent_location[0]] = 2
        grid[self._target_location[1], self._target_location[0]] = 3
        for obstacle_location in self._obstacles_location:
            grid[obstacle_location[1], obstacle_location[0]] = 1

        return {"grid": grid, "obstacle_touch_count": self.obstacle_touch_count}

    def reset(self, seed=None, options=None):
        self.obstacle_touch_count = 0

        def reset(self, seed):
            super().reset()

        self.step_num = 0

        self._agent_location = self.start
        self._target_location = self.end

        observation = self._get_obs()
        state = np.array(observation)  # Convert the list to a NumPy array
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return state, info

    def get_reward(self, agent_location, target_location, touch, action):
        reward = 0

        # Terminal reward: agent reaches target
        if np.array_equal(agent_location, target_location):
            reward += int(self.end_reward)

        # Penalty for touching obstacles or moving out of the map
        if touch == 1:
            reward += int(self.punish_obstactles)

        # Penalty based on distance to target
        distance_to_target = np.abs(agent_location[0] - target_location[0]) + np.abs(agent_location[1] - target_location[1])
        reward += -distance_to_target / 20.0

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
                or next_agent_location[0] >= self.width
                or next_agent_location[1] < 0
                or next_agent_location[1] >= self.height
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
        global window_width, window_height
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()

            # Calculate the aspect ratio and adjust window size accordingly
            aspect_ratio = self.width / self.height
            if aspect_ratio > 1:
                window_width = self.window_size
                window_height = int(self.window_size / aspect_ratio)
            else:
                window_height = self.window_size
                window_width = int(self.window_size * aspect_ratio)

            self.window = pygame.display.set_mode((window_width, window_height))

        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((window_width, window_height))
        canvas.fill((255, 255, 255))

        # Calculate the size of each grid square in pixels
        pix_square_size = min(window_width / self.width, window_height / self.height)

        # Draw the target
        pygame.draw.rect(
            canvas,
            (255, 0, 0),
            pygame.Rect(
                pix_square_size * self._target_location[0],
                pix_square_size * self._target_location[1],
                pix_square_size,
                pix_square_size,
            ),
        )
        # Draw the agent
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            (
                (self._agent_location[0] + 0.5) * pix_square_size,
                (self._agent_location[1] + 0.5) * pix_square_size,
            ),
            pix_square_size / 3,
        )

        # Draw obstacles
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

        # Add gridlines
        for x in range(self.width + 1):
            pygame.draw.line(
                canvas,
                0,
                (pix_square_size * x, 0),
                (pix_square_size * x, window_height),
                width=1,
            )
        for y in range(self.height + 1):
            pygame.draw.line(
                canvas,
                0,
                (0, pix_square_size * y),
                (window_width, pix_square_size * y),
                width=1,
            )

        if self.render_mode == "human":
            # Copy drawings from canvas to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # Ensure human-rendering occurs at the predefined framerate.
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
