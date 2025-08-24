import os
import time
from typing import Dict, List, Tuple
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from replay_buffer import ReplayBuffer
from network import Network
from tqdm import tqdm



LR = 5e-4
class DQNAgent:
    """DQN Agent interacting with environment."""

    def __init__(
            self,
            env: gym.Env,
            memory_size: int,
            batch_size: int,
            target_update: int,
            epsilon_decay: float,
            seed: int,
            max_epsilon: float = 1.0,
            min_epsilon: float = 0.1,
            gamma: float = 0.99,
    ):
        self.name = "DQN"
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        self.timestamp = None
        self.env = env
        self.memory = ReplayBuffer(obs_dim, memory_size, batch_size)
        self.batch_size = batch_size
        self.epsilon = max_epsilon
        self.epsilon_decay = epsilon_decay
        self.seed = seed
        self.max_epsilon = max_epsilon
        self.min_epsilon = min_epsilon
        self.target_update = target_update
        self.gamma = gamma

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(self.device)

        self.dqn = Network(obs_dim, action_dim).to(self.device)
        self.dqn_target = Network(obs_dim, action_dim).to(self.device)
        self.dqn_target.load_state_dict(self.dqn.state_dict())
        self.dqn_target.eval()

        self.optimizer = optim.Adam(self.dqn.parameters(),lr=LR)

        self.transition = list()

        self.is_test = False

        # Metrics storage
        self.steps_per_episode = []
        self.rewards_per_episode = []
        self.losses_per_episode = []

    def select_action(self, state: np.ndarray) -> np.ndarray:
        if self.epsilon > np.random.random():
            selected_action = self.env.action_space.sample()
        else:
            selected_action = self.dqn(
                torch.FloatTensor(state).to(self.device)
            ).argmax()
            selected_action = selected_action.detach().cpu().numpy()

        if not self.is_test:
            self.transition = [state, selected_action]

        return selected_action

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.float64, bool]:
        next_state, reward, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated

        if not self.is_test:
            self.transition += [reward, next_state, done]
            self.memory.store(*self.transition)

        return next_state, reward, done

    def update_model(self) -> torch.Tensor:
        samples = self.memory.sample_batch()
        loss = self._compute_dqn_loss(samples)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def train(self, num_frames: int, max_episodes: int, plotting_interval: int = 200, save_path: str = "./dqn_model.pth"):
        self.is_test = False
        env = self.env.env_name
        print(env)

        state, _ = self.env.reset(seed=self.seed)
        update_cnt = 0
        epsilons = []
        losses = []
        scores = []
        score = 0
        steps = 0
        episode = 0

        with tqdm(total=max_episodes, desc="Training Progress") as pbar:  # 使用 tqdm 创建进度条
            for frame_idx in range(1, num_frames + 1):
                action = self.select_action(state)
                next_state, reward, done = self.step(action)

                state = next_state
                score += reward
                steps += 1
                if done:
                    episode += 1
                    state, _ = self.env.reset(seed=self.seed)
                    scores.append(score)
                    self.steps_per_episode.append(steps)
                    self.rewards_per_episode.append(score)
                    steps = 0
                    score = 0

                    # Check if max episodes reached
                    if episode >= max_episodes:
                        print(f"Reached maximum episodes: {max_episodes}")
                        break
                    # Update tqdm progress bar
                    pbar.update(1)

                if len(self.memory) >= self.batch_size:
                    loss = self.update_model()
                    losses.append(loss)
                    self.losses_per_episode.append(loss)
                    update_cnt += 1

                    self.epsilon = max(
                        self.min_epsilon, self.epsilon - (
                                self.max_epsilon - self.min_epsilon
                        ) * self.epsilon_decay
                    )
                    epsilons.append(self.epsilon)

                    if update_cnt % self.target_update == 0:
                        self._target_hard_update()



        self.env.close()
        # Plot final results
        self._plot_final_results()

    def test(self, video_folder: str) -> None:
        self.is_test = True
        naive_env = self.env
        self.env = gym.wrappers.RecordVideo(self.env, video_folder=video_folder)

        state, _ = self.env.reset(seed=self.seed)
        done = False
        score = 0

        while not done:
            action = self.select_action(state)
            next_state, reward, done = self.step(action)

            state = next_state
            score += reward

        print("score: ", score)
        self.env.close()
        self.env = naive_env

    def _compute_dqn_loss(self, samples: Dict[str, np.ndarray]) -> torch.Tensor:
        device = self.device
        state = torch.FloatTensor(samples["obs"]).to(device)
        next_state = torch.FloatTensor(samples["next_obs"]).to(device)
        action = torch.LongTensor(samples["acts"].reshape(-1, 1)).to(device)
        reward = torch.FloatTensor(samples["rews"].reshape(-1, 1)).to(device)
        done = torch.FloatTensor(samples["done"].reshape(-1, 1)).to(device)

        curr_q_value = self.dqn(state).gather(1, action)
        next_q_value = self.dqn_target(
            next_state
        ).max(dim=1, keepdim=True)[0].detach()
        mask = 1 - done
        target = (reward + self.gamma * next_q_value * mask).to(self.device)

        loss = F.smooth_l1_loss(curr_q_value, target)

        return loss

    def _target_hard_update(self):
        self.dqn_target.load_state_dict(self.dqn.state_dict())

    def save_model(self, save_path: str):
        torch.save(self.dqn.state_dict(), save_path)

    def _plot(self, frame_idx: int, scores: List[float], losses: List[float], epsilons: List[float]):
        plt.figure(figsize=(20, 5))
        plt.subplot(131)
        plt.title('frame %s. score: %s' % (frame_idx, np.mean(scores[-10:])))
        plt.plot(scores)
        plt.subplot(132)
        plt.title('loss')
        plt.plot(losses)
        plt.subplot(133)
        plt.title('epsilons')
        plt.plot(epsilons)
        plt.show()

    def _moving_average(self, data: List[float], window_size: int) -> List[float]:
        """Compute the moving average of a list."""
        return np.convolve(data, np.ones(window_size) / window_size, mode='valid')

    def _plot_final_results(self):
        window_size = 30
        smoothed_steps = self._moving_average(self.steps_per_episode, window_size)
        smoothed_rewards = self._moving_average(self.rewards_per_episode, window_size)
        smoothed_losses = self._moving_average(self.losses_per_episode, window_size)

        plt.figure(figsize=(15, 5))
        plt.subplot(131)
        plt.title('Steps per Episode')
        plt.plot(smoothed_steps)
        plt.subplot(132)
        plt.title('Rewards per Episode')
        plt.plot(smoothed_rewards)
        plt.subplot(133)
        plt.title('Loss per Episode')
        plt.plot(smoothed_losses)
        plt.show()

        env = self.env.env_name
        print(env)
        method = self.name

        result_dir = f'{env}_result'
        model_dir = f'{env}_model'
        trajectory_dir = f'{env}_trajectory'
        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(trajectory_dir, exist_ok=True)
        self.timestamp = time.strftime('%m%d%H%M%S')
        reward_file_name = f'{env}_{method}_{self.timestamp}_reward.npy'
        step_file_name = f'{env}_{method}_{self.timestamp}_step.npy'
        loss_file_name = f'{env}_{method}_{self.timestamp}_loss.npy'
        model_file_name = f'{env}_{method}_{self.timestamp}.pth'
        trajectory_file_name = f'{env}_{method}_{self.timestamp}.txt'
        reward_file_path= os.path.join(result_dir, reward_file_name)
        step_file_path = os.path.join(result_dir, step_file_name)
        loss_file_path = os.path.join(result_dir, loss_file_name)
        model_file_path = os.path.join(model_dir, model_file_name)
        trajectory_file_path = os.path.join(trajectory_dir, trajectory_file_name)

        # Save the plot data
        np.save(reward_file_path, self.steps_per_episode)
        np.save(step_file_path, self.rewards_per_episode)
        np.save(loss_file_path, self.losses_per_episode)
        torch.save(self.dqn.state_dict(), model_file_path)

        # 画出轨迹
        state_size = 2
        action_size = 5
        qnetwork = Network(state_size, action_size)
        qnetwork.load_state_dict(torch.load(model_file_path))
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

        with open(trajectory_file_path, 'w') as file:
            for coord in trajectory:
                file.write(f"{coord[0]}, {coord[1]}\n")
        print("轨迹保存成功")
