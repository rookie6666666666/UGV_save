import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class PPO:
    def __init__(self, policy_network, value_network, policy_lr=1e-3, value_lr=1e-3, gamma=0.99, clip_epsilon=0.2):
        self.policy_network = policy_network
        self.value_network = value_network
        self.policy_optimizer = optim.Adam(policy_network.parameters(), lr=policy_lr)
        self.value_optimizer = optim.Adam(value_network.parameters(), lr=value_lr)
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.policy_losses = []
        self.value_losses = []

    def compute_advantages(self, rewards, values, next_values, dones):
        advantages = []
        gae = 0
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + self.gamma * next_values[i] * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * 0.95 * (1 - dones[i]) * gae
            advantages.insert(0, gae)
        return torch.tensor(advantages, dtype=torch.float32).view(-1, 1)

    def update(self, states, actions, log_probs, rewards, next_states, dones):
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64).reshape(-1, 1)
        log_probs = np.array(log_probs, dtype=np.float32).reshape(-1, 1)
        rewards = np.array(rewards, dtype=np.float32).reshape(-1, 1)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32).reshape(-1, 1)

        states = torch.tensor(states)
        actions = torch.tensor(actions)
        log_probs = torch.tensor(log_probs)
        rewards = torch.tensor(rewards)
        next_states = torch.tensor(next_states)
        dones = torch.tensor(dones)

        values = self.value_network(states)
        next_values = self.value_network(next_states)
        advantages = self.compute_advantages(rewards, values.detach(), next_values.detach(), dones)
        returns = values + advantages

        new_log_probs = torch.log(self.policy_network(states).gather(1, actions))

        policy_ratio = torch.exp(new_log_probs - log_probs)
        clipped_ratio = torch.clamp(policy_ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
        policy_loss = -torch.min(policy_ratio * advantages, clipped_ratio * advantages).mean()

        value_loss = nn.MSELoss()(values, returns.detach())

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()

        self.policy_losses.append(policy_loss.item())
        self.value_losses.append(value_loss.item())