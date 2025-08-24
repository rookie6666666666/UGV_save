import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import numpy as np
import gym
from sac_network import QNetwork,PolicyNetwork
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def size(self):
        return len(self.buffer)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SACAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, tau=5e-3, alpha=0.3, buffer_size=500000, batch_size=256):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size

        self.q1 = QNetwork(state_dim, action_dim).to(device)
        self.q2 = QNetwork(state_dim, action_dim).to(device)
        self.q1_target = QNetwork(state_dim, action_dim).to(device)
        self.q2_target = QNetwork(state_dim, action_dim).to(device)
        self.policy = PolicyNetwork(state_dim, action_dim).to(device)

        self.q1_optimizer = optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_optimizer = optim.Adam(self.q2.parameters(), lr=lr)
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        self.replay_buffer = ReplayBuffer(buffer_size)

        self._update_target(self.q1, self.q1_target, tau=1.0)
        self._update_target(self.q2, self.q2_target, tau=1.0)
        self.losses = []

    def _update_target(self, network, target_network, tau):
        for target_param, param in zip(target_network.parameters(), network.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        logits = self.policy(state)
        action_prob = F.softmax(logits, dim=-1)
        action = torch.multinomial(action_prob, num_samples=1)
        return action.item()

    def update(self):
        if self.replay_buffer.size() < self.batch_size:
            return

        states, actions, rewards, next_states, dones = zip(*self.replay_buffer.sample(self.batch_size))
        states = torch.tensor(np.array(states), dtype=torch.float32).to(device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

        with torch.no_grad():
            next_logits = self.policy(next_states)
            next_action_prob = F.softmax(next_logits, dim=-1)
            next_action_log_prob = F.log_softmax(next_logits, dim=-1)

            q1_next = self.q1_target(next_states)
            q2_next = self.q2_target(next_states)
            q_next = next_action_prob * (torch.min(q1_next, q2_next) - self.alpha * next_action_log_prob)
            q_next = q_next.sum(dim=-1, keepdim=True)
            q_target = rewards + (1 - dones) * self.gamma * q_next

        q1 = self.q1(states).gather(1, actions)
        q2 = self.q2(states).gather(1, actions)

        q1_loss = F.mse_loss(q1, q_target)
        q2_loss = F.mse_loss(q2, q_target)

        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()

        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()

        logits = self.policy(states)
        action_prob = F.softmax(logits, dim=-1)
        action_log_prob = F.log_softmax(logits, dim=-1)
        q1 = self.q1(states)
        q2 = self.q2(states)
        q = torch.min(q1, q2)

        policy_loss = (action_prob * (self.alpha * action_log_prob - q)).sum(dim=-1).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        self._update_target(self.q1, self.q1_target, self.tau)
        self._update_target(self.q2, self.q2_target, self.tau)
        self.losses.append(policy_loss.item())

    def add_experience(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)


