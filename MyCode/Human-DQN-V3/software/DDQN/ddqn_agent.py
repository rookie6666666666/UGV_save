import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import namedtuple, deque
from DDQN.ddqn_network import DQN

Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class DDQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, epsilon=1.0, epsilon_decay=0.999, min_epsilon=0.01,
                 target_update_freq=1000):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.steps_since_target_update = 0

        # Initialize two DQNs
        self.dqn = DQN(state_dim, action_dim)
        self.target_dqn = DQN(state_dim, action_dim)
        self.target_dqn.load_state_dict(self.dqn.state_dict())  # Initialize target network with DQN

        self.optimizer = optim.Adam(self.dqn.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.losses=[]

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_dim)
        else:
            state = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.dqn(state)
            return q_values.argmax().item()

    def train(self, replay_buffer, batch_size):
        if len(replay_buffer) < batch_size:
            return

        # Sample a minibatch from the replay buffer
        state_batch, action_batch, next_state_batch, reward_batch, done_batch = replay_buffer.sample(batch_size)

        # Convert each batch to numpy arrays
        state_batch = np.array(state_batch)
        action_batch = np.array(action_batch)
        next_state_batch = np.array(next_state_batch)
        reward_batch = np.array(reward_batch)
        done_batch = np.array(done_batch)

        # Convert numpy arrays to torch Tensors in one go
        state_batch = torch.FloatTensor(state_batch)
        action_batch = torch.LongTensor(action_batch)
        next_state_batch = torch.FloatTensor(next_state_batch)
        reward_batch = torch.FloatTensor(reward_batch)
        done_batch = torch.FloatTensor(done_batch)

        # Compute Q-values
        q_values = self.dqn(state_batch)
        next_q_values = self.target_dqn(next_state_batch)
        next_q_state_values = reward_batch + (1 - done_batch) * self.gamma * next_q_values.max(1)[0]

        # Get Q-value of the action taken
        q_value = q_values.gather(1, action_batch.unsqueeze(1)).squeeze(1)

        # Compute loss
        loss = self.criterion(q_value, next_q_state_values.detach())

        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.losses.append(loss.item())

        # Update target network periodically
        self.steps_since_target_update += 1
        if self.steps_since_target_update >= self.target_update_freq:
            self.update_target_network()
            self.steps_since_target_update = 0

        # Decay epsilon
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay

    def update_target_network(self):
        self.target_dqn.load_state_dict(self.dqn.state_dict())

