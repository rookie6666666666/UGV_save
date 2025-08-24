from DuelingDQN.dueling_dqn_network import DuelingDQN
import torch.optim as optim
import random
from collections import deque
import torch.nn.functional as F
import numpy as np
import torch


class DuelingDQNAgent:
    def __init__(self, state_size, action_size, reply_buffer_size):
        self.state_size = state_size
        self.action_size = action_size
        self.model = DuelingDQN(state_size, action_size)
        self.target_model = DuelingDQN(state_size, action_size)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.memory = deque(maxlen=reply_buffer_size)
        self.batch_size = 64
        self.gamma = 0.99  # Discount factor
        self.update_target_freq = 1000
        self.timestep = 0
        self.losses = []

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def choose_action(self, state, epsilon):
        if random.random() <= epsilon:
            return random.randrange(self.action_size)
        else:
            state = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.model(state)
            return q_values.argmax().item()

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_np = np.array(states)
        states = torch.FloatTensor(states_np)
        # states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.BoolTensor(dones)

        q_values = self.model(states)
        next_q_values = self.target_model(next_states).detach()

        target_values = rewards + (1 - dones.float()) * self.gamma * next_q_values.max(1)[0]

        action_mask = F.one_hot(actions, self.action_size)
        selected_q_values = torch.sum(q_values * action_mask, dim=1)

        loss = F.mse_loss(selected_q_values, target_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.losses.append(loss.item())

        self.timestep += 1
        if self.timestep % self.update_target_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())




