import random
from collections import namedtuple, deque
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from qnetwork import QNetwork

BUFFER_SIZE = int(5e5)
BATCH_SIZE = 64
# BATCH_SIZE_HUMAN = BATCH_SIZE // 4
BATCH_SIZE_HUMAN=14
GAMMA = 0.99
TAU = 1e-3
LR = 5e-4
UPDATE_EVERY = 4

# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

print(device)

class Agent:
    def __init__(self, state_size, action_size, seed, total_episodes):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)
        self.total_episodes = total_episodes

        self.qnetwork_local = QNetwork(state_size, action_size, seed).to(device)
        self.qnetwork_target = QNetwork(state_size, action_size, seed).to(device)
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=LR)

        self.memory = ReplayBuffer(action_size, BUFFER_SIZE, BATCH_SIZE, seed)
        self.t_step = 0
        self.losses = []
        self.current_batch_size_human = BATCH_SIZE_HUMAN
        self.BATCH_SIZE_HUMAN = BATCH_SIZE_HUMAN

    def step(self, state, action, reward, next_state, done, human, episode):
        self.memory.add(state, action, reward, next_state, done, human)
        self.t_step = (self.t_step + 1) % UPDATE_EVERY
        if self.t_step == 0:
            if len(self.memory) > BATCH_SIZE:
                experiences = self.memory.sample(self.current_batch_size_human)
                loss = self.learn(experiences, GAMMA)
                self.losses.append(loss)

        # 每个 episode 开始时更新 BATCH_SIZE_HUMAN
        if done:  # episode 完成时
            self.update_batch_size_human(episode, BATCH_SIZE_HUMAN)

    def update_batch_size_human(self, current_episode, BATCH_SIZE_HUMAN):
        # 根据当前轮数和总轮数动态调整 BATCH_SIZE_HUMAN
        if current_episode > 0 and current_episode % 500==0:
            # 计算一个逐渐减小的比例，例如：1 - (当前轮数 / 总轮数)
            # reduction_factor = 1 - (current_episode / self.total_episodes)
            # new_batch_size_human = max(int(BATCH_SIZE_HUMAN * reduction_factor), 1)
            self.current_batch_size_human = self.current_batch_size_human-1
            print(f"Updated BATCH_SIZE_HUMAN to {self.current_batch_size_human}")
            print(f"current_episode {current_episode}")

    def act(self, state, eps=0.):
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train()
        if random.random() > eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))

    def learn(self, experiences, gamma):
        states, actions, rewards, next_states, dones, _ = experiences
        q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)
        q_targets = rewards + (gamma * q_targets_next * (1 - dones))
        q_expected = self.qnetwork_local(states).gather(1, actions)
        loss = F.mse_loss(q_expected, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.soft_update(self.qnetwork_local, self.qnetwork_target, TAU)
        return loss.item()


    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

class ReplayBuffer:
    def __init__(self, action_size, buffer_size, batch_size, seed):
        self.action_size = action_size
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done", "human"])
        self.seed = random.seed(seed)

        self.human_memory = deque(maxlen=buffer_size // 50)  # 存放人类经验的队列
        self.non_human_memory = deque(maxlen=buffer_size)  # 存放非人类经验的队列

    def add(self, state, action, reward, next_state, done, human):
        e = self.experience(state, action, reward, next_state, done, human)
        self.memory.append(e)  # 添加到总经验池

        if human:
            self.human_memory.append(e)  # 添加到人类经验池
            print(len(self.human_memory))
        else:
            self.non_human_memory.append(e)  # 添加到非人类经验池

    def sample(self, current_batch_size_human):
        # 从人类经验和非人类经验中分别采样

        human_samples = random.sample(self.human_memory, k=current_batch_size_human) if len(self.human_memory) > current_batch_size_human else []
        non_human_samples = random.sample(self.non_human_memory, k=self.batch_size - len(human_samples)) if len(self.non_human_memory) > self.batch_size else []

        # 合并样本
        experiences = human_samples + non_human_samples
        random.shuffle(experiences)  # 打乱顺序，以便训练

        # 从经验中提取数据
        states = torch.from_numpy(np.vstack([e.state for e in experiences])).float().to(device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences])).long().to(device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in experiences])).float().to(device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences]).astype(np.uint8)).float().to(device)
        humans = torch.from_numpy(np.vstack([e.human for e in experiences]).astype(np.uint8)).float().to(device)

        return states, actions, rewards, next_states, dones, humans

    def __len__(self):
        return len(self.memory)


