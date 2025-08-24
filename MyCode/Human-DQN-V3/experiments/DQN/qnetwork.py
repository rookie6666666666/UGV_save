import torch
import torch.nn as nn
import torch.nn.functional as F
hidden_dim=128
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, seed):
        super(QNetwork, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values
    # def __init__(self, state_size, action_size, seed):
    #     super(QNetwork, self).__init__()
    #     self.seed = torch.manual_seed(seed)
    #     self.fc1 = nn.Linear(state_size, 64)
    #     self.fc2 = nn.Linear(64, action_size)
    #
    # def forward(self, state):
    #     x = F.relu(self.fc1(state))
    #     q_values = self.fc2(x)
    #     return q_values
