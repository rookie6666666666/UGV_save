import torch
import torch.nn as nn
hidden_dim=128
# hidden_dim=64
class DuelingDQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DuelingDQN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_dim)
        self.fc2_adv = nn.Linear(hidden_dim, hidden_dim)
        self.fc2_val = nn.Linear(hidden_dim, hidden_dim)
        self.fc3_adv = nn.Linear(hidden_dim, output_size)
        self.fc3_val = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        adv = torch.relu(self.fc2_adv(x))
        val = torch.relu(self.fc2_val(x))
        adv = self.fc3_adv(adv)
        val = self.fc3_val(val).expand(x.size(0), self.fc3_adv.out_features)
        x = val + adv - adv.mean(1).unsqueeze(1).expand(x.size(0), self.fc3_adv.out_features)
        return x