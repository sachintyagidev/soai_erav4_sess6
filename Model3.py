import torch.nn as nn
import torch.nn.functional as F

class SimpleMNIST(nn.Module):
    def __init__(self):
        super().__init__()

        # Block 1
        self.conv1a = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.bn1a   = nn.BatchNorm2d(8)
        self.conv1b = nn.Conv2d(8, 8, 3, padding=1, bias=False)
        self.bn1b   = nn.BatchNorm2d(8)

        # Block 2
        self.conv2a = nn.Conv2d(8, 12, 3, padding=1, bias=False)
        self.bn2a   = nn.BatchNorm2d(12)
        self.conv2b = nn.Conv2d(12, 12, 3, padding=1, bias=False)
        self.bn2b   = nn.BatchNorm2d(12)

        # Block 3
        self.conv3a = nn.Conv2d(12, 16, 3, padding=1, bias=False)
        self.bn3a   = nn.BatchNorm2d(16)
        self.conv3b = nn.Conv2d(16, 16, 3, padding=1, bias=False)
        self.bn3b   = nn.BatchNorm2d(16)

        # Classifier
        self.dropout = nn.Dropout(0.05)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1a(self.conv1a(x)))
        x = F.relu(self.bn1b(self.conv1b(x)))
        x = F.max_pool2d(x, 2)   # ↓ 28→14

        # Block 2
        x = F.relu(self.bn2a(self.conv2a(x)))
        x = F.relu(self.bn2b(self.conv2b(x)))
        x = F.max_pool2d(x, 2)   # ↓ 14→7

        # Block 3
        x = F.relu(self.bn3a(self.conv3a(x)))
        x = F.relu(self.bn3b(self.conv3b(x)))
        x = F.max_pool2d(x, 2)   # ↓ 7→3

        # Global Average Pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)

        # Dropout + Classifier
        x = self.dropout(x)
        return self.fc(x)