import torch.nn as nn
import torch.nn.functional as F

class SimpleMNIST(nn.Module):
    def __init__(self):
        super().__init__()

        # Reduced complexity compared to the previous model
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)

        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)

        self.conv3 = nn.Conv2d(16, 16, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(16)

        self.conv4 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(32)

        self.dropout = nn.Dropout(0.05) # Reduced dropout
        self.fc = nn.Linear(32, 10) # Adjusted input size

    def forward(self, x):
        x = self.bn1(F.relu(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = self.bn2(F.relu(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = self.bn3(F.relu(self.conv3(x)))
        x = self.bn4(F.relu(self.conv4(x)))

        # Global Average Pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)

        x = self.dropout(x)

        # Classifier
        x = self.fc(x)
        return x