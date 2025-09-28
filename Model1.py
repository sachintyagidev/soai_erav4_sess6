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

        self.conv3 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(32)

        self.conv4 = nn.Conv2d(32, 32, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(32)

        self.conv5 = nn.Conv2d(32, 64, kernel_size=1)
        self.bn5 = nn.BatchNorm2d(64)

        self.fc = nn.Linear(64 * 7 * 7, 10)

    def forward(self, x):
        x = self.bn1(F.relu(self.conv1(x)))
        x = self.bn2(F.relu(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = self.bn3(F.relu(self.conv3(x)))
        x = self.bn4(F.relu(self.conv4(x)))
        x = F.max_pool2d(x, 2)

        x = self.bn5(F.relu(self.conv5(x)))

        x = F.relu(x)

        # Flatten: [B, C, H, W] -> [B, C*H*W]
        x = torch.flatten(x, 1)

        # Classifier
        x = self.fc(x)
        return x