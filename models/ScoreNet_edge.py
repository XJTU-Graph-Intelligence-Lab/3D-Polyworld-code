import torch.nn as nn
import torch
import torch.nn.functional as F
class ScoreNet_edge(nn.Module):

    def __init__(self, in_channels):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(
            in_channels, 256, kernel_size=1, stride=1, padding=0, bias=True
        )
        self.bn1 = nn.BatchNorm2d(256)
        self.conv2 = nn.Conv2d(256, 128, kernel_size=1, stride=1, padding=0, bias=True)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 64, kernel_size=1, stride=1, padding=0, bias=True)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x,edge_feat):
        # B*F*N 
        n_points = x.shape[-1] 

        x = x.unsqueeze(-1) # B*F*N*1
        x = x.repeat(1, 1, 1, n_points) # B*F*N*N
        t = torch.transpose(x, 2, 3) # B*F*N*N
        x = torch.cat((x,edge_feat, t), dim=1) # B*3F*N*N

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)

        x = self.conv4(x)
        return x[:, 0]