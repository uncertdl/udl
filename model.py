import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(
        self,
        num_filters: int = 32,
        kernel_size: int = 4,
        dense_layer: int = 128,
        img_rows: int = 28,
        img_cols: int = 28,
    ):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, num_filters, kernel_size, 1)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        
        flattened_size = num_filters * ((img_rows - 2 * kernel_size + 2) // 2) * ((img_cols - 2 * kernel_size + 2) // 2)
        
        self.fc1 = nn.Linear(flattened_size, dense_layer)
        self.fc2 = nn.Linear(dense_layer, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        out = self.fc2(x)
        return out


class HierarchicalCNN(nn.Module):
    def __init__(
        self,
        num_filters: int = 32,
        kernel_size: int = 4,
        dense_layer: int = 128,
        img_rows: int = 28,
        img_cols: int = 28,
    ):
        super(HierarchicalCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, num_filters, kernel_size, 1)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size, 1)
        
        flattened_size = num_filters * ((img_rows - 2 * kernel_size + 2) // 2) * ((img_cols - 2 * kernel_size + 2) // 2)
        
        self.fc1 = nn.Linear(flattened_size, dense_layer)
        self.fc2 = nn.Linear(dense_layer, 10)
        
        for param in self.conv1.parameters():
            param.requires_grad = False
        for param in self.conv2.parameters():
            param.requires_grad = False
        for param in self.fc1.parameters():
            param.requires_grad = False
        
        self.posterior_mu = None
        self.posterior_sigma = None
        self.inference_method = None
        self.sigma_sq = 1.0
        self.s_sq = 1.0
        
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            x = self.conv1(x)
            x = F.relu(x)
            x = self.conv2(x)
            x = F.relu(x)
            x = F.max_pool2d(x, 2)
            x = torch.flatten(x, 1)
            x = self.fc1(x)
            x = F.relu(x)
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        
        if self.posterior_mu is None:
            return self.fc2(features)
        
        pred_mean = features @ self.posterior_mu
        
        return pred_mean