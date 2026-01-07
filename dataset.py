import os
import numpy as np
import torchvision.transforms as transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader, random_split

def load_MNIST(train_size=10000, val_size=100):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    download = not os.path.exists("MNIST/")
    mnist_train = MNIST(".", train=True, download=download, transform=transform)
    mnist_test = MNIST(".", train=False, download=download, transform=transform)
    
    pool_size = 60000 - train_size - val_size
    train_set, val_set, pool_set = random_split(
        mnist_train, [train_size, val_size, pool_size]
    )
    
    train_loader = DataLoader(dataset=train_set, batch_size=train_size, shuffle=True)
    val_loader = DataLoader(dataset=val_set, batch_size=val_size, shuffle=True)
    pool_loader = DataLoader(dataset=pool_set, batch_size=pool_size, shuffle=True)
    test_loader = DataLoader(dataset=mnist_test, batch_size=10000, shuffle=True)
    
    X_train_All, y_train_All = next(iter(train_loader))
    X_val, y_val = next(iter(val_loader))
    X_pool, y_pool = next(iter(pool_loader))
    X_test, y_test = next(iter(test_loader))
    
    initial_idx = np.array([], dtype=np.int64)
    for i in range(10):
        idx = np.random.choice(
            np.where(y_train_All.numpy() == i)[0], size=2, replace=False
        )
        initial_idx = np.concatenate((initial_idx, idx))
    
    X_init = X_train_All[initial_idx]
    y_init = y_train_All[initial_idx]
    
    return {
        "X_init": X_init.numpy(),
        "y_init": y_init.numpy(),
        "X_val": X_val.numpy(),
        "y_val": y_val.numpy(),
        "X_pool": X_pool.numpy(),
        "y_pool": y_pool.numpy(),
        "X_test": X_test.numpy(),
        "y_test": y_test.numpy()
    }