import argparse
import os
from dotenv import load_dotenv
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler
from loss_functions import MaskedL2Loss
from models.unet_v2_model import UNET_V2
from train import train_fn, val_fn
from utils import (
    get_loaders,
    get_in_channels,
    model_paths,

)

# 1. Initialize Distributed Data Parallel (DDP) environment
dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
global_rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])

torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")

if global_rank == 0:
    print(f"Using DDP across {world_size} GPUs.")
    print(f"Device Name: {torch.cuda.get_device_name(local_rank)}")

# 2. Create a dummy synthetic dataset
# 1000 samples, 10 features each
X = torch.randn(1000, 10)
y = torch.randint(0, 2, (1000,)).float().unsqueeze(1)

dataset = TensorDataset(X, y)

# Use DistributedSampler so each GPU gets a unique subset of data per epoch
sampler = DistributedSampler(dataset, num_replicas=world_size, rank=global_rank, shuffle=True)
dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)

# 3. Define a simple Multi-Layer Perceptron (MLP) model
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(10, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.sigmoid(self.fc2(x))

model = SimpleModel().to(device)
# Wrap model with DistributedDataParallel
model = DDP(model, device_ids=[local_rank])

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Train for 20 epochs
EPOCHS = 20
if global_rank == 0:
    print(f"\n--- Starting Training for {EPOCHS} Epochs ---")

for epoch in range(1, EPOCHS + 1):
    # Set epoch for sampler so shuffling works properly across epochs
    sampler.set_epoch(epoch)

    model.train()
    running_loss = 0.0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    # Optional: Aggregate loss across all ranks for accurate logging
    epoch_loss = running_loss / len(dataloader.dataset)

    # Print only from rank 0 to keep stdout clean
    if global_rank == 0:
        print(f"Epoch {epoch:02d}/{EPOCHS} - Loss: {epoch_loss:.4f}")

if global_rank == 0:
    print("\nTraining completed successfully!")

# Clean up distributed process group
dist.destroy_process_group()
