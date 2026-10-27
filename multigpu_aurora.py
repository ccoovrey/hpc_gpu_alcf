import os
import socket
from mpi4py import MPI
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

# initialize MPI communication
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
world_size = comm.Get_size()

# determine node-local rank for gpu/tile binding
#local_rank = int(os.environ["LOCAL_RANK"])
local_rank = int(
        os.environ.get("MPI_LOCALRANKID",
        os.environ.get("OMPI_COM_WORLD_LOCAL_RANK", rank % 4))
)

# explicitly set environment variables
os.environ["RANK"] = str(rank)
#os.environ["RANK"] = int(rank)
os.environ["WORLD_SIZE"] = str(world_size)
#os.environ["WORLD_SIZE"] = int(world_size)
#global_rank = int(os.environ["RANK"])
global_rank = rank
#world_size = int(os.environ["WORLD_SIZE"])

# broadcast master address and port from rank 0 to all other ranks
master_addr = socket.gethostname() if rank == 0 else None
master_addr = comm.bcast(master_addr, root=0)

os.environ["MASTER_ADDR"] = master_addr
os.environ["MASTER_PORT"] = "29500"    # available port

# sync before initialization
comm.Barrier()

# initialize process group with intel xccl backend
dist.init_process_group(
    backend="xccl",
    init_method="env://",
    rank=rank,
    world_size=world_size
)

#torch.cuda.set_device(local_rank)
torch.xpu.set_device(local_rank)
device = torch.device(f"xpu:{local_rank}")

if global_rank == 0:
    print(f"Using DDP across {world_size} GPUs.")
    print(f"Device Name: {torch.xpu.get_device_name(local_rank)}")

# create a dummy synthetic dataset
# 1000 samples, 10 features each
X = torch.randn(1000, 10)
y = torch.randint(0, 2, (1000,)).float().unsqueeze(1)

dataset = TensorDataset(X, y)

# use DistributedSampler so each GPU gets a unique subset of data per epoch
sampler = DistributedSampler(dataset, num_replicas=world_size, rank=global_rank, shuffle=True)
dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)

# define a simple Multi-Layer Perceptron (MLP) model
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
