import argparse
import os
from dotenv import load_dotenv
import pandas as pd
import socket
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
#from torch.utils.data import DataLoader, TensorDataset
#from torch.utils.data.distributed import DistributedSampler
from loss_functions import MaskedL2Loss
from models.unet_v2_model import UNET_V2
from train import train_fn, val_fn
from utils import (
    get_loaders,
    get_in_channels,
    model_paths,
    mod_paths,
    set_seed,
    model_parameters
)

set_seed(42)

# load environment variables from .env file
load_dotenv()

# environment file parameters
SKITTI_INPUT = os.getenv("SKITTI_INPUT")
VSCAPE_INPUT = os.getenv("VSCAPE_INPUT")
SKITTI_OUT = os.getenv("SKITTI_OUT")
VSCAPE_OUT = os.getenv("VSCAPE_OUT")

# transformed datasets
OUTPUT_LABEL = os.getenv("OUTPUT_LABEL")
OUTPUT_IANGLE = os.getenv("OUTPUT_IANGLE")
OUTPUT_DEPTH = os.getenv("OUTPUT_DEPTH")
OUTPUT_INTENSITY = os.getenv("OUTPUT_INTENSITY")
OUTPUT_MR = os.getenv("OUTPUT_MR")

# ---------------------------------------------------------
# Distributed Setup without mpi4py (using Aurora PALS / PMI env vars)
# ---------------------------------------------------------
rank = int(os.environ.get("PALS_RANKID", os.environ.get("PMI_RANK", 0)))
local_rank = int(os.environ.get("PALS_LOCAL_SIZE",
                                os.environ.get("PALS_LOCAL_RANKID", rank % 4))) # safety fallback
local_rank = int(os.environ.get("PALS_LOCAL_RANKID", rank % 4))

# Dynamically compute world_size since PALS doesn't export a global size var by default
if "PBS_NP" in os.environ:
    world_size = int(os.environ["PBS_NP"])
elif "PBS_NODEFILE" in os.environ and "PALS_LOCAL_SIZE" in os.environ:
    with open(os.environ["PBS_NODEFILE"], "r") as f:
        num_nodes = len({line.strip().split(".")[0] for line in f if line.strip()})
    world_size = num_nodes * int(os.environ["PALS_LOCAL_SIZE"])
else:
    # Fallback to an explicit environment variable if set in PBS script
    world_size = int(os.environ.get("WORLD_SIZE", 1))

global_rank = rank

# Export standard PyTorch environment variables required for env:// init
os.environ["RANK"] = str(rank)
os.environ["WORLD_SIZE"] = str(world_size)

# Set MASTER_ADDR and MASTER_PORT from PBS_NODEFILE if not already defined
if "MASTER_ADDR" not in os.environ:
    if "PBS_NODEFILE" in os.environ:
        with open(os.environ["PBS_NODEFILE"], "r") as f:
            os.environ["MASTER_ADDR"] = f.readline().strip()
    else:
        os.environ["MASTER_ADDR"] = socket.gethostname()

if "MASTER_PORT" not in os.environ:
    os.environ["MASTER_PORT"] = "29500"

# Initialize process group with Intel xccl backend
dist.init_process_group(
    backend="xccl",
    init_method="env://",
    rank=rank,
    world_size=world_size
)

def main():
    # set up argument parser
    parser = argparse.ArgumentParser(description="Train Multi-GPU UNet-V2 model")
    # epochs
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)"
    )
    # batch_size
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch Size (default: 16)"
    )
    # training images
    parser.add_argument(
        "--train",
        type=int,
        default=100,
        help="Training image size (default: 100)"
    )
    # validation images
    parser.add_argument(
        "--valid",
        type=int,
        default=100,
        help="Validation image size (default: 100)"
    )
    args = parser.parse_args()
    num_epochs = args.epochs
    batch_size = args.batch_size
    train_size = args.train
    valid_size = args.valid

    TVS_SET = (train_size, valid_size, 100)

    # for hpc its UNet-V2 skitti dlim, no blending
    MODALITY = 'DLIM'
    MODEL_NAME, _ = model_parameters("UNet_V2", True, MODALITY,
                                     TVS_SET, None)
    IN_CHANNELS = get_in_channels(MODALITY)
    OUT_CHANNELS = 1

    # detect gpu
    torch.xpu.set_device(local_rank)
    device = torch.device(f"xpu:{local_rank}")

    if global_rank == 0:
        print(f"Using DDP across {world_size} GPUs.")
        print(f"Device Name: {torch.xpu.get_device_name(local_rank)}")

    MOD_PATHS = mod_paths(SKITTI_INPUT)
    Loss_CSV_Path, Model_Path = model_paths(SKITTI_OUT, MODEL_NAME)

    # Use DistributedSampler in get_loaders so each GPU gets a
    # unique subset of data per epoch
    sampler_artifacts = {
        'world_size': world_size,
        'global_rank': global_rank,
    }

    # load data - both training, validation coming from one dataset
    # no need to have test dataset
    train_loader, val_loader, _, train_sampler = get_loaders(
        TVS_SET,
        MODALITY,       # 'D', 'DI', 'DL', 'DM', 'DLI', 'DLIM'
        MOD_PATHS,      # Dictionary containing all possible paths
        batch_size,
        num_workers=2,
        pin_memory=True,
        sampler_artifacts=sampler_artifacts,
    )

    model = UNET_V2(in_channels=IN_CHANNELS,
                    out_channels=OUT_CHANNELS).to(device)

    # wrap model with distributed data parallel
    model = DDP(model, device_ids=[local_rank])

    loss_fn = MaskedL2Loss()
    mse_loss_fn = nn.MSELoss()

    # adam optimizer with weight decay, hyperparams hardcoded
    optimizer = optim.Adam(model.parameters(), lr=5e-4,
                           weight_decay=1e-5)

    scaler = torch.amp.GradScaler(device)

    train_losses = []
    val_losses = []

    # Create a DataFrame to hold data
    df = pd.DataFrame(columns=['Epoch', 'Train Loss', 'Validation Loss'])
    best_val_loss = float('inf')  # start with a high loss
    print(f"Executing {MODEL_NAME} for {num_epochs} Training...")

    for epoch in range(1, num_epochs + 1):
        print(f"Epoch {epoch} of {num_epochs}")

        # Set epoch for sampler so shuffling works properly across epochs
        train_sampler.set_epoch(epoch)

        train_loss = train_fn(train_loader, model, optimizer, loss_fn, scaler,
                              device=device, svd_filter=True)
        val_loss = val_fn(val_loader, model, mse_loss_fn, device=device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Train loss: {train_losses[-1]}")
        print(f"Validation loss: {val_losses[-1]}")

        # Append the losses for this epoch to the DataFrame
        new_row = pd.DataFrame({'Epoch': [epoch+1],
                                'Train Loss': [train_loss],
                                'Validation Loss': [val_loss]})
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(Loss_CSV_Path, index=False) #Change Accordingly

        # Optional: Aggregate loss across all ranks for accurate logging
        #epoch_loss = running_loss / len(dataloader.dataset)
        # save model if validation loss has decreased
        if val_loss < best_val_loss:
            print("Validation loss decreased ({:.6f} --> {:.6f}).  Saving model ...".format(best_val_loss, val_loss))
            torch.save(model.state_dict(), Model_Path)
            best_val_loss = val_loss

        # Print only from rank 0 to keep stdout clean
        if global_rank == 0:
            print(f"Epoch {epoch:02d}/{num_epochs} - Loss: {val_loss:.4f}")

    if global_rank == 0:
        print("\nTraining completed successfully!")

    # Clean up distributed process group
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
