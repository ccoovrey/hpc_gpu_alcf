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

# initialize distributed data parallel (DDP) environment
dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
global_rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])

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
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if global_rank == 0:
        print(f"Using DDP across {world_size} GPUs.")
        print(f"Device Name: {torch.cuda.get_device_name(local_rank)}")

    # simulated dataset
    '''
    # 2. Create a dummy synthetic dataset
    # 1000 samples, 10 features each
    X = torch.randn(1000, 10)
    y = torch.randint(0, 2, (1000,)).float().unsqueeze(1)

    dataset = TensorDataset(X, y)
    '''
    MOD_PATHS = mod_paths(SKITTI_INPUT)
    Loss_CSV_Path, Model_Path = model_paths(SKITTI_OUT, MODEL_NAME)

    # Use DistributedSampler so each GPU gets a unique subset of data per epoch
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

    '''
    sampler = DistributedSampler(dataset,
                                 num_replicas=world_size,
                                 rank=global_rank, shuffle=True)
    '''
    #dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)
    '''
    # this might work!!
    train_sampler = DistributedSampler(train_loader, num_replicas=world_size,
                                       rank=global_rank, shuffle=True)
    val_sampler = DistributedSampler(val_loader, num_replicas=world_size,
                                     rank=global_rank, shuffle=True)
    train_dataloader = DataLoader(train_loader, batch_size=batch_size,
                                  sampler=train_sampler)
    val_dataloader = DataLoader(val_loader, batch_size=batch_size,
                                sampler=val_sampler)
    # simulated model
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
    '''
    # model = SimpleModel().to(device)
    model = UNET_V2(in_channels=IN_CHANNELS,
                    out_channels=OUT_CHANNELS).to(device)

    # wrap model with distributed data parallel
    model = DDP(model, device_ids=[local_rank])

    #criterion = nn.BCELoss()
    #optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = MaskedL2Loss()
    mse_loss_fn = nn.MSELoss()

    # adam optimizer with weight decay, hyperparams hardcoded
    optimizer = optim.Adam(model.parameters(), lr=5e-4,
                           weight_decay=1e-5)

    scaler = torch.amp.GradScaler(device)

    train_losses = []
    val_losses = []

    # 4. Train for 20 epochs
    '''
    EPOCHS = 20
    if global_rank == 0:
        print(f"\n--- Starting Training for {EPOCHS} Epochs ---")

    for epoch in range(1, EPOCHS + 1):
    '''
    # Create a DataFrame to hold data
    df = pd.DataFrame(columns=['Epoch', 'Train Loss', 'Validation Loss'])
    best_val_loss = float('inf')  # start with a high loss
    print(f"Executing {MODEL_NAME} for {num_epochs} Training...")

    for epoch in range(1, num_epochs + 1):
        print(f"Epoch {epoch+1} of {num_epochs}")

        # Set epoch for sampler so shuffling works properly across epochs
        #sampler.set_epoch(epoch)
        train_sampler.set_epoch(epoch)
        #val_sampler.set_epoch(epoch)

        # previous simulated
        '''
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
        '''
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

    #if global_rank == 0:
    #    print("\nTraining completed successfully!")
    print(f"END OF {MODEL_NAME} Training")

    # clean up distributed process group
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
