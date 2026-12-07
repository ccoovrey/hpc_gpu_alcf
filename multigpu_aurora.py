import argparse
import os
from datetime import datetime
from dotenv import load_dotenv
import pandas as pd
import socket
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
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
from hpc_metrics import (
    get_dist_info,
    sync_and_time,
    series_level_scale_eff,
    get_gpu_roofline_specs,
    profile_step_flops_and_bytes,
    compute_epoch_roofline_metrics,
    series_level_roofline_summary,
    get_model_parameter_size,
    compute_concurrency_and_overlap_metrics
)

set_seed(42)

# load environment variables from .env file
load_dotenv()

# set date time for hpc comment
now = datetime.now()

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

# dynamically compute world_size since PALS doesn't export a global size var by default
if "PBS_NP" in os.environ:
    world_size = int(os.environ["PBS_NP"])
elif "PBS_NODEFILE" in os.environ and "PALS_LOCAL_SIZE" in os.environ:
    with open(os.environ["PBS_NODEFILE"], "r") as f:
        num_nodes = len({line.strip().split(".")[0] for line in f if line.strip()})
    world_size = num_nodes * int(os.environ["PALS_LOCAL_SIZE"])
else:
    # fallback to an explicit environment variable if set in PBS script
    world_size = int(os.environ.get("WORLD_SIZE", 1))

global_rank = rank

# export standard PyTorch environment variables required for env:// init
os.environ["RANK"] = str(rank)
os.environ["WORLD_SIZE"] = str(world_size)

# set MASTER_ADDR and MASTER_PORT from PBS_NODEFILE if not already defined
if "MASTER_ADDR" not in os.environ:
    if "PBS_NODEFILE" in os.environ:
        with open(os.environ["PBS_NODEFILE"], "r") as f:
            os.environ["MASTER_ADDR"] = f.readline().strip()
    else:
        os.environ["MASTER_ADDR"] = socket.gethostname()

if "MASTER_PORT" not in os.environ:
    os.environ["MASTER_PORT"] = "29500"

# initialize process group with Intel xccl backend
dist.init_process_group(
    backend="xccl",
    init_method="env://",
    rank=rank,
    world_size=world_size
)

run_label = 'Aurora_4GPU'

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
        default=None,
        help="Batch Size (default: None, but defined later)"
    )
    # training images
    parser.add_argument(
        "--train",
        type=int,
        default=7500,
        help="Training image size (default: 7500)"
    )
    # validation images
    parser.add_argument(
        "--valid",
        type=int,
        default=2500,
        help="Validation image size (default: 2500)"
    )
    # validation images
    parser.add_argument(
        "--baseline_t1",
        type=int,
        default=None,
        help="Baseline T1 (default: None)"
    )
    # baseline t1 same epochs
    parser.add_argument(
        "--baseline_t1_same_epochs",
        type=int,
        default=None,
        help="Baseline T1 Same Epochs (default: None)"
    )
    args = parser.parse_args()
    num_epochs = args.epochs
    batch_size = args.batch_size
    train_size = args.train
    valid_size = args.valid
    baseline_t1 = args.baseline_t1
    baseline_t1_same_epochs = args.baseline_t1_same_epochs

    # define default batch_size if not defined
    if batch_size is None:
        batch_size = 64

    # optional: pass T_1 (seconds) when running N > 1 GPUs
    if baseline_t1 is not None:
        baseline_t1 = baseline_t1 * 1.0

    # define baseline t1 same epochs if not None
    if baseline_t1_same_epochs is not None:
        baseline_t1_same_epochs = baseline_t1_same_epochs * 1.0

    ## setup hpc scaling thruput metrics
    # treat CLI batch_size as Global Batch Size for Strong Scaling
    global_batch_size = batch_size

    rank, world_size, local_rank = get_dist_info()
    is_main_process = (rank == 0)

    # maintain fixed global batch size across N GPUs
    assert global_batch_size % world_size == 0, "Global batch size must be divisible by world_size"
    local_batch_size = global_batch_size // world_size

    TVS_SET = (train_size, valid_size, 100)

    # for hpc its UNet-V2 skitti dlim, no blending
    MODALITY = 'DLIM'
    MODEL_NAME, _ = model_parameters("UNet_V2", True, MODALITY,
                                     TVS_SET, None)
    IN_CHANNELS = get_in_channels(MODALITY)
    OUT_CHANNELS = 1

    # detect gpu
    if torch.xpu.is_available():
        num_xpus = torch.xpu.device_count()
        local_rank = int(os.environ.get("PALS_LOCAL_RANKID", rank % num_xpus))
        device = torch.device(f"xpu:{local_rank}")
        torch.xpu.set_device(device)
    else:
        local_rank = int(os.environ.get("PALS_LOCAL_RANKID", 0))
        device = torch.device("cpu")

    # retrieve hardware roofline ceilings
    hw_specs = get_gpu_roofline_specs(device, world_size, is_polaris=False)

    if is_main_process:
        print(f"Using device: {device} | World Size (N GPUs): {world_size}")
        print(f"Global Batch Size: {global_batch_size} | Local Batch Size per GPU: {local_batch_size}")
        print(f"Hardware: {hw_specs['gpu_name']} | Peak TC: {hw_specs['peak_tflops_tc']} TFLOP/s | "
              f"HBM BW: {hw_specs['peak_mem_bw_gbs']} GB/s | Inter-GPU BW: {hw_specs['inter_gpu_bw_gbs']} GB/s | "
              f"Ridge Point: {hw_specs['ridge_point_tc']:.2f} FLOPs/Byte")
    if torch.cuda.is_available():
        print(f"Device Name: {torch.xpu.get_device_name(local_rank)}")

    MOD_PATHS = mod_paths(SKITTI_INPUT)

    # hpc comment defining: type of gpu, num epochs, date time
    hpc_comment = f"multi_epochs_{num_epochs}_{now.strftime("%Y-%m-%d_%H:%M")}"
    common_metric_path, model_path = model_paths(SKITTI_OUT,
                                                 MODEL_NAME,
                                                 hpc_comment)
    epoch_metric_path = f"{common_metric_path}_epoch_metrics.csv"
    hpc_scale_path = f"{common_metric_path}_hpc_scale_metrics.csv"
    hpc_hardware_path = f"{common_metric_path}_hpc_hardware_metrics.csv"

    # use DistributedSampler in get_loaders so each GPU gets a
    # unique subset of data per epoch
    sampler_artifacts = {
        'world_size': world_size,
        'global_rank': global_rank,
    }

    # load data - both training, validation coming from one dataset
    # no need to have test dataset
    train_loader, val_loader, _ = get_loaders(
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

    # wrap model with distributed data parallel, if not cpu
    if device.type == "xpu" and dist.is_initialized():
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    else:
        model = DDP(model)

    loss_fn = MaskedL2Loss()
    mse_loss_fn = nn.MSELoss()

    # adam optimizer with weight decay, hyperparams hardcoded
    optimizer = optim.Adam(model.parameters(), lr=5e-4,
                           weight_decay=1e-5)

    scaler = torch.amp.GradScaler(device.type)

    # for timing / synchronization
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)

    # for hardware utilization
    # sample batch before timing starts to measure exact Arithmetic Intensity (FLOPs/Byte)
    sample_batch = next(iter(train_loader))
    profile_stats = profile_step_flops_and_bytes(
        model=model,
        sample_batch=sample_batch,
        loss_fn=loss_fn,
        device=device,
        use_amp=(device.type == "xpu")
    )

    if is_main_process:
        print(f"Model Profile -> {profile_stats['flops_per_sample']/1e9:.2f} GFLOPs/sample | "
              f"{profile_stats['mem_bytes_per_sample']/1e6:.2f} MB/sample | "
              f"Arithmetic Intensity (I): {profile_stats['arithmetic_intensity']:.2f} FLOPs/Byte")

    # training loss metrics
    train_losses, val_losses = [], []
    # scaling thruput metrics
    epoch_train_times = []
    epoch_samples_per_sec_gpu = []
    # hardware utilization
    epoch_roofline_records = []

    # create a DataFrame to hold data
    df = pd.DataFrame(columns=[
        'hardware',
        'epoch', 'num_gpus', 'global_batch_size', 'local_batch_size',
        'Train Loss', 'Validation Loss',
        # scaling thruput (Goyal et al., 2017)
        'train_time_s', 'val_time_s',
        'total_epoch_time_s', 'samples_per_sec_per_gpu', 'total_samples_per_sec',
        # hardware utilization (Williams et al., 2009)
        'Arithmetic_Intensity_FLOPs_Byte', 'Ridge_Point_FLOPs_Byte',
        'Attained_TFLOPS_Per_GPU', 'Attained_Cluster_TFLOPS',
        'Mem_Ceiling_TFLOPS', 'Compute_Ceiling_TFLOPS',
        'Single_GPU_Roofline_TFLOPS', 'InterGPU_Comm_Ceiling_TFLOPS',
        'Multi_GPU_Roofline_TFLOPS', 'Attained_Mem_BW_GBs',
        'Peak_Mem_BW_GBs', 'InterGPU_BW_GBs',
        'Est_Comm_Time_s', 'Comm_Overhead_Pct',
        'Roofline_Efficiency_Pct', 'Peak_Compute_Util_Pct',
        'Peak_MemBW_Util_Pct', 'Bottleneck_Regime',
        # concurrency, overlap & network bottlenecks (Ben-Nun Hoefler, 2019)
        'Model_Parameter_Size_MB', 'Comm_Volume_Per_Step_MB',
        'Est_LogP_Comm_Time_s', 'Attained_Comm_Time_s',
        'Computation_Comm_Overlap_Pct', 'Comm_to_Comp_Ratio',
        'Effective_InterGPU_BW_GBs', 'Network_Bottleneck_Regime'
    ])

    best_val_loss = float('inf')  # start with a high loss
    if is_main_process:
        print(f"Executing {MODEL_NAME} for {num_epochs} Training...")

    # Before training loop, get parameter footprint
    _, model_bytes = get_model_parameter_size(model)

    # start series timer
    if dist.is_initialized():
        dist.barrier()
    series_start_time = sync_and_time(device)
    local_samples = len(train_loader.dataset) / world_size
    num_train_steps = len(train_loader)

    for epoch in range(1, num_epochs + 1):
        if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
            # set epoch for sampler so shuffling works properly across epochs
            train_loader.sampler.set_epoch(epoch)

        if is_main_process:
            print(f"Epoch {epoch} of {num_epochs}")

        # measure training phase
        t0_train = sync_and_time(device)
        train_loss = train_fn(train_loader, model, optimizer, loss_fn, scaler,
                              device=device, svd_filter=True)
        t1_train = sync_and_time(device)
        train_time = t1_train - t0_train

        # approximate computation vs communication breakdown for overlap modeling
        # (assuming pure compute time can be approximated or profiled separately)
        # cc - these are currently hardcoded, put as arg param
        comp_time_s = train_time * 0.85  # estimated component split or measured hook time
        comm_time_s = train_time * 0.15

        concurrency_metrics = compute_concurrency_and_overlap_metrics(
            train_time_s=train_time,
            comp_time_s=comp_time_s,
            comm_time_s=comm_time_s,
            model_bytes=model_bytes,
            world_size=world_size,
            inter_gpu_bw_gbs=hw_specs['inter_gpu_bw_gbs']
        )

        # measure validation phase
        t0_val = sync_and_time(device)
        val_loss = val_fn(val_loader, model, mse_loss_fn, device=device)
        t1_val = sync_and_time(device)
        val_time = t1_val - t0_val

        total_epoch_time = train_time + val_time

        # thruput metrics
        samples_per_sec_per_gpu = local_samples / train_time
        total_samples_per_sec = samples_per_sec_per_gpu * world_size

        # roofline hardware utilization
        roofline_metrics = compute_epoch_roofline_metrics(
            local_samples=local_samples,
            train_time_s=train_time,
            num_steps=num_train_steps,
            world_size=world_size,
            profile_stats=profile_stats,
            hw_specs=hw_specs
        )

        if dist.is_initialized():
            time_tensor = torch.tensor([train_time, val_time], device=device)
            dist.all_reduce(time_tensor, op=dist.ReduceOp.MAX)
            max_train_time, max_val_time = time_tensor[0].item(), time_tensor[1].item()
            samples_per_sec_per_gpu = local_samples / max_train_time
            train_time, val_time = max_train_time, max_val_time
            total_epoch_time = train_time + val_time

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        epoch_train_times.append(train_time)
        epoch_samples_per_sec_gpu.append(samples_per_sec_per_gpu)
        epoch_roofline_records.append(roofline_metrics)

        if is_main_process:
            # loss metrics
            print(f"Train loss: {train_loss:.6f} | Validation loss: {val_loss:.6f}")
            # thruput metrics
            print(f"Train Time: {train_time:.3f}s | Val Time: {val_time:.3f}s")
            print(f"Throughput: {samples_per_sec_per_gpu:.2f} samples/s/GPU "
                  f"({total_samples_per_sec:.2f} total samples/s)")
            # roofline hardware util metrics
            print(f"Roofline [{roofline_metrics['Bottleneck_Regime']}]: "
                  f"Attained = {roofline_metrics['Attained_TFLOPS_Per_GPU']:.2f} TFLOP/s/GPU "
                  f"(Cluster: {roofline_metrics['Attained_Cluster_TFLOPS']:.2f} TFLOP/s) | "
                  f"Ceiling = {roofline_metrics['Multi_GPU_Roofline_TFLOPS']:.2f} TFLOP/s "
                  f"(Single-GPU Roof: {roofline_metrics['Single_GPU_Roofline_TFLOPS']:.2f}, "
                  f"Inter-GPU Comm Roof: {roofline_metrics['InterGPU_Comm_Ceiling_TFLOPS']:.2f}) | "
                  f"Roofline Eff: {roofline_metrics['Roofline_Efficiency_Pct']:.1f}% | "
                  f"HBM BW: {roofline_metrics['Attained_Mem_BW_GBs']:.1f}/{roofline_metrics['Peak_Mem_BW_GBs']:.0f} GB/s")
            # concurrency efficiency metrics
            print(f"Concurrency & Overlap -> Overlap Efficiency: {concurrency_metrics['Computation_Comm_Overlap_Pct']:.1f}% | "
                  f"Comm/Comp Ratio: {concurrency_metrics['Comm_to_Comp_Ratio']:.3f} | "
                  f"Effective Net BW: {concurrency_metrics['Effective_InterGPU_BW_GBs']:.1f} GB/s | "
                  f"Network Regime: {concurrency_metrics['Network_Bottleneck_Regime']}")

        # append the losses and metrics for this epoch to the DataFrame
        row_dict = {
            'hardware': run_label,
            'epoch': epoch,
            'num_gpus': world_size,
            'global_batch_size': global_batch_size,
            'local_batch_size': local_batch_size,
            'Train Loss': train_loss,
            'Validation Loss': val_loss,
            'train_time_s': round(train_time, 4),
            'val_time_s': round(val_time, 4),
            'total_epoch_time_s': round(total_epoch_time, 4),
            'samples_per_sec_per_gpu': round(samples_per_sec_per_gpu, 2),
            'total_samples_per_sec': round(total_samples_per_sec, 2),
            'Arithmetic_Intensity_FLOPs_Byte': roofline_metrics['Ridge_Point_FLOPs_Byte'],
            'Attained_TFLOPS_Per_GPU': roofline_metrics['Attained_Cluster_TFLOPS'],
            'Mem_Ceiling_TFLOPS': roofline_metrics['Compute_Ceiling_TFLOPS'],
            'Single_GPU_Roofline_TFLOPS': roofline_metrics['InterGPU_Comm_Ceiling_TFLOPS'],
            'Multi_GPU_Roofline_TFLOPS': roofline_metrics['Attained_Mem_BW_GBs'],
            'Peak_Mem_BW_GBs': roofline_metrics['InterGPU_BW_GBs'],
            'Est_Comm_Time_s': roofline_metrics['Comm_Overhead_Pct'],
            'Roofline_Efficiency_Pct': roofline_metrics['Roofline_Efficiency_Pct'],
            'Peak_MemBW_Util_Pct': roofline_metrics['Bottleneck_Regime'],
            'Model_Parameter_Size_MB': concurrency_metrics['Comm_Volume_Per_Step_MB'],
            'Est_LogP_Comm_Time_s': concurrency_metrics['Attained_Comm_Time_s'],
            'Computation_Comm_Overlap_Pct': concurrency_metrics['Comm_to_Comp_Ratio'],
            'Effective_InterGPU_BW_GBs': concurrency_metrics['Network_Bottleneck_Regime']
        }
        row_dict.update(roofline_metrics)
        new_row = pd.DataFrame([row_dict])
        df = pd.concat([df, new_row], ignore_index=True)
        if is_main_process:
            df.to_csv(epoch_metric_path, index=False)

        # save model if validation loss has decreased
        if val_loss < best_val_loss:
            print("Validation loss decreased ({:.6f} --> {:.6f}).  Saving model ...".format(best_val_loss, val_loss))
            state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(model.state_dict(), model_path)
            best_val_loss = val_loss

    # end overall series timer
    if dist.is_initialized():
        dist.barrier()
    series_end_time = sync_and_time(device)
    total_series_time = series_end_time - series_start_time
    total_train_series_time = sum(epoch_train_times)

    if is_main_process:
        # hpc_scale: scaling thruput csv summary
        summary_df = series_level_scale_eff(epoch_samples_per_sec_gpu,
                                            total_train_series_time,
                                            total_series_time, num_epochs,
                                            global_batch_size,
                                            world_size=world_size,
                                            baseline_t1=baseline_t1,
                                            baseline_t1_same_epochs=baseline_t1_same_epochs,
                                            epoch_sample_counts_per_gpu=epoch_samples_per_sec_gpu
        )
        summary_df.to_csv(hpc_scale_path, index=False)

        # hpc_hardware: roofline hardware utilization csv summary
        roofline_summary_df = series_level_roofline_summary(
            epoch_roofline_records=epoch_roofline_records,
            total_train_series_time=total_train_series_time,
            total_series_time=total_series_time,
            num_epochs=num_epochs,
            world_size=world_size,
            global_batch_size=global_batch_size,
            local_samples_per_epoch=local_samples,
            profile_stats=profile_stats,
            hw_specs=hw_specs,
            run_label=run_label
        )
        roofline_summary_df.to_csv(hpc_hardware_path, index=False)

        print(f"END OF {MODEL_NAME} Training")

    # clean up distributed process group
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
