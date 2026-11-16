# hpc_metrics.py
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import pandas as pd

def get_dist_info():
    """Returns (rank, world_size, local_rank) for both 1-GPU and DDP runs."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    return 0, 1, 0

def sync_and_time(device):
    """Synchronizes CUDA kernels before reading wall-clock time."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()

def series_level_scale_eff(epoch_samples_per_sec_gpu,
                           total_train_series_time,
                           total_series_time,
                           num_epochs,
                           global_batch_size,
                           model_name='UNet_V2',
                           world_size=1,
                           baseline_t1=None):
    '''
    Series Level Summary and Scaling Efficency report
    + epoch samples per sec gpu
    + total train series time
    + total series time (for all epochs)
    + num epochs
    + global batch size
    + model name hardcoded for this hpc paper
    + multi-gpu inputs
      - world_size
      - baseline_t1
    '''
    # exclude epoch 1 from steady-state average if num_epochs > 1 (avoids CUDA/cuDNN warmup skew)
    steady_state_sps = (
        sum(epoch_samples_per_sec_gpu[1:]) / len(epoch_samples_per_sec_gpu[1:])
        if num_epochs > 1 else epoch_samples_per_sec_gpu[0]
    )

    # calculate scaling efficiency Es = 100 * (T_1 / (N * T_N))
    if world_size == 1:
        scaling_efficiency = 100.0
        t1_ref = total_train_series_time
    elif baseline_t1 is not None:
        scaling_efficiency = 100.0 * (baseline_t1 / (world_size * total_train_series_time))
        t1_ref = baseline_t1
    else:
        scaling_efficiency = None
        t1_ref = None

    print("\n" + "=" * 60)
    print(f"SERIES SUMMARY ({model_name} | N={world_size} GPUs | {num_epochs} Epochs)")
    print(f"Total Series Wall Time (Train + Val + I/O): {total_series_time:.3f}s")
    print(f"Total Pure Training Time (T_{world_size}):            {total_train_series_time:.3f}s")
    print(f"Mean Throughput (All Epochs):               {sum(epoch_samples_per_sec_gpu)/num_epochs:.2f} samples/s/GPU")
    print(f"Steady-State Throughput (Epochs 2..{num_epochs}):      {steady_state_sps:.2f} samples/s/GPU")
    if scaling_efficiency is not None:
        print(f"Scaling Efficiency (Es):                    {scaling_efficiency:.2f}% (vs T_1={t1_ref:.3f}s)")
    else:
        print("Scaling Efficiency (Es):                    N/A (pass --baseline_t1 from N=1 run to compute)")
    print("=" * 60)

    summary_df = pd.DataFrame([{
        'Model': model_name,
        'Num_GPUs': world_size,
        'Num_Epochs': num_epochs,
        'Global_Batch_Size': global_batch_size,
        'Total_Series_Time_s': round(total_series_time, 4),
        'Total_Train_Time_TN_s': round(total_train_series_time, 4),
        'Baseline_T1_s': round(t1_ref, 4) if t1_ref else None,
        'Scaling_Efficiency_Pct': round(scaling_efficiency, 2) if scaling_efficiency else None,
        'Mean_Samples_Per_Sec_Per_GPU': round(sum(epoch_samples_per_sec_gpu) / num_epochs, 2),
        'Steady_State_Samples_Per_Sec_Per_GPU': round(steady_state_sps, 2),
    }])

    return summary_df
