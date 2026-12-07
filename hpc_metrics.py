# hpc_metrics.py
import os
import math
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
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

# for scaling throughput metrics (Goyal et al., 2017)
def series_level_scale_eff(epoch_samples_per_sec_gpu,
                           total_train_series_time,
                           total_series_time,
                           num_epochs,
                           global_batch_size,
                           model_name='UNet_V2',
                           world_size=1,
                           baseline_t1=None,
                           baseline_t1_same_epochs=None,
                           epoch_sample_counts_per_gpu=None):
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
      - baseline_t1_same_epochs
      - epoch_sample_counts_per_gpu

    Definitions:
    - Es (fixed 1-epoch, 1-GPU baseline): 100 * T_1 / (N * T_N)
    - Es_matched (same-epoch, 1-GPU baseline, optional): 100 * T_{1,E} / (N * T_{N,E})
    - Steady-state throughput: mean across epochs 2..E (None when num_epochs <= 1)
    '''
    # error checking
    if num_epochs < 1:
        raise ValueError("num_epochs must be >= 1")
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if len(epoch_samples_per_sec_gpu) != num_epochs:
        raise ValueError(
            f"Expected {num_epochs} epoch throughput values, got {len(epoch_samples_per_sec_gpu)}"
        )
    if total_train_series_time <= 0:
        raise ValueError("total_train_series_time must be > 0")

    # mean throughput across all epochs (sample-weighted if counts provided, else rate mean)
    if epoch_sample_counts_per_gpu is not None:
        if len(epoch_sample_counts_per_gpu) != num_epochs:
            raise ValueError("epoch_sample_counts_per_gpu must match num_epochs")
        total_samples_per_gpu = sum(epoch_sample_counts_per_gpu)
        total_epoch_compute_s = sum(
            cnt / sps if sps > 0 else 0.0
            for cnt, sps in zip(epoch_sample_counts_per_gpu, epoch_samples_per_sec_gpu)
        )
        mean_sps = (
            total_samples_per_gpu / total_epoch_compute_s
            if total_epoch_compute_s > 0
            else 0.0
        )
    else:
        mean_sps = sum(epoch_samples_per_sec_gpu) / num_epochs

    # exclude epoch 1 from steady-state average if num_epochs > 1 (avoids CUDA/cuDNN warmup skew)
    if num_epochs > 1:
        post_warmup = epoch_sample_counts_per_gpu[1:]
        steady_state_sps = sum(post_warmup) / len(post_warmup)
    else:
        steady_state_sps = None

    # calculate scaling efficiency Es = 100 * (T_1 / (N * T_N))
    if baseline_t1 is not None and baseline_t1 > 0:
        scaling_efficiency = 100.0 * (baseline_t1 / (world_size * total_train_series_time))
    else:
        scaling_efficiency = None

    # same-epoch parallel scaling efficiency: 100 * T_{1,E} / (N * T_{N,E})
    if baseline_t1_same_epochs is not None and baseline_t1_same_epochs > 0:
        matched_epoch_efficiency = 100.0 * (
            baseline_t1_same_epochs / (world_size * total_train_series_time)
        )
    else:
        matched_epoch_efficiency = None

    steady_str = f"{steady_state_sps:.2f} samples/s/GPU" if steady_state_sps is not None else "N/A (1 epoch)"
    es_str = (
        f"{scaling_efficiency:.2f}% (T_1={baseline_t1:.3f}s)"
        if scaling_efficiency is not None
        else "N/A (pass baseline_t1 for 1 GPU, 1 epoch)"
    )
    es_matched_str = (
        f"{matched_epoch_efficiency:.2f}% (T_1,E={baseline_t1_same_epochs:.3f}s)"
        if matched_epoch_efficiency is not None
        else "N/A"
    )

    print("\n" + "=" * 64)
    print(f"SERIES SUMMARY ({model_name} | N={world_size} GPUs | {num_epochs} Epochs)")
    print(f"Total Series Wall Time (Train + Val + I/O): {total_series_time:.3f}s")
    print(f"Total Pure Training Time (T_{world_size}):            {total_train_series_time:.3f}s")
    print(f"Mean Throughput (All Epochs):               {mean_sps:.2f} samples/s/GPU")
    print(f"Steady-State Throughput (Epochs 2..{num_epochs}):       {steady_str}")
    print(f"Scaling Efficiency Es [100*T_1/(N*T_N)]:     {es_str}")
    print(f"Matched-Epoch Efficiency [100*T_1,E/(N*T_N)]:{es_matched_str}")
    print("=" * 64)

    summary_df = pd.DataFrame([{
        'model': model_name,
        'num_gpus': world_size,
        'num_epochs': num_epochs,
        'global_batch_size': global_batch_size,
        'total_series_time_s': round(total_series_time, 4),
        'total_train_time_tn_s': round(total_train_series_time, 4),
        "baseline_t1_1epoch_s": round(baseline_t1, 4) if baseline_t1 is not None else math.nan,
        'scaling_efficiency_pct': round(scaling_efficiency, 2) if scaling_efficiency else None,
        "baseline_t1_same_epoch_s": (
            round(baseline_t1_same_epochs, 4) if baseline_t1_same_epochs is not None else math.nan
        ),
        "matched_epoch_efficiency_pct": (
            round(matched_epoch_efficiency, 2) if matched_epoch_efficiency is not None else math.nan
        ),
        'mean_samples_per_sec_per_gpu': round(mean_sps, 2),
        'steady_state_samples_per_sec_per_gpu': (
            round(steady_state_sps, 2) if steady_state_sps is not None else math.nan
        ),
    }])

    return summary_df

# roofline model utilities (Williams et al., 2009)
def get_gpu_roofline_specs(device: torch.device, world_size: int, is_polaris=True) -> dict:
    """
    Returns theoretical hardware ceilings for Roofline analysis:
      - peak_tflops_fp16_tc: Peak Tensor Core FP16/BF16 Compute (TFLOP/s)
      - peak_tflops_fp32:    Peak FP32 Compute (TFLOP/s)
      - peak_mem_bw_gbs:     Peak HBM Memory Bandwidth (GB/s)
      - inter_gpu_bw_gbs:    Unidirectional/Bidirectional Interconnect BW (GB/s)
      - ridge_point_tc:      I_ridge = Peak Compute / Peak Mem BW (FLOPs/Byte)
    new
    Returns theoretical hardware ceilings for Roofline analysis:
      - peak_tflops_tc:    Peak Tensor Core / XMX FP16/BF16/TF32 Compute (TFLOP/s)
      - peak_tflops_fp32:  Peak non-matrix FP32 Compute (TFLOP/s)
      - peak_mem_bw_gbs:   Peak HBM Memory Bandwidth per GPU (GB/s)
      - inter_gpu_bw_gbs:  Inter-GPU / inter-tile interconnect bandwidth (GB/s)
      - ridge_point_tc:    I_ridge = Peak Compute / Peak Mem BW (FLOPs/Byte)
    """
    cuda_ok = is_polaris and torch.cuda.is_available()
    xpu_ok = (not is_polaris) and hasattr(torch, "xpu") and torch.xpu.is_available()

    if not (cuda_ok or xpu_ok):
        return {
            "gpu_name": "CPU",
            "peak_tflops_tc": 1.0,
            "peak_tflops_fp32": 0.5,
            "peak_mem_bw_gbs": 50.0,
            "inter_gpu_bw_gbs": 0.0,
            "ridge_point_tc": 20.0,
        }

    if is_polaris:
        gpu_name = torch.cuda.get_device_name(device)
        props = torch.cuda.get_device_properties(device)
    else:
        gpu_name = torch.xpu.get_device_name(device)
        props = torch.xpu.get_device_properties(device)

    # hardware database
    """
    peak_tflops_tc:   FP16/TF32 Tensor Core (TC) dense peak (TFLOP/s)
    peak_tflops_fp32: Non-TC FP32 peak (TFLOP/s)
    peak_mem_bw_gbs:  Peak memory bandwidth GB/s
    inter_gpu_bw_gbs: Inter GPU bandwidth GB/s
    """
    if "A100" in gpu_name:
        peak_tflops_tc = 312.0
        peak_tflops_fp32 = 19.5
        peak_mem_bw_gbs = 1555.0
        inter_gpu_bw_gbs = 600.0 if world_size > 1 else 0.0
    elif "Data Center GPU Max" in gpu_name or "Max 1550" in gpu_name or "PVC" in gpu_name:
        peak_tflops_tc = 839.0
        peak_tflops_fp32 = 52.4
        peak_mem_bw_gbs = 3276.8
        inter_gpu_bw_gbs = 424.0 if world_size > 1 else 200.0
    else:
        sm_count = getattr(props, "multi_processor_count", 64)
        peak_tflops_fp32 = (sm_count * 128 * 1.4e9 * 2) / 1e12
        peak_tflops_tc = peak_tflops_fp32 * 8.0
        peak_mem_bw_gbs = 1000.0
        inter_gpu_bw_gbs = 300.0 if world_size > 1 else 0.0

    ridge_point_tc = (peak_tflops_tc * 1e12) / (peak_mem_bw_gbs * 1e9)

    return {
        "gpu_name": gpu_name,
        "peak_tflops_tc": peak_tflops_tc,
        "peak_tflops_fp32": peak_tflops_fp32,
        "peak_mem_bw_gbs": peak_mem_bw_gbs,
        "inter_gpu_bw_gbs": inter_gpu_bw_gbs,
        "ridge_point_tc": ridge_point_tc,
    }


# profile step flops and bytes (Williams et al., 2009)
def profile_step_flops_and_bytes(
    model: nn.Module,
    sample_batch,
    loss_fn: nn.Module,
    device: torch.device,
    use_amp: bool = True
) -> dict:
    """
    Profiles for training step (Forward + Backward) using PyTorch FlopCounterMode
    to obtain exact FLOPs per sample and estimates HBM memory traffic & gradient
    communication payload for Roofline modeling.
    """
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    # unpack sample batch depending on loader structure (x, y) or (x, y, mask)
    if isinstance(sample_batch, (list, tuple)):
        x = sample_batch[0].to(device, non_blocking=True)
        y = sample_batch[1].to(device, non_blocking=True)
        mask = sample_batch[2].to(device, non_blocking=True) if len(sample_batch) > 2 else None
    else:
        raise ValueError("Unexpected batch structure from train_loader")

    batch_n = max(int(x.shape[0]), 1)
    bytes_per_elem = 2 if use_amp else 4
    amp_device_type = "xpu" if device.type == "xpu" else ("cuda" if device.type == "cuda" else "cpu")

    # measure forward + backward FLOPs
    flop_counter = FlopCounterMode(display=False)
    with flop_counter:
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            preds = raw_model(x)
            loss = loss_fn(preds, y, mask) if mask is not None else loss_fn(preds, y)
        loss.backward()

    raw_model.zero_grad(set_to_none=True)
    raw_model.train(was_training)

    total_batch_flops = flop_counter.get_total_flops()
    flops_per_sample = total_batch_flops / batch_n

    # memory traffic estimation (HBM reads/writes per sample):
    # input + output + intermediate activation Read/Writes + Parameter Reads + Adam Optimizer States (12B/param)
    param_count = sum(p.numel() for p in raw_model.parameters())
    param_bytes = param_count * 4  # Master weights in FP32
    grad_bytes = param_count * bytes_per_elem

    # estimate activation memory footprint via hook
    act_elements = 0
    hooks = []

    def _act_hook(_, __, output):
        nonlocal act_elements
        if torch.is_tensor(output):
            act_elements += output.numel()
        elif isinstance(output, (tuple, list)):
            act_elements += sum(o.numel() for o in output if torch.is_tensor(o))

    for m in raw_model.modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(_act_hook))

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        _ = raw_model(x[:1])

    for h in hooks:
        h.remove()

    # forward reads/writes + backward reads/writes (~3x activation volume) + Input/Target IO
    io_bytes_per_sample = (x[:1].numel() + y[:1].numel()) * 4
    act_bytes_per_sample = act_elements * bytes_per_elem * 3.0
    # weight + optimizer state traffic amortized across local batch
    weight_opt_bytes_per_sample = (param_bytes * 4.0) / batch_n  # W_fp32 + W_fp16 + Grad + Momentum + Variance

    mem_bytes_per_sample = io_bytes_per_sample + act_bytes_per_sample + weight_opt_bytes_per_sample
    arithmetic_intensity = flops_per_sample / max(mem_bytes_per_sample, 1.0)

    # ring all reduce volume per GPU per step: 2 * ((N - 1) / N) * grad_bytes
    return {
        "flops_per_sample": flops_per_sample,
        "mem_bytes_per_sample": mem_bytes_per_sample,
        "arithmetic_intensity": arithmetic_intensity,
        "param_count": param_count,
        "grad_bytes_per_step": grad_bytes,
    }

# compute epoch roofline metrics (Williams et al., 2009)
def compute_epoch_roofline_metrics(
    local_samples: float,
    train_time_s: float,
    num_steps: int,
    world_size: int,
    profile_stats: dict,
    hw_specs: dict
) -> dict:
    """
    Computes Williams et al. (2009) Roofline performance, ceilings, bound regime,
    and multi-GPU inter-GPU communication degradation for a single epoch.
    """
    ai = profile_stats["arithmetic_intensity"]
    total_local_flops = local_samples * profile_stats["flops_per_sample"]
    total_local_bytes = local_samples * profile_stats["mem_bytes_per_sample"]

    # calc attained per GPU performance (TFLOP/s) & cluster aggregate performance
    attained_tflops_per_gpu = (total_local_flops / max(train_time_s, 1e-9)) / 1e12
    attained_cluster_tflops = attained_tflops_per_gpu * world_size

    # calc single GPU Roofline ceilings (Williams et al. Eq. 1)
    # memory-bound ceiling = Peak Memory BW (GB/s) * AI (FLOPs/Byte) -> GFLOP/s -> /1000 for TFLOP/s
    mem_ceiling_tflops = (hw_specs["peak_mem_bw_gbs"] * ai) / 1000.0
    compute_ceiling_tflops = hw_specs["peak_tflops_tc"]
    single_gpu_roofline_tflops = min(compute_ceiling_tflops, mem_ceiling_tflops)

    # attained memory bandwidth (GB/s)
    attained_mem_bw_gbs = (total_local_bytes / max(train_time_s, 1e-9)) / 1e9

    # calc inter-GPU communication line & multi-GPU effective Roofline
    if world_size > 1 and hw_specs["inter_gpu_bw_gbs"] > 0:
        # ring all reduce bytes transferred per GPU per step
        ring_factor = 2.0 * (world_size - 1) / world_size
        total_comm_bytes = num_steps * ring_factor * profile_stats["grad_bytes_per_step"]
        est_comm_time_s = total_comm_bytes / (hw_specs["inter_gpu_bw_gbs"] * 1e9)

        # inter-GPU communication ceiling: Max TFLOP/s sustainable if bottlenecked by NVLink/Fabric
        # comm intensity (I_comm) = Total FLOPs / Total Inter-GPU Comm Bytes
        comm_intensity = total_local_flops / max(total_comm_bytes, 1.0)
        inter_gpu_comm_ceiling_tflops = (hw_specs["inter_gpu_bw_gbs"] * comm_intensity) / 1000.0

        # combined multi-GPU Roofline ceiling (Compute/HBM ceiling degraded by Comm overhead)
        ideal_compute_time_s = (total_local_flops / 1e12) / max(single_gpu_roofline_tflops, 1e-9)
        multi_gpu_roofline_tflops = (total_local_flops / 1e12) / max(
            ideal_compute_time_s + est_comm_time_s, 1e-9
        )
        comm_overhead_pct = (est_comm_time_s / max(train_time_s, 1e-9)) * 100.0
    else:
        total_comm_bytes = 0.0
        est_comm_time_s = 0.0
        comm_intensity = float("inf")
        inter_gpu_comm_ceiling_tflops = single_gpu_roofline_tflops
        multi_gpu_roofline_tflops = single_gpu_roofline_tflops
        comm_overhead_pct = 0.0

    # determine bottleneck regime
    ceilings = {
        "Memory-Bound (HBM)": mem_ceiling_tflops,
        "Compute-Bound (TensorCore)": compute_ceiling_tflops,
    }
    if world_size > 1:
        ceilings["Comm-Bound (Inter-GPU)"] = inter_gpu_comm_ceiling_tflops
    bottleneck_regime = min(ceilings, key=ceilings.get)

    active_roofline = multi_gpu_roofline_tflops if world_size > 1 else single_gpu_roofline_tflops
    roofline_efficiency_pct = (attained_tflops_per_gpu / max(active_roofline, 1e-9)) * 100.0
    peak_compute_util_pct = (attained_tflops_per_gpu / max(compute_ceiling_tflops, 1e-9)) * 100.0
    peak_membw_util_pct = (attained_mem_bw_gbs / max(hw_specs["peak_mem_bw_gbs"], 1e-9)) * 100.0

    return {
        "Arithmetic_Intensity_FLOPs_Byte": round(ai, 2),
        "Ridge_Point_FLOPs_Byte": round(hw_specs["ridge_point_tc"], 2),
        "Attained_TFLOPS_Per_GPU": round(attained_tflops_per_gpu, 3),
        "Attained_Cluster_TFLOPS": round(attained_cluster_tflops, 3),
        "Mem_Ceiling_TFLOPS": round(mem_ceiling_tflops, 3),
        "Compute_Ceiling_TFLOPS": round(compute_ceiling_tflops, 3),
        "Single_GPU_Roofline_TFLOPS": round(single_gpu_roofline_tflops, 3),
        "InterGPU_Comm_Ceiling_TFLOPS": round(inter_gpu_comm_ceiling_tflops, 3),
        "Multi_GPU_Roofline_TFLOPS": round(multi_gpu_roofline_tflops, 3),
        "Attained_Mem_BW_GBs": round(attained_mem_bw_gbs, 2),
        "Peak_Mem_BW_GBs": round(hw_specs["peak_mem_bw_gbs"], 2),
        "InterGPU_BW_GBs": round(hw_specs["inter_gpu_bw_gbs"], 2),
        "Est_Comm_Time_s": round(est_comm_time_s, 4),
        "Comm_Overhead_Pct": round(comm_overhead_pct, 2),
        "Roofline_Efficiency_Pct": round(roofline_efficiency_pct, 2),
        "Peak_Compute_Util_Pct": round(peak_compute_util_pct, 2),
        "Peak_MemBW_Util_Pct": round(peak_membw_util_pct, 2),
        "Bottleneck_Regime": bottleneck_regime,
    }

# series level roofline summary (Williams et al., 2009)
def series_level_roofline_summary(
    epoch_roofline_records: list,
    total_train_series_time: float,
    total_series_time: float,
    num_epochs: int,
    world_size: int,
    global_batch_size: int,
    local_samples_per_epoch: float,
    profile_stats: dict,
    hw_specs: dict,
    run_label: str | None = None
) -> pd.DataFrame:
    """
    Aggregates series-level Roofline metrics across all epochs (both pure training
    series time and end-to-end wall-clock series time including validation/IO).
    """
    df_ep = pd.DataFrame(epoch_roofline_records)

    total_series_local_flops = local_samples_per_epoch * num_epochs * profile_stats["flops_per_sample"]
    total_series_local_bytes = local_samples_per_epoch * num_epochs * profile_stats["mem_bytes_per_sample"]

    # train-only series sustained performance vs Total wall-clock series performance
    train_series_tflops_gpu = (total_series_local_flops / max(total_train_series_time, 1e-9)) / 1e12
    total_series_tflops_gpu = (total_series_local_flops / max(total_series_time, 1e-9)) / 1e12

    train_series_membw_gbs = (total_series_local_bytes / max(total_train_series_time, 1e-9)) / 1e9
    total_series_membw_gbs = (total_series_local_bytes / max(total_series_time, 1e-9)) / 1e9

    mean_multi_roofline = df_ep["Multi_GPU_Roofline_TFLOPS"].mean()
    mean_single_roofline = df_ep["Single_GPU_Roofline_TFLOPS"].mean()
    ref_ceiling = mean_multi_roofline if world_size > 1 else mean_single_roofline

    label = run_label or f"{hw_specs['gpu_name']}_{world_size}gpu"

    return pd.DataFrame([{
        "hardware": label,
        "GPU_Architecture": hw_specs["gpu_name"],
        "Num_GPUs": world_size,
        "Global_Batch_Size": global_batch_size,
        "Num_Epochs": int(num_epochs),
        "Arithmetic_Intensity_FLOPs_Byte": profile_stats["arithmetic_intensity"],
        "Ridge_Point_FLOPs_Byte": hw_specs["ridge_point_tc"],
        "FLOPs_Per_Sample_GFLOP": profile_stats["flops_per_sample"] / 1e9,
        "Mem_Bytes_Per_Sample_MB": profile_stats["mem_bytes_per_sample"] / 1e6,
        "Single_GPU_Roofline_Ceiling_TFLOPS": mean_single_roofline,
        "Multi_GPU_Roofline_Ceiling_TFLOPS": mean_multi_roofline,
        "InterGPU_Comm_Ceiling_TFLOPS": df_ep["InterGPU_Comm_Ceiling_TFLOPS"].mean(),
        "Peak_Compute_Ceiling_TFLOPS": hw_specs["peak_tflops_tc"],
        "Peak_Mem_BW_Ceiling_GBs": hw_specs["peak_mem_bw_gbs"],
        "InterGPU_BW_Ceiling_GBs": hw_specs["inter_gpu_bw_gbs"],
        "Train_Series_Attained_TFLOPS_Per_GPU": train_series_tflops_gpu,
        "Train_Series_Cluster_TFLOPS": train_series_tflops_gpu * world_size,
        "Total_Series_Attained_TFLOPS_Per_GPU": total_series_tflops_gpu,
        "Train_Series_Mem_BW_GBs": train_series_membw_gbs,
        "Total_Series_Mem_BW_GBs": total_series_membw_gbs,
        "Mean_Roofline_Efficiency_Pct": (train_series_tflops_gpu / max(ref_ceiling, 1e-9)) * 100.0,
        "Train_Series_Roofline_Efficiency_Pct": (train_series_tflops_gpu / max(ref_ceiling, 1e-9)) * 100.0,
        "Total_Series_Roofline_Efficiency_Pct": (total_series_tflops_gpu / max(ref_ceiling, 1e-9)) * 100.0,
        "Total_Est_Comm_Time_s": df_ep["Est_Comm_Time_s"].sum(),
        "Mean_Comm_Overhead_Pct": df_ep["Comm_Overhead_Pct"].mean(),
        "Dominant_Bottleneck": df_ep["Bottleneck_Regime"].mode()[0],
    }])

# get model parameters for concurrency and network metrics (Ben-Nun & Hoefler, 2019)
def get_model_parameter_size(model):
    """Calculates total model parameters and gradient size in bytes."""
    total_params = sum(p.numel() for p in model.parameters())
    # assuming FP32 or AMP (FP16/BF16 mixed precision gradients)
    # for standard Adam with master weights in FP32 + gradients,
    # size depends on precision.
    param_size_bytes = total_params * 4  # FP32 bytes per parameter
    return total_params, param_size_bytes

# compute logp time for concurrency and network metrics (Ben-Nun & Hoefler, 2019)
def compute_logp_allreduce_time(model_bytes, world_size, inter_gpu_bw_gbs, latency_us=5.0):
    """
    Estimates theoretical Allreduce communication time using the LogP/LogGP model
    from Ben-Nun & Hoefler (2019), accounting for ring/tree-based Allreduce scaling:
    T_comm >= L * log2(P) + 2 * m * ((P - 1) / P) * (1 / BW)
    """
    if world_size <= 1:
        return 0.0

    latency_s = latency_us * 1e-6
    # ring/tree Allreduce message transfer cost for size m bytes across P GPUs
    bw_bytes_per_sec = inter_gpu_bw_gbs * 1e9
    # stop zero division issue if zero
    bw_bytes_per_sec = 1e-10 if bw_bytes_per_sec == 0.0 else bw_bytes_per_sec
    transfer_time = 2.0 * model_bytes * ((world_size - 1) / world_size) / bw_bytes_per_sec
    logp_time = (np.log2(world_size) * latency_s) + transfer_time
    return logp_time

# compute concurrency for concurrency and network metrics (Ben-Nun & Hoefler, 2019)
def compute_concurrency_and_overlap_metrics(
    train_time_s,
    comp_time_s,
    comm_time_s,
    model_bytes,
    world_size,
    inter_gpu_bw_gbs
):
    """
    Computes computation-communication overlap and network bottleneck metrics
    based on Ben-Nun & Hoefler (2019).
    """
    if world_size <= 1:
        return {
            'Model_Parameter_Size_MB': round(model_bytes / 1e6, 2),
            'Comm_Volume_Per_Step_MB': 0.0,
            'Est_LogP_Comm_Time_s': 0.0,
            'Attained_Comm_Time_s': 0.0,
            'Computation_Comm_Overlap_Pct': 100.0,
            'Comm_to_Comp_Ratio': 0.0,
            'Effective_InterGPU_BW_GBs': 0.0,
            'Network_Bottleneck_Regime': 'Compute-Bound (Single-GPU)'
        }

    comm_vol_per_step_mb = (model_bytes * 2.0 * ((world_size - 1) / world_size)) / 1e6
    est_logp_comm_time = compute_logp_allreduce_time(model_bytes, world_size, inter_gpu_bw_gbs)

    # if measured comm_time is not separately profiled, estimate via overlap model:
    # Total step time under overlap = max(comp_time, comm_time) + exposed_comm_time
    # Here we derive overlap ratio omega:
    if comm_time_s > 0:
        overlapped_time = max(0.0, (comp_time_s + comm_time_s) - train_time_s)
        overlap_pct = min(100.0, (overlapped_time / comm_time_s) * 100.0)
    else:
        overlap_pct = 100.0
        comm_time_s = est_logp_comm_time

    comm_to_comp_ratio = comm_time_s / max(comp_time_s, 1e-6)
    effective_bw = (model_bytes * 2.0 * ((world_size - 1) / world_size)) / max(comm_time_s, 1e-6) / 1e9

    # network regime classification from Ben-Nun & Hoefler taxonomy
    if comm_to_comp_ratio > 1.0:
        regime = "Network-Bound (Communication Dominant)"
    elif effective_bw < (inter_gpu_bw_gbs * 0.3):
        regime = "Latency-Bound / Serialization Bottleneck"
    else:
        regime = "Computation-Bound / Well-Overlapped"

    return {
        'Model_Parameter_Size_MB': round(model_bytes / 1e6, 2),
        'Comm_Volume_Per_Step_MB': round(comm_vol_per_step_mb, 2),
        'Est_LogP_Comm_Time_s': round(est_logp_comm_time, 4),
        'Attained_Comm_Time_s': round(comm_time_s, 4),
        'Computation_Comm_Overlap_Pct': round(overlap_pct, 2),
        'Comm_to_Comp_Ratio': round(comm_to_comp_ratio, 4),
        'Effective_InterGPU_BW_GBs': round(effective_bw, 2),
        'Network_Bottleneck_Regime': regime
    }
