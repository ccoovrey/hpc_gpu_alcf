# hpc_metrics.py
import os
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

# roofline model utilities (Williams et al., 2009)
def get_gpu_roofline_specs(device: torch.device, world_size: int, is_polaris=True) -> dict:
    """
    Returns theoretical hardware ceilings for Roofline analysis:
      - peak_tflops_fp16_tc: Peak Tensor Core FP16/BF16 Compute (TFLOP/s)
      - peak_tflops_fp32:    Peak FP32 Compute (TFLOP/s)
      - peak_mem_bw_gbs:     Peak HBM Memory Bandwidth (GB/s)
      - inter_gpu_bw_gbs:    Unidirectional/Bidirectional Interconnect BW (GB/s)
      - ridge_point_tc:      I_ridge = Peak Compute / Peak Mem BW (FLOPs/Byte)
    """
    if (not torch.cuda.is_available() and is_polaris) or (not torch.xpu.is_available() and \
        not is_polaris):
        return {
            "gpu_name": "CPU",
            "peak_tflops_tc": 1.0,
            "peak_tflops_fp32": 0.5,
            "peak_mem_bw_gbs": 50.0,
            "inter_gpu_bw_gbs": 0.0,
            "ridge_point_tc": 20.0,
        }

    # cc
    #gpu_name = torch.cuda.get_device_name(device)
    #props = torch.cuda.get_device_properties(device)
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
    # Polaris from (ALCF, 2022), SM = streaming multiprocessor
    if "A100-SXM4-40GB" in gpu_name or "A100" in gpu_name:
        peak_tflops_tc = 312.0       # 108 SMs x 4 TC x 512 x 1.41 GHz / 1000
        peak_tflops_fp32 = 19.5      # 108 SMs x 64 cores x 2 FLOPs x 1.41 GHz / 1000
        peak_mem_bw_gbs = 1555.0     # 5 stacks x 1024 x 2.43e9 (GB/s)
        # NVLink: 12 links x 25 GB/s
        inter_gpu_bw_gbs = 600.0 if world_size > 1 else 0.0
    # Aurora from (Allcock et al., 2025) section 2
    elif "Intel Data Center GPU Max 1550":
        peak_tflops_tc = 839.0       # 128 X^e cores x 8 XMX: 512 x 1024/1000 x 1.6
        peak_tflops_fp32 = 52.4      # 128 X^e cores x 8 XMX: 32 x 1024/1000 x 1.6
        peak_mem_bw_gbs = 3276.8     # 8 HBM2e x 4 tiles x 1024/1000
        # 8 X^e link ports per gpu x 4 tiles: 53 GB/s x 8, 25 GB/s x 8
        inter_gpu_bw_gbs = 424.0 if world_size > 1 else 200.0
    else:
        # fallback analytical estimation from CUDA device properties
        peak_tflops_fp32 = (props.multi_processor_count * 128 * 1.4e9 * 2) / 1e12
        peak_tflops_tc = peak_tflops_fp32 * 8.0
        peak_mem_bw_gbs = 1000.0
        inter_gpu_bw_gbs = 300.0 if world_size > 1 else 0.0

    # Ridge Point (FLOPs/Byte) = Peak Compute (FLOP/s) / Peak Memory BW (Bytes/s)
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
    raw_model.eval()

    # unpack sample batch depending on loader structure (x, y) or (x, y, mask)
    if isinstance(sample_batch, (list, tuple)):
        x = sample_batch[0].to(device, non_blocking=True)
        y = sample_batch[1].to(device, non_blocking=True)
        mask = sample_batch[2].to(device, non_blocking=True) if len(sample_batch) > 2 else None
    else:
        raise ValueError("Unexpected batch structure from train_loader")

    batch_n = x.shape[0]
    bytes_per_elem = 2 if use_amp else 4  # FP16 AMP vs FP32

    # measure forward + backward FLOPs
    flop_counter = FlopCounterMode(display=False)
    with flop_counter:
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            preds = raw_model(x)
            loss = loss_fn(preds, y, mask) if mask is not None else loss_fn(preds, y)
        loss.backward()

    raw_model.zero_grad(set_to_none=True)
    raw_model.train()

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
    attained_tflops_per_gpu = (total_local_flops / train_time_s) / 1e12
    attained_cluster_tflops = attained_tflops_per_gpu * world_size

    # calc single GPU Roofline ceilings (Williams et al. Eq. 1)
    # memory-bound ceiling = Peak Memory BW (GB/s) * AI (FLOPs/Byte) -> GFLOP/s -> /1000 for TFLOP/s
    mem_ceiling_tflops = (hw_specs["peak_mem_bw_gbs"] * ai) / 1000.0
    compute_ceiling_tflops = hw_specs["peak_tflops_tc"]
    single_gpu_roofline_tflops = min(compute_ceiling_tflops, mem_ceiling_tflops)

    # attained memory bandwidth (GB/s)
    attained_mem_bw_gbs = (total_local_bytes / train_time_s) / 1e9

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
        ideal_compute_time_s = (total_local_flops / 1e12) / single_gpu_roofline_tflops
        multi_gpu_roofline_tflops = (total_local_flops / 1e12) / (ideal_compute_time_s + est_comm_time_s)
        comm_overhead_pct = (est_comm_time_s / train_time_s) * 100.0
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

    roofline_efficiency_pct = (attained_tflops_per_gpu / multi_gpu_roofline_tflops) * 100.0
    peak_compute_util_pct = (attained_tflops_per_gpu / compute_ceiling_tflops) * 100.0
    peak_membw_util_pct = (attained_mem_bw_gbs / hw_specs["peak_mem_bw_gbs"]) * 100.0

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
    hw_specs: dict
) -> pd.DataFrame:
    """
    Aggregates series-level Roofline metrics across all epochs (both pure training
    series time and end-to-end wall-clock series time including validation/IO).
    """
    df_ep = pd.DataFrame(epoch_roofline_records)

    total_series_local_flops = local_samples_per_epoch * num_epochs * profile_stats["flops_per_sample"]
    total_series_local_bytes = local_samples_per_epoch * num_epochs * profile_stats["mem_bytes_per_sample"]

    # train-only series sustained performance vs Total wall-clock series performance
    train_series_tflops_gpu = (total_series_local_flops / total_train_series_time) / 1e12
    total_series_tflops_gpu = (total_series_local_flops / total_series_time) / 1e12

    train_series_membw_gbs = (total_series_local_bytes / total_train_series_time) / 1e9
    total_series_membw_gbs = (total_series_local_bytes / total_series_time) / 1e9

    mean_multi_roofline = df_ep["Multi_GPU_Roofline_TFLOPS"].mean()
    mean_single_roofline = df_ep["Single_GPU_Roofline_TFLOPS"].mean()

    return pd.DataFrame([{
        "GPU_Architecture": hw_specs["gpu_name"],
        "Num_GPUs": world_size,
        "Global_Batch_Size": global_batch_size,
        "Num_Epochs": num_epochs,
        "Arithmetic_Intensity_FLOPs_Byte": round(profile_stats["arithmetic_intensity"], 2),
        "Ridge_Point_FLOPs_Byte": round(hw_specs["ridge_point_tc"], 2),
        "FLOPs_Per_Sample_GFLOP": round(profile_stats["flops_per_sample"] / 1e9, 3),
        "Mem_Bytes_Per_Sample_MB": round(profile_stats["mem_bytes_per_sample"] / 1e6, 3),
        "Single_GPU_Roofline_Ceiling_TFLOPS": round(mean_single_roofline, 3),
        "Multi_GPU_Roofline_Ceiling_TFLOPS": round(mean_multi_roofline, 3),
        "InterGPU_Comm_Ceiling_TFLOPS": round(df_ep["InterGPU_Comm_Ceiling_TFLOPS"].mean(), 3),
        "Peak_Compute_Ceiling_TFLOPS": round(hw_specs["peak_tflops_tc"], 2),
        "Peak_Mem_BW_Ceiling_GBs": round(hw_specs["peak_mem_bw_gbs"], 2),
        "InterGPU_BW_Ceiling_GBs": round(hw_specs["inter_gpu_bw_gbs"], 2),
        "Train_Series_Attained_TFLOPS_Per_GPU": round(train_series_tflops_gpu, 3),
        "Train_Series_Cluster_TFLOPS": round(train_series_tflops_gpu * world_size, 3),
        "Total_Series_Attained_TFLOPS_Per_GPU": round(total_series_tflops_gpu, 3),
        "Train_Series_Mem_BW_GBs": round(train_series_membw_gbs, 2),
        "Total_Series_Mem_BW_GBs": round(total_series_membw_gbs, 2),
        "Mean_Roofline_Efficiency_Pct": round(df_ep["Roofline_Efficiency_Pct"].mean(), 2),
        "Train_Series_Roofline_Efficiency_Pct": round((train_series_tflops_gpu / mean_multi_roofline) * 100.0, 2),
        "Total_Series_Roofline_Efficiency_Pct": round((total_series_tflops_gpu / mean_multi_roofline) * 100.0, 2),
        "Total_Est_Comm_Time_s": round(df_ep["Est_Comm_Time_s"].sum(), 4),
        "Mean_Comm_Overhead_Pct": round(df_ep["Comm_Overhead_Pct"].mean(), 2),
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
