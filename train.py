# regular train, validate, test
import time
import torch
import random
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from loss_functions import SuiteLoss

def set_eval_metrics(mse=0.0, mae=0.0, psnr=0.0, ssim=0.0):
    return {'mse': mse, 'mae': mae, 'psnr': psnr, 'ssim': ssim}

# spectrum energy svd target filter
def filter_target_by_svd_energy(target_tensor, device, threshold=10e-5):
    """
    Filters a target image tensor [B, 1, H, W] based on SVD relative energy.
    Zeroes out modes that fall below the relative energy threshold.
    """
    # squeeze channel to have batch size 2d shape [B, H, W]
    original_shape = target_tensor.shape
    img_np = target_tensor.squeeze(1).detach().cpu().numpy()

    # compute SVD
    U, s, Vt = np.linalg.svd(img_np, full_matrices=False)

    # calculate relative energy spectrum
    energy = s**2
    # sum along singular value axis -1, keep dimensions for broadcasting
    total_energy = np.sum(energy, axis=-1, keepdims=True)
    relative_energy = energy / total_energy

    # create mask based on threshold and zero out low-energy singular values
    valid_mask = relative_energy > threshold
    s_filtered = s.copy()
    s_filtered[~valid_mask] = 0.0  # Keep only high energy modes

    # reconstruct image from filtered singular values
    img_filtered = np.matmul(U * s_filtered[:, np.newaxis, :], Vt)

    # convert back to PyTorch tensor with original channel/batch shapes
    filtered_tensor = torch.from_numpy(img_filtered).to(device, target_tensor.dtype)
    # reshape back to [B, 1, H, W]
    return filtered_tensor.view(original_shape)

def train_fn(loader, model, optimizer, loss_fn, scaler, device, svd_filter=False):
    # For progress bar
    loop = tqdm(loader)
    losses = []
    running_loss = 0.0

	# report loss shows test performance benchmark
    rpt_loss_fn = nn.MSELoss()

    model.train()

    for batch_idx, (data, targets) in enumerate(loop):

        data, targets = data.to(device=device), targets.to(device=device)

        # The mask is included in the inputs, so we need to separate it out
        mask = data[:, 0:1, :, :]


        # forward (Float 16 training), changed this like DDPM
        #with torch.amp.autocast(device, dtype=torch.bfloat16):
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            if svd_filter: targets = filter_target_by_svd_energy(targets, device)
            predictions = model(data)
            loss = loss_fn(predictions, targets, mask=mask)

        # direct backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

		# report loss using mse
        rpt_loss = rpt_loss_fn(predictions, targets)

        # calculate running loss
        running_loss = (running_loss * batch_idx + rpt_loss.item()) / (batch_idx + 1)

        loop.set_postfix(loss=running_loss)

    return running_loss

def val_fn(loader, model, loss_fn, device):
    loop = tqdm(loader)
    losses = []

    # Set the model to evaluation mode
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(loop):
            data, targets = data.to(device=device), targets.to(device=device)

            # match training precision for validation
            #with torch.amp.autocast(device, dtype=torch.bfloat16):
            with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                predictions = model(data)
                loss = loss_fn(predictions, targets)

            running_loss = (running_loss * batch_idx + loss.item()) / (batch_idx + 1)

            loop.set_postfix(loss=running_loss)

    return running_loss

def suite_val_fn(loader, model, suite_loss, device, b_diffusion=False):
    fmt = "{desc}: {postfix}"
    loop = tqdm(loader, desc="Metrics", bar_format=fmt)
    running_metrics = set_eval_metrics()
    start_time = time.perf_counter()
    batch_size = 0

    # Set the model to evaluation mode
    model.eval()

    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(loop):
            data, targets = data.to(device=device), targets.to(device=device)
            batch_size += data.shape[0]

            if b_diffusion:
                pred = model.predict(data)
            else:
                pred = model(data)

            mse, mae, psnr, ssim = suite_loss(pred, targets)
            batch_metrics = set_eval_metrics(mse=mse.item(), mae=mae.item(), psnr=psnr.item(),
                                             ssim=ssim.item())

            for key in running_metrics:
                running_metrics[key] = (running_metrics[key] * batch_idx + batch_metrics[key]) / (batch_idx + 1)

            loop.set_postfix(
                mse=running_metrics['mse'],
                mae=running_metrics['mae'],
                pnsr=running_metrics['psnr'],
                ssim=running_metrics['ssim']
            )

    # inference time cost
    stop_time = time.perf_counter()
    inference_cost = (stop_time - start_time) / batch_size

    # Set the model back to training mode
    model.train()

    return running_metrics, inference_cost
