# Loss Functions
import numpy as np
import torch
import torch.nn as nn
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric

class SuiteLoss(nn.Module):
    def __init__(self):
        super(SuiteLoss, self).__init__()
        
    def forward(self, predicted, target):
        mse = torch.mean(torch.square(predicted - target))
        mae = torch.mean(torch.abs(predicted - target))
        
        pred_np = predicted.detach().cpu().numpy()
        tgt_np = target.detach().cpu().numpy()
        psnr_list = []
        ssim_list = []

        for i in range(pred_np.shape[0]):
            img_p = pred_np[i]
            img_t = tgt_np[i]

            # if greyscale drop channel
            if img_p.shape[0] == 1:
                img_p = img_p.squeeze(0)
                img_t = img_t.squeeze(0)
                
                psnr_val = psnr_metric(img_p, img_t, data_range=1.0)
                ssim_val = ssim_metric(img_p, img_t, data_range=1.0)
                
            # rgb channels: channels on 0 axis
            else:
                psnr_val = psnr_metric(img_p, img_t, data_range=1.0)
                ssim_val = ssim_metric(img_p, img_t, data_range=1.0, channel_axis=0)
            
            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)

        # avg psnr and ssim
        avg_psnr = torch.tensor(np.mean(psnr_list), device=predicted.device)
        avg_ssim = torch.tensor(np.mean(ssim_list), device=predicted.device)
                
        return mse, mae, avg_psnr, avg_ssim
    
class MaskedL2Loss(nn.Module):
    def __init__(self):
        super(MaskedL2Loss, self).__init__()

    def forward(self, predicted, target, mask=None, color_mask=None):
        # Compute element-wise squared difference
        squared_diff = torch.pow(predicted - target, 2)

        # Default to a mask of ones if no mask is provided
        if mask is None:
            mask = torch.ones_like(target)


        # Convert mask to boolean
        mask = mask.bool()

        # Error checking: ensure that mask only contains 0s and 1s
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Mask must only contain 0s and 1s")


        # If rgb_mask is provided, convert it to boolean and combine with mask
        if color_mask is not None:
            color_mask = color_mask >= 0
            full_mask = mask & color_mask
        else:
            full_mask = mask

        # Apply the mask
        masked_squared_diff = squared_diff * full_mask

        # Compute the sum of the squared differences
        sum_squared_diff = torch.sum(masked_squared_diff)

        # Compute the mean of the loss function with numerical stability
        loss = sum_squared_diff / torch.sum(full_mask) + 1e-8

        return loss

class L2Loss(nn.Module):
    def __init__(self):
        super(L2Loss, self).__init__()

    def forward(self, predicted, target):
        # Compute element-wise squared difference
        squared_diff = torch.pow(predicted - target, 2)

        # Compute the sum of the squared differences
        sum_squared_diff = torch.sum(squared_diff)

        # Compute the mean of the loss function
        loss = sum_squared_diff / predicted.numel()

        return loss

class MaskedL1Loss(nn.Module):

    def __init__(self):
        super(MaskedL1Loss, self).__init__()

    def forward(self, predicted, target, mask=None, color_mask=None):
        # Compute element-wise absolute difference
        abs_diff = torch.abs(predicted - target)

        # Default to a mask of ones if no mask is provided
        if mask is None:
            mask = torch.ones_like(target)

        # Convert mask to boolean
        mask = mask.bool()

        # Error checking: ensure that mask only contains 0s and 1s
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Mask must only contain 0s and 1s")

        # If rgb_mask is provided, convert it to boolean and combine with mask
        if color_mask is not None:
            color_mask = color_mask.bool()  # Convert color_mask to boolean
            full_mask = mask & color_mask
        else:
            full_mask = mask

        # Apply the mask
        masked_abs_diff = abs_diff * full_mask

        # Compute the sum of the absolute differences
        sum_abs_diff = torch.sum(masked_abs_diff)

        # Compute the mean of the loss function
        loss = sum_abs_diff / torch.sum(full_mask)

        return loss


class L1Loss(nn.Module):

    def __init__(self):
        super(L1Loss, self).__init__()

    def forward(self, predicted, target,mask=None):
        # Compute element-wise absolute difference
        abs_diff = torch.abs(predicted - target)

        # Compute the mean of the absolute differences
        loss = torch.mean(abs_diff)

        return loss
