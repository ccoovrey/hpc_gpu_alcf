# utils
import torch
import torch.nn as nn
import random
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from dataset import LiDARDataset, DualLiDARDataset
from dataset import (
    depth_transform,
    label_transform,
    incidence_transform,
    reflect_transform,
    intensity_transform,
)

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

# helper methods for layer activation in model
activations = {}
def get_activation(name):
    def hook(model, input, output):
        # detach and move to CPU to save GPU memory during analysis
        activations[name] = output.detach().cpu()
    return hook

def inspect_activations(model, sample_input, bool_ddpm=False, bool_fm=False):
    # register hooks for specific encoder and decoder layers
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Conv2d) or "down" in name or "up" in name:
            layer.register_forward_hook(get_activation(name))

    # run a single forward pass
    if bool_ddpm or bool_fm:
        # dummy time
        batch_size = sample_input.shape[0]
        dummy_time = torch.zeros(batch_size, device=sample_input.device, dtype=torch.long)

        # condition changes
        if bool_ddpm:
            h, w = sample_input.shape[2], sample_input.shape[3]
            plus_one_channel = torch.zeros((batch_size, 1, h, w), device=sample_input.device)
            final_input = torch.cat((sample_input, plus_one_channel), dim=1)
            _ = model(final_input, dummy_time)
        else:
            _ = model(sample_input, dummy_time)
    else:
        _ = model(sample_input)
    return activations

def create_features_target(mod_paths, scene, device):
	'''
	create features and target from input path and scene inputs:
	+ mod_paths - string for path inputs
	+ scene     - string for scene image png

	returns:
	+ features  - tensor of features
	+ target    - tensor of target
	'''
	depth_path = f"{mod_paths['test_depth_dir']}/{scene}.png"
	label_path = f"{mod_paths['test_label_dir']}/{scene}.png"
	inc_path = f"{mod_paths['test_incidence_dir']}/{scene}.png"
	mr_path = f"{mod_paths['test_reflect_dir']}/{scene}.png"
	tgt_path = f"{mod_paths['test_intensity_dir']}/{scene}.png"

	depth = depth_transform(Image.open(depth_path).convert('RGB')).unsqueeze(0).to(device=device)
	label = label_transform(Image.open(label_path).convert('RGB')).unsqueeze(0).to(device=device)
	incidence = incidence_transform(Image.open(inc_path).convert('RGB')).unsqueeze(0).to(device=device)
	mr = reflect_transform(Image.open(mr_path).convert('L')).unsqueeze(0).to(device=device)
	target = intensity_transform(Image.open(tgt_path).convert('L')).unsqueeze(0).to(device).detach().cpu()
	target_for_svd = target.squeeze(0).squeeze(0)
	features = torch.cat((depth, label, incidence, mr), dim=1)

	return features, target_for_svd

# calculate Energy Spectrum via SVD
def calculate_svd_energy(activation_tensor, bool_complex=False):
    """
    Treats the activation map [Batch, Channels, H, W] as a set of features.
    Computes SVD on flattened spatial dimensions to see energy distribution.
    """
    if bool_complex:
        dims = len(activation_tensor.shape)

        if dims == 4:
            # [Batch, Channels, H, W] -> Flatten spatial dimensions: [Batch * Channels, H * W]
            b, c, h, w = activation_tensor.shape
            flat_act = activation_tensor.reshape(-1, h * w).numpy()
        elif dims == 3:
            # [Batch, Sequence, Features] -> Flatten sequence: [Batch * Sequence, Features]
            b, s, f = activation_tensor.shape
            flat_act = activation_tensor.reshape(-1, f).numpy()
        elif dims == 2:
            # [Batch, Features] -> Use directly
            flat_act = activation_tensor.numpy()
        else:
            # fallback for unexpected 1D or > 4D tensors
            flat_act = activation_tensor.view(activation_tensor.shape[0], -1).numpy()
    else:
        b, c, h, w = activation_tensor.shape
        flat_act = activation_tensor.view(-1, h * w).numpy()

    # compute singular values
    _, s, _ = np.linalg.svd(flat_act, full_matrices=False)

    # energy is proportional to the square of singular values
    energy = s**2
    # normalize for relative spectrum
    relative_energy = energy / np.sum(energy)
    return relative_energy

def spectrum_energy_error(pred, target, band_len=21):
	'''
	creates low, mid and high frequency spectrum energy error
	using prediction spectra vs. target
	+ pred  -  prediction spectra
	+ target - target spectra

	frequency ranges are created to understand spectrum energy misalignment from
	the target in equal ranges using approximately 21 elements each

	returns:
	+ low_err  - lower wavenumbers in x-axis 0 to 20
	+ mid_err  - middle wavenumbers in x-axis 21 to 42
	+ high_err - higher wavenumbers in x-axis 43 +
	'''
	# target has similar length as prediction
	if len(target) != len(pred):
		end = min(len(pred), len(target))
		target = target[0:end]
		pred = pred[0:end]

	low_err = np.format_float_scientific(np.sqrt((1 / len(pred[0:band_len])) * np.sum((np.abs(target[0:band_len]) ** 2 - np.abs(pred[0:band_len]) ** 2) ** 2)),
										 precision=2)
	mid_err = np.format_float_scientific(np.sqrt((1 / len(pred[band_len:2*band_len])) * np.sum((np.abs(target[band_len:2*band_len]) ** 2 - np.abs(pred[band_len:2*band_len]) ** 2) ** 2)),
										precision=2)
	high_err = np.format_float_scientific(np.sqrt((1 / len(pred[2*band_len:])) * np.sum((np.abs(target[2*band_len:]) ** 2 - np.abs(pred[2*band_len:]) ** 2) ** 2)),
										 precision=2)

	return low_err, mid_err, high_err

def model_parameters(model_id, b_skitti, modality, tvs_set, blend=None, max_train=7500):
    '''
    Constructs number train, validation files and model name, from inputs:
    + model_id  - string for model id
    + b_skitti  - boolean whether skitti or not = voxelscape
    + modality  - string for physics modalities
    + tv_set    - train and validation set of number of images
    + blend     - percentage of blend of datasets
    + max_train - maximum amount of images on defined path, if tv_set is less changes name

    returns:
    + model_name = model_name contains different characteristics for appropriate saving of model
    + blending   = tuple of images for (skitti, vcscape)
    '''
    # blending percentage
    blend_dict = {
		"1pc": 0.01,
		"5pc": 0.05,
		"10pc": 0.10,
		"20pc": 0.20,
		"25pc": 0.25,
		"50pc": 0.50,
		"80pc": 0.80,
		 None: 1.00
	}

    # if train images in tvs_set < max_train then show the train / valid images in name
    #   if not then will be full amount and no need to show
    tv_name = f"{'' if tvs_set[0]==max_train else f"TR{tvs_set[0]}VL{tvs_set[1]}_"}"
    blend_name = f"{'' if blend==None else f"_{blend}"}"
    model_name = f"{model_id}_{tv_name}{'SKiTTI' if b_skitti else 'VScape'}{blend_name}_MOD_{modality}"
    if blend is None:
        blending = [(tvs_set[0], 0), (tvs_set[1], 0)] if b_skitti \
            else [(0, tvs_set[0]), (0, tvs_set[1])]
    else:
        blending = [(int(tvs_set[0]*blend_dict[blend]), int(tvs_set[0]*(1.0 - blend_dict[blend]))), \
                    (int(tvs_set[1]*blend_dict[blend]), int(tvs_set[1]*(1.0 - blend_dict[blend])))] \
        	if b_skitti else [(int(tvs_set[0]*(1.0 - blend_dict[blend])), \
            int(tvs_set[0]*blend_dict[blend])), (int(tvs_set[1]*(1.0 - blend_dict[blend])), \
            int(tvs_set[1]*blend_dict[blend]))]

    return model_name, blending

def save_checkpoint(state, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)

# based on modality defines number of in-channels
def get_in_channels(modality):
	if modality == 'D':
		return 3
	elif modality == 'DI':
		return 6
	elif modality == 'DL':
		return 6
	elif modality == 'DM':
		return 4
	elif modality == 'DLI':
		return 9
	elif modality == 'DLIM':
		return 10
	else:
		raise ValueError("Modality not supported!")

# return input mod_paths
def mod_paths(input_path):
	BASE_PATH = input_path

	# transformed datasets
	TRAIN_LABEL_DIR = f"{BASE_PATH}/Train/train_lidar_label"
	TRAIN_INTENSITY_DIR = f"{BASE_PATH}/Train/train_lidar_intensity"
	TRAIN_DEPTH_DIR = f"{BASE_PATH}/Train/train_lidar_depth"
	TRAIN_IANGLE_DIR = f"{BASE_PATH}/Train/train_lidar_incidence_mask"
	TRAIN_MR_DIR = f"{BASE_PATH}/Train/train_lidar_mr"
	VAL_LABEL_DIR = f"{BASE_PATH}/Val/val_lidar_label"
	VAL_INTENSITY_DIR = f"{BASE_PATH}/Val/val_lidar_intensity"
	VAL_DEPTH_DIR = f"{BASE_PATH}/Val/val_lidar_depth"
	VAL_IANGLE_DIR = f"{BASE_PATH}/Val/val_lidar_incidence_mask"
	VAL_MR_DIR = f"{BASE_PATH}/Val/val_lidar_mr"
	TEST_INTENSITY_DIR = f"{BASE_PATH}/Test/test_lidar_intensity"
	TEST_DEPTH_DIR = f"{BASE_PATH}/Test/test_lidar_depth"
	TEST_LABEL_DIR = f"{BASE_PATH}/Test/test_lidar_label"
	TEST_IANGLE_DIR = f"{BASE_PATH}/Test/test_lidar_incidence_mask"
	TEST_MR_DIR = f"{BASE_PATH}/Test/test_lidar_mr"

	# complete set for data loading
	ret_mod_paths = {"train_depth_dir": TRAIN_DEPTH_DIR,
		             "train_incidence_dir": TRAIN_IANGLE_DIR,
		             "train_label_dir": TRAIN_LABEL_DIR,
		             "train_reflect_dir": TRAIN_MR_DIR,
		             "train_intensity_dir": TRAIN_INTENSITY_DIR,
		             "val_depth_dir": VAL_DEPTH_DIR,
		             "val_incidence_dir": VAL_IANGLE_DIR,
		             "val_label_dir": VAL_LABEL_DIR,
		             "val_reflect_dir": VAL_MR_DIR,
		             "val_intensity_dir": VAL_INTENSITY_DIR,
		             "test_depth_dir": TEST_DEPTH_DIR,
		             "test_incidence_dir": TEST_IANGLE_DIR,
		             "test_label_dir": TEST_LABEL_DIR,
		             "test_reflect_dir": TEST_MR_DIR,
		             "test_intensity_dir": TEST_INTENSITY_DIR
		            }

	return ret_mod_paths

# return input for dual mod_paths for training and validation blending
def dual_mod_paths(skitti_path, vscape_path):

	# transformed datasets
	SKITTI_TRAIN_LABEL_DIR = f"{skitti_path}/Train/train_lidar_label"
	SKITTI_TRAIN_INTENSITY_DIR = f"{skitti_path}/Train/train_lidar_intensity"
	SKITTI_TRAIN_DEPTH_DIR = f"{skitti_path}/Train/train_lidar_depth"
	SKITTI_TRAIN_IANGLE_DIR = f"{skitti_path}/Train/train_lidar_incidence_mask"
	SKITTI_TRAIN_MR_DIR = f"{skitti_path}/Train/train_lidar_mr"
	VSCAPE_TRAIN_LABEL_DIR = f"{vscape_path}/Train/train_lidar_label"
	VSCAPE_TRAIN_INTENSITY_DIR = f"{vscape_path}/Train/train_lidar_intensity"
	VSCAPE_TRAIN_DEPTH_DIR = f"{vscape_path}/Train/train_lidar_depth"
	VSCAPE_TRAIN_IANGLE_DIR = f"{vscape_path}/Train/train_lidar_incidence_mask"
	VSCAPE_TRAIN_MR_DIR = f"{vscape_path}/Train/train_lidar_mr"
	SKITTI_VAL_LABEL_DIR = f"{skitti_path}/Val/val_lidar_label"
	SKITTI_VAL_INTENSITY_DIR = f"{skitti_path}/Val/val_lidar_intensity"
	SKITTI_VAL_DEPTH_DIR = f"{skitti_path}/Val/val_lidar_depth"
	SKITTI_VAL_IANGLE_DIR = f"{skitti_path}/Val/val_lidar_incidence_mask"
	SKITTI_VAL_MR_DIR = f"{skitti_path}/Val/val_lidar_mr"
	VSCAPE_VAL_LABEL_DIR = f"{vscape_path}/Val/val_lidar_label"
	VSCAPE_VAL_INTENSITY_DIR = f"{vscape_path}/Val/val_lidar_intensity"
	VSCAPE_VAL_DEPTH_DIR = f"{vscape_path}/Val/val_lidar_depth"
	VSCAPE_VAL_IANGLE_DIR = f"{vscape_path}/Val/val_lidar_incidence_mask"
	VSCAPE_VAL_MR_DIR = f"{vscape_path}/Val/val_lidar_mr"

	# complete set for data loading
	ret_mod_paths = {"train_depth_dir_skitti": SKITTI_TRAIN_DEPTH_DIR,
	                 "train_depth_dir_vscape": VSCAPE_TRAIN_DEPTH_DIR,
		             "train_incidence_dir_skitti": SKITTI_TRAIN_IANGLE_DIR,
		             "train_incidence_dir_vscape": VSCAPE_TRAIN_IANGLE_DIR,
		             "train_label_dir_skitti": SKITTI_TRAIN_LABEL_DIR,
		             "train_label_dir_vscape": VSCAPE_TRAIN_LABEL_DIR,
		             "train_reflect_dir_skitti": SKITTI_TRAIN_MR_DIR,
		             "train_reflect_dir_vscape": VSCAPE_TRAIN_MR_DIR,
		             "train_intensity_dir_skitti": SKITTI_TRAIN_INTENSITY_DIR,
		             "train_intensity_dir_vscape": VSCAPE_TRAIN_INTENSITY_DIR,
					 "val_depth_dir_skitti": SKITTI_VAL_DEPTH_DIR,
	                 "val_depth_dir_vscape": VSCAPE_VAL_DEPTH_DIR,
		             "val_incidence_dir_skitti": SKITTI_VAL_IANGLE_DIR,
		             "val_incidence_dir_vscape": VSCAPE_VAL_IANGLE_DIR,
		             "val_label_dir_skitti": SKITTI_VAL_LABEL_DIR,
		             "val_label_dir_vscape": VSCAPE_VAL_LABEL_DIR,
		             "val_reflect_dir_skitti": SKITTI_VAL_MR_DIR,
		             "val_reflect_dir_vscape": VSCAPE_VAL_MR_DIR,
		             "val_intensity_dir_skitti": SKITTI_VAL_INTENSITY_DIR,
		             "val_intensity_dir_vscape": VSCAPE_VAL_INTENSITY_DIR,
		            }

	return ret_mod_paths

# return output model and loss paths
def model_paths(output_path, model_name, hpc_comment):
    # old cc
    '''
	loss_path = f"{output_path}{model_name}_loss_{hpc_comment}.csv"
	hpc_scaling_path = f"{output_path}{model_name}_hpc_scaling_{hpc_comment}.csv"
	hpc_hardware_path = f"{output_path}{model_name}_hpc_hardware_{hpc_comment}.csv"
	'''
    common_metric_path = f"{output_path}{model_name}_{hpc_comment}"
    model_path = f"{output_path}{model_name}_model.pt"

    return common_metric_path, model_path

# based on modality inputs the correct modality input paths
def get_loaders(
    tvs_set,   # number of images in path: t=train, v=valid, s=test
	modality,  # 'D', 'DI', 'DL', 'DLI', 'DLIM', 'DR', 'DRLI' or 'DRLIM'
    dirs,      # Dictionary containing all possible paths
    batch_size,
    num_workers=4,
    pin_memory=True,
    sampler_artifacts=None
	):

	# Define which keys to extract based on the modality string
	if modality == 'D':
		keys = ['depth_dir', 'intensity_dir']
	elif modality == 'DI':
		keys = ['depth_dir', 'incidence_dir', 'intensity_dir']
	elif modality == 'DL':
		keys = ['depth_dir', 'label_dir', 'intensity_dir']
	elif modality == 'DM':
		keys = ['depth_dir', 'reflect_dir', 'intensity_dir']
	elif modality == 'DLI':
		keys = ['depth_dir', 'label_dir', 'incidence_dir', 'intensity_dir']
	elif modality == 'DLIM':
		keys = ['depth_dir', 'label_dir', 'incidence_dir', 'reflect_dir', 'intensity_dir']
	else:
		raise ValueError("Modality not supported!")

	def create_loader(subset_prefix, images, shuffle):
		# Filter the main 'dirs' dict for the specific subset and modality keys
		# Example: creates {'depth_dir': dirs['train_depth_dir'], ...}
		filtered_args = {k: dirs[f"{subset_prefix}_{k}"] for k in keys}

		ds = LiDARDataset(
			modality=modality,
			images=images,
			**filtered_args
		)

		return DataLoader(
			ds,
			batch_size=batch_size,
			num_workers=num_workers,
			pin_memory=pin_memory,
			shuffle=shuffle,
		)

	def create_multi_loader(subset_prefix, images, shuffle):
		# Filter the main 'dirs' dict for the specific subset and modality keys
		# Example: creates {'depth_dir': dirs['train_depth_dir'], ...}
		filtered_args = {k: dirs[f"{subset_prefix}_{k}"] for k in keys}

		ds = LiDARDataset(
			modality=modality,
			images=images,
			**filtered_args
		)

		sampler = DistributedSampler(ds, num_replicas=sampler_artifacts['world_size'],
								     rank=sampler_artifacts['global_rank'],
								     shuffle=shuffle
		)

		return DataLoader(ds, batch_size=batch_size, num_workers=num_workers,
			              pin_memory=pin_memory, shuffle=False,
						  sampler=sampler,
		), sampler

	if sampler_artifacts is None:
		train_loader = create_loader("train", tvs_set[0], shuffle=True)
		train_sampler = None
	else:
		train_loader, train_sampler = create_multi_loader("train", tvs_set[0],
                                                    shuffle=True)

	val_loader = create_loader("val", tvs_set[1], shuffle=False)
	test_loader = create_loader("test", tvs_set[2], shuffle=False)

	return train_loader, val_loader, test_loader, train_sampler

# based on modality inputs the correct modality blending input paths
def get_blending_loader(
    blending,  # (skitti number, vscape number)
	modality,  # 'D', 'DI', 'DL', 'DLI', 'DLIM'
    dirs,      # Dictionary containing all possible paths
    batch_size,
    num_workers=4,
    pin_memory=True,
	):

	# Define which keys to extract based on the modality string
	if modality == 'D':
		keys = ['depth_dir_skitti', 'depth_dir_vscape', 'intensity_dir_skitti',
                'intensity_dir_vscape']
	elif modality == 'DI':
		keys = ['depth_dir_skitti', 'depth_dir_vscape', 'incidence_dir_skitti',
                'incidence_dir_vscape', 'intensity_dir_skitti', 'intensity_dir_vscape']
	elif modality == 'DL':
		keys = ['depth_dir_skitti', 'depth_dir_vscape', 'label_dir_skitti', 'label_dir_vscape',
                'intensity_dir_skitti', 'intensity_dir_vscape']
	elif modality == 'DM':
		keys = ['depth_dir_skitti', 'depth_dir_vscape', 'reflect_dir_skitti', 'reflect_dir_vscape',
                'intensity_dir_skitti', 'intensity_dir_vscape']
	elif modality == 'DLI':
		keys = ['depth_dir_skitti', 'depth_dir_vscape', 'label_dir_skitti', 'label_dir_vscape',
                'incidence_dir_skitti', 'incidence_dir_vscape', 'intensity_dir_skitti',
                'intensity_dir_vscape']
	elif modality == 'DLIM':
		keys = ['depth_dir_skitti', 'depth_dir_vscape', 'label_dir_skitti', 'label_dir_vscape',
                'incidence_dir_skitti', 'incidence_dir_vscape', 'reflect_dir_skitti', 'reflect_dir_vscape',
                'intensity_dir_skitti', 'intensity_dir_vscape']
	else:
		raise ValueError("Modality not supported!")

	def create_loader(subset_prefix, blending_images, shuffle):
		# Filter the main 'dirs' dict for the specific subset and modality keys
		# Example: creates {'depth_dir': dirs['train_depth_dir'], ...}
		filtered_args = {k: dirs[f"{subset_prefix}_{k}"] for k in keys}

		# here is where blending magic is done with new class DualLiDARDataset
		ds = DualLiDARDataset(
			subset_prefix=subset_prefix,
			blending=blending_images,
			modality=modality,
			**filtered_args
		)

		return DataLoader(
			ds,
			batch_size=batch_size,
			num_workers=num_workers,
			pin_memory=pin_memory,
			shuffle=shuffle,
		)

	train_loader = create_loader("train", blending, shuffle=True)
	val_loader = create_loader("val", blending, shuffle=True)

	return train_loader, val_loader

# train and validation plot losses
def plot_losses(train_losses, val_losses, model_name):
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title(f"{model_name} Losses Over Epochs")
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()
