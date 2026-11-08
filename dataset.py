# LiDAR Dataset for SemanticKiTTI and VoxelScape
import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
import torch


depth_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.1366], std=[0.1506])
])

intensity_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4257], std=[0.2276])
])

incidence_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.3771], std=[0.2514])
])

label_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.3416], std=[0.2252])
])

reflect_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.2683], std=[0.2696])
])

class LiDARDataset(Dataset):
	def __init__(self, modality, images, **kwargs):

		self.modality = modality
		self.images = images
		self.dirs = kwargs

		# target
		self.intensity_dir = self.dirs['intensity_dir']

		# features
		self.depth_dir = None
		self.label_dir = None
		self.incidence_dir = None
		self.reflect_dir = None

		if 'depth_dir' in self.dirs.keys():
			self.depth_dir = self.dirs['depth_dir']
		if 'label_dir' in self.dirs.keys():
			self.label_dir = self.dirs['label_dir']
		if 'incidence_dir' in self.dirs.keys():
			self.incidence_dir = self.dirs['incidence_dir']
		if 'reflect_dir' in self.dirs.keys():
			self.reflect_dir = self.dirs['reflect_dir']

		# here is where we have defined number of images in path
		self.idx_files = os.listdir(self.depth_dir)[0:images]

	def __len__(self):
		return len(self.idx_files)

	def __getitem__(self, index):
		depth, label, incidence, mr, rgb = None, None, None, None, None

		intensity_path = os.path.join(self.intensity_dir, self.idx_files[index])
		intensity = Image.open(intensity_path).convert("L")
		intensity = intensity_transform(intensity)


		# depth feature
		if 'D' in self.modality:
			depth_path = os.path.join(self.depth_dir, self.idx_files[index])
			depth = Image.open(depth_path).convert("RGB")
			depth = depth_transform(depth)

		# label feature
		if 'L' in self.modality:
			label_path = os.path.join(self.label_dir, self.idx_files[index])
			label = Image.open(label_path).convert("RGB")
			label = label_transform(label)

		# incidence feature
		if 'I' in self.modality:
			incidence_path = os.path.join(self.incidence_dir, self.idx_files[index])
			incidence = Image.open(incidence_path).convert("RGB")
			incidence = incidence_transform(incidence)

		# material reflectance feature
		if 'M' in self.modality:
			reflect_path = os.path.join(self.reflect_dir, self.idx_files[index])
			reflect = Image.open(reflect_path).convert("L")
			reflect = reflect_transform(reflect)

		# modalities supported: 'D', 'DI', 'DL', 'DLI', 'DLIM'
		# one depth feature
		features = depth

		if self.modality == 'DI':
			features = torch.cat((depth, incidence), dim=0)
		elif self.modality == 'DL':
			features = torch.cat((depth, label), dim=0)
		elif self.modality == 'DM':
			features = torch.cat((depth, reflect), dim=0)
		elif self.modality == 'DLI':
			features = torch.cat((depth, label, incidence), dim=0)
		elif self.modality == 'DLIM':
			features = torch.cat((depth, label, incidence, reflect), dim=0)
		# default to one feature depth
		else:
			features = depth

		return features, intensity

# lidar dataset coming from blending of skitti and vscape
class DualLiDARDataset(Dataset):
	def __init__(self, subset_prefix, blending, modality, **kwargs):
		self.subset_prefix = subset_prefix
		self.blending = blending
		self.modality = modality
		self.dirs = kwargs

		# target
		self.intensity_dir_skitti = self.dirs['intensity_dir_skitti']
		self.intensity_dir_vscape = self.dirs['intensity_dir_vscape']

		# features
		self.depth_dir_skitti = None
		self.depth_dir_vscape = None
		self.label_dir_skitti = None
		self.label_dir_vscape = None
		self.incidence_dir_skitti = None
		self.incidence_dir_vscape = None
		self.reflect_dir_skitti = None
		self.reflect_dir_vscape = None

		if 'depth_dir_skitti' in self.dirs.keys():
			self.depth_dir_skitti = self.dirs['depth_dir_skitti']
		if 'depth_dir_vscape' in self.dirs.keys():
			self.depth_dir_vscape = self.dirs['depth_dir_vscape']
		if 'label_dir_skitti' in self.dirs.keys():
			self.label_dir_skitti = self.dirs['label_dir_skitti']
		if 'label_dir_vscape' in self.dirs.keys():
			self.label_dir_vscape = self.dirs['label_dir_vscape']
		if 'incidence_dir_skitti' in self.dirs.keys():
			self.incidence_dir_skitti = self.dirs['incidence_dir_skitti']
		if 'incidence_dir_vscape' in self.dirs.keys():
			self.incidence_dir_vscape = self.dirs['incidence_dir_vscape']
		if 'reflect_dir_skitti' in self.dirs.keys():
			self.reflect_dir_skitti = self.dirs['reflect_dir_skitti']
		if 'reflect_dir_vscape' in self.dirs.keys():
			self.reflect_dir_vscape = self.dirs['reflect_dir_vscape']

		# here is where we have defined number of images in path
		self.bool_skitti = None
		self.idx_files = None
		# blended training
		if subset_prefix == "train":
			self.bool_skitti = [True] * self.blending[0][0] + [False] * self.blending[0][1]
			self.idx_files = os.listdir(self.depth_dir_skitti)[0:self.blending[0][0]] + \
				os.listdir(self.depth_dir_vscape)[0:self.blending[0][1]]
		# blended validation
		else:
			self.bool_skitti = [True] * self.blending[1][0] + [False] * self.blending[1][1]
			self.idx_files = os.listdir(self.depth_dir_skitti)[0:self.blending[1][0]] + \
				os.listdir(self.depth_dir_vscape)[0:self.blending[1][1]]

	def __len__(self):
		return len(self.idx_files)

	def __getitem__(self, index):
		depth, label, incidence, mr, rgb = None, None, None, None, None

		if self.bool_skitti[index]:
			intensity_path = os.path.join(self.intensity_dir_skitti, self.idx_files[index])
		else:
			intensity_path = os.path.join(self.intensity_dir_vscape, self.idx_files[index])

		intensity = Image.open(intensity_path).convert("L")
		intensity = intensity_transform(intensity)

		# depth feature
		if 'D' in self.modality:
			if self.bool_skitti[index]:
				depth_path = os.path.join(self.depth_dir_skitti, self.idx_files[index])
			else:
				depth_path = os.path.join(self.depth_dir_vscape, self.idx_files[index])

			depth = Image.open(depth_path).convert("RGB")
			depth = depth_transform(depth)

		# label feature
		if 'L' in self.modality:
			if self.bool_skitti[index]:
				label_path = os.path.join(self.label_dir_skitti, self.idx_files[index])
			else:
				label_path = os.path.join(self.label_dir_vscape, self.idx_files[index])

			label = Image.open(label_path).convert("RGB")
			label = label_transform(label)

		# incidence feature
		if 'I' in self.modality:
			if self.bool_skitti[index]:
				incidence_path = os.path.join(self.incidence_dir_skitti, self.idx_files[index])
			else:
				incidence_path = os.path.join(self.incidence_dir_vscape, self.idx_files[index])

			incidence = Image.open(incidence_path).convert("RGB")
			incidence = incidence_transform(incidence)

		# material reflectance feature
		if 'M' in self.modality:
			if self.bool_skitti[index]:
				reflect_path = os.path.join(self.reflect_dir_skitti, self.idx_files[index])
			else:
				reflect_path = os.path.join(self.reflect_dir_vscape, self.idx_files[index])

			reflect = Image.open(reflect_path).convert("L")
			reflect = reflect_transform(reflect)

		# modalities supported: 'D', 'DI', 'DL', 'DLI', 'DLIM'
		# one depth feature
		features = depth

		if self.modality == 'DI':
			features = torch.cat((depth, incidence), dim=0)
		elif self.modality == 'DL':
			features = torch.cat((depth, label), dim=0)
		elif self.modality == 'DM':
			features = torch.cat((depth, reflect), dim=0)
		elif self.modality == 'DLI':
			features = torch.cat((depth, label, incidence), dim=0)
		elif self.modality == 'DLIM':
			features = torch.cat((depth, label, incidence, reflect), dim=0)
		# default to one feature depth
		else:
			features = depth

		return features, intensity
