# model_training/dataset_with_aug.py
import numpy as np
from torch.utils.data import Dataset
from .evaluate_model_helpers import load_h5py_file   # already mentioned in README
from .augmentations import add_gaussian_noise, amplitude_scale, temporal_mask, time_scale

class NeuralH5DatasetAug(Dataset):
    def __init__(self, h5_path, split="train", apply_aug=False, aug_cfg=None):
        self.samples = load_h5py_file(h5_path, split)  # returns list or dicts of trials
        self.apply_aug = apply_aug and (split == "train")
        self.cfg = aug_cfg or {}

    def __len__(self):
        return len(self.samples)

    def _maybe_aug(self, x):
        # x: (T, 512) float
        if not self.apply_aug:
            return x
        if self.cfg.get("noise_std"):
            x = add_gaussian_noise(x, self.cfg["noise_std"])
        if self.cfg.get("amp_scale", False):
            x = amplitude_scale(x)
        if self.cfg.get("time_scale"):
            x = time_scale(x, self.cfg["time_scale"])
        if self.cfg.get("temporal_mask", False):
            x = temporal_mask(x)
        return x

    def __getitem__(self, idx):
        item = self.samples[idx]
        x = np.asarray(item["X"], dtype=np.float32)      # (T, 512)
        y = np.asarray(item["phoneme_ids"], dtype=np.int32)  # CTC targets
        x = self._maybe_aug(x)
        return x, y, item.get("input_len"), item.get("target_len")