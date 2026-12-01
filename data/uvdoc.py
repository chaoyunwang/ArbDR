"""
UVDoc dataset loader for sequential 3-stage ArbDR training (lnet / cnet / fnet).
"""

import json
import os
from os.path import join as pjoin
import random
from typing import Optional

import cv2
import h5py as h5
import numpy as np
import torch
import torch.nn.functional as F

from arbdr.geometry import bilinear_unwarping
from arbdr.model import GRID_SIZE, IMG_SIZE
from data.augmentations import BaseDataset
from data.crop_augmentation import (
    ImageList,
    RegionExtractor,
    crop_image_with_affine_and_margin,
    crop_image_with_affine_and_margin_mask,
    imread_unicode,
    pipeline_crop_flow,
    pipeline_with_mask_polygon,
)


class UVDocDataset(BaseDataset):
    """
    PyTorch dataset for UVDoc (`img/`, `grid2d/`, `metadata_sample/`).
    """

    def __init__(
        self,
        data_path: str,
        stage: str = "lnet",
        bg_dir: Optional[str] = None,
        bg_txt: Optional[str] = None,
        appearance_augmentation=("visual", "color"),
        grid_size=GRID_SIZE,
        img_size=IMG_SIZE,
    ) -> None:
        super().__init__(
            data_path=data_path,
            appearance_augmentation=appearance_augmentation,
            img_size=img_size,
            grid_size=grid_size,
        )
        self.stage = stage.lower()
        img_dir = pjoin(self.dataroot, "img")
        self.all_samples = sorted(os.path.splitext(x)[0] for x in os.listdir(img_dir) if x.endswith(".png"))
        self.bg_sampler = ImageList(bg_dir=bg_dir, txt_path=bg_txt)

    def __len__(self) -> int:
        return len(self.all_samples)

    def __getitem__(self, index: int):
        sample_id = self.all_samples[index]
        meta_path = pjoin(self.dataroot, "metadata_sample", f"{sample_id}.json")
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                sample_name = json.load(f)["geom_name"]
        else:
            sample_name = sample_id

        img_path = pjoin(self.dataroot, "img", f"{sample_id}.png")
        grid2D_path = pjoin(self.dataroot, "grid2d", f"{sample_name}.mat")

        img_bgr = imread_unicode(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read UVDoc image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        with h5.File(grid2D_path, "r") as file:
            grid2D_ = np.array(file["grid2d"][:].T.transpose(2, 0, 1))

        img_aug = self.appearance_transform(image=img_rgb)["image"]
        w, h = self.img_size

        if self.stage == "lnet":
            use_crop = random.random() < 0.5
            margin_up = 0.06 if use_crop else 0.20
            warped_img, grid2d_hw2, _ = crop_image_with_affine_and_margin(
                img_aug,
                grid2D_,
                target_h=h,
                target_w=w,
                margin_up=margin_up,
                max_angle_deg=30.0,
                max_shear_deg=10.0,
            )
            if len(self.bg_sampler) > 0:
                bg_rgb = self.bg_sampler.random_image()
                if bg_rgb is not None:
                    warped_img = RegionExtractor(grid2d_hw2, bg_rgb).process(warped_img)
            if use_crop:
                warped_img, grid2d_hw2 = pipeline_crop_flow(warped_img, grid2d_hw2, w, h, iou=0.1, grid_size=self.grid_size)
        else:
            warped_img, grid2d_hw2, _ = crop_image_with_affine_and_margin(
                img_aug,
                grid2D_,
                target_h=h,
                target_w=w,
                margin_up=0.06,
                max_angle_deg=10.0,
            )
            if random.random() < 0.5:
                warped_img, grid2d_hw2 = pipeline_crop_flow(warped_img, grid2d_hw2, w, h, iou=0.1, grid_size=self.grid_size)
                warped_img, grid2d_hw2, _ = crop_image_with_affine_and_margin_mask(
                    warped_img, grid2d_hw2, target_h=h, target_w=w, margin_up=0.06, max_angle_deg=10.0
                )
            else:
                if len(self.bg_sampler) > 0 and random.random() < 0.5:
                    bg_rgb = self.bg_sampler.random_image()
                    if bg_rgb is not None:
                        warped_img = RegionExtractor(grid2d_hw2, bg_rgb).process(warped_img)
                if random.random() < 0.5:
                    mask = pipeline_with_mask_polygon(warped_img, grid2d_hw2)
                    warped_img = np.where(mask[:, :, None], warped_img, 0).astype(np.uint8)

        img_tensor = torch.from_numpy(warped_img.transpose(2, 0, 1) / 255.0).float()
        grid2d_t = torch.from_numpy(grid2d_hw2.transpose(2, 0, 1)).float()
        if tuple(grid2d_t.shape[1:]) != tuple(self.grid_size):
            # UVDoc native grid is (89, 61); downsample by stride 2 or interpolate to (45, 31)
            if grid2d_t.shape[1] == 89 and grid2d_t.shape[2] == 61 and tuple(self.grid_size) == (45, 31):
                grid2d_t = grid2d_t[:, ::2, ::2]
            else:
                grid2d_t = F.interpolate(
                    grid2d_t.unsqueeze(0), size=self.grid_size, mode="bilinear", align_corners=True
                ).squeeze(0)

        gt_unwarped = bilinear_unwarping(img_tensor.unsqueeze(0), grid2d_t.unsqueeze(0), self.img_size).squeeze(0)
        return img_tensor, gt_unwarped, grid2d_t
