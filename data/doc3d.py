"""
Doc3D dataset loader for sequential 3-stage ArbDR training (lnet / cnet / fnet).
"""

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


class Doc3DDataset(BaseDataset):
    """
    PyTorch dataset for Doc3D (`img/` + `grid2D/`).
    """

    def __init__(
        self,
        data_path: str,
        split: str = "train",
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
        if not os.path.isdir(pjoin(self.dataroot, "grid2D")):
            raise FileNotFoundError(
                f"Expected preprocessed `grid2D/` under '{self.dataroot}'. "
                "Please download and extract `Doc3D_grid.zip` into your Doc3D directory."
            )
        split_file = pjoin(self.dataroot, "traindoc.txt" if split == "train" else "valdoc3D.txt")
        if split == "train" and not os.path.isfile(split_file):
            alt_split = pjoin(self.dataroot, "traindoc_all.txt")
            if os.path.isfile(alt_split):
                split_file = alt_split
        if os.path.isfile(split_file):
            with open(split_file, "r", encoding="utf-8") as f:
                self.all_samples = [line.strip() for line in f if line.strip()]
        else:
            img_dir = pjoin(self.dataroot, "img")
            self.all_samples = []
            for root, _, files in os.walk(img_dir):
                for fn in sorted(files):
                    if fn.lower().endswith((".png", ".jpg")):
                        rel = os.path.relpath(pjoin(root, fn), img_dir)
                        self.all_samples.append(os.path.splitext(rel)[0])

        self.bg_sampler = ImageList(bg_dir=bg_dir, txt_path=bg_txt)

    def __len__(self) -> int:
        return len(self.all_samples)

    def __getitem__(self, index: int):
        im_name = self.all_samples[index]
        img_path = pjoin(self.dataroot, "img", im_name + ".png")
        if not os.path.isfile(img_path):
            img_path = pjoin(self.dataroot, "img", im_name + ".jpg")
        grid2D_path = pjoin(self.dataroot, "grid2D", im_name + ".mat")

        with h5.File(grid2D_path, "r") as file:
            grid2D_ = np.array(file["grid2D"][:].T.transpose(2, 0, 1))

        img_bgr = imread_unicode(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read Doc3D image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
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
            # C-Net / F-Net: canonical affine view + incomplete-boundary cropping & polygon masking
            warped_img, grid2d_hw2, _ = crop_image_with_affine_and_margin(
                img_aug,
                grid2D_,
                target_h=h,
                target_w=w,
                margin_up=0.06,
                max_angle_deg=20.0,
            )
            if random.random() < 0.5:
                warped_img, grid2d_hw2 = pipeline_crop_flow(warped_img, grid2d_hw2, w, h, iou=0.1, grid_size=self.grid_size)
                warped_img, grid2d_hw2, _ = crop_image_with_affine_and_margin_mask(
                    warped_img, grid2d_hw2, target_h=h, target_w=w, margin_up=0.06, max_angle_deg=10.0
                )
            elif random.random() < 0.5:
                mask = pipeline_with_mask_polygon(warped_img, grid2d_hw2)
                warped_img = np.where(mask[:, :, None], warped_img, 0).astype(np.uint8)

        img_tensor = torch.from_numpy(warped_img.transpose(2, 0, 1) / 255.0).float()
        grid2d_t = torch.from_numpy(grid2d_hw2.transpose(2, 0, 1)).float()
        if tuple(grid2d_t.shape[1:]) != tuple(self.grid_size):
            grid2d_t = F.interpolate(
                grid2d_t.unsqueeze(0), size=self.grid_size, mode="bilinear", align_corners=True
            ).squeeze(0)

        gt_unwarped = bilinear_unwarping(img_tensor.unsqueeze(0), grid2d_t.unsqueeze(0), self.img_size).squeeze(0)
        return img_tensor, gt_unwarped, grid2d_t
