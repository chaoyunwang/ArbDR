"""
Appearance and geometric augmentations for ArbDR training datasets.
"""

import albumentations as A
import cv2
import numpy as np
import torch

from arbdr.model import GRID_SIZE, IMG_SIZE


class SafeHorizontalFlip(A.HorizontalFlip):
    """Horizontal flip preserving top-left-to-bottom-right grid keypoint ordering."""

    def __init__(self, gridsize=GRID_SIZE, p: float = 0.5):
        super().__init__(p=p)
        self.gridsize = gridsize

    def apply_to_keypoints(self, keypoints, **params):
        keypoints = super().apply_to_keypoints(keypoints, **params)
        keypoints = np.array(keypoints).reshape(*self.gridsize, -1)[:, ::-1, :]
        return keypoints.reshape(int(np.prod(self.gridsize)), -1)

    def get_transform_init_args_names(self):
        return ("gridsize",)


class SafePerspective(A.Perspective):
    """Perspective augmentation keeping all document keypoints visible."""

    def __init__(
        self,
        scale=(0.05, 0.1),
        keep_size=True,
        fit_output=False,
        interpolation=cv2.INTER_LINEAR,
        p=0.5,
    ):
        super().__init__(
            scale=scale,
            keep_size=keep_size,
            fit_output=fit_output,
            interpolation=interpolation,
            p=p,
        )

    def apply(self, img, matrix=np.eye(3), **params):
        return super().apply(img, matrix, **params)

    def get_params_dependent_on_targets(self, params):
        h, w = params["image"].shape[:2]
        keypoints = params["keypoints"]
        for _ in range(10):
            pts = super().get_params_dependent_on_targets(params)
            kpts = super().apply_to_keypoints(keypoints, **pts)
            kpts_np = np.array(kpts)
            if (
                np.all(kpts_np[:, 0] >= 0)
                and np.all(kpts_np[:, 0] <= w - 1)
                and np.all(kpts_np[:, 1] >= 0)
                and np.all(kpts_np[:, 1] <= h - 1)
            ):
                return pts
        return {
            "matrix": np.eye(3, dtype=np.float32),
            "interpolation": cv2.INTER_LINEAR,
        }


def get_appearance_transform(transform_types):
    transforms = []
    if "shadow" in transform_types:
        transforms.append(A.RandomShadow(p=0.1))
    if "blur" in transform_types:
        transforms.append(
            A.OneOf(
                transforms=[
                    A.Defocus(p=0.05),
                    A.Downscale(p=0.15),
                    A.GaussianBlur(p=0.65),
                    A.MedianBlur(p=0.15),
                ],
                p=0.75,
            )
        )
    if "visual" in transform_types:
        transforms.append(
            A.OneOf(
                transforms=[
                    A.ToSepia(p=0.20),
                    A.ToGray(p=0.30),
                    A.Equalize(p=0.20),
                    A.Sharpen(p=0.30),
                ],
                p=0.5,
            )
        )
    if "noise" in transform_types:
        transforms.append(
            A.OneOf(
                transforms=[
                    A.GaussNoise(p=0.70),
                    A.ISONoise(intensity=(0.1, 0.25), p=0.30),
                ],
                p=0.6,
            )
        )
    if "color" in transform_types:
        transforms.append(
            A.OneOf(
                transforms=[
                    A.ColorJitter(p=0.05),
                    A.HueSaturationValue(p=0.10),
                    A.RandomBrightnessContrast(brightness_limit=(-0.05, 0.25), p=0.85),
                ],
                p=0.95,
            )
        )
    return A.Compose(transforms=transforms)


def get_geometric_transform(transform_types, gridsize):
    transforms = []
    if "rotate" in transform_types:
        transforms.append(
            A.Rotate(
                limit=(-30, 30),
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_REPLICATE,
                p=0.5,
            )
        )
    if "flip" in transform_types:
        transforms.append(SafeHorizontalFlip(gridsize=gridsize, p=0.25))
    if "perspective" in transform_types:
        transforms.append(SafePerspective(p=1.0))
    return A.ReplayCompose(
        transforms=transforms,
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


class BaseDataset(torch.utils.data.Dataset):
    """Base PyTorch dataset for document unwarping."""

    def __init__(
        self,
        data_path: str,
        appearance_augmentation=(),
        img_size=IMG_SIZE,
        grid_size=GRID_SIZE,
    ) -> None:
        super().__init__()
        self.dataroot = data_path
        self.img_size = img_size
        self.grid_size = grid_size
        self.appearance_transform = get_appearance_transform(appearance_augmentation)
