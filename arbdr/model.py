"""
Model definition for ArbDR: Cascaded Robust Rectification for Arbitrary Document Images.

The architecture consists of three cascaded experts sharing a lightweight dilated ResNet backbone:
- L-Net (net0): Localization network for global perspective/affine normalization.
- C-Net (net1): Coarse rectification network for physical geometric deformations.
- F-Net (net2): Fine-tuning network for iterative local content distortion removal.
"""

from collections import OrderedDict
import copy
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE: Tuple[int, int] = (488, 712)  # (width, height)
GRID_SIZE: Tuple[int, int] = (45, 31)   # (grid_h, grid_w)


def _bilinear_unwarping(
    warped_img: torch.Tensor,
    point_positions: torch.Tensor,
    img_size: Tuple[int, int],
    grid_mode: str = "bilinear",
) -> torch.Tensor:
    upsampled_grid = F.interpolate(
        point_positions,
        size=(img_size[1], img_size[0]),
        mode="bilinear",
        align_corners=True,
    )
    return F.grid_sample(
        warped_img,
        upsampled_grid.permute(0, 2, 3, 1),
        align_corners=True,
        mode=grid_mode,
    )


def conv3x3(in_channels: int, out_channels: int, kernel_size: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=kernel_size // 2,
    )


def dilated_conv_bn_act(
    in_channels: int,
    out_channels: int,
    act_fn: nn.Module,
    BatchNorm,
    dilation: int,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            bias=False,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
        ),
        BatchNorm(out_channels),
        act_fn,
    )


def dilated_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    dilation: int,
    stride: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=dilation * (kernel_size // 2),
            dilation=dilation,
        )
    )


class ResidualBlockWithDilation(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        BatchNorm,
        kernel_size: int,
        stride: int = 1,
        downsample=None,
        is_activation: bool = True,
        is_top: bool = False,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.downsample = downsample
        self.is_activation = is_activation
        self.is_top = is_top
        if self.stride != 1 or self.is_top:
            self.conv1 = conv3x3(in_channels, out_channels, kernel_size, self.stride)
            self.conv2 = conv3x3(out_channels, out_channels, kernel_size)
        else:
            self.conv1 = dilated_conv(in_channels, out_channels, kernel_size, dilation=3)
            self.conv2 = dilated_conv(out_channels, out_channels, kernel_size, dilation=3)

        self.bn1 = BatchNorm(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.bn2 = BatchNorm(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        if self.downsample is not None:
            residual = self.downsample(x)

        out1 = self.relu(self.bn1(self.conv1(x)))
        out2 = self.bn2(self.conv2(out1))
        out2 += residual
        return self.relu(out2)


class ResnetStraight(nn.Module):
    def __init__(
        self,
        num_filter: int,
        map_num,
        BatchNorm,
        block_nums=(3, 4, 6, 3),
        block=ResidualBlockWithDilation,
        kernel_size: int = 5,
        stride=(1, 1, 2, 2),
    ) -> None:
        super().__init__()
        self.in_channels = num_filter * map_num[0]
        self.stride = stride
        self.relu = nn.ReLU(inplace=True)
        self.block_nums = block_nums
        self.kernel_size = kernel_size

        self.layer1 = self.blocklayer(
            block, num_filter * map_num[0], self.block_nums[0], BatchNorm, self.kernel_size, stride=self.stride[0]
        )
        self.layer2 = self.blocklayer(
            block, num_filter * map_num[1], self.block_nums[1], BatchNorm, self.kernel_size, stride=self.stride[1]
        )
        self.layer3 = self.blocklayer(
            block, num_filter * map_num[2], self.block_nums[2], BatchNorm, self.kernel_size, stride=self.stride[2]
        )

    def blocklayer(self, block, out_channels: int, block_nums: int, BatchNorm, kernel_size: int, stride: int = 1):
        downsample = None
        if (stride != 1) or (self.in_channels != out_channels):
            downsample = nn.Sequential(
                conv3x3(self.in_channels, out_channels, kernel_size=kernel_size, stride=stride),
                BatchNorm(out_channels),
            )

        layers = [
            block(self.in_channels, out_channels, BatchNorm, kernel_size, stride, downsample, is_top=True)
        ]
        self.in_channels = out_channels
        for _ in range(1, block_nums):
            layers.append(
                block(out_channels, out_channels, BatchNorm, kernel_size, is_activation=True, is_top=False)
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        return self.layer3(out2)


class UVDocnet(nn.Module):
    """
    Three-stage cascaded rectification network (L-Net / C-Net / F-Net).

    Module attribute names match the released checkpoint `arbdr.pkl` exactly.
    """

    def __init__(self, num_filter: int = 32, kernel_size: int = 5) -> None:
        super().__init__()
        self.num_filter = num_filter
        self.in_channels = 3
        self.kernel_size = kernel_size
        self.stride = [1, 2, 2, 2]

        BatchNorm = nn.BatchNorm2d
        act_fn = nn.ReLU(inplace=True)
        map_num = [1, 2, 4, 8, 16]

        self.resnet_head = nn.Sequential(
            nn.Conv2d(
                self.in_channels,
                self.num_filter * map_num[0],
                bias=False,
                kernel_size=self.kernel_size,
                stride=2,
                padding=self.kernel_size // 2,
            ),
            BatchNorm(self.num_filter * map_num[0]),
            act_fn,
            nn.Conv2d(
                self.num_filter * map_num[0],
                self.num_filter * map_num[0],
                bias=False,
                kernel_size=self.kernel_size,
                stride=2,
                padding=self.kernel_size // 2,
            ),
            BatchNorm(self.num_filter * map_num[0]),
            act_fn,
        )

        self.resnet_down = ResnetStraight(
            self.num_filter,
            map_num,
            BatchNorm,
            block_nums=[3, 4, 6, 3],
            block=ResidualBlockWithDilation,
            kernel_size=self.kernel_size,
            stride=self.stride,
        )

        map_num_i = 2
        ch = self.num_filter * map_num[map_num_i]
        self.bridge_1 = nn.Sequential(dilated_conv_bn_act(ch, ch, act_fn, BatchNorm, dilation=1))
        self.bridge_2 = nn.Sequential(dilated_conv_bn_act(ch, ch, act_fn, BatchNorm, dilation=2))
        self.bridge_3 = nn.Sequential(dilated_conv_bn_act(ch, ch, act_fn, BatchNorm, dilation=5))
        self.bridge_4 = nn.Sequential(*[dilated_conv_bn_act(ch, ch, act_fn, BatchNorm, dilation=d) for d in [8, 3, 2]])
        self.bridge_5 = nn.Sequential(*[dilated_conv_bn_act(ch, ch, act_fn, BatchNorm, dilation=d) for d in [12, 7, 4]])
        self.bridge_6 = nn.Sequential(*[dilated_conv_bn_act(ch, ch, act_fn, BatchNorm, dilation=d) for d in [18, 12, 6]])

        self.bridge_concat = nn.Sequential(
            nn.Conv2d(ch * 6, self.num_filter * map_num[2], bias=False, kernel_size=1, stride=1, padding=0),
            BatchNorm(self.num_filter * map_num[2]),
            act_fn,
        )

        self.out_point_positions2D = nn.Sequential(
            nn.Conv2d(
                self.num_filter * map_num[2],
                self.num_filter * map_num[0],
                bias=False,
                kernel_size=self.kernel_size,
                stride=1,
                padding=self.kernel_size // 2,
                padding_mode="reflect",
            ),
            BatchNorm(self.num_filter * map_num[0]),
            nn.PReLU(),
            nn.Conv2d(
                self.num_filter * map_num[0],
                2,
                kernel_size=self.kernel_size,
                stride=1,
                padding=self.kernel_size // 2,
                padding_mode="reflect",
            ),
        )

        self.out_point_positions3D = nn.Sequential(
            nn.Conv2d(
                self.num_filter * map_num[2],
                self.num_filter * map_num[0],
                bias=False,
                kernel_size=self.kernel_size,
                stride=1,
                padding=self.kernel_size // 2,
                padding_mode="reflect",
            ),
            BatchNorm(self.num_filter * map_num[0]),
            nn.PReLU(),
            nn.Conv2d(
                self.num_filter * map_num[0],
                3,
                kernel_size=self.kernel_size,
                stride=1,
                padding=self.kernel_size // 2,
                padding_mode="reflect",
            ),
        )

        self._initialize_weights()

        # Stage 1: L-Net (suffix `0`)
        self.resnet_head0 = copy.deepcopy(self.resnet_head)
        self.resnet_down0 = copy.deepcopy(self.resnet_down)
        self.bridge_10 = copy.deepcopy(self.bridge_1)
        self.bridge_20 = copy.deepcopy(self.bridge_2)
        self.bridge_30 = copy.deepcopy(self.bridge_3)
        self.bridge_40 = copy.deepcopy(self.bridge_4)
        self.bridge_50 = copy.deepcopy(self.bridge_5)
        self.bridge_60 = copy.deepcopy(self.bridge_6)
        self.bridge_concat0 = copy.deepcopy(self.bridge_concat)
        self.out_point_positions2D_0 = copy.deepcopy(self.out_point_positions2D)
        self.out_point_positions3D_0 = copy.deepcopy(self.out_point_positions3D)

        # Stage 3: F-Net (suffix `2`)
        self.resnet_head2 = copy.deepcopy(self.resnet_head)
        self.resnet_down2 = copy.deepcopy(self.resnet_down)
        self.bridge_12 = copy.deepcopy(self.bridge_1)
        self.bridge_22 = copy.deepcopy(self.bridge_2)
        self.bridge_32 = copy.deepcopy(self.bridge_3)
        self.bridge_42 = copy.deepcopy(self.bridge_4)
        self.bridge_52 = copy.deepcopy(self.bridge_5)
        self.bridge_62 = copy.deepcopy(self.bridge_6)
        self.bridge_concat2 = copy.deepcopy(self.bridge_concat)
        self.out_point_positions2D_2 = copy.deepcopy(self.out_point_positions2D)

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight, gain=0.2)
            if isinstance(m, nn.ConvTranspose2d):
                assert m.kernel_size[0] == m.kernel_size[1]
                nn.init.xavier_normal_(m.weight, gain=0.2)

    def _lnet_modules(self):
        return [
            self.resnet_head0,
            self.resnet_down0,
            self.bridge_10,
            self.bridge_20,
            self.bridge_30,
            self.bridge_40,
            self.bridge_50,
            self.bridge_60,
            self.bridge_concat0,
            self.out_point_positions2D_0,
            self.out_point_positions3D_0,
        ]

    def _cnet_modules(self):
        return [
            self.resnet_head,
            self.resnet_down,
            self.bridge_1,
            self.bridge_2,
            self.bridge_3,
            self.bridge_4,
            self.bridge_5,
            self.bridge_6,
            self.bridge_concat,
            self.out_point_positions2D,
            self.out_point_positions3D,
        ]

    def _fnet_modules(self):
        return [
            self.resnet_head2,
            self.resnet_down2,
            self.bridge_12,
            self.bridge_22,
            self.bridge_32,
            self.bridge_42,
            self.bridge_52,
            self.bridge_62,
            self.bridge_concat2,
            self.out_point_positions2D_2,
        ]

    def set_trainable_stage(self, stage: str) -> None:
        """
        Enable gradients only for the requested stage ('lnet', 'cnet', 'fnet', or 'all').
        Note: auxiliary 3D heads are unused in the 2D ArbDR pipeline and kept frozen during stage training.
        """
        stage = stage.lower()
        if stage not in {"lnet", "cnet", "fnet", "all"}:
            raise ValueError(f"Unknown stage '{stage}'. Expected one of lnet, cnet, fnet, all.")

        for p in self.parameters():
            p.requires_grad = stage == "all"

        if stage == "lnet":
            for mod in self._lnet_modules():
                if mod is not self.out_point_positions3D_0:
                    for p in mod.parameters():
                        p.requires_grad = True
        elif stage == "cnet":
            for mod in self._cnet_modules():
                if mod is not self.out_point_positions3D:
                    for p in mod.parameters():
                        p.requires_grad = True
        elif stage == "fnet":
            for mod in self._fnet_modules():
                for p in mod.parameters():
                    p.requires_grad = True

    def init_fnet_from_cnet(self) -> None:
        """Initialize F-Net weights from the converged C-Net weights (Paper Sec. IV-A)."""
        pairs = [
            (self.resnet_head, self.resnet_head2),
            (self.resnet_down, self.resnet_down2),
            (self.bridge_1, self.bridge_12),
            (self.bridge_2, self.bridge_22),
            (self.bridge_3, self.bridge_32),
            (self.bridge_4, self.bridge_42),
            (self.bridge_5, self.bridge_52),
            (self.bridge_6, self.bridge_62),
            (self.bridge_concat, self.bridge_concat2),
            (self.out_point_positions2D, self.out_point_positions2D_2),
        ]
        for src, dst in pairs:
            dst.load_state_dict(src.state_dict())

    def net0(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        resnet_head = self.resnet_head0(x)
        resnet_down = self.resnet_down0(resnet_head)
        bridge_1 = self.bridge_10(resnet_down)
        bridge_2 = self.bridge_20(resnet_down)
        bridge_3 = self.bridge_30(resnet_down)
        bridge_4 = self.bridge_40(resnet_down)
        bridge_5 = self.bridge_50(resnet_down)
        bridge_6 = self.bridge_60(resnet_down)
        bridge_concat = torch.cat([bridge_1, bridge_2, bridge_3, bridge_4, bridge_5, bridge_6], dim=1)
        bridge = self.bridge_concat0(bridge_concat)
        return self.out_point_positions2D_0(bridge), self.out_point_positions3D_0(bridge)

    def net1(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        resnet_head = self.resnet_head(x)
        resnet_down = self.resnet_down(resnet_head)
        bridge_1 = self.bridge_1(resnet_down)
        bridge_2 = self.bridge_2(resnet_down)
        bridge_3 = self.bridge_3(resnet_down)
        bridge_4 = self.bridge_4(resnet_down)
        bridge_5 = self.bridge_5(resnet_down)
        bridge_6 = self.bridge_6(resnet_down)
        bridge_concat = torch.cat([bridge_1, bridge_2, bridge_3, bridge_4, bridge_5, bridge_6], dim=1)
        bridge = self.bridge_concat(bridge_concat)
        return self.out_point_positions2D(bridge), self.out_point_positions3D(bridge)

    def net2(self, x: torch.Tensor) -> torch.Tensor:
        resnet_head = self.resnet_head2(x)
        resnet_down = self.resnet_down2(resnet_head)
        bridge_1 = self.bridge_12(resnet_down)
        bridge_2 = self.bridge_22(resnet_down)
        bridge_3 = self.bridge_32(resnet_down)
        bridge_4 = self.bridge_42(resnet_down)
        bridge_5 = self.bridge_52(resnet_down)
        bridge_6 = self.bridge_62(resnet_down)
        bridge_concat = torch.cat([bridge_1, bridge_2, bridge_3, bridge_4, bridge_5, bridge_6], dim=1)
        bridge = self.bridge_concat2(bridge_concat)
        return self.out_point_positions2D_2(bridge)

    def forward_lnet(self, x: torch.Tensor) -> torch.Tensor:
        return self.net0(x)[0]

    def forward_cnet(self, x: torch.Tensor) -> torch.Tensor:
        return self.net1(x)[0]

    def forward_fnet(self, x: torch.Tensor) -> torch.Tensor:
        return self.net2(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coarse_grid2d, coarse_grid3d = self.net1(x)
        unwarped_img = _bilinear_unwarping(x, coarse_grid2d, IMG_SIZE)
        fine_grid2d = self.net2(unwarped_img)
        return coarse_grid2d, coarse_grid3d, fine_grid2d


ArbDRNet = UVDocnet


def _torch_load_compat(path: str) -> Dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_arbdr_model(
    ckpt_path: str,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> ArbDRNet:
    """
    Load an ArbDRNet checkpoint (handles optional `module.` DDP prefixes).
    """
    model = ArbDRNet(num_filter=32, kernel_size=5)
    ckpt = _torch_load_compat(ckpt_path)
    raw_state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

    clean_state = OrderedDict()
    for key, val in raw_state.items():
        clean_key = key[7:] if key.startswith("module.") else key
        clean_state[clean_key] = val

    model.load_state_dict(clean_state, strict=strict)
    model.to(device)
    return model


def count_parameters(model: ArbDRNet) -> Dict[str, int]:
    """
    Return total checkpoint parameters and 2D inference-pipeline parameters (excluding unused 3D heads).
    """
    total = sum(p.numel() for p in model.parameters())
    unused_3d = sum(p.numel() for p in model.out_point_positions3D_0.parameters()) + sum(
        p.numel() for p in model.out_point_positions3D.parameters()
    )
    return {
        "total_params": total,
        "pipeline_2d_params": total - unused_3d,
    }
