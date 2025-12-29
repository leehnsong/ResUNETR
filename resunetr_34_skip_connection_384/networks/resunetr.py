import math
from functools import partial
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.blocks import UnetrUpBlock
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.nets import ViT

# ============================================================
# 3D ResNet Components
# ============================================================


def conv3x3x3(in_planes, out_planes, stride=1, dilation=1):
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=3,
        dilation=dilation,
        stride=stride,
        padding=dilation,
        bias=False,
    )


def downsample_basic_block(x, planes, stride, no_cuda=False):
    out = F.avg_pool3d(x, kernel_size=1, stride=stride)
    zero_pads = torch.zeros(
        out.size(0),
        planes - out.size(1),
        out.size(2),
        out.size(3),
        out.size(4),
        device=out.device,
        dtype=out.dtype,
    )
    out = torch.cat([out, zero_pads], dim=1)
    return out


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3x3(inplanes, planes, stride=stride, dilation=dilation)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes, dilation=dilation)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(
        self, block, layers, in_channels=1, shortcut_type="A", no_cuda=False, **kwargs
    ):
        super(ResNet, self).__init__()
        self.inplanes = 64
        self.no_cuda = no_cuda

        # --------------------------------------------------------
        # Main backbone layers (ResNet34-style up to layer3)
        # --------------------------------------------------------
        self.conv1 = nn.Conv3d(
            in_channels,
            64,
            kernel_size=7,
            stride=(2, 2, 2),
            padding=(3, 3, 3),
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(3, 3, 3), stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0], shortcut_type, stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], shortcut_type, stride=2)
        # layer3 is kept for a higher-resolution skip feature (enc4)
        self.layer3 = self._make_layer(block, 256, layers[2], shortcut_type, stride=2)

        # --------------------------------------------------------
        # Skip connection branch (lightweight, partially sliced from pretrained)
        # --------------------------------------------------------
        self.conv1_sc = nn.Conv3d(
            in_channels, 32, kernel_size=7, stride=1, padding=3, bias=False
        )
        self.bn1_sc = nn.BatchNorm3d(32)
        self.relu_sc = nn.ReLU(inplace=True)
        self.maxpool_sc = nn.MaxPool3d(kernel_size=(3, 3, 3), stride=2, padding=1)

        # Reset inplanes for building the skip branch (conv1_sc outputs 32 channels)
        self.inplanes = 32

        # Skip branch layers
        self.layer1_sc = self._make_layer(block, 64, layers[0], shortcut_type, stride=1)
        self.layer2_sc = self._make_layer(
            block, 128, layers[1], shortcut_type, stride=2
        )

        # Initialization
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            if shortcut_type == "A":
                downsample = partial(
                    downsample_basic_block,
                    planes=planes * block.expansion,
                    stride=stride,
                    no_cuda=self.no_cuda,
                )
            else:
                downsample = nn.Sequential(
                    nn.Conv3d(
                        self.inplanes,
                        planes * block.expansion,
                        kernel_size=1,
                        stride=stride,
                        bias=False,
                    ),
                    nn.BatchNorm3d(planes * block.expansion),
                )

        layers = [
            block(
                self.inplanes,
                planes,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
            )
        ]
        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation))

        return nn.Sequential(*layers)

    def forward_features(self, x):
        # Backbone features for ViT input (layer2 output)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        return x

    def forward(self, x):
        return self.forward_features(x)


def resnet34(in_channels=1, **kwargs):
    return ResNet(BasicBlock, [3, 4, 6, 3], in_channels=in_channels, **kwargs)


# ============================================================
# ResUNETR
# ============================================================


class ResUNETR(nn.Module):
    def __init__(
        self,
        img_size: Tuple[int, int, int],
        in_channels: int,
        out_channels: int,
        feature_size: int = 16,
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        num_heads: int = 12,
        pos_embed: str = "perceptron",
        norm_name: Union[Tuple, str] = "instance",
        conv_block: bool = False,
        res_block: bool = True,
        dropout_rate: float = 0.0,
        resnet_pretrain_path: str = "pretrain/resnet_34_23dataset.pth",
        no_cuda: bool = False,
    ) -> None:
        super().__init__()

        # ---------------------------
        # 1) ResNet34 backbone + optional pretrained weights
        # ---------------------------
        self.backbone = resnet34(
            sample_input_D=img_size[0],
            sample_input_H=img_size[1],
            sample_input_W=img_size[2],
            in_channels=in_channels,
            shortcut_type="A",
            no_cuda=no_cuda,
        )

        if resnet_pretrain_path is not None:
            state = torch.load(resnet_pretrain_path, map_location="cpu")
            if "state_dict" in state:
                state = state["state_dict"]

            new_state = {}
            for k, v in state.items():
                if k.startswith("module."):
                    k = k[len("module.") :]
                new_state[k] = v

            # Adjust conv1 weights if input channels differ
            if "conv1.weight" in new_state:
                conv_w = new_state["conv1.weight"]
                c_pre = conv_w.shape[1]
                c_new = self.backbone.conv1.in_channels
                if c_pre == 1 and c_new > 1:
                    conv_w = conv_w.repeat(1, c_new, 1, 1, 1) / c_new
                    new_state["conv1.weight"] = conv_w
                elif c_pre > 1 and c_new == 1:
                    conv_w = conv_w.mean(dim=1, keepdim=True)
                    new_state["conv1.weight"] = conv_w

            # Load backbone weights (skip branch keys are ignored)
            self.backbone.load_state_dict(new_state, strict=False)
            print("[ResUNETR] ResNet34 backbone weights loaded.")

            # Copy/slice pretrained weights into the skip branch
            self._copy_weights_to_skips()

        # Freeze backbone parameters (including skip branch)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        print("[ResUNETR] Backbone and skip branch are frozen.")

        # ---------------------------
        # 2) ViT
        # ---------------------------
        self.backbone_downsample = 8
        vit_img_size = (
            img_size[0] // self.backbone_downsample,
            img_size[1] // self.backbone_downsample,
            img_size[2] // self.backbone_downsample,
        )
        self.patch_size = (2, 2, 2)
        self.feat_size = (
            vit_img_size[0] // self.patch_size[0],
            vit_img_size[1] // self.patch_size[1],
            vit_img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size

        self.vit = ViT(
            in_channels=128,
            img_size=vit_img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=12,
            num_heads=num_heads,
            proj_type=pos_embed,
            classification=False,
            dropout_rate=dropout_rate,
        )

        # ---------------------------
        # 3) Decoder
        # ---------------------------
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=256,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=256,
            out_channels=128,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=128,
            out_channels=64,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=64,
            out_channels=32,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )

        self.out = UnetOutBlock(
            spatial_dims=3, in_channels=32, out_channels=out_channels
        )

    def _copy_weights_to_skips(self):
        with torch.no_grad():
            # 1) Conv1/BN1: slice 64 -> 32 for the skip conv stem
            self.backbone.conv1_sc.weight.copy_(self.backbone.conv1.weight[:32])

            self.backbone.bn1_sc.weight.copy_(self.backbone.bn1.weight[:32])
            self.backbone.bn1_sc.bias.copy_(self.backbone.bn1.bias[:32])
            self.backbone.bn1_sc.running_mean.copy_(self.backbone.bn1.running_mean[:32])
            self.backbone.bn1_sc.running_var.copy_(self.backbone.bn1.running_var[:32])

            # 2) layer1 -> layer1_sc: slice input channels (64 -> 32) where needed
            src_state = self.backbone.layer1.state_dict()
            dst_state = self.backbone.layer1_sc.state_dict()

            for key in src_state.keys():
                src_param = src_state[key]
                dst_param = dst_state[key]

                if src_param.shape != dst_param.shape:
                    # The only expected mismatch is the conv weight input channels
                    dst_param.copy_(src_param[:, : dst_param.shape[1], ...])
                else:
                    dst_param.copy_(src_param)

            # 3) layer2 -> layer2_sc: direct copy (inputs match at 64 channels)
            self.backbone.layer2_sc.load_state_dict(self.backbone.layer2.state_dict())

            print("[ResUNETR] Skip branch weights copied from pretrained backbone.")

    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        # 1) Frozen ResNet backbone features
        with torch.no_grad():
            feats = self.backbone.forward_features(x_in)

            # 2) Frozen skip branch features
            # enc1: (B, 32, H, W, D) after conv stem (no downsampling)
            enc1 = self.backbone.conv1_sc(x_in)
            enc1 = self.backbone.bn1_sc(enc1)
            enc1 = self.backbone.relu_sc(enc1)

            # enc2: (B, 64, H/2, W/2, D/2) after maxpool + layer1_sc
            enc2 = self.backbone.maxpool_sc(enc1)
            enc2 = self.backbone.layer1_sc(enc2)

            # enc3: (B, 128, H/4, W/4, D/4) after layer2_sc
            enc3 = self.backbone.layer2_sc(enc2)

            # enc4: (B, 256, H/8, W/8, D/8) using backbone layer3
            enc4 = self.backbone.layer3(enc3)

        # 3) ViT over backbone features
        x, _ = self.vit(feats)

        # 4) Decoder
        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)

        dec3 = self.decoder5(dec4, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        out = self.decoder2(dec1, enc1)

        logits = self.out(out)
        return logits
