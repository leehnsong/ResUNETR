import argparse
import os

import numpy as np
import torch
from networks.resunetr import ResUNETR
from trainer import dice
from utils.data_utils import get_loader

from monai.inferers import sliding_window_inference

parser = argparse.ArgumentParser(description="UNETR segmentation pipeline")
parser.add_argument(
    "--pretrained_dir",
    default="./pretrain/",
    type=str,
    help="pretrained checkpoint directory",
)
parser.add_argument(
    "--resnet_pretrained_model_name",
    default="resnet_18_23dataset.pth",
    type=str,
    help="pretrained model name",
)
parser.add_argument(
    "--data_dir", default="./dataset/BTCV/", type=str, help="dataset directory"
)
parser.add_argument(
    "--json_list", default="dataset_0.json", type=str, help="dataset json file"
)
parser.add_argument(
    "--pretrained_model_name",
    default="ResUNETR_model_best_acc.pth",
    type=str,
    help="pretrained model name",
)
parser.add_argument(
    "--saved_checkpoint",
    default="ckpt",
    type=str,
    help="Supports torchscript or ckpt pretrained checkpoint type",
)
parser.add_argument(
    "--mlp_dim", default=3072, type=int, help="mlp dimention in ViT encoder"
)
parser.add_argument(
    "--hidden_size", default=504, type=int, help="hidden size dimention in ViT encoder"
)
parser.add_argument(
    "--feature_size", default=16, type=int, help="feature size dimention"
)
parser.add_argument(
    "--infer_overlap", default=0.5, type=float, help="sliding window inference overlap"
)
parser.add_argument(
    "--in_channels", default=1, type=int, help="number of input channels"
)
parser.add_argument(
    "--out_channels", default=14, type=int, help="number of output channels"
)
parser.add_argument(
    "--num_heads", default=12, type=int, help="number of attention heads in ViT encoder"
)
parser.add_argument("--res_block", action="store_true", help="use residual blocks")
parser.add_argument("--conv_block", action="store_true", help="use conv blocks")
parser.add_argument(
    "--a_min", default=-175.0, type=float, help="a_min in ScaleIntensityRanged"
)
parser.add_argument(
    "--a_max", default=250.0, type=float, help="a_max in ScaleIntensityRanged"
)
parser.add_argument(
    "--b_min", default=0.0, type=float, help="b_min in ScaleIntensityRanged"
)
parser.add_argument(
    "--b_max", default=1.0, type=float, help="b_max in ScaleIntensityRanged"
)
parser.add_argument("--space_x", default=1.5, type=float, help="spacing in x direction")
parser.add_argument("--space_y", default=1.5, type=float, help="spacing in y direction")
parser.add_argument("--space_z", default=2.0, type=float, help="spacing in z direction")
parser.add_argument("--roi_x", default=96, type=int, help="roi size in x direction")
parser.add_argument("--roi_y", default=96, type=int, help="roi size in y direction")
parser.add_argument("--roi_z", default=96, type=int, help="roi size in z direction")
parser.add_argument("--dropout_rate", default=0.0, type=float, help="dropout rate")
parser.add_argument(
    "--distributed", action="store_true", help="start distributed training"
)
parser.add_argument("--workers", default=8, type=int, help="number of workers")
parser.add_argument(
    "--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability"
)
parser.add_argument(
    "--RandRotate90d_prob",
    default=0.2,
    type=float,
    help="RandRotate90d aug probability",
)
parser.add_argument(
    "--RandScaleIntensityd_prob",
    default=0.1,
    type=float,
    help="RandScaleIntensityd aug probability",
)
parser.add_argument(
    "--RandShiftIntensityd_prob",
    default=0.1,
    type=float,
    help="RandShiftIntensityd aug probability",
)
parser.add_argument(
    "--pos_embed", default="perceptron", type=str, help="type of position embedding"
)
parser.add_argument(
    "--norm_name",
    default="instance",
    type=str,
    help="normalization layer type in decoder",
)


def main():
    args = parser.parse_args()
    args.test_mode = True
    val_loader = get_loader(args)
    pretrained_dir = args.pretrained_dir
    model_name = args.pretrained_model_name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained_pth = os.path.join(pretrained_dir, model_name)

    resnet_path = os.path.join(
        pretrained_dir, args.resnet_pretrained_model_name
    )  # pretrained resnet의 경로
    if args.saved_checkpoint == "torchscript":
        model = torch.jit.load(pretrained_pth)
    elif args.saved_checkpoint == "ckpt":
        model = ResUNETR(
            img_size=(args.roi_x, args.roi_y, args.roi_z),
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            feature_size=args.feature_size,
            hidden_size=args.hidden_size,
            mlp_dim=args.mlp_dim,
            num_heads=args.num_heads,
            pos_embed=args.pos_embed,
            norm_name=args.norm_name,
            conv_block=True,
            res_block=True,
            dropout_rate=args.dropout_rate,
            resnet_pretrain_path=resnet_path,
        )

        model_dict = torch.load(pretrained_pth, map_location=device, weights_only=False)
        model.load_state_dict(model_dict)
    model.eval()
    model.to(device)

    with torch.no_grad():
        dice_list_case = []
        for idx, batch in enumerate(val_loader):
            # 이미지/라벨 텐서 가져오기 (cuda/CPU 상관 없이 device로)
            val_inputs = batch["image"].to(device)
            val_labels = batch["label"].to(device)

            # 1) 메타데이터가 있을 때: 파일 이름 사용
            if (
                "image_meta_dict" in batch
                and "filename_or_obj" in batch["image_meta_dict"]
            ):
                img_path = batch["image_meta_dict"]["filename_or_obj"][0]
                img_name = os.path.basename(img_path)
            else:
                # 2) 메타데이터가 없을 때: 그냥 인덱스로 이름 생성
                img_name = f"case_{idx:03d}"

            print(f"Inference on case {img_name}")
            val_outputs = sliding_window_inference(
                val_inputs, (96, 96, 96), 4, model, overlap=args.infer_overlap
            )
            val_outputs = torch.softmax(val_outputs, 1).cpu().numpy()
            val_outputs = np.argmax(val_outputs, axis=1).astype(np.uint8)
            val_labels = val_labels.cpu().numpy()[:, 0, :, :, :]
            dice_list_sub = []
            for i in range(1, 14):
                organ_Dice = dice(val_outputs[0] == i, val_labels[0] == i)
                dice_list_sub.append(organ_Dice)
            mean_dice = np.mean(dice_list_sub)
            print("Mean Organ Dice: {}".format(mean_dice))
            dice_list_case.append(mean_dice)
        print("Overall Mean Dice: {}".format(np.mean(dice_list_case)))


if __name__ == "__main__":
    main()
