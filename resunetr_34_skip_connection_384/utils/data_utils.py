import math
import os

import numpy as np
import torch

from monai import data, transforms
from monai.data import (
    load_decathlon_datalist,
)  # MONAI에서 Medical Segmentation Decathlon(MSD) 형식의 JSON 파일을 읽어서 훈련/검증용 데이터 리스트를 만들어주는 함수


class Sampler(torch.utils.data.Sampler):
    def __init__(
        self, dataset, num_replicas=None, rank=None, shuffle=True, make_even=True
    ):
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()
        self.shuffle = shuffle
        self.make_even = make_even
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        indices = list(range(len(self.dataset)))
        self.valid_length = len(
            indices[self.rank : self.total_size : self.num_replicas]
        )

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
        if self.make_even:
            if len(indices) < self.total_size:
                if self.total_size - len(indices) < len(indices):
                    indices += indices[: (self.total_size - len(indices))]
                else:
                    extra_ids = np.random.randint(
                        low=0, high=len(indices), size=self.total_size - len(indices)
                    )
                    indices += [indices[ids] for ids in extra_ids]
            assert len(indices) == self.total_size
        indices = indices[self.rank : self.total_size : self.num_replicas]
        self.num_samples = len(indices)
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


def get_loader(args):
    data_dir = args.data_dir
    datalist_json = os.path.join(data_dir, args.json_list)
    train_transform = transforms.Compose(
        [
            transforms.LoadImaged(
                keys=["image", "label"]
            ),  # nii.gz 파일을 메모리로 로딩함
            transforms.EnsureChannelFirstd(
                keys=["image", "label"],
                channel_dim="no_channel",
            ),  # 채널 차원 추가
            transforms.Orientationd(
                keys=["image", "label"], axcodes="RAS"
            ),  # 의료영상은 병원/기계마다 orientation이 다름. -> 이를 RAS(Right-Anterior-Superior) 기준으로 통일
            transforms.Spacingd(
                keys=["image", "label"],
                pixdim=(args.space_x, args.space_y, args.space_z),
                mode=("bilinear", "nearest"),
            ),  # voxel spacing(1 pixel의 물리적 크기)을 (1mm, 1mm, 1mm) 같은 기준으로 맞춤.
            transforms.ScaleIntensityRanged(
                keys=["image"],
                a_min=args.a_min,
                a_max=args.a_max,
                b_min=args.b_min,
                b_max=args.b_max,
                clip=True,
            ),  # CT 값(a_min~a_max)을 → (b_min~b_max) 범위로 정규화
            transforms.CropForegroundd(
                keys=["image", "label"], source_key="image", allow_smaller=True
            ),  # 이미지의 foreground(장기, 조직)를 기반으로 빈 배경 부분을 잘라냄.
            transforms.RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=(args.roi_x, args.roi_y, args.roi_z),
                pos=1,
                neg=1,
                num_samples=4,
                image_key="image",
                image_threshold=0,
            ),  # ROI 크기(예: 96×96×96)로 랜덤 패치를 4개 추출. 라벨이 있는 위치(positive)와 배경 위치(negative)를 1:1로 샘플링
            transforms.RandFlipd(
                keys=["image", "label"], prob=args.RandFlipd_prob, spatial_axis=0
            ),  # x축/ y축/ z축으로 랜덤 뒤집기
            transforms.RandFlipd(
                keys=["image", "label"], prob=args.RandFlipd_prob, spatial_axis=1
            ),
            transforms.RandFlipd(
                keys=["image", "label"], prob=args.RandFlipd_prob, spatial_axis=2
            ),
            transforms.RandRotate90d(
                keys=["image", "label"], prob=args.RandRotate90d_prob, max_k=3
            ),  # 90°, 180°, 270° 랜덤 회전
            transforms.RandScaleIntensityd(
                keys="image", factors=0.1, prob=args.RandScaleIntensityd_prob
            ),  # intensity를 ±10% 스케일 조절
            transforms.RandShiftIntensityd(
                keys="image", offsets=0.1, prob=args.RandShiftIntensityd_prob
            ),  # 밝기를 +0.1 또는 -0.1 shift
            transforms.ToTensord(keys=["image", "label"]),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image", "label"]),
            transforms.EnsureChannelFirstd(
                keys=["image", "label"],
                channel_dim="no_channel",
            ),  # 채널 차원 추가
            transforms.Orientationd(keys=["image", "label"], axcodes="RAS"),
            transforms.Spacingd(
                keys=["image", "label"],
                pixdim=(args.space_x, args.space_y, args.space_z),
                mode=("bilinear", "nearest"),
            ),
            transforms.ScaleIntensityRanged(
                keys=["image"],
                a_min=args.a_min,
                a_max=args.a_max,
                b_min=args.b_min,
                b_max=args.b_max,
                clip=True,
            ),
            transforms.CropForegroundd(
                keys=["image", "label"], source_key="image", allow_smaller=True
            ),
            transforms.ToTensord(keys=["image", "label"]),
        ]
    )

    if args.test_mode:
        test_files = load_decathlon_datalist(
            datalist_json, True, "validation", base_dir=data_dir
        )
        test_ds = data.Dataset(data=test_files, transform=val_transform)
        test_sampler = Sampler(test_ds, shuffle=False) if args.distributed else None
        test_loader = data.DataLoader(
            test_ds,
            batch_size=1,
            shuffle=False,
            num_workers=args.workers,
            sampler=test_sampler,
            pin_memory=True,
            persistent_workers=True,
        )
        loader = test_loader
    else:
        datalist = load_decathlon_datalist(
            datalist_json, True, "training", base_dir=data_dir
        )
        if args.use_normal_dataset:
            train_ds = data.Dataset(data=datalist, transform=train_transform)
        else:
            train_ds = data.CacheDataset(
                data=datalist,
                transform=train_transform,
                cache_num=18,
                cache_rate=1.0,
                num_workers=args.workers,
            )
        train_sampler = Sampler(train_ds) if args.distributed else None
        train_loader = data.DataLoader(  # train_ds를 읽어서 모델 학습에 사용할 mini-batch를 만들어 주는 DataLoader
            train_ds,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            num_workers=args.workers,
            sampler=train_sampler,
            pin_memory=True,
            persistent_workers=True,
        )
        val_files = load_decathlon_datalist(
            datalist_json, True, "validation", base_dir=data_dir
        )
        val_ds = data.Dataset(data=val_files, transform=val_transform)
        val_sampler = Sampler(val_ds, shuffle=False) if args.distributed else None
        val_loader = data.DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=args.workers,
            sampler=val_sampler,
            pin_memory=True,
            persistent_workers=True,
        )
        loader = [train_loader, val_loader]

    return loader
