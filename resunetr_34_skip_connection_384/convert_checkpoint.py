import torch
import os

src = "./runs/test/model.pt"
dst_dir = "./pretrain"
os.makedirs(dst_dir, exist_ok=True)
dst = os.path.join(dst_dir, "ResUNETR_model_best_acc.pth")

ckpt = torch.load(src, map_location="cpu", weights_only=False)  # 🔥 여기 수정

state_dict = ckpt["state_dict"]
torch.save(state_dict, dst)

print("saved:", dst)
