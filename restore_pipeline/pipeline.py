import sys
sys.path.append("/home/admin1/NAFNet")  # path ไปที่ repo NAFNet

import os
import cv2
import torch
import numpy as np

from basicsr.models.archs.NAFNet_arch import NAFNet
from ultralytics import YOLO


# ------------------
# Device
# ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ------------------
# Load NAFNet
# ------------------
nafnet = NAFNet(
    img_channel=3,
    width=64,
    middle_blk_num=1,
    enc_blk_nums=[1, 1, 1, 28],
    dec_blk_nums=[1, 1, 1, 1]
)

state = torch.load(
    "weights/NAFNet-GoPro-width64.pth",
    map_location="cpu"
)

# weight อยู่ใน key "params"
nafnet.load_state_dict(state["params"], strict=True)
nafnet = nafnet.to(device).eval()


# ------------------
# Load YOLO
# ------------------
yolo = YOLO("weights/best.pt")


# ------------------
# Folders
# ------------------
input_dir = "input_images"
os.makedirs("output/restored", exist_ok=True)
os.makedirs("output/detected", exist_ok=True)


# ------------------
# Pipeline
# ------------------
for img_name in os.listdir(input_dir):
    img_path = os.path.join(input_dir, img_name)

    img = cv2.imread(img_path)
    if img is None:
        continue

    # BGR -> RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ---- Restoration (NAFNet) ----
    with torch.no_grad():
        inp = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
        inp = inp.float().div(255.0).to(device)

        restored = nafnet(inp)
        restored = restored.clamp(0, 1)

    restored_img = (
        restored[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255.0
    ).astype(np.uint8)

    # save restored
    restored_bgr = cv2.cvtColor(restored_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"output/restored/{img_name}", restored_bgr)

    # ---- YOLO Detection ----
    # สำคัญ: ทำให้ contiguous ก่อนส่งเข้า YOLO
    # RGB -> BGR ก่อนส่งเข้า YOLO
    restored_bgr = cv2.cvtColor(restored_img, cv2.COLOR_RGB2BGR)
    restored_bgr = np.ascontiguousarray(restored_bgr)

    results = yolo(restored_bgr)
    detected_img = results[0].plot()   # output เป็น BGR อยู่แล้ว


    cv2.imwrite(f"output/detected/{img_name}", detected_img)

    print(f"✅ Done: {img_name}")


print("🎉 Pipeline Finished Successfully")

