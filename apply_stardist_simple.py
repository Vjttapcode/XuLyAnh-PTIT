#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script đơn giản để áp dụng StarDist cho một vài frames (test nhanh)
"""

import sys
import os
import io

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import numpy as np
from glob import glob
from PIL import Image
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from stardist.models import StarDist2D
from stardist.plot import render_label
from csbdeep.utils import normalize

print("="*70)
print("TEST NHANH STARdist VỚI FRAMES")
print("="*70)

# Cấu hình
FRAMES_DIR = 'frames'
NUM_TEST = 5  # Số frames để test
MODEL_TYPE = '2D_versatile_fluo'

# Load mô hình - thử các mô hình theo thứ tự
print(f"\n[1/2] Đang tải mô hình...")
models_to_try = [MODEL_TYPE, '2D_versatile_he', '2D_paper_dsb2018', '2D_demo']
model = None

for model_name in models_to_try:
    try:
        print(f"   Đang thử: {model_name}...")
        model = StarDist2D.from_pretrained(model_name)
        print(f"   ✅ Đã tải mô hình {model_name}")
        break
    except Exception as e:
        error_msg = str(e)
        if "privilege" in error_msg.lower() or "1314" in error_msg:
            print(f"   ⚠️  Lỗi quyền truy cập - cần chạy với quyền Admin")
        continue

if model is None:
    print("   ❌ Không thể tải mô hình!")
    print("   💡 Vui lòng chạy với quyền Administrator")
    sys.exit(1)

# Load và xử lý frames
print(f"\n[2/2] Đang xử lý {NUM_TEST} frames...")
frame_files = sorted(glob(os.path.join(FRAMES_DIR, 'frame_*.png')))[:NUM_TEST]

if len(frame_files) == 0:
    print(f"   ❌ Không tìm thấy frame nào trong: {FRAMES_DIR}")
    sys.exit(1)

# Tạo figure
fig, axes = plt.subplots(NUM_TEST, 3, figsize=(15, 5*NUM_TEST))
if NUM_TEST == 1:
    axes = axes.reshape(1, -1)

for idx, frame_path in enumerate(frame_files):
    try:
        # Load và preprocess
        img = Image.open(frame_path)
        img_array = np.array(img)
        if img_array.ndim == 3:
            img_array = np.mean(img_array, axis=2).astype(np.uint8)
        
        img_norm = normalize(img_array, 1, 99.8, axis=(0,1))
        
        # Dự đoán
        labels, details = model.predict_instances(img_norm)
        n_objects = len(details['coord'])
        
        # Hiển thị
        axes[idx, 0].imshow(img_array, cmap='gray')
        axes[idx, 0].set_title(f"Ảnh gốc\n{os.path.basename(frame_path)}")
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(render_label(labels, img=img_array))
        axes[idx, 1].set_title(f"Kết quả\n{n_objects} đối tượng")
        axes[idx, 1].axis('off')
        
        axes[idx, 2].imshow(labels, cmap='nipy_spectral')
        axes[idx, 2].set_title("Labels")
        axes[idx, 2].axis('off')
        
        print(f"   ✅ {os.path.basename(frame_path)}: {n_objects} đối tượng")
        
    except Exception as e:
        print(f"   ⚠️  Lỗi với {frame_path}: {e}")
        continue

plt.tight_layout()
output_file = 'test_stardist_results.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"\n✅ Đã lưu kết quả vào: {output_file}")

print("\n" + "="*70)
print("HOÀN TẤT!")
print("="*70)
print("\nĐể xử lý tất cả frames, chạy: python apply_stardist_to_frames.py")

