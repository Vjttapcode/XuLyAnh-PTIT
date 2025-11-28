#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script xem kết quả chi tiết - hiển thị các frame có kết quả tốt/xấu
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
from stardist.plot import render_label
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("XEM KẾT QUẢ CHI TIẾT")
print("="*70)

# ============================================================================
# CẤU HÌNH
# ============================================================================
RESULTS_DIR = 'results_stardist'
LABELS_DIR = os.path.join(RESULTS_DIR, 'labels')
FRAMES_DIR = 'frames'
NUM_SAMPLES = 6  # Số frame mẫu để hiển thị

# ============================================================================
# LOAD VÀ PHÂN TÍCH
# ============================================================================
print("\n[1/3] Đang phân tích kết quả...")

label_files = sorted(glob(os.path.join(LABELS_DIR, '*.npy')))
if len(label_files) == 0:
    print(f"   ❌ Không tìm thấy kết quả")
    sys.exit(1)

# Tính số đối tượng cho mỗi frame
frame_stats = []
for label_file in label_files:
    try:
        labels = np.load(label_file)
        n_objects = len(np.unique(labels[labels > 0]))
        frame_name = os.path.basename(label_file).replace('_labels.npy', '.png')
        frame_stats.append({
            'file': frame_name,
            'path': label_file,
            'n_objects': n_objects,
            'labels': labels
        })
    except:
        continue

if len(frame_stats) == 0:
    print("   ❌ Không có dữ liệu hợp lệ")
    sys.exit(1)

# Sắp xếp theo số đối tượng
frame_stats_sorted = sorted(frame_stats, key=lambda x: x['n_objects'])

# Chọn các frame mẫu
n_samples = min(NUM_SAMPLES, len(frame_stats_sorted))
indices = [
    0,  # Ít nhất
    len(frame_stats_sorted) // 4,  # 25%
    len(frame_stats_sorted) // 2,  # 50% (median)
    3 * len(frame_stats_sorted) // 4,  # 75%
    len(frame_stats_sorted) - 1,  # Nhiều nhất
    len(frame_stats_sorted) // 3  # Thêm một mẫu
]

selected_frames = [frame_stats_sorted[i] for i in sorted(set(indices))[:n_samples]]

print(f"   ✅ Đã chọn {len(selected_frames)} frame mẫu để hiển thị")

# ============================================================================
# HIỂN THỊ CÁC FRAME MẪU
# ============================================================================
print("\n[2/3] Đang load và xử lý ảnh...")

fig, axes = plt.subplots(len(selected_frames), 3, figsize=(15, 5*len(selected_frames)))
if len(selected_frames) == 1:
    axes = axes.reshape(1, -1)

for idx, frame_info in enumerate(selected_frames):
    try:
        # Load ảnh gốc
        img_path = os.path.join(FRAMES_DIR, frame_info['file'])
        img = Image.open(img_path)
        img_array = np.array(img)
        if img_array.ndim == 3:
            img_array = np.mean(img_array, axis=2).astype(np.uint8)
        
        labels = frame_info['labels']
        n_objects = frame_info['n_objects']
        
        # Ảnh gốc
        axes[idx, 0].imshow(img_array, cmap='gray')
        axes[idx, 0].set_title(f"Ảnh gốc\n{frame_info['file']}\n({n_objects} đối tượng)", 
                              fontsize=10, fontweight='bold')
        axes[idx, 0].axis('off')
        
        # Kết quả với overlay
        axes[idx, 1].imshow(render_label(labels, img=img_array))
        axes[idx, 1].set_title(f"Kết quả phát hiện\n{n_objects} đối tượng", 
                              fontsize=10, fontweight='bold')
        axes[idx, 1].axis('off')
        
        # Chỉ labels
        axes[idx, 2].imshow(labels, cmap='nipy_spectral')
        axes[idx, 2].set_title("Labels\n(Mỗi màu = 1 đối tượng)", 
                              fontsize=10)
        axes[idx, 2].axis('off')
        
    except Exception as e:
        print(f"   ⚠️  Lỗi khi xử lý {frame_info['file']}: {e}")
        continue

plt.tight_layout()
output_file = os.path.join(RESULTS_DIR, 'xem_ket_qua_chi_tiet.png')
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"   ✅ Đã lưu hình ảnh vào: {output_file}")

# ============================================================================
# THỐNG KÊ CÁC FRAME ĐẶC BIỆT
# ============================================================================
print("\n[3/3] Thống kê các frame đặc biệt...")

print("\n" + "="*70)
print("TOP 10 FRAMES CÓ NHIỀU ĐỐI TƯỢNG NHẤT")
print("="*70)
top_frames = sorted(frame_stats, key=lambda x: x['n_objects'], reverse=True)[:10]
for i, frame in enumerate(top_frames, 1):
    print(f"{i:2d}. {frame['file']:25s}: {frame['n_objects']:3d} đối tượng")

print("\n" + "="*70)
print("TOP 10 FRAMES CÓ ÍT ĐỐI TƯỢNG NHẤT")
print("="*70)
bottom_frames = sorted(frame_stats, key=lambda x: x['n_objects'])[:10]
for i, frame in enumerate(bottom_frames, 1):
    print(f"{i:2d}. {frame['file']:25s}: {frame['n_objects']:3d} đối tượng")

# Tính thống kê
n_objects_list = [f['n_objects'] for f in frame_stats]
mean_objects = np.mean(n_objects_list)
std_objects = np.std(n_objects_list)

print("\n" + "="*70)
print("PHÂN TÍCH")
print("="*70)
print(f"Trung bình: {mean_objects:.1f} đối tượng/frame")
print(f"Độ lệch chuẩn: {std_objects:.1f}")
print(f"Frames trên trung bình: {sum(1 for n in n_objects_list if n > mean_objects)}")
print(f"Frames dưới trung bình: {sum(1 for n in n_objects_list if n < mean_objects)}")

print("\n" + "="*70)
print("HOÀN TẤT!")
print("="*70)
print(f"\n📊 Xem hình ảnh chi tiết: {output_file}")

