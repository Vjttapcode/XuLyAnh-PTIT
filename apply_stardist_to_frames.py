#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script áp dụng mô hình StarDist pretrained cho tập dữ liệu frames
Sử dụng mô hình đã được huấn luyện sẵn để phát hiện đối tượng
"""

import sys
import os
import io

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import numpy as np
from pathlib import Path
from glob import glob
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from stardist.models import StarDist2D
from stardist.plot import render_label
from csbdeep.utils import normalize

print("="*70)
print("ÁP DỤNG MÔ HÌNH STARdist CHO FRAMES")
print("="*70)

# ============================================================================
# CẤU HÌNH
# ============================================================================
FRAMES_DIR = 'frames'
OUTPUT_DIR = 'results_stardist'
MODEL_TYPE = '2D_versatile_fluo'  # Có thể thay đổi: '2D_versatile_fluo', '2D_versatile_he', '2D_paper_dsb2018'

# Tạo thư mục output
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'images'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'labels'), exist_ok=True)

# ============================================================================
# LOAD MÔ HÌNH PRETRAINED
# ============================================================================
print("\n[1/4] Đang tải mô hình StarDist pretrained...")
print(f"   Mô hình: {MODEL_TYPE}")
print("   (Lần đầu tiên sẽ tải mô hình từ internet, có thể mất vài phút)")

# Thử các mô hình theo thứ tự ưu tiên
models_to_try = [MODEL_TYPE, '2D_versatile_he', '2D_paper_dsb2018', '2D_demo']
model = None

for model_name in models_to_try:
    try:
        print(f"   Đang thử mô hình: {model_name}...")
        model = StarDist2D.from_pretrained(model_name)
        print(f"   ✅ Đã tải mô hình {model_name} thành công")
        MODEL_TYPE = model_name  # Cập nhật để hiển thị đúng
        break
    except Exception as e:
        error_msg = str(e)
        if "privilege" in error_msg.lower() or "1314" in error_msg:
            print(f"   ⚠️  Lỗi quyền truy cập với {model_name}")
            print("   💡 Vui lòng chạy script với quyền Administrator")
            print("      Hoặc thử mô hình khác...")
        else:
            print(f"   ⚠️  Không thể load {model_name}: {error_msg}")
        continue

if model is None:
    print("\n   ❌ Không thể tải bất kỳ mô hình nào!")
    print("\n   💡 Giải pháp:")
    print("      1. Chạy PowerShell/CMD với quyền Administrator")
    print("      2. Hoặc kiểm tra kết nối internet")
    print("      3. Hoặc thử tải mô hình thủ công")
    print("\n   Các mô hình có sẵn:")
    try:
        StarDist2D.from_pretrained()
    except:
        pass
    sys.exit(1)

# ============================================================================
# LOAD DANH SÁCH FRAMES
# ============================================================================
print("\n[2/4] Đang tìm frames...")

frame_files = sorted(glob(os.path.join(FRAMES_DIR, 'frame_*.png')))
if len(frame_files) == 0:
    print(f"   ❌ Không tìm thấy frame nào trong: {FRAMES_DIR}")
    sys.exit(1)

print(f"   ✅ Tìm thấy {len(frame_files)} frames")

# ============================================================================
# XỬ LÝ VÀ DỰ ĐOÁN
# ============================================================================
print("\n[3/4] Đang xử lý và dự đoán...")
print("   (Quá trình này có thể mất vài phút tùy vào số lượng frames)")

results = []
errors = []

for idx, frame_path in enumerate(tqdm(frame_files, desc="Processing frames")):
    try:
        # Load ảnh
        img = Image.open(frame_path)
        img_array = np.array(img)
        
        # Chuyển sang grayscale nếu là RGB
        if img_array.ndim == 3:
            # Chuyển RGB sang grayscale (weighted average)
            img_array = np.mean(img_array, axis=2).astype(np.uint8)
        
        # Chuẩn hóa ảnh
        img_norm = normalize(img_array, 1, 99.8, axis=(0,1))
        
        # Dự đoán
        labels, details = model.predict_instances(img_norm)
        
        # Thống kê
        n_objects = len(details['coord'])
        frame_name = os.path.basename(frame_path)
        
        results.append({
            'file': frame_name,
            'n_objects': n_objects,
            'labels': labels,
            'img': img_array,
            'img_norm': img_norm,
            'details': details
        })
        
        # Lưu labels (numpy array)
        label_file = os.path.join(OUTPUT_DIR, 'labels', frame_name.replace('.png', '_labels.npy'))
        np.save(label_file, labels)
        
    except Exception as e:
        error_msg = f"Lỗi khi xử lý {os.path.basename(frame_path)}: {e}"
        errors.append(error_msg)
        print(f"\n   ⚠️  {error_msg}")
        continue

print(f"\n   ✅ Đã xử lý thành công {len(results)}/{len(frame_files)} frames")
if errors:
    print(f"   ⚠️  {len(errors)} frames có lỗi")

# ============================================================================
# LƯU KẾT QUẢ HÌNH ẢNH
# ============================================================================
print("\n[4/4] Đang lưu kết quả hình ảnh...")

# Lưu từng ảnh kết quả
for result in tqdm(results, desc="Saving images"):
    try:
        frame_name = result['file']
        
        # Tạo figure với 3 subplot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Ảnh gốc
        axes[0].imshow(result['img'], cmap='gray')
        axes[0].set_title(f"Ảnh gốc\n{frame_name}", fontsize=12)
        axes[0].axis('off')
        
        # Kết quả với overlay
        axes[1].imshow(render_label(result['labels'], img=result['img']))
        axes[1].set_title(f"Kết quả phát hiện\n{result['n_objects']} đối tượng", fontsize=12)
        axes[1].axis('off')
        
        # Chỉ labels
        axes[2].imshow(result['labels'], cmap='nipy_spectral')
        axes[2].set_title("Labels\n(Mỗi màu = 1 đối tượng)", fontsize=12)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        # Lưu
        output_file = os.path.join(OUTPUT_DIR, 'images', f"result_{frame_name}")
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"   ⚠️  Lỗi khi lưu kết quả cho {result['file']}: {e}")

# ============================================================================
# LƯU TÓM TẮT
# ============================================================================
summary_file = os.path.join(OUTPUT_DIR, 'summary.txt')
with open(summary_file, 'w', encoding='utf-8') as f:
    f.write("TÓM TẮT KẾT QUẢ PHÁT HIỆN ĐỐI TƯỢNG\n")
    f.write("="*70 + "\n\n")
    f.write(f"Mô hình sử dụng: {MODEL_TYPE}\n")
    f.write(f"Tổng số frames: {len(frame_files)}\n")
    f.write(f"Số frames xử lý thành công: {len(results)}\n")
    f.write(f"Số frames lỗi: {len(errors)}\n\n")
    
    if results:
        total_objects = sum([r['n_objects'] for r in results])
        n_objects_list = [r['n_objects'] for r in results]
        
        f.write("THỐNG KÊ ĐỐI TƯỢNG:\n")
        f.write(f"  Tổng số đối tượng được phát hiện: {total_objects}\n")
        f.write(f"  Trung bình: {total_objects/len(results):.2f} đối tượng/ảnh\n")
        f.write(f"  Tối thiểu: {min(n_objects_list)} đối tượng\n")
        f.write(f"  Tối đa: {max(n_objects_list)} đối tượng\n")
        f.write(f"  Median: {np.median(n_objects_list):.1f} đối tượng\n\n")
        
        f.write("CHI TIẾT TỪNG FRAME:\n")
        f.write("-"*70 + "\n")
        for result in results:
            f.write(f"{result['file']}: {result['n_objects']} đối tượng\n")
    
    if errors:
        f.write("\n\nCÁC LỖI GẶP PHẢI:\n")
        f.write("-"*70 + "\n")
        for error in errors:
            f.write(f"{error}\n")

print(f"   ✅ Đã lưu tóm tắt vào: {summary_file}")

# ============================================================================
# HIỂN THỊ THỐNG KÊ
# ============================================================================
print("\n" + "="*70)
print("THỐNG KÊ KẾT QUẢ")
print("="*70)

if results:
    total_objects = sum([r['n_objects'] for r in results])
    n_objects_list = [r['n_objects'] for r in results]
    
    print(f"\nTổng số frames xử lý: {len(results)}")
    print(f"Tổng số đối tượng được phát hiện: {total_objects}")
    print(f"Trung bình: {total_objects/len(results):.2f} đối tượng/ảnh")
    print(f"Tối thiểu: {min(n_objects_list)} đối tượng")
    print(f"Tối đa: {max(n_objects_list)} đối tượng")
    print(f"Median: {np.median(n_objects_list):.1f} đối tượng")
    
    # Top 10 frames có nhiều đối tượng nhất
    sorted_results = sorted(results, key=lambda x: x['n_objects'], reverse=True)
    print(f"\nTop 10 frames có nhiều đối tượng nhất:")
    for i, r in enumerate(sorted_results[:10], 1):
        print(f"  {i}. {r['file']}: {r['n_objects']} đối tượng")

if errors:
    print(f"\n⚠️  Có {len(errors)} frames gặp lỗi (xem chi tiết trong summary.txt)")

print("\n" + "="*70)
print("HOÀN TẤT!")
print("="*70)
print(f"\nKết quả đã được lưu tại: {OUTPUT_DIR}/")
print(f"  - Hình ảnh kết quả: {OUTPUT_DIR}/images/")
print(f"  - Labels (numpy): {OUTPUT_DIR}/labels/")
print(f"  - Tóm tắt: {OUTPUT_DIR}/summary.txt")

