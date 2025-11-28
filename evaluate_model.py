#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script đánh giá chi tiết mô hình CNN đã huấn luyện
"""

import sys
import os
import numpy as np
from pathlib import Path
from glob import glob
from PIL import Image
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from stardist.models import StarDist2D
from stardist.matching import matching, matching_dataset
from csbdeep.utils import normalize

print("="*70)
print("ĐÁNH GIÁ CHI TIẾT MÔ HÌNH CNN")
print("="*70)

# ============================================================================
# CẤU HÌNH
# ============================================================================
MODEL_DIR = 'models/cnn_object_detection'
MODEL_NAME = 'cnn_object_detection'
FRAMES_DIR = 'frames'
TEST_SIZE = 20  # Số ảnh để test

# ============================================================================
# LOAD MÔ HÌNH
# ============================================================================
print("\n[1/4] Đang tải mô hình...")

try:
    model = StarDist2D(None, name=MODEL_NAME, basedir=MODEL_DIR)
    print(f"   ✅ Đã tải mô hình từ: {MODEL_DIR}")
except Exception as e:
    print(f"   ❌ Lỗi khi tải mô hình: {e}")
    sys.exit(1)

# ============================================================================
# LOAD DỮ LIỆU TEST
# ============================================================================
print("\n[2/4] Đang load dữ liệu test...")

frame_files = sorted(glob(os.path.join(FRAMES_DIR, 'frame_*.png')))
if len(frame_files) == 0:
    print(f"   ❌ Không tìm thấy frame nào trong: {FRAMES_DIR}")
    sys.exit(1)

# Lấy một số ảnh để test
test_files = frame_files[:TEST_SIZE]
print(f"   Sử dụng {len(test_files)} ảnh để đánh giá")

# Load ảnh
X_test = []
for f in test_files:
    try:
        img = Image.open(f)
        img_array = np.array(img)
        if img_array.ndim == 3:
            img_array = np.mean(img_array, axis=2).astype(np.uint8)
        X_test.append(img_array)
    except Exception as e:
        print(f"   ⚠️  Lỗi khi load {f}: {e}")
        continue

print(f"   ✅ Đã load {len(X_test)} ảnh")

# Chuẩn hóa
X_test_norm = [normalize(x, 1, 99.8, axis=(0,1)) for x in X_test]

# ============================================================================
# TẠO GROUND TRUTH (Nếu có labels thật, thay thế phần này)
# ============================================================================
print("\n[3/4] Đang tạo ground truth labels...")
print("   (Sử dụng pretrained model để tạo ground truth)")

try:
    pretrained_model = StarDist2D.from_pretrained('2D_versatile_fluo')
    Y_test = []
    for img in X_test_norm:
        labels, _ = pretrained_model.predict_instances(img)
        Y_test.append(labels.astype(np.uint16))
    print(f"   ✅ Đã tạo {len(Y_test)} ground truth labels")
except Exception as e:
    print(f"   ⚠️  Không thể tạo ground truth: {e}")
    print("   Sử dụng labels rỗng")
    Y_test = [np.zeros_like(x, dtype=np.uint16) for x in X_test]

# ============================================================================
# DỰ ĐOÁN VÀ ĐÁNH GIÁ
# ============================================================================
print("\n[4/4] Đang dự đoán và đánh giá...")

# Dự đoán
Y_pred = []
for img in X_test_norm:
    labels, _ = model.predict_instances(img)
    Y_pred.append(labels)

print(f"   ✅ Đã dự đoán {len(Y_pred)} ảnh")

# Đánh giá với nhiều threshold
print("\n" + "="*70)
print("KẾT QUẢ ĐÁNH GIÁ")
print("="*70)

thresholds = [0.3, 0.5, 0.7]
best_f1 = 0
best_thresh = 0

for thresh in thresholds:
    results = matching_dataset(Y_test, Y_pred, thresh=thresh)
    print(f"\nThreshold: {thresh}")
    print(f"  Precision: {results.precision:.4f}")
    print(f"  Recall:    {results.recall:.4f}")
    print(f"  F1 Score:  {results.f1:.4f}")
    print(f"  Average IoU: {results.mean_true_score:.4f}")
    print(f"  TP: {results.tp}, FP: {results.fp}, FN: {results.fn}")
    
    if results.f1 > best_f1:
        best_f1 = results.f1
        best_thresh = thresh

print("\n" + "="*70)
print(f"THRESHOLD TỐI ƯU: {best_thresh} (F1 = {best_f1:.4f})")
print("="*70)

# Thống kê chi tiết
print("\nTHỐNG KÊ CHI TIẾT:")
print(f"  Tổng số ảnh test: {len(X_test)}")
total_gt = sum([len(np.unique(y[y > 0])) for y in Y_test])
total_pred = sum([len(np.unique(y[y > 0])) for y in Y_pred])
print(f"  Tổng đối tượng ground truth: {total_gt}")
print(f"  Tổng đối tượng dự đoán: {total_pred}")
print(f"  Tỷ lệ phát hiện: {total_pred/total_gt*100:.1f}%" if total_gt > 0 else "  Tỷ lệ phát hiện: N/A")

# Lưu kết quả
output_file = 'evaluation_results.txt'
with open(output_file, 'w', encoding='utf-8') as f:
    f.write("KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH CNN\n")
    f.write("="*70 + "\n\n")
    f.write(f"Threshold tối ưu: {best_thresh}\n")
    f.write(f"F1 Score tốt nhất: {best_f1:.4f}\n\n")
    for thresh in thresholds:
        results = matching_dataset(Y_test, Y_pred, thresh=thresh)
        f.write(f"Threshold: {thresh}\n")
        f.write(f"  Precision: {results.precision:.4f}\n")
        f.write(f"  Recall: {results.recall:.4f}\n")
        f.write(f"  F1 Score: {results.f1:.4f}\n")
        f.write(f"  Average IoU: {results.mean_true_score:.4f}\n\n")

print(f"\n✅ Đã lưu kết quả vào: {output_file}")

print("\n" + "="*70)
print("HOÀN TẤT ĐÁNH GIÁ!")
print("="*70)

