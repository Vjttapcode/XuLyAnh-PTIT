#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script đánh giá tỷ lệ phát hiện đối tượng
Phân tích kết quả và đưa ra đánh giá về chất lượng phát hiện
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
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("ĐÁNH GIÁ TỶ LỆ PHÁT HIỆN ĐỐI TƯỢNG")
print("="*70)

# ============================================================================
# CẤU HÌNH
# ============================================================================
RESULTS_DIR = 'results_stardist'
LABELS_DIR = os.path.join(RESULTS_DIR, 'labels')
FRAMES_DIR = 'frames'

# ============================================================================
# LOAD KẾT QUẢ
# ============================================================================
print("\n[1/4] Đang load kết quả...")

# Load tất cả labels
label_files = sorted(glob(os.path.join(LABELS_DIR, '*.npy')))
if len(label_files) == 0:
    print(f"   ❌ Không tìm thấy kết quả trong: {LABELS_DIR}")
    print("   Vui lòng chạy 'python apply_stardist_to_frames.py' trước")
    sys.exit(1)

print(f"   ✅ Tìm thấy {len(label_files)} kết quả")

# Load labels và tính số đối tượng
n_objects_list = []
labels_data = []

for label_file in label_files:
    try:
        labels = np.load(label_file)
        n_objects = len(np.unique(labels[labels > 0]))  # Số đối tượng (bỏ background = 0)
        n_objects_list.append(n_objects)
        labels_data.append(labels)
    except Exception as e:
        print(f"   ⚠️  Lỗi khi load {label_file}: {e}")
        continue

if len(n_objects_list) == 0:
    print("   ❌ Không có dữ liệu hợp lệ")
    sys.exit(1)

n_objects_array = np.array(n_objects_list)
total_objects = np.sum(n_objects_array)

print(f"   ✅ Đã load {len(n_objects_list)} kết quả hợp lệ")
print(f"   Tổng số đối tượng được phát hiện: {total_objects}")

# ============================================================================
# PHÂN TÍCH THỐNG KÊ
# ============================================================================
print("\n[2/4] Đang phân tích thống kê...")

# Tính các thống kê cơ bản
mean_objects = np.mean(n_objects_array)
median_objects = np.median(n_objects_array)
std_objects = np.std(n_objects_array)
min_objects = np.min(n_objects_array)
max_objects = np.max(n_objects_array)

# Tính percentile
p25 = np.percentile(n_objects_array, 25)
p75 = np.percentile(n_objects_array, 75)

# Tính tỷ lệ frames có đối tượng
frames_with_objects = np.sum(n_objects_array > 0)
frames_without_objects = len(n_objects_array) - frames_with_objects
detection_rate = frames_with_objects / len(n_objects_array) * 100

print("\n" + "="*70)
print("THỐNG KÊ CHI TIẾT")
print("="*70)
print(f"\n📊 Số đối tượng trung bình mỗi frame: {mean_objects:.2f}")
print(f"📊 Số đối tượng median: {median_objects:.1f}")
print(f"📊 Độ lệch chuẩn: {std_objects:.2f}")
print(f"📊 Tối thiểu: {min_objects} đối tượng")
print(f"📊 Tối đa: {max_objects} đối tượng")
print(f"📊 Percentile 25%: {p25:.1f}")
print(f"📊 Percentile 75%: {p75:.1f}")
print(f"\n📈 Tỷ lệ frames có phát hiện đối tượng: {detection_rate:.1f}%")
print(f"   - Frames có đối tượng: {frames_with_objects}")
print(f"   - Frames không có đối tượng: {frames_without_objects}")

# ============================================================================
# ĐÁNH GIÁ CHẤT LƯỢNG
# ============================================================================
print("\n[3/4] Đang đánh giá chất lượng...")

# Phân loại chất lượng
def evaluate_quality(n_objects, mean_val, std_val):
    """Đánh giá chất lượng dựa trên số đối tượng"""
    if n_objects == 0:
        return "Không phát hiện"
    elif n_objects < mean_val - std_val:
        return "Thấp"
    elif n_objects < mean_val:
        return "Trung bình"
    elif n_objects < mean_val + std_val:
        return "Tốt"
    else:
        return "Rất tốt"

quality_distribution = {
    "Không phát hiện": 0,
    "Thấp": 0,
    "Trung bình": 0,
    "Tốt": 0,
    "Rất tốt": 0
}

for n_obj in n_objects_list:
    quality = evaluate_quality(n_obj, mean_objects, std_objects)
    quality_distribution[quality] += 1

print("\n" + "="*70)
print("PHÂN LOẠI CHẤT LƯỢNG")
print("="*70)
for quality, count in quality_distribution.items():
    percentage = count / len(n_objects_list) * 100
    bar = "█" * int(percentage / 2)
    print(f"{quality:20s}: {count:4d} frames ({percentage:5.1f}%) {bar}")

# Đánh giá tổng thể
print("\n" + "="*70)
print("ĐÁNH GIÁ TỔNG THỂ")
print("="*70)

# Tiêu chí đánh giá
criteria = []

# 1. Tỷ lệ phát hiện
if detection_rate >= 90:
    criteria.append(("✅ Tỷ lệ phát hiện", f"{detection_rate:.1f}%", "Rất tốt"))
elif detection_rate >= 70:
    criteria.append(("⚠️  Tỷ lệ phát hiện", f"{detection_rate:.1f}%", "Tốt"))
elif detection_rate >= 50:
    criteria.append(("⚠️  Tỷ lệ phát hiện", f"{detection_rate:.1f}%", "Trung bình"))
else:
    criteria.append(("❌ Tỷ lệ phát hiện", f"{detection_rate:.1f}%", "Thấp"))

# 2. Số đối tượng trung bình
if mean_objects >= 10:
    criteria.append(("✅ Số đối tượng trung bình", f"{mean_objects:.1f}", "Rất tốt"))
elif mean_objects >= 5:
    criteria.append(("✅ Số đối tượng trung bình", f"{mean_objects:.1f}", "Tốt"))
elif mean_objects >= 2:
    criteria.append(("⚠️  Số đối tượng trung bình", f"{mean_objects:.1f}", "Trung bình"))
else:
    criteria.append(("❌ Số đối tượng trung bình", f"{mean_objects:.1f}", "Thấp"))

# 3. Độ ổn định (dựa trên độ lệch chuẩn)
cv = std_objects / mean_objects if mean_objects > 0 else 0  # Coefficient of variation
if cv < 0.3:
    criteria.append(("✅ Độ ổn định", f"CV={cv:.2f}", "Rất ổn định"))
elif cv < 0.5:
    criteria.append(("✅ Độ ổn định", f"CV={cv:.2f}", "Ổn định"))
elif cv < 0.7:
    criteria.append(("⚠️  Độ ổn định", f"CV={cv:.2f}", "Khá ổn định"))
else:
    criteria.append(("❌ Độ ổn định", f"CV={cv:.2f}", "Không ổn định"))

# 4. Tỷ lệ frames chất lượng tốt
good_quality_rate = (quality_distribution["Tốt"] + quality_distribution["Rất tốt"]) / len(n_objects_list) * 100
if good_quality_rate >= 70:
    criteria.append(("✅ Tỷ lệ frames chất lượng tốt", f"{good_quality_rate:.1f}%", "Rất tốt"))
elif good_quality_rate >= 50:
    criteria.append(("✅ Tỷ lệ frames chất lượng tốt", f"{good_quality_rate:.1f}%", "Tốt"))
elif good_quality_rate >= 30:
    criteria.append(("⚠️  Tỷ lệ frames chất lượng tốt", f"{good_quality_rate:.1f}%", "Trung bình"))
else:
    criteria.append(("❌ Tỷ lệ frames chất lượng tốt", f"{good_quality_rate:.1f}%", "Thấp"))

for criterion, value, status in criteria:
    print(f"{criterion:35s}: {value:10s} ({status})")

# Tính điểm tổng thể (0-100)
score = 0
score += min(detection_rate, 100) * 0.3  # 30% cho tỷ lệ phát hiện
score += min(mean_objects / 10 * 100, 100) * 0.2  # 20% cho số đối tượng
score += max(0, (1 - cv) * 100) * 0.2  # 20% cho độ ổn định
score += good_quality_rate * 0.3  # 30% cho chất lượng

print(f"\n{'ĐIỂM TỔNG THỂ':35s}: {score:.1f}/100")

if score >= 80:
    print("🎉 KẾT LUẬN: Tỷ lệ phát hiện RẤT CAO! Mô hình hoạt động xuất sắc.")
elif score >= 65:
    print("✅ KẾT LUẬN: Tỷ lệ phát hiện CAO. Mô hình hoạt động tốt.")
elif score >= 50:
    print("⚠️  KẾT LUẬN: Tỷ lệ phát hiện TRUNG BÌNH. Có thể cần cải thiện.")
elif score >= 35:
    print("⚠️  KẾT LUẬN: Tỷ lệ phát hiện THẤP. Nên điều chỉnh tham số hoặc huấn luyện lại.")
else:
    print("❌ KẾT LUẬN: Tỷ lệ phát hiện RẤT THẤP. Cần kiểm tra lại dữ liệu và mô hình.")

# ============================================================================
# TẠO BIỂU ĐỒ
# ============================================================================
print("\n[4/4] Đang tạo biểu đồ phân tích...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Histogram phân bố số đối tượng
axes[0, 0].hist(n_objects_array, bins=min(50, len(set(n_objects_array))), edgecolor='black', alpha=0.7)
axes[0, 0].axvline(mean_objects, color='r', linestyle='--', linewidth=2, label=f'Trung bình: {mean_objects:.1f}')
axes[0, 0].axvline(median_objects, color='g', linestyle='--', linewidth=2, label=f'Median: {median_objects:.1f}')
axes[0, 0].set_xlabel('Số đối tượng mỗi frame')
axes[0, 0].set_ylabel('Số lượng frames')
axes[0, 0].set_title('Phân bố số đối tượng được phát hiện')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Box plot
bp = axes[0, 1].boxplot([n_objects_array], vert=True, patch_artist=True)
bp['boxes'][0].set_facecolor('lightblue')
axes[0, 1].set_ylabel('Số đối tượng')
axes[0, 1].set_title('Box Plot - Phân bố số đối tượng')
axes[0, 1].grid(True, alpha=0.3)

# 3. Biểu đồ cột phân loại chất lượng
qualities = list(quality_distribution.keys())
counts = list(quality_distribution.values())
colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
bars = axes[1, 0].bar(qualities, counts, color=colors[:len(qualities)])
axes[1, 0].set_ylabel('Số lượng frames')
axes[1, 0].set_title('Phân loại chất lượng phát hiện')
axes[1, 0].tick_params(axis='x', rotation=45)
for i, (bar, count) in enumerate(zip(bars, counts)):
    height = bar.get_height()
    axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{count}\n({count/len(n_objects_list)*100:.1f}%)',
                    ha='center', va='bottom')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 4. Timeline số đối tượng theo frame
axes[1, 1].plot(range(len(n_objects_array)), n_objects_array, 'b-', alpha=0.6, linewidth=1)
axes[1, 1].axhline(mean_objects, color='r', linestyle='--', linewidth=2, label=f'Trung bình: {mean_objects:.1f}')
axes[1, 1].fill_between(range(len(n_objects_array)), 
                        mean_objects - std_objects, 
                        mean_objects + std_objects, 
                        alpha=0.2, color='red', label=f'±1 SD')
axes[1, 1].set_xlabel('Frame số')
axes[1, 1].set_ylabel('Số đối tượng')
axes[1, 1].set_title('Số đối tượng theo từng frame')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
output_file = os.path.join(RESULTS_DIR, 'danh_gia_ty_le_phat_hien.png')
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"   ✅ Đã lưu biểu đồ vào: {output_file}")

# ============================================================================
# LƯU BÁO CÁO CHI TIẾT
# ============================================================================
report_file = os.path.join(RESULTS_DIR, 'bao_cao_danh_gia.txt')
with open(report_file, 'w', encoding='utf-8') as f:
    f.write("BÁO CÁO ĐÁNH GIÁ TỶ LỆ PHÁT HIỆN ĐỐI TƯỢNG\n")
    f.write("="*70 + "\n\n")
    
    f.write("THỐNG KÊ CƠ BẢN\n")
    f.write("-"*70 + "\n")
    f.write(f"Tổng số frames phân tích: {len(n_objects_list)}\n")
    f.write(f"Tổng số đối tượng được phát hiện: {total_objects}\n")
    f.write(f"Số đối tượng trung bình mỗi frame: {mean_objects:.2f}\n")
    f.write(f"Số đối tượng median: {median_objects:.1f}\n")
    f.write(f"Độ lệch chuẩn: {std_objects:.2f}\n")
    f.write(f"Tối thiểu: {min_objects} đối tượng\n")
    f.write(f"Tối đa: {max_objects} đối tượng\n")
    f.write(f"Percentile 25%: {p25:.1f}\n")
    f.write(f"Percentile 75%: {p75:.1f}\n")
    f.write(f"Tỷ lệ frames có phát hiện đối tượng: {detection_rate:.1f}%\n\n")
    
    f.write("PHÂN LOẠI CHẤT LƯỢNG\n")
    f.write("-"*70 + "\n")
    for quality, count in quality_distribution.items():
        percentage = count / len(n_objects_list) * 100
        f.write(f"{quality:20s}: {count:4d} frames ({percentage:5.1f}%)\n")
    
    f.write("\nĐÁNH GIÁ TỔNG THỂ\n")
    f.write("-"*70 + "\n")
    for criterion, value, status in criteria:
        f.write(f"{criterion:35s}: {value:10s} ({status})\n")
    
    f.write(f"\nĐIỂM TỔNG THỂ: {score:.1f}/100\n")
    
    if score >= 80:
        f.write("\nKẾT LUẬN: Tỷ lệ phát hiện RẤT CAO! Mô hình hoạt động xuất sắc.\n")
    elif score >= 65:
        f.write("\nKẾT LUẬN: Tỷ lệ phát hiện CAO. Mô hình hoạt động tốt.\n")
    elif score >= 50:
        f.write("\nKẾT LUẬN: Tỷ lệ phát hiện TRUNG BÌNH. Có thể cần cải thiện.\n")
    elif score >= 35:
        f.write("\nKẾT LUẬN: Tỷ lệ phát hiện THẤP. Nên điều chỉnh tham số hoặc huấn luyện lại.\n")
    else:
        f.write("\nKẾT LUẬN: Tỷ lệ phát hiện RẤT THẤP. Cần kiểm tra lại dữ liệu và mô hình.\n")

print(f"   ✅ Đã lưu báo cáo chi tiết vào: {report_file}")

print("\n" + "="*70)
print("HOÀN TẤT ĐÁNH GIÁ!")
print("="*70)
print(f"\n📊 Xem biểu đồ: {output_file}")
print(f"📄 Xem báo cáo: {report_file}")

