#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ví dụ đơn giản sử dụng StarDist để phân đoạn nhân tế bào
Chạy script này để xem StarDist hoạt động với mô hình có sẵn
"""

print("Đang khởi động StarDist...")

# Import các thư viện cần thiết
from stardist.models import StarDist2D
from stardist.data import test_image_nuclei_2d
from stardist.plot import render_label
from csbdeep.utils import normalize
import matplotlib.pyplot as plt
import numpy as np

print("✅ Đã import các thư viện")

# Bước 1: Tải mô hình đã huấn luyện sẵn
print("\n1. Đang tải mô hình pretrained...")
print("   (Lần đầu tiên sẽ tải mô hình từ internet, có thể mất vài phút)")

try:
    # Xem danh sách mô hình có sẵn
    print("\n   Các mô hình có sẵn:")
    StarDist2D.from_pretrained()
    
    # Tải mô hình cho ảnh huỳnh quang
    model = StarDist2D.from_pretrained('2D_versatile_fluo')
    print("   ✅ Đã tải mô hình '2D_versatile_fluo'")
except Exception as e:
    print(f"   ❌ Lỗi khi tải mô hình: {e}")
    print("   Vui lòng kiểm tra kết nối internet và thử lại")
    exit(1)

# Bước 2: Tải ảnh test
print("\n2. Đang tải ảnh test...")
try:
    img = test_image_nuclei_2d()
    print(f"   ✅ Đã tải ảnh: kích thước = {img.shape}")
    print(f"   Kiểu dữ liệu: {img.dtype}, Giá trị min/max: {img.min()}/{img.max()}")
except Exception as e:
    print(f"   ❌ Lỗi khi tải ảnh: {e}")
    exit(1)

# Bước 3: Chuẩn hóa ảnh
print("\n3. Đang chuẩn hóa ảnh...")
img_norm = normalize(img, 1, 99.8)
print("   ✅ Đã chuẩn hóa ảnh")

# Bước 4: Dự đoán
print("\n4. Đang chạy dự đoán...")
print("   (Quá trình này có thể mất vài giây...)")
try:
    labels, details = model.predict_instances(img_norm)
    n_objects = len(details['coord'])
    print(f"   ✅ Hoàn thành! Đã phát hiện {n_objects} nhân tế bào")
except Exception as e:
    print(f"   ❌ Lỗi khi dự đoán: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Bước 5: Hiển thị kết quả
print("\n5. Đang tạo hình ảnh kết quả...")
try:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Ảnh gốc
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Ảnh gốc', fontsize=14)
    axes[0].axis('off')
    
    # Kết quả phân đoạn
    axes[1].imshow(render_label(labels, img=img))
    axes[1].set_title(f'Kết quả phân đoạn\n({n_objects} đối tượng)', fontsize=14)
    axes[1].axis('off')
    
    # Chỉ labels
    axes[2].imshow(labels, cmap='nipy_spectral')
    axes[2].set_title('Labels (mỗi màu = 1 đối tượng)', fontsize=14)
    axes[2].axis('off')
    
    plt.tight_layout()
    
    # Lưu kết quả
    output_file = 'ket_qua_phan_doan.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"   ✅ Đã lưu kết quả vào file: {output_file}")
    
    # Hiển thị
    print("\n   Đang hiển thị kết quả...")
    plt.show()
    
except Exception as e:
    print(f"   ⚠️  Lỗi khi hiển thị (có thể do không có GUI): {e}")
    print(f"   Nhưng dự đoán đã thành công! Số đối tượng: {n_objects}")

# Thống kê
print("\n" + "="*60)
print("THỐNG KÊ KẾT QUẢ")
print("="*60)
print(f"Số đối tượng được phát hiện: {n_objects}")
print(f"Kích thước ảnh: {img.shape}")
print(f"Số pixel trong mỗi đối tượng:")
if n_objects > 0:
    unique, counts = np.unique(labels[labels > 0], return_counts=True)
    print(f"  - Trung bình: {counts.mean():.1f} pixels")
    print(f"  - Nhỏ nhất: {counts.min()} pixels")
    print(f"  - Lớn nhất: {counts.max()} pixels")

print("\n" + "="*60)
print("HOÀN TẤT!")
print("="*60)
print("\nBạn đã chạy thành công ví dụ StarDist!")
print("Tiếp theo, bạn có thể:")
print("  1. Xem các notebook trong thư mục examples/ để học cách huấn luyện")
print("  2. Sử dụng mô hình này với ảnh của riêng bạn")
print("  3. Huấn luyện mô hình mới với dữ liệu của bạn")
print("\nXem file HUONG_DAN_CHAY_CODE.md để biết thêm chi tiết.")


