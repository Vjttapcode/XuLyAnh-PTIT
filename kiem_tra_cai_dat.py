#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script kiểm tra cài đặt StarDist
Chạy script này để kiểm tra xem môi trường đã được cài đặt đúng chưa
"""
import sys
import io

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

print("=" * 60)
print("KIỂM TRA CÀI ĐẶT STARdist")
print("=" * 60)

# Kiểm tra Python version
print("\n1. Kiểm tra phiên bản Python...")
python_version = sys.version_info
print(f"   Python {python_version.major}.{python_version.minor}.{python_version.micro}")
if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 6):
    print("   ❌ CẢNH BÁO: StarDist yêu cầu Python 3.6 trở lên!")
else:
    print("   ✅ Phiên bản Python phù hợp")

# Kiểm tra TensorFlow
print("\n2. Kiểm tra TensorFlow...")
try:
    import tensorflow as tf
    tf_version = tf.__version__
    print(f"   ✅ TensorFlow {tf_version} đã được cài đặt")
    
    # Kiểm tra GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"   ✅ GPU được phát hiện: {len(gpus)} GPU(s)")
        for i, gpu in enumerate(gpus):
            print(f"      - GPU {i}: {gpu.name}")
    else:
        print("   ⚠️  Không phát hiện GPU (sẽ sử dụng CPU)")
except ImportError:
    print("   ❌ TensorFlow chưa được cài đặt!")
    print("   Chạy: pip install tensorflow")

# Kiểm tra StarDist
print("\n3. Kiểm tra StarDist...")
try:
    import stardist
    print(f"   ✅ StarDist đã được cài đặt")
    
    # Kiểm tra các module chính
    try:
        from stardist.models import StarDist2D
        print("   ✅ Module StarDist2D có thể import")
    except ImportError as e:
        print(f"   ❌ Lỗi import StarDist2D: {e}")
    
    try:
        from stardist.data import test_image_nuclei_2d
        print("   ✅ Module data có thể import")
    except ImportError as e:
        print(f"   ❌ Lỗi import data module: {e}")
        
except ImportError:
    print("   ❌ StarDist chưa được cài đặt!")
    print("   Chạy: pip install stardist")

# Kiểm tra các thư viện phụ thuộc
print("\n4. Kiểm tra các thư viện phụ thuộc...")
dependencies = {
    'numpy': 'numpy',
    'scipy': 'scipy',
    'matplotlib': 'matplotlib',
    'scikit-image': 'skimage',
    'tifffile': 'tifffile',
    'csbdeep': 'csbdeep',
}

for name, import_name in dependencies.items():
    try:
        __import__(import_name)
        print(f"   ✅ {name} đã được cài đặt")
    except ImportError:
        print(f"   ❌ {name} chưa được cài đặt")
        print(f"      Chạy: pip install {name}")

# Kiểm tra Jupyter
print("\n5. Kiểm tra Jupyter Notebook...")
try:
    import jupyter
    print("   ✅ Jupyter đã được cài đặt")
except ImportError:
    print("   ⚠️  Jupyter chưa được cài đặt (không bắt buộc)")
    print("   Chạy: pip install jupyter notebook")

# Test chức năng cơ bản
print("\n6. Kiểm tra chức năng cơ bản...")
try:
    from stardist.models import StarDist2D
    from stardist.data import test_image_nuclei_2d
    from csbdeep.utils import normalize
    
    print("   Đang tải mô hình test...")
    model = StarDist2D.from_pretrained('2D_versatile_fluo')
    print("   ✅ Mô hình pretrained có thể tải được")
    
    print("   Đang tải ảnh test...")
    img = test_image_nuclei_2d()
    print(f"   ✅ Ảnh test đã tải: shape = {img.shape}")
    
    print("   Đang chạy dự đoán test...")
    labels, details = model.predict_instances(normalize(img))
    print(f"   ✅ Dự đoán thành công: {len(details['coord'])} đối tượng được phát hiện")
    
except Exception as e:
    print(f"   ❌ Lỗi khi test chức năng: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("HOÀN TẤT KIỂM TRA")
print("=" * 60)
print("\nNếu tất cả đều ✅, bạn đã sẵn sàng sử dụng StarDist!")
print("Nếu có ❌, vui lòng cài đặt các package còn thiếu.")
print("\nXem file HUONG_DAN_CHAY_CODE.md để biết thêm chi tiết.")

