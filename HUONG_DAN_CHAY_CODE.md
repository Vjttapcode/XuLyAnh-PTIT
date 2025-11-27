# Hướng Dẫn Chi Tiết Chạy StarDist

## Tổng Quan
StarDist là một thư viện Python dùng để phát hiện và phân đoạn đối tượng (như tế bào, nhân tế bào) trong hình ảnh y sinh học sử dụng deep learning với hình dạng star-convex.

---

## BƯỚC 1: Cài Đặt Python và Môi Trường

### 1.1. Kiểm tra Python
StarDist yêu cầu Python 3.6 - 3.12. Kiểm tra phiên bản Python của bạn:

```bash
python --version
# hoặc
python3 --version
```

Nếu chưa có Python, tải từ [python.org](https://www.python.org/downloads/)

### 1.2. Tạo môi trường ảo (Khuyến nghị)
Tạo môi trường ảo để tránh xung đột với các package khác:

**Trên Windows:**
```bash
python -m venv stardist_env
stardist_env\Scripts\activate
```

**Trên Linux/Mac:**
```bash
python3 -m venv stardist_env
source stardist_env/bin/activate
```

---

## BƯỚC 2: Cài Đặt TensorFlow

### 2.1. Cài đặt TensorFlow 2 (Khuyến nghị)
StarDist hỗ trợ cả TensorFlow 1 và 2, nhưng TensorFlow 2 được khuyến nghị:

```bash
pip install tensorflow
```

### 2.2. Kiểm tra cài đặt TensorFlow
```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

### 2.3. Hỗ trợ GPU (Tùy chọn - Nếu có GPU NVIDIA)
Nếu bạn có GPU NVIDIA và muốn tăng tốc độ xử lý:

1. Cài đặt CUDA và cuDNN tương thích với phiên bản TensorFlow
2. Cài đặt TensorFlow với GPU:
```bash
pip install tensorflow-gpu
```

**Lưu ý:** Cần cài đặt đúng phiên bản CUDA và cuDNN. Xem hướng dẫn tại: https://www.tensorflow.org/install/gpu

---

## BƯỚC 3: Cài Đặt StarDist

### 3.1. Cài đặt từ PyPI (Cách đơn giản nhất)
```bash
pip install stardist
```

### 3.2. Nếu dùng TensorFlow 1
```bash
pip install "stardist[tf1]"
```

### 3.3. Cài đặt từ source code (Nếu muốn phát triển)
Nếu bạn đang ở trong thư mục dự án:

```bash
pip install -e .
```

### 3.4. Kiểm tra cài đặt
```bash
python -c "import stardist; print('StarDist đã được cài đặt thành công!')"
```

---

## BƯỚC 4: Cài Đặt Jupyter Notebook (Để chạy ví dụ)

### 4.1. Cài đặt Jupyter
```bash
pip install jupyter notebook
```

### 4.2. Cài đặt các thư viện bổ sung cho ví dụ
```bash
pip install matplotlib tifffile tqdm
```

---

## BƯỚC 5: Chạy Ví Dụ

### 5.1. Khởi động Jupyter Notebook
Trong thư mục dự án, chạy:

```bash
jupyter notebook
```

Trình duyệt sẽ tự động mở. Nếu không, truy cập: http://localhost:8888

### 5.2. Chạy ví dụ 2D
1. Mở thư mục `examples/2D/`
2. Chạy các notebook theo thứ tự:
   - `1_data.ipynb` - Tải và xem dữ liệu
   - `2_training.ipynb` - Huấn luyện mô hình
   - `3_prediction.ipynb` - Dự đoán trên ảnh mới

### 5.3. Chạy ví dụ 3D
Tương tự, mở thư mục `examples/3D/` và chạy các notebook theo thứ tự.

---

## BƯỚC 6: Sử Dụng Mô Hình Đã Huấn Luyện (Quick Start)

### 6.1. Sử dụng mô hình có sẵn
StarDist cung cấp các mô hình đã được huấn luyện sẵn:

```python
from stardist.models import StarDist2D
from stardist.data import test_image_nuclei_2d
from stardist.plot import render_label
from csbdeep.utils import normalize
import matplotlib.pyplot as plt

# Xem danh sách mô hình có sẵn
StarDist2D.from_pretrained()

# Tải mô hình đã huấn luyện
model = StarDist2D.from_pretrained('2D_versatile_fluo')

# Tải ảnh test
img = test_image_nuclei_2d()

# Dự đoán
labels, details = model.predict_instances(normalize(img))

# Hiển thị kết quả
plt.figure(figsize=(12, 5))
plt.subplot(1,2,1)
plt.imshow(img, cmap="gray")
plt.axis("off")
plt.title("Ảnh gốc")

plt.subplot(1,2,2)
plt.imshow(render_label(labels, img=img))
plt.axis("off")
plt.title("Kết quả phân đoạn")
plt.tight_layout()
plt.show()
```

### 6.2. Các mô hình có sẵn cho 2D:
- `2D_versatile_fluo` - Cho ảnh huỳnh quang (fluorescence)
- `2D_versatile_he` - Cho ảnh H&E (Hematoxylin & Eosin)
- `2D_paper_dsb2018` - Mô hình từ bài báo DSB 2018

---

## BƯỚC 7: Huấn Luyện Mô Hình Riêng

### 7.1. Chuẩn bị dữ liệu
Bạn cần:
- **Ảnh gốc (raw images)**: Ảnh đầu vào
- **Ảnh nhãn (label images)**: Ảnh mask với mỗi pixel được gán một ID duy nhất (0 = background, 1, 2, 3... = các đối tượng)

### 7.2. Cấu trúc thư mục
```
data/
├── train/
│   ├── images/
│   │   ├── img1.tif
│   │   ├── img2.tif
│   │   └── ...
│   └── masks/
│       ├── img1.tif
│       ├── img2.tif
│       └── ...
└── test/
    ├── images/
    └── masks/
```

### 7.3. Code huấn luyện cơ bản
```python
from stardist.models import Config2D, StarDist2D
from stardist.matching import matching_dataset
from csbdeep.utils import normalize
from glob import glob
from tifffile import imread

# Tải dữ liệu
X = sorted(glob('data/train/images/*.tif'))
Y = sorted(glob('data/train/masks/*.tif'))
X = list(map(imread, X))
Y = list(map(imread, Y))

# Chuẩn hóa dữ liệu
X = [normalize(x, 1, 99.8, axis=(0,1)) for x in X]

# Cấu hình mô hình
config = Config2D(
    n_rays=32,
    n_channel_in=1,
    grid=(2,2),
)

# Tạo mô hình
model = StarDist2D(config, name='my_model', basedir='models')

# Huấn luyện
model.train(X, Y, validation_data=(X[:3], Y[:3]))

# Lưu mô hình
model.export_TF()
```

---

## BƯỚC 8: Dự Đoán Trên Ảnh Mới

### 8.1. Sử dụng mô hình đã huấn luyện
```python
from stardist.models import StarDist2D
from csbdeep.utils import normalize
from tifffile import imread

# Tải mô hình
model = StarDist2D(None, name='my_model', basedir='models')

# Tải ảnh mới
img = imread('path/to/your/image.tif')

# Chuẩn hóa
img_norm = normalize(img, 1, 99.8)

# Dự đoán
labels, details = model.predict_instances(img_norm)

# Lưu kết quả
from tifffile import imwrite
imwrite('result.tif', labels)
```

---

## BƯỚC 9: Xử Lý Lỗi Thường Gặp

### 9.1. Lỗi cài đặt trên Windows
Nếu gặp lỗi khi cài đặt, có thể cần cài Visual Studio Build Tools:
- Tải từ: https://visualstudio.microsoft.com/downloads/
- Chọn "Build Tools for Visual Studio"
- Cài đặt "C++ build tools"

### 9.2. Lỗi import
```bash
# Kiểm tra cài đặt
pip list | grep stardist
pip list | grep tensorflow

# Cài đặt lại nếu cần
pip uninstall stardist
pip install stardist
```

### 9.3. Lỗi GPU
Nếu GPU không được sử dụng:
```python
import tensorflow as tf
print("GPU Available: ", tf.config.list_physical_devices('GPU'))
```

---

## BƯỚC 10: Tài Nguyên Bổ Sung

### 10.1. Tài liệu
- Tài liệu chính thức: https://stardist.net/
- FAQ: https://stardist.net/docs/faq.html
- GitHub: https://github.com/stardist/stardist

### 10.2. Ví dụ nâng cao
Xem trong thư mục `examples/other2D/` và `examples/other3D/`:
- Multi-class prediction
- Big data prediction
- Export to ImageJ
- BioImage.IO export

### 10.3. Hỗ trợ
- Diễn đàn: https://forum.image.sc/ (tag: stardist)
- GitHub Issues: https://github.com/stardist/stardist/issues

---

## Tóm Tắt Các Lệnh Quan Trọng

```bash
# 1. Tạo môi trường ảo
python -m venv stardist_env
stardist_env\Scripts\activate  # Windows
# source stardist_env/bin/activate  # Linux/Mac

# 2. Cài đặt TensorFlow
pip install tensorflow

# 3. Cài đặt StarDist
pip install stardist

# 4. Cài đặt Jupyter
pip install jupyter notebook matplotlib tifffile tqdm

# 5. Khởi động Jupyter
jupyter notebook

# 6. Kiểm tra cài đặt
python -c "import stardist; print('OK')"
```

---

## Lưu Ý Quan Trọng

1. **Dữ liệu huấn luyện**: Cần có ảnh gốc và ảnh mask tương ứng
2. **Định dạng ảnh**: Hỗ trợ .tif, .tiff, .png, .jpg
3. **Bộ nhớ**: Mô hình có thể tốn nhiều RAM/VRAM khi huấn luyện
4. **GPU**: Không bắt buộc nhưng sẽ nhanh hơn nhiều
5. **Python version**: Chỉ hỗ trợ Python 3.6 - 3.12

---

Chúc bạn thành công với StarDist! 🎉

