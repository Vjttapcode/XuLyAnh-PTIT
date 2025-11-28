# Hướng Dẫn Áp Dụng StarDist Cho Frames

## Tổng Quan

Script này sử dụng mô hình **StarDist pretrained** (đã được huấn luyện sẵn) để phát hiện đối tượng trong các frame ảnh mà không cần huấn luyện lại.

## Cài Đặt

Đảm bảo đã cài đặt StarDist:

```bash
pip install stardist tensorflow
```

## Sử Dụng

### 1. Test Nhanh (5 frames đầu tiên)

```bash
python apply_stardist_simple.py
```

Script này sẽ:
- Tải mô hình pretrained
- Xử lý 5 frames đầu tiên
- Hiển thị và lưu kết quả vào `test_stardist_results.png`

### 2. Xử Lý Tất Cả Frames

```bash
python apply_stardist_to_frames.py
```

Script này sẽ:
- Tải mô hình pretrained (`2D_versatile_fluo`)
- Xử lý **TẤT CẢ** frames trong thư mục `frames/`
- Lưu kết quả vào `results_stardist/`:
  - `images/`: Hình ảnh kết quả (3 panel: ảnh gốc, kết quả, labels)
  - `labels/`: Labels dưới dạng numpy array (.npy)
  - `summary.txt`: Tóm tắt thống kê

## Các Mô Hình Có Sẵn

Bạn có thể thay đổi mô hình trong script bằng cách sửa biến `MODEL_TYPE`:

- **`2D_versatile_fluo`** (mặc định): Cho ảnh huỳnh quang
- **`2D_versatile_he`**: Cho ảnh H&E (Hematoxylin & Eosin)
- **`2D_paper_dsb2018`**: Mô hình từ bài báo DSB 2018

## Kết Quả

Sau khi chạy, bạn sẽ có:

```
results_stardist/
├── images/
│   ├── result_frame_0001.png
│   ├── result_frame_0002.png
│   └── ...
├── labels/
│   ├── frame_0001_labels.npy
│   ├── frame_0002_labels.npy
│   └── ...
└── summary.txt
```

File `summary.txt` chứa:
- Tổng số đối tượng được phát hiện
- Thống kê (trung bình, min, max, median)
- Top 10 frames có nhiều đối tượng nhất
- Chi tiết từng frame

## Lưu Ý

1. **Lần đầu chạy**: Mô hình sẽ được tải từ internet (có thể mất vài phút)
2. **Thời gian xử lý**: Phụ thuộc vào số lượng frames và GPU
3. **Bộ nhớ**: Mỗi frame được xử lý riêng, không cần lo về RAM
4. **GPU**: Nếu có GPU, sẽ tự động sử dụng để tăng tốc

## Xử Lý Lỗi

Nếu gặp lỗi:
1. Kiểm tra kết nối internet (để tải mô hình lần đầu)
2. Kiểm tra thư mục `frames/` có chứa ảnh không
3. Xem file `summary.txt` để biết frames nào gặp lỗi

## So Sánh Với Huấn Luyện Mới

| Phương pháp | Ưu điểm | Nhược điểm |
|------------|---------|------------|
| **Pretrained** (script này) | Nhanh, không cần huấn luyện | Có thể không tối ưu cho dữ liệu cụ thể |
| **Huấn luyện mới** | Tối ưu cho dữ liệu của bạn | Mất thời gian, cần labels |

**Khuyến nghị**: Bắt đầu với pretrained model, nếu kết quả chưa tốt thì mới huấn luyện lại.

