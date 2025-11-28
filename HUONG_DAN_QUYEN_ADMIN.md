# Hướng Dẫn Chạy Với Quyền Administrator

## Vấn Đề

Khi chạy script, bạn có thể gặp lỗi:
```
[WinError 1314] A required privilege is not held by the client
```

Đây là lỗi về quyền truy cập trên Windows khi StarDist cố gắng giải nén mô hình vào thư mục `.keras`.

## Giải Pháp

### Cách 1: Chạy PowerShell/CMD với quyền Administrator

1. **Tìm PowerShell hoặc CMD** trong Start Menu
2. **Click chuột phải** → Chọn **"Run as administrator"**
3. **Chuyển đến thư mục dự án**:
   ```powershell
   cd D:\LapTrinh\XLA\XLA
   ```
4. **Chạy script**:
   ```powershell
   python apply_stardist_simple.py
   ```
   hoặc
   ```powershell
   python apply_stardist_to_frames.py
   ```

### Cách 2: Sử dụng mô hình đã có sẵn

Nếu mô hình đã được tải trước đó (có thể từ lần chạy khác), script sẽ tự động thử các mô hình khác nhau.

### Cách 3: Thay đổi thư mục lưu mô hình (Nâng cao)

Bạn có thể thay đổi biến môi trường để lưu mô hình ở thư mục khác:

```powershell
# Trong PowerShell
$env:KERAS_HOME = "D:\models\keras"
python apply_stardist_to_frames.py
```

## Kiểm Tra Mô Hình Đã Tải

Chạy script kiểm tra:

```bash
python check_and_load_model.py
```

Script này sẽ:
- Liệt kê các mô hình có sẵn
- Thử load từng mô hình
- Báo cáo mô hình nào có thể sử dụng

## Lưu Ý

- **Lần đầu tiên**: Mô hình sẽ được tải từ internet (khoảng 5-10 MB)
- **Sau khi tải**: Mô hình được lưu tại `C:\Users\<TênUser>\.keras\models\StarDist2D\`
- **Lần sau**: Script sẽ sử dụng mô hình đã tải, không cần tải lại

## Sau Khi Tải Thành Công

Sau khi mô hình đã được tải và giải nén thành công, bạn có thể chạy script bình thường mà không cần quyền Administrator nữa.

