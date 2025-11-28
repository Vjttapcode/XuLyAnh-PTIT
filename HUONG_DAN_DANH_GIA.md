# Hướng Dẫn Đánh Giá Tỷ Lệ Phát Hiện

## Tổng Quan

Sau khi chạy StarDist trên tập frames, bạn cần đánh giá xem tỷ lệ phát hiện có cao hay không. Có 3 cách chính:

## 1. Chạy Script Đánh Giá Tự Động (Khuyến Nghị)

```bash
python danh_gia_ty_le_phat_hien.py
```

Script này sẽ:
- ✅ Phân tích tất cả kết quả
- ✅ Tính các chỉ số thống kê
- ✅ Đánh giá chất lượng tự động
- ✅ Tạo biểu đồ và báo cáo

### Kết Quả Sẽ Có:

1. **Thống kê chi tiết:**
   - Số đối tượng trung bình mỗi frame
   - Độ lệch chuẩn (độ ổn định)
   - Min, Max, Median
   - Tỷ lệ frames có phát hiện đối tượng

2. **Phân loại chất lượng:**
   - Không phát hiện
   - Thấp
   - Trung bình
   - Tốt
   - Rất tốt

3. **Điểm tổng thể (0-100):**
   - **≥ 80**: RẤT CAO - Mô hình hoạt động xuất sắc ✅
   - **65-79**: CAO - Mô hình hoạt động tốt ✅
   - **50-64**: TRUNG BÌNH - Có thể cần cải thiện ⚠️
   - **35-49**: THẤP - Nên điều chỉnh tham số ⚠️
   - **< 35**: RẤT THẤP - Cần kiểm tra lại ❌

4. **Biểu đồ phân tích:**
   - Histogram phân bố số đối tượng
   - Box plot
   - Phân loại chất lượng
   - Timeline theo frame

5. **Báo cáo chi tiết:**
   - File `bao_cao_danh_gia.txt` với đầy đủ thông tin

## 2. Xem Kết Quả Trực Quan

```bash
python xem_ket_qua_chi_tiet.py
```

Script này sẽ:
- Hiển thị các frame mẫu (tốt nhất, trung bình, kém nhất)
- So sánh trực quan
- Liệt kê top 10 frames có nhiều/ít đối tượng nhất

## 3. Đọc File Summary

Xem file `results_stardist/summary.txt` để xem:
- Tổng số đối tượng được phát hiện
- Thống kê cơ bản
- Chi tiết từng frame

## Các Chỉ Số Quan Trọng

### 1. Tỷ Lệ Phát Hiện (Detection Rate)
- **Tốt**: ≥ 90% frames có đối tượng
- **Trung bình**: 70-89%
- **Thấp**: < 70%

### 2. Số Đối Tượng Trung Bình
- Phụ thuộc vào loại dữ liệu
- Nên so sánh với kỳ vọng của bạn
- **Ổn định**: Nếu tất cả frames có số lượng tương đương

### 3. Độ Ổn Định (Coefficient of Variation - CV)
- **CV < 0.3**: Rất ổn định ✅
- **CV 0.3-0.5**: Ổn định ✅
- **CV 0.5-0.7**: Khá ổn định ⚠️
- **CV > 0.7**: Không ổn định ❌

### 4. Phân Bố Chất Lượng
- Tỷ lệ frames "Tốt" và "Rất tốt" nên ≥ 50%
- Nếu nhiều frames "Thấp" hoặc "Không phát hiện" → Cần cải thiện

## Ví Dụ Kết Quả Tốt

```
✅ Tỷ lệ phát hiện: 100.0% (Rất tốt)
✅ Số đối tượng trung bình: 135.4 (Rất tốt)
✅ Độ ổn định: CV=0.11 (Rất ổn định)
✅ Tỷ lệ frames chất lượng tốt: 50.1% (Tốt)

ĐIỂM TỔNG THỂ: 82.9/100
🎉 KẾT LUẬN: Tỷ lệ phát hiện RẤT CAO! Mô hình hoạt động xuất sắc.
```

## Khi Nào Cần Cải Thiện?

### Dấu Hiệu Cần Cải Thiện:

1. **Tỷ lệ phát hiện < 70%**
   - Nhiều frames không phát hiện được đối tượng
   - → Thử điều chỉnh threshold trong prediction
   - → Thử mô hình khác (2D_versatile_he, 2D_paper_dsb2018)

2. **Số đối tượng quá thấp so với kỳ vọng**
   - → Có thể mô hình không phù hợp với dữ liệu
   - → Cân nhắc huấn luyện lại với dữ liệu của bạn

3. **Độ ổn định kém (CV > 0.7)**
   - Số đối tượng dao động nhiều giữa các frames
   - → Kiểm tra chất lượng ảnh
   - → Có thể cần preprocess ảnh tốt hơn

4. **Nhiều frames "Thấp" hoặc "Không phát hiện"**
   - → Xem các frame này có đặc điểm gì khác biệt
   - → Có thể cần data augmentation hoặc huấn luyện lại

## So Sánh Với Ground Truth (Nếu Có)

Nếu bạn có labels thật (ground truth), có thể so sánh:

```python
from stardist.matching import matching_dataset

# Load ground truth và predictions
Y_true = [...]  # Labels thật
Y_pred = [...]  # Labels dự đoán

# Đánh giá
results = matching_dataset(Y_true, Y_pred, thresh=0.5)
print(f"Precision: {results.precision:.3f}")
print(f"Recall: {results.recall:.3f}")
print(f"F1 Score: {results.f1:.3f}")
```

- **Precision**: Tỷ lệ đối tượng phát hiện đúng
- **Recall**: Tỷ lệ đối tượng thật được phát hiện
- **F1 Score**: Trung bình điều hòa của Precision và Recall

## Tóm Tắt

1. **Chạy script đánh giá**: `python danh_gia_ty_le_phat_hien.py`
2. **Xem điểm tổng thể**: ≥ 80 = Rất tốt, ≥ 65 = Tốt
3. **Kiểm tra các chỉ số**: Tỷ lệ phát hiện, độ ổn định, phân bố chất lượng
4. **Xem biểu đồ**: `results_stardist/danh_gia_ty_le_phat_hien.png`
5. **Đọc báo cáo**: `results_stardist/bao_cao_danh_gia.txt`

Nếu điểm < 65, xem phần "Khi Nào Cần Cải Thiện" để biết cách xử lý.

