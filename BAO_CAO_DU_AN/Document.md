# Báo cáo dự án

## Phân loại bệnh trên lá cây bằng Deep Learning

**Dự án:** Leaf Detector Model  
**Ngày cập nhật:** 29/11/2026  

> Đây là tài liệu báo cáo dự án độc lập. Tài liệu này không thay thế và không liên kết đến README GitHub của dự án.

---

## 1. Tổng quan

Leaf Detector Model là hệ thống Python sử dụng thị giác máy tính và học sâu để phân loại ảnh lá cây thành một trong **38 lớp cây - tình trạng bệnh**. Một số nhãn mô tả lá khỏe mạnh, trong khi các nhãn còn lại mô tả bệnh cụ thể.

Dự án sử dụng mô hình **ResNet-50** với transfer learning để trích xuất đặc trưng ảnh. Hệ thống còn có mô hình baseline dựa trên đặc trưng màu sắc, kích thước và histogram làm đối tượng so sánh.

Hệ thống cung cấp:

- pipeline tạo manifest dữ liệu;
- phân tích dữ liệu bằng EDA;
- huấn luyện và đánh giá mô hình;
- sinh ma trận nhầm lẫn và báo cáo theo từng lớp;
- dự đoán qua dòng lệnh;
- giao diện web cục bộ bằng Gradio.

### Quy tắc quan trọng

Đây là bài toán **phân loại ảnh**, không phải phát hiện vị trí lá hay phân đoạn vùng bệnh:

- mô hình nhận một ảnh hoặc vùng ảnh lá;
- mô hình gán ảnh vào một trong 38 lớp đã học;
- mô hình không tự xác định tọa độ lá trong ảnh phức tạp;
- mô hình không phải công cụ chẩn đoán cuối cùng.

---

## 2. Mục tiêu và phạm vi

### Mục tiêu

1. Xây dựng quy trình tiền xử lý và huấn luyện phân loại lá cây.
2. Fine-tune ResNet-50 cho 38 lớp của dataset.
3. So sánh mô hình CNN với baseline đặc trưng thủ công.
4. Đánh giá mô hình bằng accuracy, precision, recall, F1-score và confusion matrix.
5. Cung cấp công cụ dự đoán qua CLI và giao diện web.

### Phạm vi dữ liệu

Dataset nghiên cứu là **New Plant Diseases Dataset** trên Kaggle:

- khoảng 87.867 ảnh;
- 38 lớp cây - tình trạng bệnh;
- 14 nhóm loài cây;
- ảnh gốc kích thước 256 x 256;
- 70.295 ảnh huấn luyện;
- 17.572 ảnh validation theo thống kê EDA hiện có.

Dữ liệu gốc có dung lượng khoảng 4 GB và được lưu riêng. Kho mã nguồn công khai không bao gồm bộ ảnh gốc.

### Giới hạn

Mô hình chỉ hoạt động đáng tin cậy trong bối cảnh dữ liệu đã học. Ảnh không thuộc 38 lớp, lá ngoài loài đã học hoặc ảnh có nền phức tạp vẫn có thể được ép về một lớp gần nhất.

---

## 3. Công nghệ sử dụng

- **Ngôn ngữ:** Python
- **Học sâu:** PyTorch, Torchvision
- **Mô hình:** ResNet-50 pretrained trên ImageNet
- **Xử lý ảnh:** Pillow
- **Dữ liệu và cấu hình:** CSV, JSON, PyYAML
- **Phân tích:** NumPy, Matplotlib
- **Giao diện:** Gradio

Cấu hình chung được lưu trong `config/config.yaml`:

| Thông số | Giá trị |
|---|---|
| Kích thước ảnh đầu vào | 224 x 224 |
| Batch size huấn luyện | 64 |
| Batch size validation | 128 |
| Num workers | 4 |
| Mean RGB | 0.485, 0.456, 0.406 |
| Std RGB | 0.229, 0.224, 0.225 |
| Số lớp | 38 |

---

## 4. Cấu trúc giải pháp

| Thành phần | Vai trò |
|---|---|
| `src/dataset.py` | Tìm dữ liệu, kiểm tra lớp, tạo manifest CSV và PyTorch DataLoader |
| `src/eda.py` | Kiểm tra ảnh, kích thước, số lượng lớp và rủi ro giao nhau giữa hai split |
| `src/feature_engineering.py` | Tạo đặc trưng màu sắc, kích thước và histogram |
| `src/model.py` | Xây dựng ResNet-50 và mô hình baseline |
| `src/train.py` | Huấn luyện mô hình CNN hoặc baseline |
| `src/evaluate.py` | Tính metric, confusion matrix và danh sách ảnh dự đoán sai |
| `src/predict.py` | Dự đoán top-k cho một ảnh |
| `demo_web.py` | Giao diện Gradio hỗ trợ tải ảnh và cắt vùng lá bằng hai điểm |
| `config/class_mapping.json` | Ánh xạ 38 nhãn sang chỉ số lớp từ 0 đến 37 |

---

## 5. Quy trình dữ liệu

### 5.1. Chuẩn bị manifest

Mỗi record trong manifest lưu:

- đường dẫn tương đối đến ảnh;
- split: `train` hoặc `valid`;
- tên lớp;
- chỉ số lớp.

Hai tệp manifest chính là:

- `dataset/processed/train_manifest.csv`;
- `dataset/processed/valid_manifest.csv`.

### 5.2. Chia tập

Pipeline gom các ảnh augment có cùng ảnh gốc theo source stem, sau đó chia theo tỷ lệ khoảng 80/20 với seed 42. Cách chia này nhằm ngăn các biến thể của cùng một ảnh gốc xuất hiện đồng thời trong train và validation.

### 5.3. Tiền xử lý ảnh

Quá trình huấn luyện áp dụng:

- random resized crop;
- lật ngang hoặc dọc;
- điều chỉnh màu;
- resize về 224 x 224;
- chuẩn hóa theo thống kê RGB của ImageNet.

Quá trình validation và dự đoán sử dụng resize xác định và chuẩn hóa tương tự, không áp dụng augmentation ngẫu nhiên.

---

## 6. Thiết kế mô hình

### 6.1. ResNet-50

ResNet-50 pretrained được sử dụng làm backbone:

- đóng băng phần lớn backbone;
- fine-tune `layer4`;
- thay head phân loại thành một tầng Dropout, Linear 2048 -> 512, ReLU, Dropout và Linear 512 -> 38 lớp.

Cấu hình huấn luyện chính:

| Thông số | Giá trị |
|---|---|
| Hàm mất mát | CrossEntropy với label smoothing 0.1 |
| Optimizer | AdamW |
| Learning rate head | 0.001 |
| Learning rate layer4 | 0.0001 |
| Scheduler | Cosine Annealing |
| Mixed precision | Tự bật khi sử dụng CUDA |

### 6.2. Mô hình baseline

Baseline trích xuất 63 đặc trưng gồm kích thước, aspect ratio, thống kê RGB/HSV và histogram từng kênh. Đặc trưng được chuẩn hóa và đưa vào mạng fully-connected nhỏ.

Baseline có vai trò so sánh. Mô hình chính của dự án là ResNet-50 huấn luyện trực tiếp trên pixels.

---

## 7. Kết quả thực nghiệm

### 7.1. So sánh mô hình

| Mô hình | Accuracy | Macro precision | Macro recall | Macro F1 | Ảnh sai |
|---|---:|---:|---:|---:|---:|
| Baseline đặc trưng | 81.91% | chưa lưu rõ trong metric hiện có | chưa lưu rõ trong metric hiện có | 81.73% | 3.178 / 17.572 |
| ResNet-50 | 99.09% | 99.07% | 99.09% | 99.07% | 160 / 17.570 |

Các kết quả baseline và ResNet-50 được lưu theo các lần chạy khác nhau, nên chỉ nên sử dụng cho mục đích so sánh tham khảo. Số mẫu validation trong artifacts không hoàn toàn trùng khớp: một bộ ghi 17.572 ảnh, bộ metric ResNet hiện ghi 17.570 ảnh.

### 7.2. Kết quả ResNet-50

Checkpoint hiện có có metadata:

- kiến trúc `resnet50`;
- 38 lớp;
- pretrained `True`;
- dung lượng khoảng 94 MiB;
- lịch sử checkpoint hiện lưu một epoch.

Mức accuracy của checkpoint và metrics hiện tại là 99.09%, nhưng kết quả chưa được xem là bằng chứng mô hình đã sẵn sàng triển khai thực tế.

### 7.3. Phân tích theo lớp

Ba lớp có F1 thấp nhất trong metrics hiện có:

| Lớp | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Corn - Cercospora leaf spot Gray leaf spot | 91.42% | 98.30% | 94.74% |
| Corn - Northern Leaf Blight | 98.44% | 92.65% | 95.45% |
| Tomato - Target Spot | 97.27% | 95.96% | 96.61% |

Các lớp này cần được kiểm tra kỹ trong confusion matrix vì các triệu chứng có thể tương tự bệnh lá khác, góc chụp hoặc điều kiện ánh sáng.

---

## 8. Phân tích chất lượng dữ liệu

### Điểm tích cực

Theo EDA đã lưu:

- 87.867 ảnh được kiểm tra;
- không ghi nhận ảnh thiếu;
- không ghi nhận ảnh không đọc được;
- 38 lớp có ảnh trong train và validation;
- kích thước ảnh thống nhất 256 x 256;
- phân bố lớp tương đối cân bằng.

### Rủi ro cần xử lý

EDA đã lưu cảnh báo có **7.625 source stem xuất hiện ở cả train và validation**. Điều này cho thấy có nguy cơ rò rỉ dữ liệu tương quan nếu ảnh augment chưa được gom đúng cách.

Ngoài ra:

- thư mục dữ liệu gốc `data/` hiện không có trong workspace;
- số dòng manifest hiện có khác với số dòng trong tệp CSV và summary;
- metric không ghi đầy đủ checkpoint ID, manifest hash hoặc phiên bản dataset;
- checkpoint CNN hiện chỉ có lịch sử một epoch.

Vì vậy, số liệu 99.09% chỉ mang tính kết quả hiện có trên validation artifact. Cần tái tạo dữ liệu, manifest và đánh giá trước khi kết luận khả năng tổng quát hóa.

---

## 9. Giao diện sử dụng

Giao diện Gradio cho phép:

1. tải ảnh hoặc dán ảnh từ clipboard;
2. xem ảnh gốc;
3. chọn hai góc của chiếc lá để cắt thủ công;
4. xem vùng ảnh đã cắt;
5. xem 3 lớp có xác suất cao nhất;
6. xem tên loài cây, trạng thái khỏe/bệnh và độ tin cậy.

Việc cắt ảnh là thao tác người dùng lựa chọn thủ công. Giao diện không thực hiện object detection hoặc segmentation tự động.

---

## 10. Hướng dẫn chạy dự án

### Cài đặt môi trường

```powershell
python -m pip install -r requirements.txt
python -m pip install gradio kaggle
```

`requirements.txt` hiện chưa khai báo `gradio` và `kaggle`, dù hai thành phần này được sử dụng bởi giao diện và notebook tải dữ liệu.

### Tạo manifest

```powershell
python -c "from src.dataset import generate_dataset_manifests; print(generate_dataset_manifests())"
```

### Chạy EDA

```powershell
python -m src.eda
```

### Tạo đặc trưng baseline

```powershell
python -m src.feature_engineering
```

### Huấn luyện mô hình

```powershell
python -m src.train --epochs 10
```

### Đánh giá mô hình

```powershell
python -m src.evaluate --checkpoint models/plant_disease_resnet50.pt
```

### Dự đoán một ảnh

```powershell
python -m src.predict --image "C:\duong-dan\la-cay.jpg"
```

### Khởi chạy giao diện

```powershell
python demo_web.py
```

---

## 11. Ưu điểm

- pipeline khá đầy đủ, từ dữ liệu đến giao diện;
- thiết kế mã nguồn tách rõ dataset, mô hình, huấn luyện và đánh giá;
- sử dụng transfer learning với ResNet-50;
- lưu checkpoint theo cơ chế tệp tạm để giảm rủi ro ghi hỏng;
- đánh giá cả metric tổng thể lẫn từng lớp;
- có danh sách ảnh dự đoán sai và confusion matrix;
- có baseline để so sánh với mô hình CNN;
- có test dành cho pipeline dữ liệu và export kết quả.

## 12. Hạn chế

- chưa có cơ chế từ chối ảnh ngoài miền dữ liệu;
- softmax chỉ là score xếp hạng, không phải xác suất chẩn đoán đã hiệu chuẩn;
- chưa đánh giá tự động trên ảnh thực địa độc lập;
- resize cố định có thể làm biến dạng tỷ lệ ảnh;
- dữ liệu gốc và provenance chưa đồng nhất trong các artifact hiện có;
- mô hình chưa có cơ chế phát hiện lá hoặc tìm vùng lá tự động;
- UI chưa kiểm tra hoàn thiện ảnh ngoài 38 lớp;
- dependency cho Gradio và Kaggle chưa được khai báo đầy đủ trong `requirements.txt`.

---

## 13. Hướng cải thiện

1. Khôi phục dataset gốc và tạo lại toàn bộ manifest.
2. Xác nhận source stem overlap bằng 0 trước khi huấn luyện.
3. Tách train, validation và test theo nguồn ảnh gốc để tránh rò rỉ.
4. Huấn luyện nhiều epoch và theo dõi train/validation loss.
5. Lưu seed, commit, manifest hash, checkpoint hash, thời gian và cấu hình cùng metric.
6. Thêm tập ảnh thực địa và ảnh ngoài 38 lớp.
7. Hiệu chuẩn confidence và xây dựng cơ chế “không chắc chắn”.
8. Tự động phát hiện/cắt lá thay vì phụ thuộc hai điểm do người dùng chọn.
9. Thống nhất mã nguồn, loại bỏ bản sao trong `notebooks/src/` nếu không còn cần.
10. Tối ưu kích thước checkpoint, thời gian suy luận và mức tài nguyên khi triển khai.

---

## 14. Kết luận

Dự án đã triển khai một pipeline phân loại 38 lớp bệnh và tình trạng lá cây bằng ResNet-50. Hệ thống gồm xử lý dữ liệu, EDA, feature baseline, huấn luyện, đánh giá, suy luận CLI và giao diện Gradio.

Kết quả ResNet-50 hiện lưu là 99.09% accuracy và 99.07% macro F1 trên bộ validation artifact. Tuy nhiên, kết quả này cần được kiểm chứng lại vì dữ liệu gốc chưa có trong workspace, source overlap đã từng xuất hiện trong EDA và các artifact lưu số lượng mẫu không hoàn toàn đồng nhất.

Ưu tiên tiếp theo là tái lập dữ liệu không rò rỉ, lưu provenance đầy đủ và đánh giá mô hình trên tập ảnh độc lập. Sau đó mới có thể xem kết quả là cơ sở triển khai thực tế; kết quả dự đoán vẫn nên được sử dụng làm thông tin tham khảo, không thay thế chuyên gia nông học hoặc chẩn đoán sinh học.
