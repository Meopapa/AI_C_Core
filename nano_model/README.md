# SpiLiFormer Nano

Thư mục này gom model Nano đã huấn luyện trên RAF-DB:

- `checkpoint-best.pth`: checkpoint tốt nhất theo validation accuracy.
- `checkpoint-last.pth`: checkpoint tại epoch cuối trước khi early stopping.
- `nano_model.pt`: TorchScript binary chứa weights và graph activation/LIF.
- `nano_model.onnx`: đồ thị ONNX, nhận một ảnh mỗi lượt với input
  `[1, 3, 224, 224]`, trả logits `[1, 7]`.
- `nano_model.bin`: các weight và BatchNorm statistics dạng float32 raw,
  little-endian, nối liên tiếp để C đọc bằng `fread`.
- `nano_model_bin_manifest.json`: tên tensor, shape và offset tính theo byte
  lẫn số phần tử trong file `.bin`.
- `config.yaml`: cấu hình huấn luyện/đánh giá; đường dẫn dữ liệu và output đã
  được đặt theo workspace hiện tại.
- `parameters.json`: thông tin kiến trúc, số tham số và thiết lập huấn luyện.
- `class_to_idx.json`: ánh xạ nhãn lớp.

Export lại từ thư mục `raf_df_experiments/` (cần cài `onnx` trong môi trường
Python của dự án):

```bash
python tools/export_nano.py
```

Input cho TorchScript/ONNX cần resize ảnh về `224x224`, chuyển sang tensor RGB
`[0, 1]`, rồi chuẩn hóa theo ImageNet mean/std. Các file export thực thi inference
CPU/GPU qua PyTorch hoặc runtime ONNX; chúng không lưu activation của một ảnh
đầu vào cụ thể. Trace hiện tại cố định batch size là 1.

File `.bin` chỉ chứa dữ liệu tensor float32 theo thứ tự trong manifest; không
chứa graph hay mã thực thi. Các bộ đếm `num_batches_tracked` kiểu int64 được bỏ
qua vì không cần cho inference. C đọc tensor bằng `offset_bytes` và `count` trong
manifest, ví dụ:

```c
FILE *f = fopen("nano_model.bin", "rb");
fseek(f, (long)offset_bytes, SEEK_SET);
size_t read_count = fread(weights, sizeof(float), count, f);
fclose(f);
```

Binary dùng IEEE-754 float32 little-endian; chương trình C cần xử lý byte order
nếu chạy trên máy big-endian.

Run nguồn: `runs/local_20261127_nano_4_192_mlp2p5_t4_224_lr2e-3_wd1e-1_es20s60`.
Đánh giá checkpoint-best trên test split: accuracy 86.60%, macro-F1 0.8028.

Chạy đánh giá từ thư mục `raf_df_experiments/`:

```bash
python tools/run_experiment.py test nano_model/config.yaml
```

Lệnh trên cần môi trường phụ thuộc của dự án, mã nguồn model và dữ liệu RAF-DB
ở `../Raf-df`.
