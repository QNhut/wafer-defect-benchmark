# Cấu trúc thư mục `notebooks/`

Mỗi giai đoạn xử lý và bộ dữ liệu tăng cường được gom riêng vào một thư mục khớp với `configs/aug/*.yaml`:

- **`00_preprocessing/`** — Notebook tiền xử lý ảnh, EDA, làm sạch nhãn & sinh 3 bộ dữ liệu tăng cường (`Tang_cuong_data_Wafer_Defect_v3.ipynb`).
- **`aug0_clean/`** — Bộ dữ liệu gốc **Clean Only** (`configs/aug/aug0_none.yaml`):
  - `01_kaggle_train_yolo_clean.ipynb` (YOLOv11n/s Det & Seg)
  - `02_kaggle_train_rtdetr_clean.ipynb` (RT-DETR-L)
  - `03_kaggle_train_rcnn_clean.ipynb` (Mask R-CNN & Faster R-CNN)
  - `04_kaggle_train_yolov8_v9_seg_clean.ipynb` (YOLOv8n/s-Seg & tùy chọn YOLOv9c-Seg)
  - `05_kaggle_benchmark_summary.ipynb` (Tổng hợp bảng, biểu đồ, Ma trận nhầm lẫn & ảnh lỗi)
- **`aug1_geo_light/`** — Bộ tăng cường 1 (`configs/aug/aug1_geo_light.yaml`): đủ 5 notebook `01`–`05` (bổ sung **`RF-DETR-Seg-L`** trong `02_kaggle_train_detr_*`).
- **`aug2_balanced_targeted/`** — Bộ tăng cường 2 (`configs/aug/aug2_balanced_targeted.yaml`): đủ 5 notebook `01`–`05` (bổ sung **`RF-DETR-Seg-L`** trong `02_kaggle_train_detr_*`).
- **`aug3_balanced_copypaste/`** — Bộ tăng cường 3 (`configs/aug/aug3_balanced_copypaste.yaml`): đủ 5 notebook `01`–`05` (bổ sung **`RF-DETR-Seg-L`** trong `02_kaggle_train_detr_*`).
- **`legacy/`** — Notebook gộp cũ (`kaggle_train_launcher.ipynb`) giữ lại để tham khảo.
