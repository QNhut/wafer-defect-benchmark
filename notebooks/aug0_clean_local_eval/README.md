# Local Evaluation & XAI Notebooks (01–05) — Không cần Train lại

Thư mục này chứa bộ 5 notebook chạy trực tiếp trên máy cá nhân (Mac/PC) bằng cách **dán 1 đường dẫn duy nhất `KAGGLE_OUTPUT_PATH`** trỏ tới Output tải về từ Kaggle (file `.zip` hoặc thư mục đã giải nén).

## Danh sách notebook
1. `01_local_eval_yolo.ipynb` — Đánh giá & XAI cho nhóm **YOLOv11** (`yolov11n/s_det`, `yolov11n/s_seg`).
2. `02_local_eval_detr.ipynb` — Đánh giá & XAI cho nhóm **DETR** (`rtdetr_l_det`, `rfdetr_seg_l`).
3. `03_local_eval_rcnn.ipynb` — Đánh giá & XAI cho nhóm **R-CNN** (`faster_rcnn_r50`, `mask_rcnn_r50`).
4. `04_local_eval_yolov8_v9_seg.ipynb` — Đánh giá & XAI cho nhóm **YOLOv8-Seg & YOLOv9-Seg**.
5. `05_local_benchmark_summary.ipynb` — Tổng hợp toàn bộ **01–04** (bảng BBox & Mask mAP, Recall/Precision/F1, FPS, Training Curves, Confusion Matrix, ảnh lỗi & XAI tổng hợp).

## Cách sử dụng nhanh
1. Tải Output từ Kaggle về máy (ví dụ `results.zip` hoặc thư mục chứa các output).
2. Mở notebook tương ứng, điền **1 dòng** ở Cell 1:
   ```python
   KAGGLE_OUTPUT_PATH = "/duong/dan/toi/results.zip"  # hoặc thư mục đã giải nén
   ```
   *(Nếu để `""`, notebook tự động lấy thư mục mặc định trong `experiments/experiments_clean/`.)*
3. Chạy tuần tự từ Cell 1 đến hết — notebook tự giải nén `.zip` (nếu có), tự dò `wafer_defect_capped_balanced` từ `data/clean/Dataset_wafer_defect.zip`, xuất bảng/biểu đồ và chạy XAI trực tiếp từ `weights/best.pt` / `best.pth` mà **không huấn luyện lại**.
