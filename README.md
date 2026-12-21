# Wafer Defect Benchmark (`wafer_defect_clean_v3`)

Khung dự án chuẩn hóa cho tăng cường dữ liệu (offline + online), huấn luyện và so sánh đa họ mô hình (**YOLO-Seg/Det, RT-DETR, Faster R-CNN, Mask R-CNN**) trên cùng một thước đo **MS COCO (`pycocotools`)**.

## Cấu trúc chính
- `configs/`: Cấu hình YAML tách biệt (`base.yaml`, `paths.yaml`, `aug/*.yaml`, `models/<family>/*.yaml`).
- `src/utils/`: Seed cố định, tự dò đường dẫn Kaggle/Colab/Local, đồng bộ COCO <-> YOLO.
- `src/augment/`: Tăng cường offline (D4, photometric, Copy-Paste cho lớp hiếm `SEZ BURNT`, chống shortcut `224x224` cho `PARTICLE`) và PyTorch `WaferCocoDataset` cho họ R-CNN.
- `src/models/`: Runner tách riêng theo từng họ (`yolo_runner.py`, `rtdetr_runner.py`, `rcnn_runner.py`) nhưng chung 1 interface `BaseModelRunner`.
- `src/eval/`: Chấm điểm duy nhất bằng `pycocotools` và kiểm toán theo nhóm độ phân giải (`224x224` vs `>224`).
- `scripts/`: Điểm chạy CLI (`01_build_aug_dataset.py` -> `04_compare_experiments.py`).
- `notebooks/kaggle_train_launcher.ipynb`: Notebook khởi chạy trực tiếp trên Kaggle GPU.

## Chạy nhanh (CLI)
```bash
# 1. Tạo tập train tăng cường (chỉ tăng cường train, valid/test trỏ về clean_v3)
python scripts/01_build_aug_dataset.py --aug configs/aug/aug2_copypaste_scale.yaml

# 2. Huấn luyện (ví dụ YOLO11n-Seg, RT-DETR-L, Mask R-CNN)
python scripts/02_train.py --model configs/models/yolo/yolov11n_seg.yaml --aug configs/aug/aug2_copypaste_scale.yaml
python scripts/02_train.py --model configs/models/rtdetr/rtdetr_l_det.yaml --aug configs/aug/aug2_copypaste_scale.yaml
python scripts/02_train.py --model configs/models/rcnn/mask_rcnn_r50.yaml --aug configs/aug/aug2_copypaste_scale.yaml

# 3. Đánh giá thống nhất bằng pycocotools + kiểm toán độ phân giải
python scripts/03_evaluate.py --run experiments/yolov11n_seg__aug2_copypaste_scale__640__s42 --split test

# 4. Tổng hợp bảng so sánh toàn bộ thí nghiệm
python scripts/04_compare_experiments.py --exp-dir experiments --split test
```
