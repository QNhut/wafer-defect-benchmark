# Thư mục gom kết quả chạy từ Notebook 01–04

Thả thư mục output (hoặc file `.zip` tải từ Kaggle Output) của từng notebook vào đúng thư mục con tương ứng:

- `01_yolo/`: output của `01_kaggle_train_yolo_clean.ipynb` (`yolov11n_seg`, `yolov11n_det`, `yolov11s_seg`, `yolov11s_det`)
- `02_rtdetr/`: output của `02_kaggle_train_rtdetr_clean.ipynb` (`rtdetr_l_det`)
- `03_rcnn/`: output của `03_kaggle_train_rcnn_clean.ipynb` (`mask_rcnn_r50`, `faster_rcnn_r50`)
- `04_yolov8_v9_seg/`: output của `04_kaggle_train_yolov8_v9_seg_clean.ipynb` (`yolov8n_seg`, `yolov8s_seg`, `yolov9c_seg`)

Mỗi thư mục run chỉ cần có ít nhất:
- `metrics_test.json` (và `metrics_valid.json` nếu muốn xem valid)
- `preds_test_coco.json` (để vẽ Ma trận nhầm lẫn & ảnh lỗi)
- `ultralytics_train/results.csv` hoặc `rtdetr_train/results.csv` hoặc `train_history.json` (để vẽ biểu đồ Loss/mAP)

Sau khi thả file vào đây, mở và chạy **`notebooks/05_kaggle_benchmark_summary.ipynb`** — Cell 1 sẽ tự giải nén `.zip` (nếu có) và tự quét toàn bộ mô hình trong `experiments_clean/`.
