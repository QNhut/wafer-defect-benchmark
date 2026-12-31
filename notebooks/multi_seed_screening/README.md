# Multi-Seed Diverse Family Baseline & Augmentation Screening (`5 Họ CV × 3 Seeds: 42, 123, 2024`)

Bộ **6 notebook** (`01`–`05` cho 5 họ mô hình CV đa dạng + `06` tổng hợp) dùng để đánh giá ổn định theo **3 seeds chuẩn (`42, 123, 2024`)**, tương thích trực tiếp với cả **dữ liệu tiền xử lý sạch** lẫn **các bộ dữ liệu tăng cường sau này**.

## Danh sách notebook (5 họ đại diện + 1 tổng hợp)
| File | Họ kiến trúc CV | Model đại diện mặc định | Tùy chọn đổi nhanh (1 dòng ở Cell 2) |
| :--- | :--- | :--- | :--- |
| `01_yolo_base_3seeds.ipynb` | **1-Stage Anchor-free (YOLO)** | `YOLOv11s-Seg` (`yolov11s_seg.yaml`) | `yolov11s_det.yaml` / `yolov11n_seg.yaml` |
| `02_onestage_retinanet_3seeds.ipynb` | **1-Stage Anchor-based kinh điển (Focal Loss)** | `RetinaNet R50-FPN-v2` (`retinanet_r50.yaml`) | `fcos_r50.yaml` (1-Stage Anchor-free non-YOLO) |
| `03_rcnn_base_3seeds.ipynb` | **2-Stage CNN (R-CNN)** | `Mask R-CNN R50-FPN-v2` (`mask_rcnn_r50.yaml`) | `faster_rcnn_r50.yaml` |
| `04_detr_base_3seeds.ipynb` | **End-to-End Transformer (DETR)** | `RT-DETR-L` (`rtdetr_l_det.yaml`) | `rfdetr_seg_l.yaml` (DETR hỗ trợ Mask) |
| `05_openvocab_yoloworld_3seeds.ipynb` | **Open-Vocabulary / Vision-Language** | `YOLO-Worldv2-S` (`yoloworld_s_det.yaml`) | Tự động đo thêm **Zero-shot** trước khi fine-tune |
| `06_summary_multiseed_benchmark.ipynb` | **Tổng hợp đa-họ × 3 seeds** | Tự gom mọi run `01`–`05` (`Mean ± Std`, `Δ vs clean`, `Win-Rate`) | Chạy được trên Kaggle CPU / Colab / Local |

*(Tất cả 5 họ đều cài đặt chuẩn bằng `torchvision` và `ultralytics` — không cần build Detectron2/MMDetection nên chạy ổn định trên Kaggle GPU.)*

## Cách dùng cho 2 giai đoạn
### Giai đoạn 1: Chạy trên dữ liệu tiền xử lý sạch (từ `Tien_xu_ly_data_2_huong.ipynb`)
1. Gắn 3 file `.zip` (hoặc thư mục giải nén) theo 3 seed (`..._s42.zip`, `..._s123.zip`, `..._s2024.zip`) vào Kaggle Input hoặc Google Drive.
2. Giữ nguyên mặc định ở Cell 1:
   ```python
   SEEDS = [42, 123, 2024]
   SPLIT_VARIANT = "capped_balanced"
   STAGE_NAME = "clean"
   AUG_CFG = "configs/aug/aug0_none.yaml"
   ```
3. Chạy lần lượt `01`–`05` (trên GPU), sau đó gắn output của các notebook vào `06_summary_multiseed_benchmark.ipynb` (CPU) để lấy bảng `Mean ± Std`.

### Giai đoạn 2: Khi bạn có thêm notebook tăng cường dữ liệu sau này
Không cần sửa code huấn luyện — chỉ đổi **2 dòng** ở Cell 1 của `01`–`05`:
```python
STAGE_NAME = "aug1_geo_light"  # hoặc "aug2_balanced_targeted", "aug3_balanced_copypaste"
DATA_BY_SEED = {
    42: "/duong/dan/toi/wafer_aug1_s42.zip",
    123: "/duong/dan/toi/wafer_aug1_s123.zip",
    2024: "/duong/dan/toi/wafer_aug1_s2024.zip",
}
```
*(Hoặc để trống `DATA_BY_SEED` và chỉ cần đặt `DATASET_HINT_PREFIX = "aug1"` để notebook tự dò theo hậu tố `_s42 / _s123 / _s2024`.)*

Sau đó gắn **cả output của `clean` lẫn output của `aug1`/`aug2`/`aug3`** vào `06_summary_multiseed_benchmark.ipynb`: Cell 4 sẽ tự động tính **`Δ = aug - clean` theo cặp trên từng seed** và **Win-Rate (thắng bao nhiêu/3 seeds)**.
