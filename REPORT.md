# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (Ultralytics 8.4.215, fine-tune 50 epoch, `imgsz=640`, `freeze=23`, `AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test (10 ảnh mỗi đoạn từ 3 đoạn `R04`, `R05`, `R06`), tổng 97 box: **`car`: 84**, **`truck`: 4**, **`pedestrian`: 9** (`test_sha256` đã được chốt trước khi chạy baseline và train).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `python tools/al.py init` để lấy đều 20 ảnh phủ khắp 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh và `R10` 2 ảnh), đảm bảo hai ảnh cùng đoạn cách nhau ít nhất 3 giây nhằm tạo tập khởi đầu đa dạng bối cảnh đường, hướng nắng và tránh lặp khung hình gần trùng.
- **Quy ước tôi tự thêm khi gán nhãn** Áp dụng thống nhất theo `docs/GUIDELINE.md` (chỉ gán box cao từ 16 px trở lên; bỏ xe buýt/shuttle như 2 xe buýt lớn ở `d19_084.jpg`; bỏ người đang ngồi đạp xe như người đi xe đạp ở mép phải `d19_253.jpg`; bỏ rơ-moóc và ảnh phản chiếu kính lái). Với các xe bán tải lắp khung giá đồ hoặc xe RV/camper (ví dụ ở `d19_272.jpg`), giữ quy ước nhất quán chỉ gán `truck` cho xe tải thùng kín hoặc xe chuyên dụng rõ ràng, còn các khối xe quá xa mờ dưới ngưỡng 16 px thì bỏ qua.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.625 | 0.776 | 0.784 | 0.779 | 0.832 | 0.239 | 0.804 |
| round0 | 20 | 0.799 | 0.860 | 0.825 | 0.842 | 0.901 | 0.658 | 0.839 |
| round1 | 35 | 0.797 | 0.848 | 0.866 | 0.857 | 0.911 | 0.667 | 0.813 |
| round2 | 50 | 0.822 | 0.840 | 0.866 | 0.853 | 0.906 | 0.716 | 0.845 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 43 / 12 / 1 / 9 / 7 | `d19_243.jpg` (`uncertainty = 0.9427`, 7 box ở ngưỡng conf 0.05) và `d19_167.jpg` (`0.9241`): ngã tư ngược sáng nắng chiều với nhiều xe chồng lấp, bóng râm đậm bên phải và xe tải/bán tải dễ nhầm giữa `car` và `truck` (ở `d19_167.jpg` phải đổi 1 box `car` sang `truck`). |
| round2 | 15 / 15 | 40 / 7 / 0 / 6 / 5 | `d19_238.jpg` (`uncertainty = 0.9406`, 11 box ở ngưỡng conf 0.05) và `d19_012.jpg` (`0.8462`): giao lộ đông xe có người đi bộ đứng sát cột đèn giao thông bên phải, nhiều xe SUV/xe tải sàn phẳng chồng lấp ở nền sau và độ tương phản nắng gắt (ở `d19_012.jpg` model gợi ý nhầm 1 `truck` thành `car`). |

Số thao tác phải sửa pre-label (chỉnh, đổi lớp, thêm, xóa) giảm rõ rệt từ vòng 1 (29 thao tác sửa) xuống vòng 2 (18 thao tác sửa), cho thấy độ chính xác nhãn gợi ý của model được cải thiện qua từng vòng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** `round2` nâng `mAP50` từ `0.625` lên `0.822` (**+0.197**), `Precision` `0.776 → 0.840`, `Recall` `0.784 → 0.866`. Theo từng lớp: `car` `0.832 → 0.906` (+0.074), `truck` `0.239 → 0.716` (+0.477), `pedestrian` `0.804 → 0.845` (+0.041).
- **Lớp cải thiện nhiều nhất & kém nhất:** **`truck`** tăng mạnh nhất (+0.477 AP50) nhờ học đúng guideline pickup → `car`, giúp giảm một nửa FP (`12 → 6`). Dù vậy `truck` vẫn kém nhất (`0.716`, `Precision 0.333`) vì quá ít mẫu (chỉ 4 box test, 11 box train) và dễ nhầm với van/pickup lắp giá.
- **Lỗi theo ID ảnh (`round2`, `FN = 13`, `FP = 16`):**
  - **Bỏ sót (FN):** `d19_042.jpg` bỏ sót `pedestrian` (32 px) trong bóng cây tối sát biển STOP và `truck` trắng ở xa (21 px). *Giả thuyết:* tương phản thấp trong bóng râm hoặc vật nhỏ sát ngưỡng 16 px khiến độ tin cậy tụt dưới ngưỡng phát hiện.
  - **Nhận nhầm (FP):** `d19_253.jpg` nhận nhầm `pedestrian` (`conf = 0.401`) lên người đang đạp xe đạp ở mép phải. *Giả thuyết:* trọng số COCO gốc coi cyclist là `person`, còn 50 ảnh train chưa đủ mẫu âm để bỏ thói quen này.
- **Ảnh model chọn khác gì vòng 0?** Vòng 0 chọn đều 7 đoạn nên mật độ thấp (**1,90 box/ảnh**); vòng 1 và 2 tập trung vào giao lộ đông đúc (`R07`, `R03`, `R08` chiếm 11/15 ảnh) với mật độ gần gấp đôi (**4,33** và **3,53 box/ảnh**), nhiều cảnh ngược sáng và chồng lấp.

## 5. Giới hạn

- **Giới hạn bộ test (30 ảnh từ `R04`, `R05`, `R06`):** `truck` chỉ có 4 box và `pedestrian` có 9 box, nên đổi 1 dự đoán đã làm AP50 dao động mạnh; cả 3 đoạn đều quay ban ngày nắng ráo nên chưa đánh giá được điều kiện mưa hay ban đêm.
- **Vòng dừng & hướng làm thêm (nếu có +2 giờ):** Dừng sau khi hoàn thành `round2` (`15/15` ảnh đã duyệt, `mAP50 = 0.822`). Nếu có thêm 2 giờ, sẽ hoàn tất `round3`, bổ sung thêm mẫu `truck`, `pedestrian` trong bóng râm, mẫu âm cyclist và mở rộng bộ test đa dạng điều kiện ánh sáng hơn.
