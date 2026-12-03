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

- **So sánh model sau train với baseline COCO** Sau 2 vòng active learning (50 ảnh train), `round2` nâng `mAP50` từ `0.625` lên `0.822` (**+0.197**), `Precision` từ `0.776` lên `0.840`, `Recall` từ `0.784` lên `0.866` và `F1` từ `0.779` lên `0.853`. Theo từng lớp: `car` tăng `0.832 → 0.906` (+0.074), `truck` tăng `0.239 → 0.716` (+0.477) và `pedestrian` tăng `0.804 → 0.845` (+0.041). Ở `round1`, `mAP50` giảm nhẹ `0.799 → 0.797` chủ yếu do `AP50 pedestrian` tụt `0.839 → 0.813` (tập vòng 1 bổ sung chủ yếu `car` và `truck`), rồi phục hồi và vượt trội ở `round2`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** Lớp cải thiện nhiều nhất là **`truck`** (+0.477 AP50, từ `0.239` lên `0.716`), vì baseline COCO sinh rất nhiều dương tính giả (`FP = 12`, `Precision = 0.200`) do gán nhầm pickup/SUV/van theo định nghĩa COCO trong khi guideline Day 19 quy định pickup tiêu chuẩn là `car`; sau khi fine-tune theo guideline, số FP của `truck` giảm một nửa xuống còn 6. Tuy nhiên **`truck` vẫn là lớp kém nhất** (`AP50 = 0.716`, `Precision = 0.333`, `FP = 6`, `FN = 1`) do số lượng mẫu quá ít (chỉ có 4 box trong test và 11 box trong cả 50 ảnh train: 4 + 5 + 2) và ranh giới hình dạng giữa `truck`, van chở hàng và pickup lắp giá/RV vẫn dễ gây nhầm.
- **Lỗi theo ID ảnh** (trên `round2`, `FN = 13`, `FP = 16`):
  - **Bỏ sót (FN):** `d19_042.jpg` — model bỏ sót cả `pedestrian` (`[368, 133, 380, 165]`, cao 32 px) đứng sát biển STOP trong bóng cây rất tối bên vỉa hè phải lẫn chiếc `truck` trắng ở xa (`[293, 140, 321, 161]`, cao 21 px). *Giả thuyết:* vật thể nằm trong bóng râm sâu có độ tương phản thấp hoặc kích thước nhỏ gần ngưỡng 16 px dễ bị điểm tin cậy tụt dưới ngưỡng phát hiện (tương tự các xe ở xa cao 16–19 px bị sót ở `d19_035.jpg`, `d19_068.jpg`, `d19_214.jpg`).
  - **Nhận nhầm (FP):** `d19_253.jpg` — model dự đoán nhầm `pedestrian` (`conf = 0.401`, `[440.4, 122.5, 464.9, 182.4]`) lên một **người đang đi xe đạp** ở mép phải (theo guideline phải bỏ qua người ngồi trên yên đạp xe). *Giả thuyết:* trọng số COCO gốc coi cả người đạp xe là `person`, còn 50 ảnh train chưa có đủ mẫu âm (cyclist) để model học phân biệt. Ngoài ra, ở `d19_272.jpg` model nhận nhầm `truck` (`conf = 0.896`) lên xe bán tải tiện ích lắp giá thang phía sau sedan, và ở `d19_024.jpg` box dự đoán bị lệch (`IoU = 0.39`) chỉ ôm phần đầu xe tải do bị xe trắng phía trước che khuất.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 chọn đều 20 ảnh trên cả 7 đoạn ghi nên mật độ trung bình chỉ đạt **1,90 box/ảnh** (38 box / 20 ảnh), nhiều khung hình đường thoáng ít vật. Ngược lại, active learning ở vòng 1 và vòng 2 tập trung vào các đoạn giao lộ đông đúc (`R07`, `R03`, `R08` chiếm 11/15 ảnh ở cả hai vòng) với mật độ vật thể gần gấp đôi (**4,33 box/ảnh** ở vòng 1 và **3,53 box/ảnh** ở vòng 2), giàu tình huống khó như ngược sáng (`d19_243.jpg`), chồng lấp, bóng râm và các xe ở ranh giới `car`/`truck`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Bộ test (`R04`, `R05`, `R06`) có số mẫu rất nhỏ ở các lớp hiếm: `truck` chỉ có **4 box** và `pedestrian` chỉ có **9 box**, nên chỉ cần thay đổi 1 TP/FP/FN là AP50 có thể dao động 10–25 điểm phần trăm, khiến chênh lệch nhỏ giữa các vòng (như `round0` 0.799 so với `round1` 0.797) mang nhiều nhiễu thống kê. Ngoài ra cả 3 đoạn ghi đều quay ban ngày trời nắng tại cùng khu vực, nên chưa kiểm chứng được khả năng tổng quát sang điều kiện mưa, ban đêm hoặc bối cảnh giao thông khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Dừng sau khi hoàn thành trọn vẹn **`round2`** (50 ảnh train đã duyệt đủ `15/15`, `mAP50 = 0.822`, đã tạo sẵn `selections/round3.txt` và `prelabels/round3.xml`). Nếu có thêm 2 giờ, tôi sẽ: (1) rà nhãn và train tiếp `round3` từ `selections/round3.txt`, (2) ưu tiên bổ sung thêm các ảnh chứa `truck`, `pedestrian` trong bóng râm và mẫu âm người đi xe đạp/xe buýt để giảm FP của `truck` và lỗi nhầm cyclist, và (3) mở rộng bộ test độc lập từ thêm nhiều đoạn ghi và điều kiện ánh sáng khác để đánh giá ổn định hơn.
