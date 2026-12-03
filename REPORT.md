# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt`. Dùng cùng weight này cho vòng 0, vòng 1 và vòng 2 để so sánh được giữa các vòng. Baseline là YOLO26 với trọng số COCO, ánh xạ `car`, `truck`, `person` sang ba lớp của bài.
- **Số ảnh test và số box theo từng lớp** 30 ảnh, 90 box: `car` 74, `truck` 8, `pedestrian` 8. Bốn ảnh được duyệt với 0 box (d19_035, d19_068, d19_139, d19_267) vì mọi vật trong ảnh đều thấp hơn ngưỡng 16 px hoặc không nhận ra được lớp.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Chạy `python3 tools/al.py init --seed 42`, giữ nguyên danh sách công cụ sinh ra. Công cụ rút ảnh luân phiên qua từng đoạn ghi và bỏ ảnh cách nhau dưới 3 giây trong cùng đoạn, nên 20 ảnh trải đều ba đoạn và không có cặp ảnh gần trùng. Vòng 0 chưa có model nên không có tín hiệu bất định để chọn theo; phủ đều là cách giảm rủi ro nhất. Kết quả: 46 box — `car` 31, `truck` 6, `pedestrian` 9 — và 5 ảnh duyệt với 0 box (d19_039, d19_155, d19_165, d19_195, d19_278).
- **Quy ước tôi tự thêm khi gán nhãn** (áp dụng giống nhau cho bộ test và mọi vòng train)
  1. **Xe buýt, xe shuttle, xe nhà di động (RV):** bỏ hẳn, không đổi thành `truck`. Ví dụ d19_156: xe thân trắng dài, có dải kính tối chạy dọc thân, đỗ bên trái ảnh (x ≈ 0–66) bị một cột đèn chia đôi — tôi coi là một vật, loại xe shuttle, nên không gán.
  2. **Pickup có giá nóc hoặc khung thùng tiêu chuẩn → `car`.** Chỉ chuyển sang `truck` khi thùng lắp thêm cao hơn cabin. Ví dụ d19_037 (test) giữ `car` và kéo cạnh trên lên để ôm khung thùng.
  3. **Van:** nhìn rõ kính dọc thân hoặc dáng gia đình → `car`; thân kín chở hàng → `truck`; chỉ thấy đuôi và không đủ căn cứ → `car`. Ví dụ d19_197: van trắng có chữ quảng cáo, chỉ thấy mặt sau, gán `car`.
  4. **Ngưỡng 16 px là ngưỡng cứng, không làm tròn lên.** Các vật đo được 14–15,5 px bị bỏ dù nhìn ra rõ là xe, ví dụ d19_035 (≈15,4 px), d19_068 (≈14,2 px), d19_123 (≈14,3 px), d19_212 (≈14,1 px) ở bộ test và dãy xe đỗ xa trong d19_116, d19_155, d19_165, d19_195, d19_278 ở vòng 0.
  5. **Vật bị lóa nắng hoặc ngược sáng đến mức không đoán được lớp:** bỏ. Ví dụ d19_064: khối sáng giữa hai xe đỗ ở x ≈ 300–310 không đủ căn cứ để gọi là người hay là phần thân xe, nên không gán. Cùng lý do với vật trắng bị cây che ở x ≈ 405–440 trong d19_197.
  6. **Dãy xe đỗ chồng nhau:** gán từng xe còn tách được và còn đạt 16 px, box chỉ ôm phần nhìn thấy. Ví dụ d19_064 gán 5 `car`, các xe phía sau hòa thành một khối thì bỏ.
  7. **Người đứng cạnh xe trong khu công trường vẫn là `pedestrian`.** Ví dụ d19_180 (công nhân áo phản quang) và d19_249 (hai người đứng sau xe tải). Khối tối quanh xe công trường trong d19_137 không tách được thành người riêng nên bỏ.
  8. **Người mang túi, balo:** box ôm cả đồ mang sát người. Ví dụ d19_249, người bên phải ảnh có túi đeo lệch sang trái thân.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

…

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | giữ 55 / chỉnh 8 / đổi lớp 1 / thêm 6 / xóa 4 | d19_243 (0,9148): hoàng hôn ngược sáng, dãy xe đỗ hai bên ngã tư, model cho mỗi xe một độ tin cậy quanh 0,5. d19_238 (0,8888): dãy xe đỗ xa bị cháy sáng phía bên kia đường, model vừa thấy vừa không thấy xe SUV trắng và xe bán tải kéo rơ-moóc. d19_113 (0,8668): xe tải thùng hở tối om chắn gần hết khung hình, phần xe phía sau chỉ lộ vài mảnh trắng lóa. |
| round2 | 15 / 15 | giữ 27 / chỉnh 1 / đổi lớp 0 / thêm 10 / xóa 2 | d19_124 (0,8533): nắng hoàng hôn gắt, hai xe bán tải trắng đỗ hai bên đường có giá nóc, model phân vân giữa car và truck. d19_191 (0,8316): xe tải thùng hở chở hàng ở giữa ngã tư cộng một xe tải thùng kín trắng ở xa, cả hai đều bị cháy sáng. d19_101 (0,7 trở lên): ngược sáng mạnh, model vẽ box lên mái nhà và lên vệt mờ của ống kính nên tôi xóa cả hai. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) …
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? …
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) …
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? …

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? …
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? …
