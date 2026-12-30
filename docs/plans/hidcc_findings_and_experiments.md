# HiDCC: kết quả đã có và kế hoạch thực nghiệm

Cập nhật 30/12/2026.

> Bước 0 đã được thực hiện một phần: có dữ liệu mới (synthetic-hcc-v2) và spec-anchor train lại 1 seed, nhưng nó không học được phụ thuộc liên chunk trên dữ liệu này. Kết quả và các bước tiếp theo nằm trong [kế hoạch v5](hidcc_v5_plan.md).

## Tóm tắt

- **Kiến trúc tạm chọn:** 16 slot + anchor cho state, và mỗi câu state đọc slot + anchor của specification (tối đa 512 token). Tài liệu gọi bản này là **spec-anchor**, mô tả trong [tài liệu v4](../v4/hierarchical_cross_chunk_architecture_v4.md). Mới có 1 seed.
- **Trên test gốc, spec-anchor ngang Cách 1** (AP 0,994 ở cả hai, F1 0,937 so với 0,952). Lý do chọn là nó chịu được việc luật đổi vị trí tốt hơn.
- **Dữ liệu synthetic có lối tắt:** luật quyết định luôn ở cuối specification. Khi chuyển luật đi chỗ khác, mọi bản đã thử đều giảm, kể cả spec-anchor (mục 1.3).
- **Anchor của state cần thiết.** Bản chỉ có token specification không ổn định qua 3 seed: 53, 20 và 20 trên 62 bản ghi đạt margin.
- **Việc tiếp theo:** sửa dữ liệu trước, rồi train lại các bản với 3 seed. Chưa nên chốt kiến trúc hay chạy thêm seed trên dữ liệu cũ.

## 1. Kết quả đã có

### 1.1. Thành phần nào giúp học phụ thuộc liên chunk?

Tập test synthetic-hcc: 50 case, 62 bản ghi đổi nhãn. Sáu run cùng seed, dữ liệu, 7 epoch, pre-norm, cross-entropy + CF loss (trọng số 1). Bản có anchor thêm loss cho bộ chọn (trọng số 0,5).

- **Đúng hướng:** điểm KEEP đổi đúng chiều khi selector đổi. Đoán mò được khoảng 50%.
- **Đạt margin:** đổi đúng chiều với khoảng cách ít nhất 1 logit. Đây là thước đo chặt hơn.

| Bộ nhớ fusion | AP | F1 | Đúng hướng | Đạt margin | Đủ bằng chứng khi giữ 10% |
|---|---:|---:|---:|---:|---:|
| 16 slot | 0,940 | 0,823 | 47/62 | 28/62 | 40/50 |
| 80 slot | 0,873 | 0,774 | 31/62 | 0/62 | 36/50 |
| 16 slot + token specification | 0,979 | 0,906 | 58/62 | 53/62 | 44/50 |
| 16 slot + anchor | 0,981 | 0,893 | 50/62 | 40/62 | 42/50 |
| 16 slot + token specification + anchor | 0,975 | 0,920 | **62/62** | 58/62 | **45/50** |
| 16 slot + anchor, đọc specification theo câu | **0,993** | **0,952** | **62/62** | **62/62** | **45/50** |

Số bản ghi đúng hướng, trong ngoặc là số đạt margin:

| Loại phụ thuộc | 16 slot | + specification | + anchor | + cả hai | + anchor, đọc theo câu |
|---|---:|---:|---:|---:|---:|
| Đổi tiêu chí (20) | 9 (0) | 20 (20) | 10 (0) | 20 (20) | 20 (20) |
| So sánh ràng buộc (12) | 12 (12) | 12 (12) | 12 (12) | 12 (12) | 12 (12) |
| Selector nằm sau (8) | 7 (6) | 8 (8) | 8 (8) | 8 (8) | 8 (8) |
| Selector nằm trước (6) | 6 (2) | 6 (5) | 6 (6) | 6 (2) | 6 (6) |
| Nối nhiều bước (8) | 7 (6) | 5 (3) | 7 (6) | 8 (8) | 8 (8) |
| Thông tin mới ghi đè (8) | 6 (2) | 7 (5) | 8 (8) | 8 (8) | 8 (8) |
| **Năm loại trong state (42)** | 38 (28) | 38 (33) | 41 (40) | 42 (38) | 42 (42) |

- **Token specification** giải quyết trọn loại đổi tiêu chí. Không có nó, cả bản 16 slot lẫn bản anchor đều ở mức đoán mò và không đạt margin ở bản ghi nào.
- **Anchor** nâng số bản ghi đạt margin ở năm loại còn lại từ 28 lên 40 trên 42, dù không có token specification trong fusion.
- **Bộ chọn anchor đọc specification là chưa đủ.** Ở bản "+ anchor", bộ chọn vẫn đọc toàn bộ specification, nhưng kết quả đọc chỉ dùng để chấm điểm câu và không tới được token state.
- **Đọc specification theo câu** nối đúng đường còn thiếu đó: kết quả đọc của mỗi câu được cộng vào mọi token của câu, qua một lớp Linear khởi tạo bằng 0 ([sơ đồ](../v3/HiDCC_diagram_sentence_spec.png)). Loại đổi tiêu chí tăng từ 10/20 lên 20/20.
- **Bản này học muộn.** Trên validation, loại đổi tiêu chí vẫn là 10/20 ở epoch 5, rồi đạt 20/20 ở epoch 6. Epoch tốt nhất là epoch cuối, nên train ngắn hơn có thể cho kết quả kém hẳn.
- **80 slot** không học được gì: CF loss đứng ở 1,00 suốt 7 epoch.
- **Cần CF loss.** Bản có anchor nhưng không có CF loss chỉ đúng hướng 50%.

### 1.2. Lặp lại với 3 seed

Seed đổi trọng số khởi tạo của phần HiDCC và thứ tự dữ liệu. Dữ liệu, encoder ban đầu, loss và 7 epoch giữ nguyên. Ba số trong mỗi ô ứng với seed 20261227 / 1000 / 2000.

| Bản | AP | F1 | Đạt margin (62) | Đổi tiêu chí đạt margin (20) | Đủ bằng chứng khi giữ 10% (50) |
|---|---:|---:|---:|---:|---:|
| Token specification | 0,979 / 0,937 / 0,900 | 0,906 / 0,843 / 0,790 | 53 / 20 / 20 | 20 / 20 / 20 | 44 / 41 / 40 |
| Token specification + anchor | 0,975 / 0,986 / 0,988 | 0,920 / 0,904 / 0,964 | 58 / 43 / 60 | 20 / 1 / 20 | 45 / 43 / 44 |
| Anchor, đọc specification theo câu | 0,994 / 0,992 / 0,974 | 0,952 / 0,977 / 0,898 | 62 / 62 / 59 | 20 / 20 / 20 | 45 / 44 / 41 |

- **Bản chỉ có token specification** chỉ học được loại đổi tiêu chí ở seed 1000 và 2000. Năm loại còn lại không bản ghi nào đạt margin.
- **Bản token specification + anchor** không học được loại đổi tiêu chí ở seed 1000 trong 7 epoch.
- **Thời điểm học dao động nhiều.** Cách 1 học loại đổi tiêu chí ở epoch 6, 5 và 4. Một phần chênh lệch giữa các bản có thể chỉ là học chậm, chưa chắc là không học được.

**Đối chiếu với quy tắc đã chốt ở mục 2:**

| Quy tắc | Kết quả |
|---|---|
| Giữ anchor | Đạt ở cả 3 seed |
| Cách 1: loại đổi tiêu chí đạt ít nhất 90% margin ở cả 3 seed | Đạt |
| Cách 1: số case đủ bằng chứng không thấp hơn bản token specification + anchor | **Không đạt ở seed 2000** (41 so với 44). Tổng 3 seed là 130 so với 132 trên 150 |

Trong ba bản này, Cách 1 ổn định nhất ở counterfactual và rẻ hơn khi specification dài. Tiêu chí thứ hai cần kiểm tra lại trên tập test lớn hơn. Tài liệu v4 sau đó chuyển sang bản spec-anchor, vì lý do ở mục 1.3.

### 1.3. Rút gọn specification và lối tắt trong dữ liệu

**Bản spec-anchor.** Cách 1 cho mỗi câu state đọc toàn bộ token specification. Spec-anchor thay phần đó bằng các slot và các câu luật nguyên văn được chọn theo question, tối đa 512 token. State không còn đọc trực tiếp toàn bộ specification. Specification dài nhất trong test có 3.720 token, còn 640 hàng.

| Seed 20261227, test 50 case | Cách 1 | Spec-anchor |
|---|---:|---:|
| AP | 0,994 | 0,994 |
| F1 | 0,952 | 0,937 |
| Đạt margin | 62/62 | 61/62 |
| Đủ bằng chứng khi giữ 10% | 45/50 | 45/50 |
| Epoch học xong loại đổi tiêu chí (validation) | 7 | 3 |

**Lối tắt trong dữ liệu.** Ở cả 100 case đổi tiêu chí, luật quyết định luôn là câu cuối của specification. Khu vực được hỏi luôn là `Central`, còn luật gây nhiễu dùng tên `Region-xxx`. Vì vậy kết quả của loại đổi tiêu chí ở mục 1.1 và 1.2 chỉ đúng khi luật nằm cuối.

Phép thử dưới đây chuyển luật đó sang chỗ khác, giữ nguyên nội dung, trên 8 case test có specification dài (16 bản ghi đổi nhãn). Mỗi ô là số bản ghi đạt margin, trong ngoặc là AP:

| Bản | Luật ở cuối | Ở giữa | Gần đầu |
|---|---:|---:|---:|
| Anchor post-norm (`hidcc-anchor`) | 16 (1,000) | 4 (0,646) | 0 (0,469) |
| Cách 1 | 16 (chưa đo) | 0 (chưa đo) | 2 (chưa đo) |
| Spec-anchor | 16 (1,000) | **16 (0,836)** | **7 (0,561)** |

- **Spec-anchor đỡ phụ thuộc vị trí hơn, nhưng vẫn phụ thuộc.** AP giảm rõ ngay cả khi luật ở giữa và margin vẫn đạt 16/16.
- **Bộ chọn câu luật không phải chỗ hỏng.** Nó giữ được luật quyết định trong 8/8 case ở cả ba vị trí. Ở gần đầu, điểm vẫn đổi đúng hướng 16/16, nhưng mức đổi trung bình giảm từ 35,9 xuống 1,3. State đọc luật quá yếu dù luật đã có trong bộ nhớ.
- **Nguyên nhân nghi ngờ, chưa kiểm chứng:** embedding vị trí chunk của specification, và ngữ cảnh trong encoder khác lúc train.
- **Chưa loại trừ lối tắt theo chữ `Central`.**

### 1.4. Trên BABILong-500

| Kết quả | Số liệu |
|---|---|
| Anchor train 3 epoch trên BABILong, 50 case test | AP 0,655, so với 0,500 của HiDCC v2 và 0,442 của LLMLingua-2 prefix |
| Đủ bằng chứng khi giữ 10% | Anchor và LLMLingua-2 prefix bằng nhau, 37/50 |
| Accuracy của Jev khi xóa 95%, 50 case test | Original 80%, anchor 74%, HCC 68%, HiDCC v2 64%, LLMLingua-2 fine-tune 62% |
| Accuracy khi xóa 95%, cả 500 case (gồm 400 case train) | Original 73,6%, anchor 74,4% |
| State không chèn nhiễu (147 case, cả 500) | Nén làm accuracy giảm từ 86% xuống 53%. Chỉ 21 case đủ ngân sách chứa bằng chứng |
| Train trên synthetic-hcc, chạy trên BABILong | 33,8%, gần mức đoán mò. Chưa tổng quát hóa |

HiDCC v2 ở đây dùng 4 slot và cách train khác, nên chưa thể quy chênh lệch cho anchor.

### 1.5. Chi phí

- **Anchor:** ước tính bằng chi phí encoder ở khoảng 23K token state, sau đó thành phần nặng nhất vì tăng theo bình phương độ dài.
- **Token specification:** ước tính bằng chi phí encoder khi specification dài khoảng 3.000 token. Hiện chưa có giới hạn.
- **So với dense attention 12 lớp:** ít hơn khoảng 10 lần số cặp attention ở 8K token. Đây là ước lượng số phép tính, chưa phải tốc độ đo được.
- **Tốc độ đo được của Cách 1 so với `hidcc-anchor`,** RTX 3050 Laptop, bf16, state 8.000 token: bằng nhau khi specification dưới 500 token, nhanh hơn 5% ở 3.000 token (280 so với 295 ms) và 9% ở 8.000 token (384 so với 420 ms). Encoder chiếm phần lớn thời gian nên số cặp attention không phản ánh tốc độ. Spec-anchor chưa được đo.

### 1.6. Điều chưa được phép kết luận

| Chưa nói được | Vì sao |
|---|---|
| Bản không anchor không học được phụ thuộc trong state | Hai seed mới dừng ở 7 epoch khi CF loss vẫn đang giảm |
| Đọc theo câu tốt hơn đưa token specification vào fusion | Ổn định hơn ở counterfactual, nhưng số case đủ bằng chứng ngang nhau; tập test chỉ 50 case |
| Spec-anchor tốt hơn Cách 1 | Một seed, và lợi thế chỉ thấy ở phép thử đổi vị trí với 8 case |
| Model hiểu được luật nào áp dụng | Dữ liệu có lối tắt về vị trí và từ khóa |
| Lợi ích của anchor đến từ câu nguyên văn | Bản anchor còn có loss cho bộ chọn |
| 80 slot kém 16 slot | Một seed, và thời điểm bắt đầu học dao động giữa các run |
| Slot cung cấp ngữ cảnh khi thông tin trải rộng | Chưa có dữ liệu nào kiểm tra điều này |
| HiDCC tổng quát hóa sang dữ liệu mới | Test synthetic-hcc khác lĩnh vực nhưng cùng bộ sinh với train; kết quả sang BABILong kém |

## 2. Kế hoạch thực nghiệm

Làm theo thứ tự. Mỗi run 7 epoch trên synthetic-hcc mất khoảng 11 phút trên A100.

### Bước 0. Sửa lối tắt trong dữ liệu

Tạo bộ synthetic mới trong thư mục riêng, giữ nguyên bộ cũ:
- Đặt luật quyết định ở vị trí ngẫu nhiên trong specification, chia đều đầu, giữa và cuối.
- Đổi tên khu vực được hỏi giữa các case, và cho luật gây nhiễu dùng cùng kiểu tên.
- Kiểm tra xem các loại phụ thuộc khác có lối tắt vị trí tương tự không.

Sau đó train lại `hidcc-anchor`, Cách 1 và spec-anchor, mỗi bản 3 seed, cùng dùng pre-norm. Tổng cộng 9 run.

**Quy tắc quyết định, chốt trước khi chạy:**
- **Giữ spec-anchor** nếu ở cả 3 seed, loại đổi tiêu chí đạt ít nhất 90% margin ở từng vị trí, và số case đủ bằng chứng khi giữ 10% không thấp hơn Cách 1.
- **Quay về Cách 1** nếu Cách 1 đạt điều kiện trên còn spec-anchor thì không.
- **Nếu cả ba đều đạt,** lợi thế hiện tại của spec-anchor đến từ dữ liệu. Khi đó chọn theo chi phí đo được.
- **Nếu luật ở đầu vẫn yếu,** thử bỏ embedding vị trí chunk của specification anchor.

**Vì sao làm trước:** mọi so sánh về đọc specification trên dữ liệu cũ đều bị lối tắt này làm sai lệch.

### Bước 1. Tập test lớn hơn

Sinh theo cách đã sửa ở bước 0. Sinh ít nhất 200 cặp mới, không trùng case nào trong 500 case hiện có. Mỗi loại phụ thuộc cần ít nhất 60 bản ghi đổi nhãn. Tập test hiện tại đã dùng lĩnh vực và tên thực thể khác train, nhưng chung sáu cấu trúc phụ thuộc và cách diễn đạt; tập mới nên có thêm một phần với cách diễn đạt khác hẳn. Chấm các checkpoint train lại ở bước 0.

**Vì sao cần:** với 62 bản ghi, chênh lệch vài bản ghi đủ đổi kết luận của mọi bước sau.

### Bước 2. Anchor có đáng giữ không? (đã chạy, kết quả ở mục 1.2)

| Cấu hình | Seed mới | Số run |
|---|---:|---:|
| 16 slot + token specification | 2 | 2 |
| 16 slot + token specification + anchor | 2 | 2 |
| 16 slot + anchor, đọc specification theo câu | 2 | 2 |

Script `train_seeds.py` nhận seed qua tham số `--seeds`.

**Quy tắc quyết định, chốt trước khi chạy:**
- **Giữ anchor** nếu tỷ lệ đạt margin ở hai loại nối nhiều bước và ghi đè cao hơn ở cả 3 seed, và số case đủ bằng chứng khi giữ 10% không giảm.
- **Bỏ anchor** nếu không đạt. Kiến trúc chính khi đó là slot + token specification, rẻ hơn ở state dài.
- **Chọn đọc theo câu làm kiến trúc chính** nếu ở cả 3 seed, loại đổi tiêu chí đạt ít nhất 90% margin, và số case đủ bằng chứng khi giữ 10% không thấp hơn bản token specification + anchor.

### Bước 3. Tách từng thành phần

| Thí nghiệm | Trả lời câu hỏi | Khi nào chạy |
|---|---|---|
| Anchor, bỏ loss bộ chọn | Lợi ích đến từ câu nguyên văn hay từ loss phụ? | Nếu giữ anchor |
| Anchor chọn ngẫu nhiên | Bộ chọn có quan trọng không? | Nếu giữ anchor |
| Token specification + anchor, bỏ toàn bộ slot | Slot còn cần không? | Nếu giữ anchor |
| Bỏ specification pooling, query của state đọc thẳng token specification | Có thể đơn giản hóa kiến trúc không? | Luôn chạy |
| LLMLingua-2 prefix + CF loss | Kiến trúc hay loss tạo ra khác biệt? | Luôn chạy |

Bỏ slot mà kết quả vẫn ngang trên synthetic-hcc thì chưa đủ để loại slot. Cần thêm một mẫu dữ liệu mà selector là chủ đề của cả đoạn thay vì một câu.

### Bước 4. Kiểm tra ngoài synthetic-hcc

1. **BABILong:** train bản 16 slot + token specification, 3 epoch, cùng cách train với bản anchor đã có.
2. **Train chung synthetic-hcc và BABILong,** rồi test trên bộ chưa thấy (MuSiQue hoặc HotpotQA). Chạy LLMLingua-2 prefix với cùng dữ liệu làm đối chứng.
3. **Downstream:** chạy lại accuracy của Jev ở mức xóa 90% và 95%. Thử thêm quy tắc không nén state dưới 1K token.

### Bước 5. Chi phí ở input dài

- **Đo latency** của HiDCC và ModernBERT trên cùng GPU ở 2K, 4K và 8K token, sau đó đo HiDCC ở 32K.
- **Giới hạn số token specification:** bản spec-anchor đã giới hạn ở 512 token anchor cộng các slot. Khi đánh giá trên MMdM, báo riêng nhóm specification trên 512 token.
- **Đo tốc độ spec-anchor** theo độ dài specification, cùng cách đo với Cách 1 ở mục 1.5.
- **Cache specification** nếu nhiều state dùng chung một question và tiêu chí. Ước tính tiết kiệm khoảng 150 ms ở specification 8.000 token, chưa cài.
- **Nếu giữ anchor,** thử đặt trần tổng số anchor cho toàn state.

## 3. Ảnh hưởng tới tài liệu kiến trúc

[Tài liệu v4](../v4/hierarchical_cross_chunk_architecture_v4.md) mô tả bản spec-anchor theo đúng code đã train (pre-norm). Kết quả 3 seed ở mục 1.2 thuộc Cách 1, không dùng để chứng minh cho spec-anchor. Trong lúc chờ bước 0, khi viết khóa luận nên dùng cách nói này:

> Trên synthetic-hcc, cho state đọc specification qua slot và một số câu luật nguyên văn đạt kết quả ngang với đọc toàn bộ token (một seed). Bản này ít nhạy hơn với vị trí của luật, nhưng chất lượng vẫn giảm khi luật không nằm ở cuối như trong dữ liệu train.

## 4. Nguồn

Kết quả đầy đủ và script train nằm ở [runs/hidcc-ablation/synthetic-hcc](../../runs/hidcc-ablation/synthetic-hcc). Checkpoint nằm trên Modal, volume `kltn-hidcc-training`, thư mục `runs/`:

| Cấu hình | Run |
|---|---|
| 16 slot | `hidcc-v2-joint-synthetic-hcc-732de77a` |
| 80 slot | `hidcc-v2-joint-ks80-synthetic-hcc-95d18bd1` |
| 16 slot + token specification | `hidcc-v2-joint-spectok-synthetic-hcc-929e2771` |
| 16 slot + anchor | `hidcc-v2-anchor-joint-nospec-synthetic-hcc-77289e04` |
| 16 slot + anchor, đọc specification theo câu | `hidcc-v2-anchor-joint-sentspec-synthetic-hcc-41a5b2ca` |
| 16 slot + token specification + anchor | `hidcc-v2-anchor-joint-synthetic-hcc-ff2f3dde` |
| Spec-anchor | `hidcc-v2-anchor-joint-sentspec-specanchor-synthetic-hcc-ee2ef733` |
| Token specification, seed 1000 / 2000 | `hidcc-v2-joint-spectok-s1000-synthetic-hcc-6652b470`, `hidcc-v2-joint-spectok-s2000-synthetic-hcc-ca620da0` |
| Token specification + anchor, seed 1000 / 2000 | `hidcc-v2-anchor-joint-s1000-synthetic-hcc-7702ddd9`, `hidcc-v2-anchor-joint-s2000-synthetic-hcc-e2ec6ca2` |
| Đọc theo câu, seed 1000 / 2000 | `hidcc-v2-anchor-joint-sentspec-s1000-synthetic-hcc-5353faf1`, `hidcc-v2-anchor-joint-sentspec-s2000-synthetic-hcc-c0a0498b` |

Các run này dùng pre-norm để so sánh với nhau.

**Trong gateway** (đã đối chiếu với số lúc train trên 50 case test):

| Strategy | Checkpoint trong `models/hidcc-v2-anchor/` | AP | F1 |
|---|---|---:|---:|
| `hidcc-anchor` | `synthetic-hcc-joint-postnorm-7epochs` | 0,995 | 0,961 |
| `hidcc-spec-anchor` | `synthetic-hcc-spec-anchor-prenorm-7epochs` | 0,994 | 0,937 |

`hidcc-anchor` là bản post-norm train riêng, không so trực tiếp với bảng ở mục 1.1. Cách 1 không còn trong gateway; checkpoint vẫn ở `synthetic-hcc-sentence-spec-prenorm-7epochs`.
