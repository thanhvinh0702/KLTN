# HiDCC v5: kết quả trên synthetic-hcc-v2 và kế hoạch thực nghiệm

Cập nhật 30/12/2026. Tiếp nối [kết quả và kế hoạch của v1–v4](hidcc_findings_and_experiments.md).

## Tóm tắt

- **Dữ liệu cũ có lối tắt.** Có thể tìm ra bản ghi cần giữ mà không đọc câu hỏi. Kết quả trên synthetic-hcc cao hơn khả năng thật của model.
- **Trên dữ liệu mới, v4 không học được phụ thuộc liên chunk:** 30/62 bản ghi đổi đúng hướng, ngang mức đoán mò, và 0/62 đạt margin. ModernBERT học được trọn vẹn từ cùng 400 case train.
- **Sửa anchor không cứu được v4.** Đưa sẵn bản ghi đúng vào anchor, hoặc cho mọi token state làm anchor, vẫn đạt 0/62 margin.
- **Đề xuất v5:** cho các chunk trao đổi thông tin ngay trong encoder, thay vì chỉ sau khi encoder chạy xong.
- **Việc tiếp theo:** train v5 bản không giới hạn bộ nhớ để kiểm tra ý tưởng. Chỉ rút gọn nếu bản này học được.

Mọi kết quả trên dữ liệu mới trong tài liệu này đều là 1 seed. v5 chưa được cài đặt.

## 1. Vì sao cần dữ liệu mới

Trong [synthetic-hcc](../../data/synthetic-hcc), bản ghi nhiễu có ID liên tiếp, còn bản ghi cần giữ có ID đứng riêng. Khoảng 98% bản ghi nhiễu có ID liền kề với một bản ghi khác, so với 0% ở bản ghi cần giữ. Luật quyết định cũng luôn nằm cuối specification.

[synthetic-hcc-v2](../../data/synthetic-hcc-v2/README.md) giữ nguyên quy mô (500 case, chia 400/50/50) và bỏ các lối tắt này: ID ngẫu nhiên, nhiễu sao chép từ bản ghi thật, vị trí bằng chứng và vị trí luật ngẫu nhiên.

Một bộ phân loại không được đọc câu hỏi cho thấy mức độ lối tắt:

| Dữ liệu | AP của bộ phân loại không đọc câu hỏi | AP khi đoán ngẫu nhiên |
|---|---:|---:|
| synthetic-hcc | 0,948 | 0,026 |
| synthetic-hcc-v2 | 0,100 | 0,018 |

Dữ liệu mới vẫn còn một ít tín hiệu không cần câu hỏi, vì 0,100 cao hơn mức ngẫu nhiên.

## 2. Kết quả trên synthetic-hcc-v2

Test gồm 50 case và 62 bản ghi đổi nhãn. Mỗi model train 7 epoch trên 400 case.

- **Đúng hướng:** điểm KEEP đổi đúng chiều khi thông tin quyết định đổi. Đoán mò được khoảng 50%.
- **Đạt margin:** đổi đúng chiều với khoảng cách ít nhất 1 logit.
- **Đủ bằng chứng:** số case giữ được toàn bộ bằng chứng ở mức giữ đó.

| Model | Loss | AP | F1 | Đúng hướng | Đạt margin | Đủ bằng chứng khi giữ 10% | Khi giữ 20% |
|---|---|---:|---:|---:|---:|---:|---:|
| ModernBERT, đọc toàn bộ context | CE + CF | 0,9995 | 0,987 | 64/64 | 64/64 | 48/50 | 50/50 |
| LLMLingua-2 + specification prefix | CE | 0,578 | 0,287 | 4/62 | chưa ghi | 20/50 | 29/50 |
| HiDCC v4 | CE + CF + bộ chọn | 0,555 | 0,366 | 30/62 | 0/62 | 6/50 | 23/50 |

- ModernBERT có 64 bản ghi vì cách đếm của nó tính thêm hai bản ghi đổi nhãn ngoài chunk mục tiêu.
- LLMLingua-2 không có CF loss, và chỉ thấy từng chunk riêng, nên số đúng hướng của nó không so ngang với hai model kia.
- **400 case là đủ để học bài này,** vì ModernBERT học được. Không cần sinh thêm dữ liệu để giải thích thất bại của v4.
- **v4 bắt đầu học thuộc:** ở epoch 7, CF loss trên train giảm còn 0,69 nhưng trên validation vẫn là 0,98.
- **v4 vẫn khớp được khi chỉ có 6 case:** đạt AP 1,0 và 100% margin sau 100 epoch. Riêng loại đổi tiêu chí mất 95–100 epoch, so với 45–55 của ModernBERT.

## 3. Tìm nguyên nhân: phép thử A và B

Bộ chọn của v4 chỉ đưa được khoảng một nửa số token cần thiết vào anchor. Hai phép thử kiểm tra xem đây có phải nguyên nhân chính không:

- **A:** dùng nhãn để đưa sẵn mọi bản ghi cần thiết vào anchor.
- **B:** bỏ giới hạn 64 token mỗi chunk, mọi token state đều là anchor.

Cả hai cố định hệ số nhân của anchor bằng 1, để điểm chọn sai không làm mờ bản ghi đúng.

| Bản | Token cần thiết có trong anchor (test) | AP | F1 | Đúng hướng | Đạt margin | Đủ bằng chứng khi giữ 10% | CF loss train / validation, epoch 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4 | 56% | 0,555 | 0,366 | 30/62 | 0/62 | 6/50 | 0,69 / 0,98 |
| A | 100% | 0,536 | 0,421 | 34/62 | 0/62 | 10/50 | 0,82 / 1,01 |
| B | 100% | 0,471 | 0,289 | 28/62 | 0/62 | 10/50 | 0,96 / 1,00 |

A dùng nhãn cả khi test, nên AP, F1 và số case đủ bằng chứng của nó có thể được lợi. A và B chỉ để chẩn đoán.

**Kết luận:** việc bản ghi có mặt trong anchor không đủ để v4 học. Giả thuyết còn lại hợp lý nhất là v4 thiếu khả năng khớp ID và nối nhiều bước, vì mỗi chunk được mã hóa riêng và chỉ có 2 lượt đọc chéo sau encoder.

**Chưa loại trừ được:**
- **Encoder.** v4 dùng mBERT, ModernBERT là một encoder khác. Chênh lệch có thể đến từ đây.
- **Bộ chọn câu luật.** Trên 8 case validation có specification dài, luật quyết định được chọn 4/8 (A) và 0/8 (B) ở epoch 7. v4 gốc chọn được 6–8/8 từ epoch 3 mà vẫn thất bại, nên đây khó là nguyên nhân chính.
- **Học chậm.** CF loss trên train chỉ mới bắt đầu giảm ở epoch 6–7.

## 4. Thiết kế v5

Giữ mBERT 12 lớp và chunk 512 token. Chèn một lớp trao đổi liên chunk sau lớp 4, 8 và 12:

```text
chunk specification và state
  → lớp 1–4   → trao đổi 1
  → lớp 5–8   → trao đổi 2
  → lớp 9–12  → trao đổi 3
  → chấm KEEP/DROP cho từng token state
```

Ở mỗi điểm trao đổi, mỗi token đọc một bộ nhớ chung bằng cross-attention, rồi cộng kết quả vào chính nó. Các lớp mBERT phía sau xử lý tiếp thông tin vừa nhận. Đây là khác biệt chính so với v4.

| Thành phần | v5 không giới hạn | v5 rút gọn |
|---|---|---|
| Mục đích | Kiểm tra ý tưởng | Bản dùng thật |
| Bộ nhớ chung | Mọi token của mọi chunk | Slot + anchor |
| 2 block phía sau encoder của v4 | Bỏ | Bỏ |
| Bộ chọn anchor | Không có | Có, chọn lại hay chọn một lần sẽ thử sau |

**Chi tiết dự kiến:**
- Lớp chiếu cuối của mỗi điểm trao đổi khởi tạo bằng 0, để lúc đầu encoder hoạt động như mBERT gốc.
- Token mang thêm embedding cho biết chunk và nguồn (specification hoặc state).
- Loss là CE + CF loss. Bản không giới hạn không có bộ chọn nên không có loss bộ chọn.
- Dữ liệu, seed, learning rate và số epoch giữ như v4.

## 5. Kế hoạch thực nghiệm

Làm theo thứ tự. Quy tắc được chốt trước khi chạy. Epoch tốt nhất được chọn theo AP trên validation; test chỉ dùng để báo cáo.

### Bước 1. v5 không giới hạn, 1 seed, 7 epoch

Trước khi train đủ, kiểm tra trên 6 case đã dùng cho v4. Nếu không khớp được 6 case này thì sửa code trước.

| Kết quả trên validation | Làm tiếp |
|---|---|
| Đạt margin ≥ 90% | Ý tưởng đúng. Sang bước 2 |
| Đạt margin 10–90%, CF loss validation vẫn giảm | Train tới 14 epoch rồi xét lại |
| Đạt margin < 10% | Sang bước 1b |

**Bước 1b. Kiểm tra encoder:** thay mBERT của v4 bằng ModernBERT, vẫn chia chunk 512 token. Nếu bản này học được thì nguyên nhân chính là encoder. Nếu không, xem lại việc chia chunk độc lập.

### Bước 2. Rút gọn bộ nhớ

Chạy song song ba bản, mỗi bản 1 seed:

| Bản | Bộ nhớ của mỗi chunk state | Trả lời câu hỏi |
|---|---|---|
| Chỉ slot | 16 slot | Slot có giữ được ID không? |
| Slot + anchor nhỏ | 16 slot + 64 token | Ngân sách của v4 đã đủ chưa? |
| Slot + anchor lớn | 16 slot + 128 token | Có cần thêm anchor không? |

Specification dùng slot + tối đa 512 token như v4. **Chọn bản nhỏ nhất** đạt margin ≥ 90% trên validation và số case đủ bằng chứng khi giữ 10% kém bản không giới hạn tối đa 2 case. Nếu không bản nào đạt, chạy lại với anchor chọn bằng nhãn (như phép thử A) để tách lỗi bộ chọn khỏi lỗi ngân sách.

### Bước 3. Lặp lại và so sánh công bằng

- Chạy bản được chọn, ModernBERT và v4, mỗi bản 3 seed.
- Thêm LLMLingua-2 + specification prefix với CF loss, để biết khác biệt đến từ kiến trúc hay từ loss.
- Sinh ít nhất 200 cặp test mới. Với 62 bản ghi, chênh lệch vài bản ghi đủ đổi kết luận.

**Giữ v5** nếu cả 3 seed đều đạt margin ≥ 90% trên tập test mới.

### Bước 4. Input dài và dữ liệu khác

- Đo thời gian nén và VRAM ở 2K, 8K, 32K và 64K token, cùng GPU với v4 và ModernBERT.
- Kiểm tra bằng chứng có được giữ ở 64K token với ID ngẫu nhiên. Trong một mẫu thử trước đây, v4 train trên dữ liệu cũ bắt đầu bỏ sót từ khoảng 2K token.
- Đánh giá trên BABILong và một bộ dữ liệu chưa dùng khi train.

## 6. Chi phí

Số của v5 là ước tính, chưa đo.

| | v4 | v5 không giới hạn | v5 rút gọn |
|---|---:|---:|---:|
| Lượt trao đổi | 2, sau encoder | 3, trong encoder | 3, trong encoder |
| Cặp attention mỗi lượt, state 64K token | ~0,7 tỷ | ~4,5 tỷ | ~0,7 tỷ (anchor 64 token) |
| Tham số thêm so với mBERT (~178 triệu) | – | ~7–21 triệu | ~7–21 triệu |

- **Thời gian nén:** v4 mất 2,19 giây ở 64K token. Bản rút gọn có thể gần mức này vì đã bỏ 2 block phía sau, nhưng phải đo mới biết.
- **VRAM:** ở mỗi điểm trao đổi phải giữ kết quả của mọi chunk cùng lúc.
- **Cache:** với v4, kết quả encoder của một chunk không phụ thuộc chunk khác nên dùng lại được. Với v5 chỉ 4 lớp đầu dùng lại được. Điều này bất lợi khi context của agent dài dần qua từng lượt.
- **Độ dài:** phần trao đổi vẫn tăng theo bình phương độ dài state, giống v4, vì số anchor tăng theo số chunk.

## 7. Ảnh hưởng tới các kết quả cũ

- Các kết quả trên synthetic-hcc trong [báo cáo POC](../../reports/synthetic_hcc_poc_report.md), [lịch sử phiên bản](../version_history.md) và [kế hoạch trước](hidcc_findings_and_experiments.md) vẫn đúng với bộ dữ liệu đó, nhưng **chưa chứng minh model hiểu phụ thuộc liên chunk**. Báo cáo POC và lịch sử phiên bản chưa ghi hạn chế này.
- So sánh giữa các bản v1–v4 trên dữ liệu cũ cần kiểm tra lại nếu muốn dùng làm kết luận trong khóa luận.

## 8. Nguồn

Checkpoint nằm trên Modal, volume `kltn-hidcc-training`, thư mục `runs/`.

| Kết quả | Script | Run |
|---|---|---|
| HiDCC v4 | [thư mục](../../models/hidcc-v2-anchor/synthetic-hcc-v2-spec-anchor-prenorm-7epochs) | `hidcc-v2-anchor-joint-sentspec-specanchor-synthetic-hcc-v2-586e961f` |
| A | [thư mục](../../models/hidcc-v2-anchor/synthetic-hcc-v2-diag-oracle-allstate-7epochs) | `hidcc-v2-anchor-joint-sentspec-specanchor-oracle-fast-synthetic-hcc-v2-d21d50f5` |
| B | cùng thư mục với A | `hidcc-v2-anchor-joint-sentspec-specanchor-allstate-fast-synthetic-hcc-v2-1df53db0` |
| ModernBERT | [thư mục](../../models/modernbert/synthetic-hcc-v2-7epochs) | `modernbert-cecf-synthetic-hcc-v2-7epochs-8fc1c5b1` |
| LLMLingua-2 + prefix | [thư mục](../../models/llmlingua2-spec-prefix/synthetic-hcc-v2-full-finetune-7epochs) | `llmlingua2-spec-prefix-synthetic-hcc-v2-7epochs-67637af0` |

A và B dùng bản train nhanh (bf16, batch encoder 32), v4 trong bảng dùng bản train gốc. Bản nhanh của v4 cho kết quả tương tự tới epoch 5, sau đó dừng nên không có kết quả test.
