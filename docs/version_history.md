# HiDCC: thay đổi qua các phiên bản

Cập nhật 30/12/2026.

HiDCC nén **state** (dữ liệu dài của một yêu cầu ra quyết định) bằng cách chấm điểm KEEP/DROP cho từng token. Model đọc thêm **specification**, gồm câu hỏi, các lựa chọn và tiêu chí. State và specification đều được cắt thành chunk 512 token, nên vấn đề trung tâm của cả bốn phiên bản là: **làm sao để token ở chunk này biết thông tin nằm ở chunk khác?**

## Tóm tắt

| Bản | Thay đổi chính | Kết quả trên synthetic-hcc |
|---|---|---|
| **v1** (HCC-Dual) | Tóm tắt mỗi chunk thành vài vector (**slot**) rồi cho các slot trao đổi với nhau | Chưa học được phụ thuộc giữa các chunk |
| **v2** (đổi tên thành HiDCC) | Lặp việc trao đổi hai lần, token đọc được slot của mọi chunk | Vẫn chưa học được |
| **v3** | Thêm **anchor**: token đọc nguyên văn một số câu ở chunk khác. Thêm loss phản thực tế | Học được, 62/62 bản ghi |
| **v4** | Rút gọn cả specification thành slot + anchor | Ngang v3 trên test gốc, ít phụ thuộc vị trí của luật hơn |

**Bước ngoặt là v3.** v4 chủ yếu làm việc đọc specification gọn hơn và ít nhạy với vị trí hơn; nó chưa được chứng minh là tốt hơn v3 về chất lượng nén.

## 1. Bốn phiên bản khác nhau ở đâu

| Thành phần | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| Slot mỗi chunk, specification / state | 4 / 4 | 16 / 4 | 16 / 16 | 16 / 16 |
| Số lần trao đổi giữa các chunk | 1 | 2 block | 2 block | 2 block |
| Token state đọc gì từ state | Slot của chunk mình | Slot của mọi chunk | Slot của mọi chunk + **anchor** | Như v3 |
| Token state nhận specification qua | Slot | Slot | Slot + **toàn bộ token** | Slot + **kết quả đọc của câu** |
| Câu state đọc specification qua | – | – | Toàn bộ token (chỉ để chọn anchor) | **Slot + câu luật được chọn**, tối đa 512 token |
| Mạng feed-forward sau fusion | Không | Có | Có | Có |
| Vị trí LayerNorm | Post-norm | Post-norm | Post-norm | **Pre-norm** |
| Loss | Cross-entropy | Cross-entropy | Cross-entropy + phản thực tế + chọn anchor | Như v3 |
| Số tham số | 199,0 triệu | 230,5 triệu | 234,1 triệu | 235,9 triệu |
| Số cặp attention* | 0,46 tỷ | 0,55 tỷ | 2,52 tỷ | 1,95 tỷ |

\* Ước tính cho state 65.536 token và specification 4.096 token. Đây là số phép tính, không phải tốc độ.

Cả bốn bản dùng chung encoder mBERT của LLMLingua-2 và lặp câu hỏi (tối đa 128 token) ở đầu mỗi chunk của state.

## 2. Từng phiên bản

### v1: HCC-Dual (25/12)

**Ý tưởng.** Encoder chỉ nhìn được trong một chunk. v1 rút mỗi chunk thành 4 slot, cho một Transformer nhỏ xử lý slot của cả state lẫn specification, rồi để từng token đọc lại kết quả.

**Hạn chế.** Token chỉ đọc slot của chunk mình và slot của specification. Thông tin từ chunk khác phải đi vòng qua slot của chunk mình, và cả quá trình chỉ diễn ra một lần.

### v2: HiDCC (29/12)

**Thay đổi so với v1**
- Gom các bước trao đổi thành một **block** và xếp hai block nối tiếp. Block sau đọc lại các token đã nhận thông tin từ chunk khác.
- Token đọc trực tiếp slot của mọi chunk.
- Specification có 16 slot mỗi chunk thay vì 4, kèm embedding vị trí.
- Thêm mạng feed-forward sau mỗi lần fusion.

**Kết quả.** Vẫn không học được phụ thuộc giữa các chunk: điểm gần như không đổi khi thông tin ở xa thay đổi.

**Bài học.** Tăng từ 16 lên 80 slot cho state cũng không giúp được, trong một lần thử dùng cả loss phản thực tế. Slot là bản tóm tắt nên dễ làm mất mã số và giá trị chính xác, trong khi đây thường là thứ quyết định câu nào cần giữ.

### v3: thêm anchor (30/12)

**Thay đổi so với v2**
- **Anchor:** mỗi chunk chọn các câu quan trọng nhất, tối đa 64 token, giữ nguyên văn để token ở mọi chunk đọc trực tiếp. Anchor chỉ là bộ nhớ trung gian; câu được chọn vẫn có thể bị bỏ khi nén.
- **Token specification:** token state đọc thẳng toàn bộ specification thay vì chỉ qua slot.
- **Loss phản thực tế:** dữ liệu gồm các cặp case gần giống hệt nhau, chỉ khác một thông tin ở xa. Loss này phạt model nếu điểm không đổi theo.
- State có 16 slot mỗi chunk thay vì 4.

**Kết quả.** Điểm đổi đúng ở cả 62/62 bản ghi.

**Hạn chế.** Từng token state đọc toàn bộ specification, nên chi phí tăng theo tích độ dài của hai bên.

### Bước trung gian: đọc specification theo câu

Bản này từng là nội dung của tài liệu v4, sau đó được thay thế. Mỗi **câu** của state đọc toàn bộ specification một lần, rồi cộng kết quả vào mọi token của câu. Bước fusion không còn đọc token specification.

- **Được:** ổn định qua 3 seed (62, 62 và 59 trên 62 bản ghi), nhanh hơn v3 5–9% khi specification dài từ 3.000 đến 8.000 token.
- **Chưa được:** gần như mất tác dụng khi luật quyết định không nằm ở cuối specification.

### v4: slot + anchor cho cả specification (30/12)

**Thay đổi so với v3**
- **Chọn câu luật:** model chấm điểm từng câu của specification theo câu hỏi và giữ nguyên văn các câu điểm cao, tối đa 512 token cho cả specification.
- **Đọc theo câu:** mỗi câu state đọc slot và các câu luật được chọn. Kết quả được cộng vào mọi token của câu.
- State không còn đọc trực tiếp toàn bộ specification. Với specification 3.720 token, phần cần đọc còn 640 hàng.
- Chuyển sang pre-norm.

**Kết quả.** Ngang v3 trên test gốc. Chịu được việc luật đổi vị trí tốt hơn, nhưng chất lượng vẫn giảm (mục 3.2).

**Hạn chế.** Encoder vẫn phải đọc hết specification, nên thời gian chạy giảm ít hơn nhiều so với số cặp attention. Bộ chọn câu luật chưa có nhãn riêng để học. Mới có một seed.

## 3. Kết quả

Dữ liệu synthetic-hcc có 500 case: 400 train, 50 validation, 50 test. Tập test có 62 bản ghi đổi nhãn giữa hai case của một cặp.

- **Đúng hướng:** điểm KEEP đổi đúng chiều khi thông tin ở xa đổi. Đoán mò được khoảng 50%.
- **Đạt margin:** đổi đúng chiều và đủ mạnh, ít nhất 1 logit.

### 3.1. Chấm điểm token, 50 case test

| Bản | Epoch | AP | F1 | Đúng hướng | Đạt margin |
|---|---:|---:|---:|---:|---:|
| v1 | 3 | 0,848 | 0,774 | 31/62 | 0/62 |
| v2 | 3 | 0,812 | 0,767 | 30/62 | 0/62 |
| v3, pre-norm | 3 | 0,949 | 0,860 | 53/62 | 40/62 |
| **v3** | 7 | **0,995** | **0,961** | **62/62** | **62/62** |
| Đọc specification theo câu | 7 | 0,994 | 0,952 | 62/62 | 62/62 |
| **v4** | 7 | 0,994 | 0,937 | 62/62 | 61/62 |

v1 và v2 train 3 epoch, không có loss phản thực tế. Vì vậy khoảng cách từ v2 lên v3 là của **cả kiến trúc lẫn loss**, không phải của riêng anchor. Các thử nghiệm tách từng phần nằm trong [kế hoạch thực nghiệm](plans/hidcc_findings_and_experiments.md).

### 3.2. Khi luật quyết định đổi vị trí

Trong dữ liệu, luật quyết định của nhóm đổi tiêu chí luôn nằm cuối specification. Bảng dưới chuyển luật đó sang chỗ khác, giữ nguyên nội dung, trên 8 case test có specification dài. Mỗi ô là số bản ghi đạt margin trên 16, trong ngoặc là AP.

| Bản | Ở cuối (như dữ liệu train) | Ở giữa | Gần đầu |
|---|---:|---:|---:|
| v3 | 16 (1,000) | 4 (0,646) | 0 (0,469) |
| Đọc specification theo câu | 16 (chưa đo) | 0 (chưa đo) | 2 (chưa đo) |
| **v4** | 16 (1,000) | **16 (0,836)** | **7 (0,561)** |

### 3.3. Accuracy của Jev sau khi nén

| Bản | Xóa 90%, test (50) | Xóa 90%, cả 500* | Xóa 95%, test (50) | Xóa 95%, cả 500* |
|---|---:|---:|---:|---:|
| Không nén | 80% | 85,4% | 80% | 85,4% |
| **v3** | **86%** | 84,2% | 72% | 78,8% |
| **v4** | 80% | **87,4%** | **76%** | **80,0%** |
| LLMLingua-2 fine-tune | 68% | 82,6% | 64% | 69,6% |
| Sentinel fine-tune | 66% | 65,4% | 54% | 59,8% |

\* Gồm 400 case đã dùng để train, nên chỉ để tham khảo.

**v3 và v4 chưa phân biệt được ở đây.** Trên cả 500 case, chênh lệch chưa có ý nghĩa thống kê ở mức xóa 90% (p = 0,11) và 95% (p = 0,64). Trên 50 case test, v3 hơn 3 case ở mức 90% và v4 hơn 2 case ở mức 95%. v1 và v2 chưa có số liệu Jev trên bộ dữ liệu này.

## 4. Điều chưa kết luận được

- **v4 tốt hơn v3.** Mỗi bản mới có một seed, và lợi thế của v4 chỉ rõ ở phép thử đổi vị trí với 8 case. Hai bản còn khác nhau ở pre-norm và post-norm.
- **Model hiểu luật nào áp dụng.** Ngoài vị trí, dữ liệu còn một lối tắt: vùng được hỏi luôn tên là `Central`, còn các vùng gây nhiễu tên là `Region-xxx`.
- **Kết quả đúng với dữ liệu khác.** Tập test cùng bộ sinh với tập train. v3 train trên synthetic rồi chạy trên BABILong chỉ đạt 33,8% accuracy, gần mức đoán mò.
- **Kết quả trên BABILong.** Khi train 3 epoch trên chính BABILong, AP test là 0,443 (v1), 0,500 (v2) và 0,655 (v3). Cách train của v3 khác hai bản đầu, nên chưa thể quy hết chênh lệch cho kiến trúc. v4 chưa được thử.

**Bước tiếp theo:** sinh lại dữ liệu với vị trí luật và tên vùng đa dạng, rồi train lại các bản với 3 seed.

## 5. Tài liệu, model và gateway

| Bản | Tài liệu | Checkpoint synthetic-hcc trong `models/` | Tên trong gateway |
|---|---|---|---|
| v1 | [v1](<v1/hierarchical_cross_chunk_architecture(2).md>) | `synthetic-hcc-full-finetune-3epochs` | `hcc` |
| v2 | [v2](<v2/hierarchical_cross_chunk_architecture_v2(3).md>) | `hidcc-v2/synthetic-hcc-full-finetune-3epochs` | `hidcc` |
| v3 | [v3](v3/hierarchical_cross_chunk_architecture_v3.md) | `hidcc-v2-anchor/synthetic-hcc-joint-postnorm-7epochs` | `hidcc-anchor` |
| Đọc theo câu | [Sơ đồ](v3/HiDCC_diagram_sentence_spec.png) | `hidcc-v2-anchor/synthetic-hcc-sentence-spec-prenorm-7epochs` | Đã gỡ |
| v4 | [v4](v4/hierarchical_cross_chunk_architecture_v4.md) | `hidcc-v2-anchor/synthetic-hcc-spec-anchor-prenorm-7epochs` | `hidcc-spec-anchor` |

Thư mục checkpoint của v3 và v4 vẫn mang tên `hidcc-v2-anchor` vì phát triển từ code của v2. Kết quả Jev nằm ở `runs/synthetic-hcc/hidcc-v3` và `runs/synthetic-hcc/hidcc-v4`.
