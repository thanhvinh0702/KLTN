# POC HiDCC trên synthetic-hcc: so sánh với LLMLingua-2 và Sentinel đã fine-tune

## Tóm tắt

POC kiểm tra một câu hỏi: khi câu cần giữ phụ thuộc vào một thông tin nằm ở **chunk khác**, bộ nén có đổi lựa chọn theo thông tin đó không? Bốn bộ nén (HiDCC v3, HiDCC v4, LLMLingua-2, Sentinel) được fine-tune trên cùng 400 case và đánh giá trên 50 case test (25 cặp phản thực tế).

| Chỉ số | Original | HiDCC v3 | HiDCC v4 | LLMLingua-2 + prefix | Sentinel |
|---|---:|---:|---:|---:|---:|
| Token F1, test | – | **0,961** | 0,937 | 0,775 | 0,339 |
| Đổi điểm đúng hướng khi thông tin ở xa đổi, test | – | **62/62** | **62/62** | 2/62 | 26/62 |
| Accuracy của Jev, xóa 90%, **50 case test** | 80% | **86%** | 80% | 68% | 66% |
| Accuracy của Jev, xóa 90%, **cả 500 case*** | 85,4% | 84,2% | **87,4%** | 82,6% | 65,4% |
| Accuracy của Jev, xóa 95%, 50 case test | **80%** | 72% | 76% | 64% | 54% |
| Accuracy của Jev, xóa 95%, cả 500 case* | **85,4%** | 78,8% | 80,0% | 69,6% | 59,8% |
| Latency trung bình mỗi request, xóa 90%, cả 500 case | 535 ms | 667 ms | 645 ms | **488 ms** | 1.426 ms |

\* Gồm 400 case đã dùng để train bốn bộ nén.

- **Cả hai bản HiDCC học được phụ thuộc liên chunk.** Điểm của cả 62 bản ghi đổi nhãn đều đổi đúng hướng. LLMLingua-2 giữ nguyên điểm ở 58/62 bản ghi vì nó chấm từng chunk độc lập.
- **Ở mức xóa 90%, HiDCC giữ accuracy gần bằng Original.** Trên cả 500 case, v3 đạt 84,2% và v4 đạt 87,4%, so với 85,4% của Original. Các chênh lệch này chưa có ý nghĩa thống kê, nên không thể nói HiDCC tốt hơn Original.
- **Chưa phân biệt được v3 và v4 về accuracy.** v3 hơn 3 case trên test ở mức 90%, v4 hơn 2 case ở mức 95%; cả hai đều nằm trong mức dao động ngẫu nhiên.
- **v4 ít phụ thuộc vị trí của luật hơn v3.** Khi chuyển luật quyết định từ cuối vào giữa specification, v4 vẫn đạt 16/16 bản ghi còn v3 chỉ đạt 4/16. Phép thử này chỉ có 8 case (mục 3.5).
- **Mỗi request qua HiDCC chậm hơn qua LLMLingua-2 khoảng 160–180 ms** tính trung bình, nhưng nhanh hơn Sentinel hơn hai lần.
- **Bằng chứng còn hẹp.** Tập test nhỏ, cùng bộ sinh dữ liệu với tập train (khác lĩnh vực, chung cấu trúc và cách diễn đạt), và mỗi model trong báo cáo chỉ dùng một seed. Kết quả này chứng minh cơ chế hoạt động, chưa chứng minh khả năng tổng quát hóa sang dữ liệu tự nhiên.

## 1. Thiết lập

| Thành phần | Thiết lập |
|:---|:---|
| Dữ liệu | synthetic-hcc: 500 case, 250 cặp; train 400, validation 50, test 50 case. State dài 365–8.046 token mBERT, khoảng 3% token cần giữ |
| Cặp phản thực tế | Hai case gần như giống hệt nhau, chỉ khác một thông tin (ví dụ đơn hàng được chỉ định). 225 cặp có đáp án đổi, 25 cặp đối chứng có đáp án giữ nguyên |
| Decision model | `typesafe/jev-1.14-20261014`, 500/500 response thành công ở mọi run |
| Mức nén | Xóa mục tiêu 90% và 95% state. Question, options và criteria gửi nguyên vẹn |
| Phần cứng nén | RTX 3050 Laptop 4 GB |

| Bộ nén | Cách huấn luyện | Đọc gì khi chấm điểm | Đơn vị giữ |
|:---|:---|:---|:---|
| **HiDCC v3** | Fine-tune toàn bộ, 7 epoch, cross-entropy + counterfactual loss + loss chọn anchor | Toàn bộ specification và mọi chunk của state | Token |
| **HiDCC v4** | Như v3 | Như v3, nhưng specification được rút thành slot và các câu luật được chọn (tối đa 512 token) trước khi state đọc | Token |
| **LLMLingua-2 + prefix** | Fine-tune toàn bộ, 7 epoch, cross-entropy | Phần đầu specification và một chunk | Token |
| **Sentinel** | Qwen2.5-0.5B đóng băng, chỉ fit logistic regression tới hội tụ | Câu hỏi và toàn bộ state trong một cửa sổ | Câu |

Chỉ hai bản HiDCC dùng counterfactual loss. Vì vậy chênh lệch với LLMLingua-2 và Sentinel dưới đây là của cả giải pháp (kiến trúc và loss), không phải của riêng kiến trúc. v3 và v4 dùng cùng loss, seed và số epoch, nhưng còn khác nhau ở vị trí LayerNorm (v3 post-norm, v4 pre-norm).

**Đối chiếu checkpoint.** Chạy lại bốn checkpoint trên 50 case test cho ra đúng từng ký tự với log benchmark, 50/50 case ở cả hai mức nén. Các số liệu offline và downstream vì thế cùng thuộc một model.

**Cách đọc kết quả.** Bảng chính dùng 50 case test. Số liệu trên cả 500 case bao gồm 400 case đã dùng để train, nên chỉ để tham khảo.

## 2. Chất lượng chấm điểm token

Ngưỡng KEEP là 0,5. Mọi model được đo trên cùng 81.088 vị trí token, trong đó 2.438 token cần giữ. Với Sentinel, mọi token trong một câu nhận điểm của câu đó.

![Chất lượng chấm điểm token: hai bản HiDCC cao nhất ở cả bốn chỉ số](figures/synthetic_hcc_poc/token_quality.png)

<details>
<summary>Bảng số liệu</summary>

| Bộ nén | AP | **F1** | Precision | Recall | Token accuracy |
|:---|---:|---:|---:|---:|---:|
| **HiDCC v3** | **0,995** | **0,961** | **0,925** | **1,000** | **99,8%** |
| **HiDCC v4** | 0,994 | 0,937 | 0,894 | 0,984 | 99,6% |
| LLMLingua-2 + prefix | 0,878 | 0,775 | 0,644 | 0,975 | 98,3% |
| Sentinel | 0,439 | 0,339 | 0,225 | 0,680 | 92,0% |

</details>

v3 và v4 xếp hạng token gần như nhau (AP 0,995 và 0,994). Ở ngưỡng 0,5, v4 giữ thừa và bỏ sót nhiều hơn một chút nên F1 thấp hơn.

Token accuracy ít có ý nghĩa ở đây: một model bỏ hết mọi token cũng đạt 97%.

**Giữ bằng chứng khi chỉ được giữ một phần token**

![Số case giữ đủ bằng chứng theo ngân sách](figures/synthetic_hcc_poc/evidence_budget.png)

<details>
<summary>Bảng số liệu, kèm recall token</summary>

| Phần giữ lại | Chỉ số | HiDCC v3 | HiDCC v4 | LLMLingua-2 + prefix | Sentinel | Tối đa có thể |
|:---:|:---|---:|---:|---:|---:|---:|
| 5% | Recall token bằng chứng | 77,1% | **78,2%** | 73,5% | 49,9% | – |
| | Case giữ đủ bằng chứng | **30/50** | **30/50** | 27/50 | 11/50 | 30/50 |
| 10% | Recall token bằng chứng | **95,7%** | 95,6% | 89,3% | 60,3% | – |
| | Case giữ đủ bằng chứng | **46/50** | 45/50 | 37/50 | 18/50 | 46/50 |
| 20% | Recall token bằng chứng | **100%** | **100%** | 98,7% | 71,3% | 100% |
| | Case giữ đủ bằng chứng | **50/50** | **50/50** | 48/50 | 28/50 | 50/50 |

</details>

Vạch đứt là số case mà bằng chứng đủ ngắn để vừa ngân sách. v3 đạt mức tối đa này ở cả ba ngân sách; v4 chỉ thiếu một case ở mức 10%.

## 3. Phản ứng khi thông tin ở xa thay đổi

### 3.1. Điểm token có đổi theo không?

23 cặp test có 62 bản ghi đổi nhãn: cần giữ ở case này, không cần ở case kia. Nội dung của các bản ghi này giống hệt nhau ở hai case.

![62 bản ghi đổi nhãn: điểm token và văn bản sau nén](figures/synthetic_hcc_poc/counterfactual_records.png)

Hình trái là điểm token. Hình phải là văn bản đã gửi cho Jev, giải thích ở mục 3.2.

<details>
<summary>Bảng số liệu</summary>

| Bộ nén | Đúng hướng | Không đổi | Sai hướng | Đúng hướng với khoảng cách ≥ 1 logit |
|:---|---:|---:|---:|---:|
| **HiDCC v3** | **62** | 0 | 0 | **62** |
| **HiDCC v4** | **62** | 0 | 0 | 61 |
| LLMLingua-2 + prefix | 2 | 58 | 2 | 0 |
| Sentinel | 26 | 21 | 15 | 13 |

</details>

![Tỷ lệ bản ghi đổi điểm đúng hướng theo loại phụ thuộc](figures/synthetic_hcc_poc/counterfactual_patterns.png)

<details>
<summary>Bảng số liệu</summary>

| Loại phụ thuộc | Số bản ghi | HiDCC v3 | HiDCC v4 | LLMLingua-2 + prefix | Sentinel |
|:---|---:|---:|---:|---:|---:|
| Selector nằm sau bằng chứng | 8 | **8** | **8** | 0 | 4 |
| Selector nằm trước bằng chứng | 6 | **6** | **6** | 0 | **6** |
| Nối nhiều bước | 8 | **8** | **8** | 0 | 6 |
| Thông tin mới ghi đè thông tin cũ | 8 | **8** | **8** | 0 | 4 |
| So sánh ràng buộc | 12 | **12** | **12** | 0 | 6 |
| Đổi tiêu chí trong specification | 20 | **20** | **20** | 2 | 0 |

</details>

- **LLMLingua-2** không có đường truyền thông tin giữa các chunk, nên năm loại phụ thuộc trong state đều bằng 0.
- **Sentinel** làm tốt khi selector nằm trước bằng chứng. Khi selector nằm sau, kết quả chỉ ngang mức ngẫu nhiên. Qwen đọc từ trái sang phải, nên đây có thể là nguyên nhân; chưa kiểm chứng riêng.
- **Đổi tiêu chí:** Sentinel chỉ nhận câu hỏi, không nhận criteria, nên không thể phản ứng.

### 3.2. Văn bản nén có đổi theo không?

Với mỗi bản ghi đổi nhãn, xét văn bản đã gửi cho Jev ở hai case. “Chọn đúng theo case” là giữ nguyên văn bản ghi ở case cần nó và bỏ ở case không cần.

<details>
<summary>Bảng số liệu, gồm cả mức xóa 95%</summary>

| Xóa | Bộ nén | Chọn đúng theo case | Giữ ở cả hai | Mất ở case cần | Tổng |
|:---:|:---|---:|---:|---:|---:|
| 90% | **HiDCC v3** | **22** | 32 | **8** | 62 |
| | **HiDCC v4** | 20 | 33 | 9 | 62 |
| | LLMLingua-2 + prefix | 0 | 43 | 19 | 62 |
| | Sentinel | 1 | 30 | 31 | 62 |
| 95% | **HiDCC v3** | **14** | 19 | 29 | 62 |
| | **HiDCC v4** | 13 | 23 | **26** | 62 |
| | LLMLingua-2 + prefix | 0 | 28 | 34 | 62 |
| | Sentinel | 3 | 17 | 42 | 62 |

</details>

Cả hai bản HiDCC giữ bản ghi ở cả hai case khá thường xuyên, vì ngân sách 10% thường dư chỗ sau khi đã giữ đủ bằng chứng. Phần dư được lấp bằng token điểm cao tiếp theo.

### 3.3. Quyết định của Jev có đổi theo không?

Trong 23 cặp test này, đáp án đúng của hai case luôn khác nhau.

![Số cặp đúng cả hai case](figures/synthetic_hcc_poc/pairs_both_correct.png)

<details>
<summary>Bảng số liệu, kèm số cặp bị trả lời giống nhau</summary>

| Xóa | Bộ nén | Đúng cả hai case | Trả lời giống nhau dù đáp án phải khác |
|:---:|:---|---:|---:|
| 0% | Original | 15/23 | 7/23 |
| 90% | **HiDCC v3** | **17/23** | 5/23 |
| | **HiDCC v4** | 16/23 | **4/23** |
| | LLMLingua-2 + prefix | 10/23 | 10/23 |
| | Sentinel | 7/23 | 15/23 |
| 95% | **HiDCC v3** | **11/23** | **10/23** |
| | **HiDCC v4** | **11/23** | 12/23 |
| | LLMLingua-2 + prefix | 6/23 | 16/23 |
| | Sentinel | 3/23 | 19/23 |

</details>

Hai cặp đối chứng (đáp án không đổi) đều được trả lời giống nhau ở cả bốn bộ nén. Chỉ có 2 cặp nên chưa kết luận được về độ ổn định.

### 3.4. Ví dụ: cặp synth_0035, xóa 90%

Câu hỏi: *“Does the subscription request subscription267265 have at least 59 available units?”* Ở case A, yêu cầu này trỏ tới `subscription683326` (54 units, đáp án **No**). Ở case B, nó trỏ tới `subscription218717` (70 units, đáp án **Yes**).

| Bộ nén | Bản ghi capacity còn lại ở case A | Bản ghi capacity còn lại ở case B | Jev đúng |
|:---|:---|:---|:---:|
| **HiDCC v3** | `subscription683326`, 54 units | `subscription218717`, 70 units | **A và B** |
| **HiDCC v4** | `subscription683326`, 54 units | `subscription218717`, 70 units | **A và B** |
| LLMLingua-2 + prefix | `subscription21 717`, 70 units (ID bị cắt) | `subscription21 717`, 70 units (ID bị cắt) | Chỉ B |
| Sentinel | `subscription830590`, 45 units (không liên quan) | `subscription830590`, 45 units (không liên quan) | Chỉ A |

Cả bốn đều giữ bản ghi phân công. Chỉ hai bản HiDCC dùng nó để chọn đúng bản ghi capacity. Sentinel đúng ở case A nhờ may: 45 cũng nhỏ hơn 59.

### 3.5. Khi luật quyết định đổi vị trí trong specification

Trong dữ liệu, luật quyết định của nhóm đổi tiêu chí luôn là câu cuối của specification. Model có thể học vị trí này thay vì học nội dung luật. Phép thử dưới đây chuyển luật sang chỗ khác, giữ nguyên nội dung, trên 8 case test có specification dài. Mỗi ô là số bản ghi đổi điểm đúng hướng với khoảng cách ≥ 1 logit trên tổng 16, trong ngoặc là AP.

| Vị trí của luật | HiDCC v3 | HiDCC v4 |
|:---|---:|---:|
| Ở cuối, như dữ liệu train | 16 (1,000) | 16 (1,000) |
| Ở giữa | 4 (0,646) | **16 (0,836)** |
| Gần đầu | 0 (0,469) | **7 (0,561)** |

- **v3 phụ thuộc nhiều vào vị trí.** Điểm gần như hết phản ứng khi luật rời khỏi cuối specification.
- **v4 chịu được tốt hơn nhưng chưa ổn định.** Bộ chọn câu luật của v4 vẫn chọn đúng luật ở cả 8 case, mọi vị trí. Dù vậy, AP giảm khi luật ở giữa và phần lớn bản ghi không đạt khi luật ở gần đầu.
- Phép thử này chưa chạy với LLMLingua-2 và Sentinel, và chưa đo accuracy của Jev.

## 4. Accuracy downstream

![Accuracy trên 50 case test và trên cả 500 case](figures/synthetic_hcc_poc/downstream_accuracy.png)

Vạch đen là khoảng tin cậy (KTC) 95%.

<details>
<summary>Bảng số liệu, kèm accuracy trên 500 case</summary>

| Xóa mục tiêu | Bộ nén | State còn lại (%) | **Accuracy test** | KTC 95% | Accuracy 500 case* (%) |
|:---:|:---|---:|---:|:---:|---:|
| 0% | Original | 100 | 40/50 (80%) | 68–90 | 85,4 |
| 90% | **HiDCC v3** | 11,6 | **43/50 (86%)** | 76–96 | 84,2 |
| | **HiDCC v4** | 11,1 | 40/50 (80%) | 66–92 | **87,4** |
| | LLMLingua-2 + prefix | 11,1 | 34/50 (68%) | 54–82 | 82,6 |
| | Sentinel | 9,3 | 33/50 (66%) | 56–76 | 65,4 |
| 95% | **HiDCC v3** | 5,8 | 36/50 (72%) | 60–84 | 78,8 |
| | **HiDCC v4** | 5,7 | **38/50 (76%)** | 66–86 | **80,0** |
| | LLMLingua-2 + prefix | 5,4 | 32/50 (64%) | 54–74 | 69,6 |
| | Sentinel | 4,5 | 27/50 (54%) | 44–64 | 59,8 |

</details>

\* Gồm 400 case train. State còn lại đếm bằng `cl100k_base` trên tập test. Khoảng tin cậy (KTC) lấy bằng bootstrap theo cặp, 10.000 lần.

**So từng case trên tập test, HiDCC v3 với các phương án khác**

| Xóa | So với | Chỉ v3 đúng | Chỉ bên kia đúng | Chênh lệch (pp) | KTC 95% (pp) | McNemar p |
|:---:|:---|---:|---:|---:|:---:|---:|
| 90% | LLMLingua-2 + prefix | 13 | 4 | +18 | 4 đến 32 | 0,049 |
| | Sentinel | 13 | 3 | +20 | 8 đến 32 | 0,021 |
| | Original | 5 | 2 | +6 | −4 đến 16 | 0,453 |
| 95% | LLMLingua-2 + prefix | 9 | 5 | +8 | −4 đến 20 | 0,424 |
| | Sentinel | 13 | 4 | +18 | 4 đến 32 | 0,049 |
| | Original | 4 | 8 | −8 | −24 đến 6 | 0,388 |

**So từng case trên tập test, HiDCC v4 với các phương án khác**

| Xóa | So với | Chỉ v4 đúng | Chỉ bên kia đúng | Chênh lệch (pp) | KTC 95% (pp) | McNemar p |
|:---:|:---|---:|---:|---:|:---:|---:|
| 90% | HiDCC v3 | 3 | 6 | −6 | −20 đến 6 | 0,508 |
| | LLMLingua-2 + prefix | 10 | 4 | +12 | −2 đến 26 | 0,180 |
| | Sentinel | 12 | 5 | +14 | 0 đến 28 | 0,143 |
| | Original | 5 | 5 | 0 | −12 đến 12 | 1,000 |
| 95% | HiDCC v3 | 8 | 6 | +4 | −8 đến 16 | 0,791 |
| | LLMLingua-2 + prefix | 11 | 5 | +12 | 4 đến 20 | 0,210 |
| | Sentinel | 15 | 4 | +22 | 10 đến 34 | 0,019 |
| | Original | 7 | 9 | −4 | −16 đến 10 | 0,804 |

- **Xóa 90%:** v3 tốt hơn LLMLingua-2 và Sentinel. v4 cũng cao hơn hai bộ nén này 12–14 điểm, nhưng chưa đạt ý nghĩa thống kê trên 50 case. Các p-value của v3 ở sát 0,05 và chưa hiệu chỉnh cho nhiều phép so sánh, nên cần xác nhận trên tập lớn hơn.
- **Xóa 95%:** cả hai bản HiDCC tốt hơn Sentinel. So với LLMLingua-2 thì chưa kết luận được: v3 không khác biệt rõ, còn với v4 hai cách kiểm định cho kết quả trái nhau. Ngân sách này chỉ đủ chứa hết bằng chứng ở 30/50 case.
- **v4 so với v3:** không có chênh lệch nào có ý nghĩa thống kê. Trên cả 500 case, v4 hơn 3,2 điểm ở mức 90% (p = 0,11) và 1,2 điểm ở mức 95% (p = 0,64).
- **Trên cả 500 case ở mức 90%,** v3 chỉ hơn LLMLingua-2 1,6 điểm (KTC −2,4 đến 5,4) và v4 hơn 4,8 điểm (KTC 0,8 đến 8,6). Phần này gồm 400 case train nên chỉ để tham khảo. LLMLingua-2 giảm từ 84% ở phần còn lại xuống 68% ở test.
- **Ngân sách chưa khớp tuyệt đối.** Ở mức 90%, v3 giữ 11,6% state, v4 và LLMLingua-2 giữ 11,1%, Sentinel giữ 9,3%, do mỗi bộ nén đếm token và chọn đơn vị khác nhau.

**Phần lỗi còn lại ở mức 90%, tập test**

| | HiDCC v3 | HiDCC v4 |
|:---|---:|---:|
| Số case Jev sai | 7 | 10 |
| Văn bản nén vẫn chứa đủ bằng chứng | 6 | 9 |
| Trong số đó, Jev cũng sai khi đọc state gốc | 5 | 5 |

Phần lớn lỗi xảy ra khi bằng chứng vẫn còn đủ, nên không phải do bộ nén bỏ mất bản ghi cần giữ. Với v4, 4 case có đủ bằng chứng nhưng Jev chỉ đúng khi đọc state gốc; chưa rõ nguyên nhân.

## 5. Độ trễ và chi phí

### 5.1. Latency toàn request theo độ dài state

Lấy từ `latency_ms` trong log benchmark: 500 case, 8 request đồng thời, xóa 90%. Con số gồm thời gian nén, chờ GPU và gọi API.

![Latency trung vị theo vùng độ dài state](figures/synthetic_hcc_poc/latency_by_region.png)

Từ nhóm dưới 1K lên nhóm 4–8K token, state dài hơn khoảng 6,4 lần:

- **HiDCC v3 tăng 1,2 lần** (551 lên 666 ms), **v4 tăng 1,3 lần** (538 lên 693 ms) và **LLMLingua-2 tăng 1,5 lần** (367 lên 549 ms). Cả ba tăng rất ít từ nhóm 2–4K trở đi.
- **v3 và v4 có tốc độ tương đương.** Chênh lệch ở mỗi nhóm không quá 30 ms và đổi chiều giữa các nhóm.
- **Sentinel tăng 2,2 lần** (803 lên 1.767 ms). Ở nhóm dài nhất, nó chậm hơn hai bản HiDCC khoảng 1,1 giây mỗi request.
- **Original gần như phẳng** và thấp hơn mọi bộ nén ở nhóm dài nhất. Trong thiết lập này, nén giảm token gửi đi nhưng chưa làm request nhanh hơn.

<details>
<summary>Latency trung vị (ms) theo vùng độ dài, cả hai mức nén</summary>

| Xóa | Bộ nén | <1K (n=148) | 1–2K (n=182) | 2–4K (n=110) | 4–8K (n=60) |
|:---:|:---|---:|---:|---:|---:|
| 0% | Original | 382 | 371 | 390 | 415 |
| 90% | **HiDCC v3** | 551 | 627 | 686 | 666 |
|  | **HiDCC v4** | 538 | 644 | 663 | 693 |
|  | LLMLingua-2 + prefix | 367 | 464 | 546 | 549 |
|  | Sentinel | 803 | 1.221 | 1.581 | 1.767 |
| 95% | **HiDCC v3** | 535 | 609 | 668 | 664 |
|  | **HiDCC v4** | 520 | 615 | 663 | 672 |
|  | LLMLingua-2 + prefix | 368 | 462 | 519 | 536 |
|  | Sentinel | 821 | 1.205 | 1.533 | 1.667 |

</details>

<details>
<summary>Latency trung bình, P95, thời gian chạy và input token</summary>

| Xóa | Bộ nén | Latency TB (ms) | P95 (ms) | Tổng thời gian chạy (s) | Input token API | Tiết kiệm |
|:---:|:---|---:|---:|---:|---:|---:|
| 0% | Original | 535 | 550 | 38,9 | 1.434.526 | – |
| 90% | **HiDCC v3** | 667 | 966 | 44,4 | 538.695 | 62,4% |
| | **HiDCC v4** | 645 | 939 | 40,9 | 533.505 | 62,8% |
| | LLMLingua-2 + prefix | **488** | **770** | **33,3** | 524.929 | 63,4% |
| | Sentinel | 1.426 | 2.731 | 98,0 | 520.249 | 63,7% |
| 95% | **HiDCC v3** | 722 | 997 | 48,5 | 480.059 | 66,5% |
| | **HiDCC v4** | 720 | 939 | 45,6 | 479.277 | 66,6% |
| | LLMLingua-2 + prefix | **557** | **780** | **36,8** | 476.332 | 66,8% |
| | Sentinel | 1.348 | 2.743 | 89,9 | 471.376 | 67,1% |

</details>

Hai yếu tố làm biểu đồ này phẳng hơn chi phí nén thật: mỗi request có một phần thời gian API gần như cố định, và request ngắn có thể phải chờ request dài trong hàng đợi GPU. Các run cũng không chạy cùng lúc nên thời gian API có thể khác nhau. Mục 5.2 tách riêng bước nén.

### 5.2. Khả năng scale của riêng bước nén

Đo từng request một trên 50 case test, 3 lượt sau khi model đã nạp, xóa 90%, RTX 3050 Laptop. Số liệu này đo riêng, không có trong log benchmark, và chỉ gồm HiDCC v3. Với v4, xem latency toàn request ở mục 5.1.

![Thời gian nén theo độ dài state](figures/synthetic_hcc_poc/compression_scaling.png)

- **Hai giải pháp dùng encoder nhỏ scale tốt hơn Sentinel.** State dài hơn 6,5 lần thì HiDCC v3 tăng 2,6 lần, LLMLingua-2 tăng 4,3 lần, còn Sentinel tăng 7,6 lần.
- **Chi phí liên chunk của HiDCC v3 nhỏ dần về tỷ lệ.** HiDCC v3 chậm hơn LLMLingua-2 khoảng 80% ở state ngắn nhưng chỉ còn khoảng 10% ở nhóm từ 3K token.
- **Nguyên nhân hợp lý:** encoder nhỏ xử lý state theo từng chunk tối đa 512 token và ghép nhiều chunk vào một batch, còn Sentinel đưa toàn bộ state qua một LLM 0,5B tham số.
- **Chưa thể ngoại suy:** state dài nhất ở đây khoảng 8K token. Phần fusion của HiDCC v3 vẫn tăng theo bình phương số chunk, nên cần đo ở 32K và 64K.

<details>
<summary>Bảng số liệu, kèm bộ nhớ GPU</summary>

| Bộ nén | Trung vị (ms) | Trung bình (ms) | P95 (ms) | State <1K token | 1–3K | ≥3K | GPU cao nhất (MB) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| LLMLingua-2 + prefix | **38** | **51** | **113** | **26** | **38** | **113** | 776 |
| **HiDCC v3** | 60 | 79 | 124 | 48 | 60 | 123 | **668** |
| Sentinel | 118 | 175 | 501 | 59 | 129 | 454 | 1.138 |

</details>

HiDCC v3 và LLMLingua-2 chạy BF16, Sentinel chạy FP16. Hai kiểu này cho tốc độ tương đương trên GPU đo.

### 5.3. Token gửi đi

![Input token gửi API ở mức xóa 90%](figures/synthetic_hcc_poc/api_tokens.png)

Ở mức xóa 90%, cả bốn bộ nén giảm 62–64% input token. Mức giảm thấp hơn 90% vì question, options, criteria và phần khung prompt không bị nén.

## 6. Kết luận và giới hạn

**POC cho thấy**

1. Cả v3 và v4 đổi được lựa chọn theo thông tin ở chunk khác, điều mà bộ nén chấm từng chunk độc lập không làm được.
2. Với v3, khả năng đó chuyển thành quyết định tốt hơn LLMLingua-2 và Sentinel ở mức xóa 90% trên tập test. v4 có cùng xu hướng nhưng chưa đủ ý nghĩa thống kê.
3. v4 giữ được chất lượng và tốc độ tương đương v3, đồng thời ít phụ thuộc vị trí của luật hơn.
4. Mỗi request qua HiDCC chậm hơn qua LLMLingua-2 khoảng 160–180 ms trong log benchmark (8 request đồng thời).

**POC chưa cho thấy**

| Giới hạn | Ảnh hưởng | Bước tiếp theo |
|:---|:---|:---|
| Test khác lĩnh vực nhưng cùng bộ sinh và cách diễn đạt với train | Có thể đã học đặc điểm riêng của dữ liệu tổng hợp | Đánh giá trên BABILong, MuSiQue, MMdM và cách diễn đạt chưa thấy |
| Chỉ có 50 case test | Khoảng tin cậy rộng, một vài case đủ đổi kết luận | Sinh tập test từ 200 cặp trở lên |
| Luật quyết định luôn nằm cuối specification trong dữ liệu | v3, và một phần v4, có thể đã học vị trí thay vì nội dung | Sinh lại dữ liệu với vị trí luật ngẫu nhiên rồi train lại |
| Một seed cho mỗi model | Chưa biết độ dao động giữa các lần train; chưa thể xếp hạng v3 và v4 | Lặp lại ít nhất 3 seed |
| Chỉ HiDCC dùng counterfactual loss | Chưa tách được đóng góp của kiến trúc và của loss | Train LLMLingua-2 với cùng loss làm đối chứng |
| Sentinel chỉ train 336 hệ số và không đọc criteria | Bất lợi so với hai model fine-tune toàn bộ | Ghi rõ khi so sánh; thử đưa criteria vào câu hỏi |
| State dài nhất khoảng 8.000 token | Chưa rõ chi phí của HiDCC ở state rất dài | Đo ở 32K và 64K token |

## Nguồn

- Log benchmark: [hidcc-v3](../runs/synthetic-hcc/hidcc-v3), [hidcc-v4](../runs/synthetic-hcc/hidcc-v4), [llmlingua2-finetuned](../runs/synthetic-hcc/llmlingua2-finetuned), [sentinel-finetuned](../runs/synthetic-hcc/sentinel-finetuned), [original](../runs/synthetic-hcc/original)
- Số liệu tổng hợp: [synthetic_hcc_poc_metrics.json](synthetic_hcc_poc_metrics.json). Phép thử đổi vị trí luật (mục 3.5) được chạy riêng, xem [lịch sử phiên bản](../docs/version_history.md)
- Kiến trúc: [HiDCC v3](../docs/v3/hierarchical_cross_chunk_architecture_v3.md), [HiDCC v4](../docs/v4/hierarchical_cross_chunk_architecture_v4.md), [thay đổi qua các phiên bản](../docs/version_history.md)

| Bộ nén | Checkpoint |
|:---|:---|
| HiDCC v3 | `models/hidcc-v2-anchor/synthetic-hcc-joint-postnorm-7epochs/best.pt` |
| HiDCC v4 | `models/hidcc-v2-anchor/synthetic-hcc-spec-anchor-prenorm-7epochs/best.pt` |
| LLMLingua-2 + prefix | `models/llmlingua2-spec-prefix/synthetic-hcc-full-finetune-7epochs/best_model` |
| Sentinel | `models/sentinel/synthetic-hcc-7epochs/probe_all_cases.json` |
