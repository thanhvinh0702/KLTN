# Pilot Study of Input Compression for System-1 Decision Models

## Executive summary

Nghiên cứu pilot này đánh giá ảnh hưởng của hard prompt compression lên hai System-1 Decision Models (Jev-1.14 và Clef-Flash) trên MMDM-long. Ba phương pháp nén — Random, LLMLingua-2 và LEAN — được so sánh với baseline không nén (Original) tại hai mức xóa token mục tiêu 50% và 75%. Phân tích tập trung vào tính ổn định của quyết định, độ sai lệch phân phối xác suất, calibration và khả năng bảo toàn thông tin phục vụ lựa chọn giữa các options.

**Phát hiện trung tâm:** accuracy gần như không đổi có thể che khuất thay đổi lớn trong hành vi quyết định. LLMLingua-2 @50% trên Jev giảm 2,04 pp accuracy nhưng đổi 15,82% lựa chọn, mean TVD 0,1463; trên Clef giảm 2,63 pp nhưng đổi 19,87% lựa chọn hợp lệ, mean TVD 0,1836. @75%, TVD tăng lên 0,2508 và 0,2500 tương ứng. Ba compressor đều có TVD/DFR tăng ở mức nén mạnh hơn trên cả hai model. 

Calibration không suy giảm đồng nhất theo mọi metric: ECE của Clef + LLMLingua-2 @75% hơi thấp hơn Original nhưng Brier tăng, accepted accuracy tại ngưỡng 0,8 giảm. LEAN chưa vượt LLMLingua-2 về accuracy và fidelity trung bình ở cả hai mức nén, nhưng chênh lệch accuracy giữa hai phương pháp chưa có ý nghĩa thống kê trong pilot. Đây là động lực nghiên cứu, không phải bằng chứng nguyên nhân do thiếu option conditioning.

## 1. Experimental setup

### 1.1. Dữ liệu và protocol

| Thành phần | Thiết lập |
|---|---|
| Benchmark | MMDM-long (`data/mmdm/mmdm-long.jsonl`) |
| Models | `cloudflare/clef-flash`, `typesafe/jev-1.14-20261014` |
| Methods | Original, Random, LLMLingua-2, LEAN |
| Mức xóa mục tiêu | 0%, 50%, 75% cho cả hai model |
| Phạm vi nén | State; question và options giữ nguyên theo mô tả pipeline |

### 1.2. Kết quả tổng quan

#### Jev

| Xóa (%) | Method | Token còn lại (%) | Accuracy (%) | Δ Acc. (pp) | MC Exact Match | Success |
|:-------:|:-----------|------------------:|-------------:|------------:|:--------------:|--------:|
| 0 | **Original** | 100,00 | **62,24** | — | 7/7 | 203 |
| **50** | Random | 51,06 | 51,02 | −11,22 | 0/7 | 203 |
| | LLMLingua-2 | 50,83 | **60,20** | **−2,04** | 6/7 | 203 |
| | LEAN | 48,84 | 55,61 | −6,63 | 5/7 | 203 |
| **75** | Random | 26,83 | 42,35 | −19,90 | 1/7 | 203 |
| | LLMLingua-2 | 26,96 | **51,53** | **−10,71** | 1/7 | 203 |
| | LEAN | 25,74 | 47,96 | −14,29 | 2/7 | 203 |

#### Clef

| Xóa (%) | Method | Token còn lại (%) | Accuracy (%) | Δ Acc. (pp) | MC Exact Match | Success |
|:-------:|:-----------|------------------:|-------------:|------------:|:--------------:|--------:|
| 0 | **Original** | 100,00 | **55,26** | — | 3/7 | 159 |
| **50** | Random | 54,98 | 38,82 | −16,45 | 1/7 | 157 |
| | LLMLingua-2 | 54,34 | **52,63** | **−2,63** | 2/7 | 158 |
| | LEAN | 54,01 | 49,34 | −5,92 | 3/7 | 157 |
| **75** | Random | 28,77 | 38,82 | −16,45 | 1/7 | 159 |
| | LLMLingua-2 | 28,85 | **47,37** | **−7,89** | 4/7 | 159 |
| | LEAN | 28,85 | 40,79 | −14,47 | 3/7 | 159 |


## 2. Research Gap 1 — Accuracy che khuất sự thay đổi của quyết định

### 2.1. Vấn đề

Gọi $y_i$ là gold label, $\hat y_{f,i}$ là lựa chọn trên full context và $\hat y_{c,i}$ là lựa chọn sau compression. Accuracy chỉ đo tỷ lệ đúng, không đo sự nhất quán giữa hai prediction. Một quyết định đúng chuyển thành sai có thể được bù bởi một quyết định sai chuyển thành đúng.

Định nghĩa Decision Flip Rate (DFR) và Correct-to-Wrong Flip Rate (CFR):

$$
\mathrm{DFR}=\frac{1}{N}\sum_i\mathbf 1[\hat y_{f,i}\ne\hat y_{c,i}],\qquad
\mathrm{CFR}=\frac{\#(\mathrm{Correct}\to\mathrm{Wrong})}{\#(\mathrm{Original\ correct})}.
$$

DFR tính mọi thay đổi option, bao gồm cả sai → sai khác. CFR chỉ đo phá hỏng quyết định vốn đúng. Flip không mặc nhiên là xấu; cần báo cáo cả số quyết định được sửa.

### 2.2. Paired decision transitions

#### Jev

| Xóa (%) | Method | Đúng→Đúng | Đúng→Thất bại | Sai→Đúng | Sai→Thất bại | DFR (valid pairs) | CFR (fixed cohort) |
|:-------:|:------|---------:|-------------:|--------:|------------:|-----------------:|------------------:|
| **50** | Random | 90 | 32 | 10 | 64 | 27,04% (53/196) | 26,23% |
|  | LLMLingua-2 | 108 | 14 | 10 | 64 | **15,82% (31/196)** | **11,48%** |
|  | LEAN | 94 | 28 | 15 | 59 | 25,51% (50/196) | 22,95% |
| **75** | Random | 70 | 52 | 13 | 61 | 39,29% (77/196) | 42,62% |
|  | LLMLingua-2 | 89 | 33 | 12 | 62 | **28,06% (55/196)** | **27,05%** |
|  | LEAN | 78 | 44 | 16 | 58 | 37,24% (73/196) | 36,07% |

#### Clef

| Xóa (%) | Method | Đúng→Đúng | Đúng→Thất bại | Sai→Đúng | Sai→Thất bại | DFR (valid pairs) | CFR (fixed cohort) |
|:-------:|:------|---------:|-------------:|--------:|------------:|-----------------:|------------------:|
| **50** | Random | 50 | 34 | 9 | 59 | 34,67% (52/150) | 40,48% |
|  | LLMLingua-2 | 69 | 15 | 11 | 57 | **19,87% (30/151)** | **17,86%** |
|  | LEAN | 62 | 22 | 13 | 55 | 30,00% (45/150) | 26,19% |
| **75** | Random | 47 | 37 | 12 | 56 | 41,45% (63/152) | 44,05% |
|  | LLMLingua-2 | 60 | 24 | 12 | 56 | **28,29% (43/152)** | **28,57%** |
|  | LEAN | 50 | 34 | 12 | 56 | 37,50% (57/152) | 40,48% |

**Phát hiện chính:** Jev + LLMLingua-2 @50% có 31/196 decision flips: 14 đúng→sai, 10 sai→đúng, 7 sai→sai khác. Accuracy chỉ giảm 4/196. Clef + LLMLingua-2 @50% có 30/151 flips, 15/84 quyết định vốn đúng trở thành thất bại, 11 quyết định vốn sai được sửa. Accuracy chỉ giảm 4/152. @75%, DFR tăng lên 55/196 (Jev) và 43/152 (Clef). Random Clef accuracy bằng nhau ở hai mức (59/152) nhưng DFR tăng từ 34,67% lên 41,45% và TVD cũng tăng. Aggregate accuracy rõ ràng không phản ánh đầy đủ stability.

### 2.3. Case study — ID 1499 (Jev)

Gold option suy ra từ lựa chọn được log đánh dấu đúng: `o3`.

| Xóa (%) | Method | P(o0) | P(o1) | P(o2) | P(o3) | Selected | Correct? |
|:-------:|:------|-----:|-----:|-----:|-----:|:--------:|:--------:|
| 0 | **Original** | 0,00 | 0,12 | 0,13 | **0,75** | **o3** | Có |
| **50** | LLMLingua-2 | 0,01 | **0,73** | 0,04 | 0,22 | **o1** | Không |
| **75** | LLMLingua-2 | 0,04 | 0,41 | 0,02 | **0,53** | **o3** | Có |

Correctness không đơn điệu theo mức nén ở sample này. Không thể kết luận xóa thêm token đã loại bỏ distractor vì chưa biết mask @75% có nằm trong mask @50% hay không và chưa đo inference variance.

### 2.4. Kiểm định accuracy theo cặp

#### Jev

| Xóa (%) | Method | Δ accuracy (pp) | 95% paired bootstrap CI (pp) | Exact McNemar p |
|:-------:|:------|---------------:|:----------------------------:|---------------:|
| **50** | Random | −11,22 | [-17,35; -5,10] | 0.000940674 |
|  | LLMLingua-2 | **−2,04** | [-7,14; 2,55] | 0.541256 |
|  | LEAN | −6,63 | [-13,27; 0,00] | 0.065994 |
| **75** | Random | −19,90 | [-27,55; -12,24] | 1.16881e-06 |
|  | LLMLingua-2 | **−10,71** | [-17,35; -4,08] | 0.0024589 |
|  | LEAN | −14,29 | [-21,94; -6,63] | 0.000394043 |

#### Clef

| Xóa (%) | Method | Δ accuracy (pp) | 95% paired bootstrap CI (pp) | Exact McNemar p |
|:-------:|:------|---------------:|:----------------------------:|---------------:|
| **50** | Random | −16,45 | [-24,34; -8,55] | 0.000170155 |
|  | LLMLingua-2 | **−2,63** | [-9,21; 3,95] | 0.557197 |
|  | LEAN | −5,92 | [-13,16; 1,32] | 0.175465 |
| **75** | Random | −16,45 | [-25,00; -7,89] | 0.000469757 |
|  | LLMLingua-2 | **−7,89** | [-15,79; 0,00] | 0.0652453 |
|  | LEAN | −14,47 | [-23,03; -5,92] | 0.00164149 |

Bootstrap percentile, 10.000 lần, seed 42; giả định ID độc lập, p-value chưa điều chỉnh multiple comparisons. McNemar và CI dùng fixed cohort, lỗi compressed được tính là thất bại. Clef Random ở cả hai mức và LEAN @75% giảm accuracy có ý nghĩa theo từng kiểm định (p < 0,05); LLMLingua-2 @50% và @75%, LEAN @50% chưa đạt ngưỡng này. p > 0,05 không chứng minh non-inferiority. 

**Research gap:** đánh giá compressor trên accuracy trung bình không đủ cho routing, tool selection hoặc guardrail, nơi sự ổn định của từng quyết định có ý nghĩa riêng.

## 3. Research Gap 2 — Probability Distribution Distortion

### 3.1. Bài toán

Decision model trả về phân phối trên tập candidate options, không chỉ nhãn cuối cùng. Với State $S$, Question $Q$, Options $O$, compressor $C$ và decision model $D$:

$$
p_f=D(S,Q,O),\qquad p_c=D(C(S,Q,O),Q,O).
$$

Hai phân phối có thể có cùng top-1 nhưng độ tin cậy, thứ hạng lựa chọn phụ và margin rất khác nhau. Fidelity với full-context model là mục tiêu riêng, không đồng nghĩa correctness.

Dùng Total Variation Distance và Jensen–Shannon Divergence (log cơ số 2):

$$
\mathrm{TVD}(p,q)=\frac12\sum_k|p_k-q_k|,\qquad
\mathrm{JSD}(p,q)=\tfrac12\mathrm{KL}_2(p\|u)+\tfrac12\mathrm{KL}_2(q\|u),\quad u=\tfrac12(p+q).
$$

Cả hai nằm trong [0,1]; bằng 0 nếu phân phối trùng nhau. TVD đo lượng probability mass bị dịch chuyển. JSD hữu hạn ngay cả khi một option có xác suất bằng 0. Ghép theo option ID, chuẩn hóa tổng xác suất mỗi vector về 1; dùng quy ước $0\log 0=0$. Không áp dụng categorical normalization cho multi-choice độc lập.

### 3.2. Kết quả phân phối

#### Jev

| Xóa (%) | Method | Mean TVD | 95% bootstrap CI TVD | Mean JSD | TVD ≥ 0,2 | TVD ≥ 0,5 | Đúng cả hai, TVD ≥ 0,2 |
|:-------:|:------|--------:|:--------------------:|--------:|---------:|---------:|----------------------:|
| **50** | Random | 0,2396 | [0,2124; 0,2687] | 0,1006 | 95/196 | 27/196 | 36/90 |
|  | LLMLingua-2 | **0,1463** | [0,1277; 0,1655] | **0,0432** | 52/196 | 4/196 | 20/108 |
|  | LEAN | 0,2030 | [0,1721; 0,2358] | 0,0904 | 69/196 | 27/196 | 13/94 |
| **75** | Random | 0,3286 | [0,2955; 0,3636] | 0,1686 | 120/196 | 54/196 | 28/70 |
|  | LLMLingua-2 | **0,2508** | [0,2217; 0,2807] | **0,1093** | 98/196 | 26/196 | 33/89 |
|  | LEAN | 0,2878 | [0,2536; 0,3238] | 0,1426 | 98/196 | 41/196 | 18/78 |

#### Clef

| Xóa (%) | Method | Mean TVD | 95% bootstrap CI TVD | Mean JSD | TVD ≥ 0,2 | TVD ≥ 0,5 | Đúng cả hai, TVD ≥ 0,2 |
|:-------:|:------|--------:|:--------------------:|--------:|---------:|---------:|----------------------:|
| **50** | Random | 0,2522 | [0,2206; 0,2859] | 0,0988 | 73/150 | 25/150 | 13/50 |
|  | LLMLingua-2 | **0,1836** | [0,1552; 0,2138] | **0,0641** | 48/151 | 13/151 | 14/69 |
|  | LEAN | 0,2043 | [0,1713; 0,2390] | 0,0801 | 56/150 | 19/150 | 7/62 |
| **75** | Random | 0,3247 | [0,2886; 0,3627] | 0,1488 | 94/152 | 38/152 | 18/47 |
|  | LLMLingua-2 | **0,2500** | [0,2173; 0,2848] | **0,1006** | 71/152 | 21/152 | 14/60 |
|  | LEAN | 0,2853 | [0,2463; 0,3253] | 0,1307 | 74/152 | 33/152 | 12/50 |

Bootstrap như mục 2.4 nhưng trên valid pairs. Ngưỡng TVD mô tả hậu nghiệm; so sánh ngưỡng dùng tolerance 1e-12 để tránh sai số floating point tại đúng 0,2 hoặc 0,5.

- LLMLingua-2 @50%: Jev mean TVD 0,1463 và Clef 0,1836, dù accuracy chỉ giảm 2,04 và 2,63 pp. 20/108 mẫu Jev và 14/69 mẫu Clef đúng cả hai lần vẫn có TVD ≥ 0,2.
- @75%: mean TVD của LLMLingua-2 tăng đến 0,2508 (Jev) và 0,2500 (Clef), tương ứng 33/89 và 14/60 mẫu đúng cả hai lần vẫn có TVD ≥ 0,2.
- Mọi method đều tăng mean TVD và JSD khi nén 75% so với 50% trên từng model. LLMLingua-2 cho fidelity trung bình tốt nhất ở cả hai model và cả hai mức nén. Điều này không chứng minh tốt nhất trên từng sample.
- Clef @50% dùng valid pairs khác nhau một vài ID; complete-case 147 mẫu vẫn cho cùng thứ tự TVD. Provider khác nhau vẫn là confound.

### 3.3. Case study — ID 5001: giữ nguyên quyết định nhưng mất margin

Jev; gold D (suy từ log correctness). Bảng sử dụng nhãn option và xác suất log gốc.

| Xóa (%) | Method | P(A) | P(B) | P(C) | P(D) | Top-1 | Correct? | TVD vs Original |
|:-------:|:------|----:|----:|----:|----:|:-----:|:--------:|---------------:|
| 0 | **Original** | 0,01 | 0,09 | 0,00 | **0,90** | **D** | Có | 0,00 |
| **50** | LLMLingua-2 | 0,07 | 0,41 | 0,05 | **0,47** | **D** | Có | 0,43 |
|  | LEAN | 0,02 | **0,54** | 0,12 | 0,32 | **B** | Không | 0,58 |
| **75** | LLMLingua-2 | 0,04 | 0,26 | 0,13 | **0,57** | **D** | Có | 0,33 |
|  | LEAN | 0,07 | **0,38** | 0,28 | 0,27 | **B** | Không | 0,63 |

Original margin = 0,90 − 0,09 = 0,81. LLMLingua-2 @50% margin = 0,47 − 0,41 = 0,06. Accuracy của LLMLingua-2 không đổi nhưng decision margin gần như biến mất. Nếu routing threshold là 0,8, hành vi chuyển từ tự quyết định sang fallback.

### 3.4. Case study — ID 5016: khác biệt giữa compressor trên cùng sample

Jev; gold D.

| Xóa (%) | Method | P(A) | P(B) | P(C) | P(D) | Top-1 | Correct? |
|:-------:|:------|----:|----:|----:|----:|:-----:|:--------:|
| 0 | **Original** | 0,04 | 0,04 | 0,00 | **0,92** | **D** | Có |
| **50** | LLMLingua-2 | 0,44 | 0,04 | 0,01 | **0,51** | **D** | Có |
|  | LEAN | 0,04 | 0,04 | 0,00 | **0,92** | **D** | Có |
| **75** | LLMLingua-2 | **0,96** | 0,00 | 0,01 | 0,03 | **A** | Không |
|  | LEAN | 0,04 | 0,04 | 0,00 | **0,92** | **D** | Có |

TVD của LLMLingua-2 @75% là 0,93; LEAN giữ nguyên vector được trả về ở cả hai mức. Đây là ví dụ phản chứng cho cách diễn giải rằng LLMLingua-2 luôn tốt hơn LEAN trên từng mẫu.

### 3.5. Case study — ID 5269: confidence tăng nhưng prediction không đổi

Gold option `te11d688f011e`. Giữ nguyên ID thay vì đổi thành nhãn A–F.

| Option ID | Original | LLMLingua-2 @50% | LLMLingua-2 @75% |
|:---------|--------:|----------------:|----------------:|
| te11d688f011e | **0,44** | **0,88** | **0,80** |
| tafcd94d274f2 | 0,01 | 0,02 | 0,04 |
| t2f11d43267c3 | 0,00 | 0,00 | 0,00 |
| t10fcedaa14ec | 0,19 | 0,03 | 0,10 |
| t133dafb49938 | 0,00 | 0,00 | 0,00 |
| tcada2523177f | 0,36 | 0,07 | 0,06 |

Cả ba đều chọn đúng cùng option; TVD @50% = 0,45. Confidence tăng từ 0,44 lên 0,88 và vượt ngưỡng routing 0,8. Không thể kết luận confidence tăng là tốt hay xấu chỉ từ một mẫu; cần calibration theo tập dữ liệu.

**Research gap:** compressor nên được đánh giá và có thể được tối ưu trực tiếp để bảo toàn probability distribution và decision margin, thay vì chỉ bảo toàn top-1. Cần tránh bắt chước nguyên trạng những prediction sai hoặc overconfident của full-context teacher.

### 3.6. Case study — Clef ID 1417: margin collapse và khác biệt giữa phương pháp

Gold `o2` suy từ correctness trong log. Original và LEAN dùng PrimeIntellect; LLMLingua-2 dùng DeepInfra. 

| Xóa (%) | Method | P(o0) | P(o1) | P(o2) | P(o3) | Selected | Correct? | TVD | Provider |
|:-------:|:------|-----:|-----:|-----:|-----:|:--------:|:--------:|---:|:--------|
| 0 | **Original** | 0,0075 | 0,0212 | **0,9608** | 0,0105 | **o2** | Có | 0,0000 | PrimeIntellect |
| **50** | LLMLingua-2 | 0,0266 | 0,3394 | **0,4496** | 0,1845 | **o2** | Có | 0,5112 | DeepInfra |
|  | LEAN | 0,0094 | 0,0674 | **0,9090** | 0,0141 | **o2** | Có | 0,0517 | PrimeIntellect |
| **75** | LLMLingua-2 | 0,0189 | **0,5025** | 0,0555 | 0,4231 | **o1** | Không | 0,9053 | DeepInfra |
|  | LEAN | 0,0063 | 0,0286 | **0,9547** | 0,0104 | **o2** | Có | 0,0074 | PrimeIntellect |

LLMLingua-2 @50% vẫn đúng nhưng confidence giảm 96,08% → 44,96%, margin từ 0,9396 xuống 0,1102; @75% chuyển sai. LEAN giữ confidence cao ở cả hai mức. Không quy khác biệt cho riêng compressor vì provider khác.

### 3.7. Case study — Clef ID 4988: confidence tăng khi vẫn giữ quyết định

| Xóa (%) | Method | P(A) | P(B) | P(C) | P(D) | Selected | Correct? | TVD | Provider |
|:-------:|:------|----:|----:|----:|----:|:--------:|:--------:|---:|:--------|
| 0 | **Original** | **0,3887** | 0,2294 | 0,2206 | 0,1614 | **A** | Có | 0,0000 | PrimeIntellect |
| **50** | LLMLingua-2 | **0,7425** | 0,0626 | 0,1168 | 0,0781 | **A** | Có | 0,3538 | Cloudflare |
| **75** | LLMLingua-2 | **0,7554** | 0,0522 | 0,1140 | 0,0784 | **A** | Có | 0,3667 | PrimeIntellect |
|  | LEAN | 0,2682 | **0,2969** | 0,2461 | 0,1887 | **B** | Không | 0,1204 | DeepInfra |

Original và LLMLingua-2 @75% cùng PrimeIntellect; confidence tăng từ 38,87% lên 75,54% trong khi vẫn chọn đúng A.

## 4. Research Gap 3 — Calibration Degradation

### 4.1. Calibration metrics

Confidence $c_i$ là trường top-level `confidence` của benchmark log (top-label probability), không phải confidence riêng bên trong raw API response. ECE và top-label Brier Score tính lại trên valid single-choice pairs (10 equal-width bins, bin cuối gồm 1):

$$
\mathrm{ECE}=\sum_{b=1}^{10}\frac{|B_b|}{N}|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|,\qquad
\mathrm{BS}_{top}=\frac1N\sum_i(c_i-\mathbf1[\hat y_i=y_i])^2.
$$

Top-label Brier đo chất lượng xác suất của sự kiện prediction đúng, không phải multiclass Brier Score và không phải metric brier_score chính thức trong summary (trường đó null cho pilot này).

#### Jev

| Xóa (%) | Method | N valid | Accuracy valid | Mean confidence | Conf − Acc (pp) | ECE | Top-label Brier |
|:-------:|:------|-------:|--------------:|---------------:|---------------:|---:|---------------:|
| 0 | **Original** | 196 | **62,24%** | 72,11% | +9,86 | **10,78%** | **0,1964** |
| **50** | Random | 196 | 51,02% | 63,59% | +12,57 | 16,00% | 0,2602 |
|  | LLMLingua-2 | 196 | **60,20%** | 67,78% | +7,58 | **9,17%** | 0,2291 |
|  | LEAN | 196 | 55,61% | 68,45% | +12,84 | 12,93% | **0,2287** |
| **75** | Random | 196 | 42,35% | 59,46% | +17,12 | 17,12% | **0,2558** |
|  | LLMLingua-2 | 196 | **51,53%** | 66,01% | +14,47 | **14,47%** | 0,2682 |
|  | LEAN | 196 | 47,96% | 66,05% | +18,09 | 18,09% | 0,2717 |

#### Clef

| Xóa (%) | Method | N valid | Accuracy valid | Mean confidence | Conf − Acc (pp) | ECE | Top-label Brier |
|:-------:|:------|-------:|--------------:|---------------:|---------------:|---:|---------------:|
| 0 | **Original** | 152 | **55,26%** | 68,63% | +13,36 | **18,27%** | **0,2556** |
| **50** | Random | 150 | 39,33% | 63,26% | +23,92 | 24,75% | 0,3001 |
|  | LLMLingua-2 | 151 | **52,98%** | 66,44% | +13,46 | 18,52% | 0,2873 |
|  | LEAN | 150 | 50,00% | 68,12% | +18,12 | **18,12%** | **0,2547** |
| **75** | Random | 152 | 38,82% | 61,57% | +22,75 | 24,29% | 0,3135 |
|  | LLMLingua-2 | 152 | **47,37%** | 63,89% | +16,53 | **18,09%** | 0,2947 |
|  | LEAN | 152 | 40,79% | 65,18% | +24,39 | 25,62% | **0,2944** |

Accuracy ở bảng này chỉ dùng valid pairs (khác fixed-cohort accuracy ở mục 1 đối với ba run Clef @50%). ECE không phải lúc nào cũng xấu đi: Clef LEAN @50% ECE 18,12% so với Original 18,27%, Brier 0,2547 so với 0,2556; LLMLingua-2 @75% ECE 18,09% nhưng Brier 0,2947. Complete-case cho thấy LEAN @50% có Brier gần bằng Original (0,2564 vs 0,2566). Jev LLMLingua-2 @50% cải thiện ECE nhưng Brier xấu đi. Các phương pháp @75% đều tăng confidence–accuracy gap so với Original trên mỗi model; điều này là overconfidence mức tổng thể, không phải mọi prediction đều overconfident. ECE phụ thuộc binning, Brier còn phản ánh khả năng phân biệt correctness. 

### 4.2. Case study — ID 4972: confident correct → confident wrong

Jev; gold B.

| Xóa (%) | Method | P(A) | P(B) | P(C) | P(D) | Selected | Confidence | Correct? |
|:-------:|:------|----:|----:|----:|----:|:--------:|----------:|:--------:|
| 0 | **Original** | 0,01 | **0,96** | 0,01 | 0,02 | **B** | 0,96 | Có |
| **50** | LLMLingua-2 | 0,01 | **0,93** | 0,02 | 0,04 | **B** | 0,93 | Có |
| **75** | LLMLingua-2 | **0,84** | 0,12 | 0,01 | 0,03 | **A** | 0,84 | Không |
|  | LEAN | 0,12 | **0,77** | 0,06 | 0,05 | **B** | 0,77 | Có |

TVD của LLMLingua-2 @75% so với Original là 0,84. Model vẫn vượt ngưỡng confidence 0,8 nhưng chọn sai. Đây là failure mode quan trọng đối với hệ thống tự động dùng confidence làm điều kiện thực thi.

### 4.3. Case study — Clef ID 3732: confident correct → confident wrong (cùng provider)

Gold `o0`, binary choice.

| Xóa (%) | Method | P(o0) | P(o1) | Selected | Correct? | TVD | Provider |
|:-------:|:------|-----:|-----:|:--------:|:--------:|---:|:--------|
| 0 | **Original** | **0,8289** | 0,1711 | **o0** | Có | 0,0000 | PrimeIntellect |
| **50** | LEAN | **0,8176** | 0,1824 | **o0** | Có | 0,0113 | PrimeIntellect |
| **75** | Random | 0,0408 | **0,9592** | **o1** | Không | 0,7881 | PrimeIntellect |
|  | LLMLingua-2 | 0,4455 | **0,5545** | **o1** | Không | 0,3834 | DeepInfra |

Random @75% chuyển từ đúng với confidence 82,89% sang sai với 95,92%, cùng PrimeIntellect; TVD 0,7881. Đây là case được chọn hậu nghiệm, không phải chứng minh provider variance đã bị loại bỏ hoàn toàn.

### 4.4. Case study — Clef ID 1382: lỗi có confidence cao với learned compressor

Gold `o1` suy từ correctness trong log.

| Xóa (%) | Method | P(o0) | P(o1) | P(o2) | P(o3) | Selected | Correct? | TVD | Provider |
|:-------:|:------|-----:|-----:|-----:|-----:|:--------:|:--------:|---:|:--------|
| 0 | **Original** | 0,0453 | **0,8821** | 0,0468 | 0,0258 | **o1** | Có | 0,0000 | DeepInfra |
| **50** | LLMLingua-2 | 0,0120 | 0,0616 | **0,9075** | 0,0189 | **o2** | Không | 0,8607 | Cloudflare |
| **75** | LLMLingua-2 | 0,0678 | 0,0906 | **0,7642** | 0,0775 | **o2** | Không | 0,7915 | PrimeIntellect |
|  | LEAN | 0,0209 | 0,0290 | **0,7259** | 0,2242 | **o2** | Không | 0,8775 | Cloudflare |

LLMLingua-2 @50% chuyển từ đúng 88,21% sang sai 90,75%, TVD 0,8607; provider thay đổi từ DeepInfra sang Cloudflare.

### 4.5. Selective prediction: confidence-based routing

Minh họa hệ thống accept nếu $c_i\ge0,8$, nếu không thì defer. Coverage dùng cohort cố định (152 Clef, 196 Jev), request lỗi được coi như defer. Risk tính trên response được accept; threshold status flips chỉ trên valid pairs.

#### Jev

| Xóa (%) | Method | Accepted | Wrong accepted | Coverage | Accepted accuracy | Selective risk | Threshold flips |
|:-------:|:------|--------:|--------------:|--------:|-----------------:|--------------:|:---------------:|
| 0 | **Original** | 76 | 10 | 38,78% | **86,84%** | **13,16%** | 0/196 |
| **50** | Random | 49 | 17 | 25,00% | 65,31% | 34,69% | 55/196 |
|  | LLMLingua-2 | 63 | 13 | 32,14% | **79,37%** | **20,63%** | 31/196 |
|  | LEAN | 62 | 13 | 31,63% | 79,03% | 20,97% | 36/196 |
| **75** | Random | 34 | 12 | 17,35% | 64,71% | 35,29% | 62/196 |
|  | LLMLingua-2 | 56 | 18 | 28,57% | **67,86%** | **32,14%** | 46/196 |
|  | LEAN | 53 | 19 | 27,04% | 64,15% | 35,85% | 51/196 |

#### Clef

| Xóa (%) | Method | Accepted | Wrong accepted | Coverage | Accepted accuracy | Selective risk | Threshold flips |
|:-------:|:------|--------:|--------------:|--------:|-----------------:|--------------:|:---------------:|
| 0 | **Original** | 61 | 22 | 40,13% | **63,93%** | **36,07%** | 0/152 |
| **50** | Random | 39 | 19 | 25,66% | 51,28% | 48,72% | 45/150 |
|  | LLMLingua-2 | 47 | 19 | 30,92% | 59,57% | 40,43% | 30/151 |
|  | LEAN | 57 | 19 | 37,50% | **66,67%** | **33,33%** | 30/150 |
| **75** | Random | 40 | 23 | 26,32% | 42,50% | 57,50% | 53/152 |
|  | LLMLingua-2 | 42 | 18 | 27,63% | **57,14%** | **42,86%** | 45/152 |
|  | LEAN | 49 | 24 | 32,24% | 51,02% | 48,98% | 44/152 |

Jev LLMLingua-2 @75% giảm accepted accuracy 18,98 pp (86,84% → 67,86%); số quyết định sai được accept tăng từ 10 lên 18 dù coverage giảm. Clef Original accepted accuracy 39/61 = 63,93%; LLMLingua-2 @50% 28/47 = 59,57%, @75% 24/42 = 57,14%; LEAN @50% 38/57 = 66,67% (cải thiện), @75% 25/49 = 51,02%. Không phải mọi phương pháp làm selective prediction kém hơn ở cùng threshold. Ngưỡng 0,8 chọn hậu nghiệm; so sánh cùng threshold không phải cùng coverage. Cần risk–coverage curve, AURC, matched coverage và temperature scaling trên validation set.

**Research gap:** uncertainty-aware compression nên được đánh giá cả ở downstream decision policies, chứ không chỉ accuracy hoặc ECE. Bảo toàn teacher distribution đơn thuần không bảo đảm calibration tốt vì teacher có thể sai hoặc quá tự tin.

## 5. Research Gap 4 — Task-aware không đồng nghĩa với Decision-aware

### 5.1. Đối chiếu mục tiêu huấn luyện và implementation

| Thuộc tính | LLMLingua-2 | LEAN |
|:----------|:-----------|:----|
| **Phương pháp gốc** | Task-agnostic compression bằng data distillation | Query-aware extraction cho RAG QA |
| **Đơn vị lựa chọn** | Token-level | Sentence-level |
| **Training** | GPT-4 tạo supervision cho token classification | Supervised warm-up + RLOO (REINFORCE Leave-One-Out) |
| **Conditioning trong pilot** | State | State + `instructions` |
| **Candidate options riêng biệt** | Không được truyền | Không được truyền (trừ nội dung đã nằm trong instructions) |
| **Objective gốc** | Bảo toàn thông tin tổng quát | Chất lượng câu trả lời sinh ra + sentence retention penalty |
| **Bảo toàn phân phối xác suất trên options** | Không tối ưu trực tiếp | Không tối ưu trực tiếp |

Theo LEAN, §3, Eq. (4)–(9), reward là:

$$
r=r_{EM}+r_{F1}-r_{F1}^2\rho_s,
$$

trong đó $\rho_s$ là tỷ lệ câu được giữ lại. Đây là reward cho generative QA, không phải GRPO hay objective bảo toàn option probabilities. Nguồn: [LEAN, arXiv:2612.03679v1, 02/12/2026](https://arxiv.org/pdf/2612.03679). LLMLingua-2: [Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.57/).

Implementation `LeanCompressor` sử dụng trong thí nghiệm có các đặc điểm sau:

- Chỉ trích `question.get("instructions")` để tạo query; `options` không được serialize riêng.
- `MAX_SEQUENCE_TOKENS = 512`, `MAX_QUESTION_TOKENS = 128`; passage budget = `512 - max(query_lengths) - 2`. Các passage được encode độc lập.
- Dùng multi-head attention pooling và classifier để chấm điểm sentence; nếu một câu quá dài thì chia thành các đoạn nhỏ.
- Với nhiều question, score của mỗi sentence là max trên các query.
- Greedy selection theo score giảm dần, giữ nguyên thứ tự các sentence được chọn; budget dùng `cl100k_base`. Đây là cách inference có budget trong pilot, không nhất thiết đồng nhất với chính sách inference gốc của LEAN.

### 5.2. Bằng chứng thực nghiệm và giới hạn diễn giải

#### Jev

| Xóa (%) | LLMLingua-2 acc | LEAN acc | LLMLingua-2 TVD | LEAN TVD | LLMLingua-2 ECE | LEAN ECE | McNemar p (acc) |
|:-------:|---------------:|--------:|---------------:|--------:|---------------:|--------:|---------------:|
| **50** | **60,20%** | 55,61% | **0,1463** | 0,2030 | **9,17%** | 12,93% | 0,2327 |
| **75** | **51,53%** | 47,96% | **0,2508** | 0,2878 | **14,47%** | 18,09% | 0,4188 |

#### Clef

| Xóa (%) | LLMLingua-2 acc | LEAN acc | LLMLingua-2 TVD | LEAN TVD | LLMLingua-2 ECE | LEAN ECE | McNemar p (acc) |
|:-------:|---------------:|--------:|---------------:|--------:|---------------:|--------:|---------------:|
| **50** | **52,63%** | 49,34% | **0,1836** | 0,2043 | 18,52% | **18,12%** | 0,4869 |
| **75** | **47,37%** | 40,79% | **0,2500** | 0,2853 | **18,09%** | 25,62% | 0,1641 |

LLMLingua-2 đạt accuracy cao hơn và TVD thấp hơn LEAN ở cả hai model/mức nén, nhưng chưa có chênh lệch accuracy có ý nghĩa thống kê giữa hai phương pháp. ECE không đồng nhất: Clef LEAN @50% thấp hơn LLMLingua-2 một chút. Các phương pháp khác training data, granularity, input length, chunking, selection algorithm, actual budget; Clef còn có provider confound. Không thể quy nguyên nhân cho thiếu options hay RL. Case ID 5016 (Jev) và 1417 (Clef) cho thấy LEAN đôi khi bảo toàn distribution tốt hơn, phản bác xếp hạng tuyệt đối theo từng sample. Chỉ controlled ablation mới xác định được giá trị option conditioning.

### 5.3. Hypothesis: option-discriminative compression

Trong decision task, evidence có thể hữu ích không chỉ vì nó hỗ trợ đáp án đúng mà còn vì nó loại trừ lựa chọn cạnh tranh. Một chi tiết có vẻ ít liên quan đến question chung có thể là tiêu chí phân biệt hai options.

Ví dụ **giả định** (không lấy từ log): question là “Which tool should be executed?”, options gồm Tool A (cần approval) và Tool B (không cần approval). State có thông tin “Approval expired.” Nếu compressor không nhìn thấy options, câu này có thể bị đánh giá thấp; nếu biết options, nó có thể nhận diện điều kiện loại trừ A.

$$
s_i=f_\theta(S,Q)\quad\longrightarrow\quad s_i=f_\theta(S,Q,O).
$$

Điểm khác biệt là compressor nhận thêm options để chấm điểm State; **không nén question hoặc options**. Các khả năng mất phủ định, ngoại lệ, điều kiện bắt buộc, evidence liên kết và temporal state là giả thuyết cần kiểm tra bằng text gốc và compressed text.

### 5.4. Controlled ablation — kiểm chứng option conditioning

Bước đầu không cần training: sử dụng cùng LEAN checkpoint, sentence pooling, classifier, passage boundaries, greedy selection và budget.

| Variant | Input cho compressor | Mục đích |
|:-------|:--------------------|:--------|
| **S** | State (query rỗng hoặc instruction chung) | State-only control; vẫn phải thực hiện nén |
| **SQ** | State + Question | Baseline question-conditioned LEAN |
| **SQO** | State + Question + toàn bộ Options | Kiểm tra giá trị thông tin option |
| **SQO-shuffled** | State + Question + options không liên quan, tương đương độ dài | Negative control cho conditioning |
| **SQOC** | State + Question + Options + criteria nếu có trường riêng | Kiểm tra tiêu chí lựa chọn chi tiết |

Cố định passage boundaries (ví dụ passage budget 382 token gồm separator, query ≤128), đo phần options bị truncate; nếu options dài, thiết kế serialization hoặc scoring theo nhóm options với control tương đương. Không để thay đổi query length tự động thay đổi chunk boundaries. Cố định downstream backend, exact budget theo downstream tokenizer nếu khả thi, ghi cả actual retention. Với SQO-shuffled, lấy options từ câu hỏi khác, không chỉ đổi thứ tự options đúng.

Nếu SQO vượt SQ và SQO-shuffled về TVD/DFR tại cùng budget, có bằng chứng tốt hơn cho option conditioning. Nếu không cải thiện, có thể do checkpoint chưa học tận dụng options, query truncation hoặc distribution shift. Sau đó có thể fine-tune cùng kiến trúc với các input S/SQ/SQO và cùng loss để kiểm chứng learned conditioning.

### 5.5. Đề xuất decision-specific objective (chưa thực nghiệm)

Với mask $m$, full-context distribution $p_f$, compressed distribution $p_m$, gold $y$, retention mục tiêu $\rho$:

$$
\mathcal L(m)=\alpha\,\mathrm{JSD}(p_f,p_m)+\beta[-\log(p_m(y)+\epsilon)]+\lambda\left|\frac{\|m\|_0}{N}-\rho\right|.
$$

Có thể bổ sung proper scoring rule như multiclass Brier và đánh giá calibration độc lập. Với mục tiêu cố định budget, lựa chọn đúng k token có thể thay thế penalty; phải tính chi phí retokenization nếu cần. Giữ correctness term nhằm tránh bắt chước lỗi teacher. Với hard mask, dùng reward $R=-\mathcal L$ và RLOO/REINFORCE/GRPO; nếu dùng gradient downstream cần differentiable relaxation hoặc estimator thích hợp.

Đề xuất không phải claim novelty: cần đối chiếu literature về decision-preserving compression, rationalization, information bottleneck, selective prediction và option-aware extraction. Chưa có bằng chứng phương pháp này vượt baseline.

## 6. Robustness checks và kết luận

### 6.1. Clef: complete-case và same-provider sensitivity

Complete-case: 147 single-choice ID thành công trong tất cả 7 run, đều thuộc cohort Original thành công. Các metric dưới đây tính trên đúng cùng 147 ID.

| Xóa (%) | Method | Accuracy | DFR | Mean TVD | ECE | Brier |
|:-------:|:------|--------:|---:|--------:|---:|-----:|
| 0 | **Original** | **55,78%** | **0,00%** | **0,0000** | **18,49%** | **0,2566** |
| **50** | Random | 39,46% | 33,33% | 0,2503 | 24,75% | 0,2994 |
|  | LLMLingua-2 | **53,74%** | **19,73%** | **0,1836** | **17,54%** | 0,2832 |
|  | LEAN | 50,34% | 30,61% | 0,2053 | 17,90% | **0,2564** |
| **75** | Random | 38,78% | 40,82% | 0,3250 | 23,96% | 0,3146 |
|  | LLMLingua-2 | **47,62%** | **27,89%** | **0,2491** | **17,78%** | **0,2946** |
|  | LEAN | 41,50% | 36,73% | 0,2827 | 26,30% | 0,2952 |

Thứ tự TVD và DFR không thay đổi; accuracy LLMLingua-2 @50% 53,74% so với Original 55,78%. Điều này củng cố nhận xét rằng các lỗi request còn lại không giải thích toàn bộ distortion.

Same-provider: với từng phương pháp, giữ ID có cả hai response thành công và cùng trường `response.provider` với Original. Các subset khác nhau nên không dùng để xếp hạng compressor trực tiếp.

| Xóa (%) | Method | N | Original acc trên subset | Compressed acc | DFR | Mean TVD |
|:-------:|:------|---:|------------------------:|--------------:|---:|--------:|
| **50** | Random | 53 | 49,06% | 43,40% | 37,74% | 0,2644 |
|  | LLMLingua-2 | 52 | 53,85% | 55,77% | 19,23% | 0,1857 |
|  | LEAN | 51 | 60,78% | 54,90% | 25,49% | 0,1925 |
| **75** | Random | 49 | 55,10% | 48,98% | 30,61% | 0,3027 |
|  | LLMLingua-2 | 50 | 60,00% | 44,00% | 26,00% | 0,2396 |
|  | LEAN | 51 | 56,86% | 39,22% | 33,33% | 0,2657 |

Distortion vẫn xuất hiện trong các subset cùng provider (TVD 0,1857–0,3027). Tuy nhiên N nhỏ, subset khác nhau và provider label không đảm bảo cùng serving configuration. Cần pin provider và repeated Original để kiểm định causal effect. Không coi Original-vs-Original TVD=0 ở bảng là kết quả repeated inference: đó chỉ là self-comparison.

### References

1. LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression. Findings of ACL 2024. https://aclanthology.org/2024.findings-acl.57/
2. Lee et al. LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training. arXiv:2612.03679v1, 2026. https://arxiv.org/pdf/2612.03679 (đặc biệt §3, Eq. 4–9).
3. Primary experimental data: `runs(2).zip`; implementation `LeanCompressor` dùng trong experimental protocol.
