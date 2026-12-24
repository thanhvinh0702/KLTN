# Pilot Study of Input Compression on LongReason 8k

## Tóm tắt

Trên 794 câu LongReason 8k, Jev-1.14 đạt **75,19% accuracy** với context gốc. Sentinel giữ accuracy cao nhất và làm dịch chuyển phân phối xác suất ít nhất trong bốn phương pháp nén ở cả hai mức thử nghiệm. Ở mức xóa mục tiêu 75%, Sentinel **giảm 70,79% input token theo usage của Jev**, đạt **73,68% accuracy** (−1,51 điểm phần trăm) và mean TVD **0,0972**. Dù accuracy chỉ giảm ròng 12 câu, Jev **đổi lựa chọn ở 101/794 câu**, gồm 46 câu đúng thành sai và 34 câu sai thành đúng.

Log trước và sau nén cho thấy những kiểu mất thông tin cụ thể. Ở ID 786, cả LEAN và Sentinel giữ tên ngành và số doanh nghiệp mới nhưng xóa câu chứa **tốc độ tăng trưởng 97,87%** của ngành dẫn đầu. Jev chuyển từ đáp án đúng với confidence 0,96 sang đáp án sai với confidence lần lượt 0,97 và 0,98. Ở ID 794, Sentinel giữ thời gian của cả ba vận động viên, còn LEAN bỏ thời gian của người về nhất. Ở ID 539, LEAN vẫn trả lời đúng theo gold sau khi bỏ chi tiết của hai lần cân, trong khi confidence từ 0,91 xuống 0,36. Accuracy, độ dịch chuyển xác suất và khả năng giữ bằng chứng đo các kết quả khác nhau.

## 1. Thiết lập và chi phí

| Thành phần        | Thiết lập                                                                                                                                 |
| :---------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| Dữ liệu           | LongReason `default/8k`, 794 câu single-choice, từ 2 đến 5 phương án                                                                      |
| Model và provider | `typesafe/jev-1.14-20261014`, TypeSafe trên cả 7.146 response                                                                             |
| Các run           | Original và Random, LLMLingua-2, LEAN, Sentinel ở mức xóa mục tiêu 50% và 75%                                                             |
| Cohort            | Ghép cùng ID, 794/794 response thành công ở mỗi run, cùng tập option ID và gold                                                           |
| Gateway           | Nén `state`, giữ question và options trong request gửi Jev. LEAN và Sentinel dùng instruction để chấm điểm các đoạn state                 |
| Log văn bản       | `prompt_before` khớp chính xác `state` dataset ở mọi dòng. Tám run nén đều có `prompt_after` cho cả 794 mẫu. Original lưu `prompt_before` |

Tên thư mục `0.5x` và `0.75x` lần lượt chỉ tỷ lệ **xóa** mục tiêu 50% và 75%. Cột state còn lại dùng tổng token của `prompt_after` chia cho tổng token của `prompt_before`, đếm bằng `cl100k_base`. State gốc có 3.795.810 token, median 4.824 token/câu. Cột input token dùng `usage.input_tokens` do API trả về, bao gồm phần câu hỏi, phương án và định dạng upstream. Cả hai phép đo đều được tổng hợp trên cùng 794 ID.

### Kết quả tổng quan

| Xóa (%) | Method       | State còn lại (%) | Accuracy (%) | Δ acc. (pp) | Đúng / tổng | Input tiết kiệm (%) |
| :-----: | :----------- | ----------------: | -----------: | ----------: | ----------: | ------------------: |
| 0       | **Original** |            100,00 |    **75,19** |           — |     597/794 |                0,00 |
| **50**  | Random       |             49,51 |        61,46 |      −13,73 |     488/794 |               46,30 |
|         | LLMLingua-2  |             47,03 |        67,51 |       −7,68 |     536/794 |               47,75 |
|         | LEAN         |             47,91 |        71,28 |       −3,90 |     566/794 |               49,19 |
|         | **Sentinel** |             47,95 |    **74,31** |   **−0,88** | **590/794** |               48,94 |
| **75**  | Random       |             24,67 |        51,76 |      −23,43 |     411/794 |               69,54 |
|         | LLMLingua-2  |             23,07 |        59,19 |      −15,99 |     470/794 |               69,89 |
|         | LEAN         |             23,98 |        65,62 |       −9,57 |     521/794 |               71,16 |
|         | **Sentinel** |             24,14 |    **73,68** |   **−1,51** | **585/794** |               70,79 |

### Input token API và thời gian chạy

| Xóa (%) | Method       | Input token API | Latency TB / P95 (s) | Wall time (s) |
| :-----: | :----------- | --------------: | -------------------: | ------------: |
| 0       | **Original** |       4.347.987 |          0,47 / 0,66 |         102,8 |
| **50**  | Random       |       2.334.705 |          0,41 / 0,50 |          84,1 |
|         | LLMLingua-2  |       2.271.991 |          2,28 / 2,53 |         464,1 |
|         | LEAN         |       2.209.403 |          2,55 / 2,85 |         512,3 |
|         | **Sentinel** |       2.219.905 |          2,00 / 2,18 |         404,5 |
| **75**  | Random       |       1.324.195 |          0,39 / 0,48 |          83,0 |
|         | LLMLingua-2  |       1.309.106 |          2,14 / 2,48 |         441,3 |
|         | LEAN         |       1.254.143 |          2,49 / 2,79 |         499,0 |
|         | **Sentinel** |       1.270.256 |          1,95 / 2,17 |         395,2 |

Sentinel và LEAN có tỷ lệ giữ state gần nhau ở cả hai mức. Ở mức xóa 75%, Sentinel dùng thêm 16.113 input token API trên toàn bộ tập (+1,28% so với LEAN) và trả lời đúng thêm 64 câu (+8,06 pp). LLMLingua-2 giữ ít token state hơn LEAN theo `cl100k_base`, trong khi API báo input dài hơn. Khác biệt về tokenizer và văn bản đầu ra khiến hai cách đếm có thể xếp hạng khác nhau.

Chi phí API ghi trong `usage.cost` là 0,18262 USD cho Original, 0,09324 USD cho Sentinel 50% và 0,05335 USD cho Sentinel 75%. Latency ở bảng là thời gian end-to-end với concurrency 4. Wall time Sentinel 75% khoảng **3,84 lần Original** dù giảm chi phí API. Các run diễn ra riêng lẻ nên latency bao gồm chi phí nén, thời gian chờ gateway và biến động mạng/API. Log dự đoán thiếu thời gian tách riêng của compressor và upstream.

## 2. Độ ổn định của quyết định

Decision Flip Rate (DFR) chia số câu đổi option được chọn cho 794. Correct-to-Wrong Rate (CFR) chia số câu đúng → sai cho 597 câu Original trả lời đúng. Cột sai → sai gồm cả trường hợp giữ nguyên đáp án sai và chuyển sang đáp án sai khác.

### Thay đổi đáp án

| Xóa (%) | Method       | Đúng→Đúng | Đúng→Sai | Sai→Đúng | Sai→Sai |              DFR | CFR (%) |
| :-----: | :----------- | --------: | -------: | -------: | ------: | ---------------: | ------: |
| **50**  | Random       |       440 |      157 |       48 |     149 |     249 (31,36%) |   26,30 |
|         | LLMLingua-2  |       501 |       96 |       35 |     162 |     173 (21,79%) |   16,08 |
|         | LEAN         |       528 |       69 |       38 |     159 |     133 (16,75%) |   11,56 |
|         | **Sentinel** |       565 |       32 |       25 |     172 |   **76 (9,57%)** |    5,36 |
| **75**  | Random       |       368 |      229 |       43 |     154 |     335 (42,19%) |   38,36 |
|         | LLMLingua-2  |       423 |      174 |       47 |     150 |     267 (33,63%) |   29,15 |
|         | LEAN         |       476 |      121 |       45 |     152 |     204 (25,69%) |   20,27 |
|         | **Sentinel** |       551 |       46 |       34 |     163 | **101 (12,72%)** |    7,71 |

### Kiểm định accuracy theo cặp

| Xóa (%) | Method       | CI 95% Δ acc. (pp) | McNemar p |
| :-----: | :----------- | -----------------: | --------: |
| **50**  | Random       |   [−17,13, −10,33] |  1,04e−14 |
|         | LLMLingua-2  |    [−10,45, −4,91] |   9,40e−8 |
|         | LEAN         |     [−6,42, −1,26] |   0,00353 |
|         | **Sentinel** |     [−2,77, +1,01] |     0,427 |
| **75**  | Random       |   [−27,20, −19,77] |  7,80e−32 |
|         | LLMLingua-2  |   [−19,65, −12,47] |  2,46e−18 |
|         | LEAN         |    [−12,72, −6,42] |   3,12e−9 |
|         | **Sentinel** |     [−3,65, +0,63] |     0,219 |

CI dùng paired percentile bootstrap theo ID, 10.000 lượt, seed 42. McNemar dùng kiểm định nhị thức chính xác hai phía trên các cặp đúng/sai bất đồng. P-value thô dùng để mô tả thăm dò. CI của Sentinel ở cả hai mức giao với 0, đồng thời vẫn bao gồm mức giảm có thể đáng kể trong triển khai. Thử nghiệm chưa xác lập biên non-inferiority.

Ở Sentinel 75%, 21 trong 101 lần đổi option là sai → sai khác. Độ nhạy cao hơn ở các câu Original phân vân. Trong 97 câu có margin top-1/top-2 ≤ 0,10, Sentinel 75% đổi option ở 41 câu (42,27%). Trong 462 câu có margin ≥ 0,50, tỷ lệ là 17 câu (3,68%). Margin thấp giúp nhận diện một nhóm dễ đổi quyết định, và các ca ở mục 5 cho thấy cả những dự đoán rất tự tin vẫn có thể đổi.

## 3. Độ lệch phân phối xác suất

So sánh vector xác suất theo option ID. TVD là một nửa tổng chênh lệch tuyệt đối trên các option. JSD dùng log cơ số 2 với quy ước thành phần xác suất bằng 0 đóng góp 0. Cả hai thước đo nằm trong [0, 1]. Fidelity ở đây đo mức tương đồng với phân phối Original, kể cả khi Original chọn sai.

### Mức lệch phân phối

| Xóa (%) | Method       |   Mean TVD |  CI 95% mean TVD | Median |  P90 |  Max |   Mean JSD |
| :-----: | :----------- | ---------: | ---------------: | -----: | ---: | ---: | ---------: |
| **50**  | Random       |     0,2439 | [0,2285, 0,2601] |   0,18 | 0,57 | 0,98 |     0,1113 |
|         | LLMLingua-2  |     0,1624 | [0,1501, 0,1751] |   0,10 | 0,42 | 0,97 |     0,0602 |
|         | LEAN         |     0,1248 | [0,1133, 0,1366] |   0,06 | 0,34 | 0,99 |     0,0456 |
|         | **Sentinel** | **0,0644** | [0,0586, 0,0705] |   0,04 | 0,15 | 0,69 | **0,0127** |
| **75**  | Random       |     0,3407 | [0,3238, 0,3578] |   0,30 | 0,72 | 0,98 |     0,1784 |
|         | LLMLingua-2  |     0,2676 | [0,2521, 0,2833] |   0,21 | 0,60 | 0,97 |     0,1258 |
|         | LEAN         |     0,1848 | [0,1700, 0,1997] |   0,11 | 0,49 | 0,99 |     0,0817 |
|         | **Sentinel** | **0,0972** | [0,0884, 0,1064] |   0,05 | 0,25 | 0,96 | **0,0291** |

### Số mẫu có TVD lớn

| Xóa (%) | Method       | TVD ≥ 0,2 | TVD ≥ 0,5 | Đúng cả hai và TVD ≥ 0,2 |
| :-----: | :----------- | --------: | --------: | -----------------------: |
| **50**  | Random       |       383 |       117 |                  135/440 |
|         | LLMLingua-2  |       239 |        50 |                   70/501 |
|         | LEAN         |       163 |        39 |                   58/528 |
|         | **Sentinel** |        43 |         7 |                   14/565 |
| **75**  | Random       |       524 |       212 |                  170/368 |
|         | LLMLingua-2  |       416 |       140 |                  133/423 |
|         | LEAN         |       259 |        78 |                   67/476 |
|         | **Sentinel** |       110 |        14 |                   39/551 |

Hai cột số đếm TVD dùng mẫu số 794. CI dùng bootstrap percentile theo ID như mục 2. TVD thấp nhất là 0 trong từng cấu hình nén. Cả bốn phương pháp tăng mean TVD và JSD ở mức xóa 75%. Riêng Sentinel 75%, 110 câu dịch chuyển ít nhất 0,2 đơn vị probability mass, và 39 câu trong số đó vẫn được trả lời đúng ở cả hai run. Trường hợp ID 539 ở mục 5 minh họa distribution drift khi top-1 được giữ.

## 4. Calibration và quyết định theo confidence

Confidence là xác suất của option Jev chọn, lấy từ vector trong log. ECE tái tạo kết quả summary với 10 bin đều. Brier categorical được tính lại bằng trung bình theo mẫu của $\sum_k(p_k-\mathbf{1}[k=y])^2$. `summary.json` để Brier trống cho hard choice, và bảng dùng tổng theo các option của từng mẫu, không chia cho số option. Mô phỏng hệ thống tự xử lý khi confidence ≥ 0,8, chuyển fallback ở các câu còn lại.

### Calibration

| Xóa (%) | Method       | Conf. TB (%) | Conf. − acc. (pp) | ECE (%) |  Brier |
| :-----: | :----------- | -----------: | ----------------: | ------: | -----: |
| 0       | **Original** |        74,36 |             −0,83 |    2,93 | 0,3408 |
| **50**  | Random       |        66,39 |             +4,93 |    5,38 | 0,4819 |
|         | LLMLingua-2  |        71,70 |             +4,19 |    5,16 | 0,4300 |
|         | LEAN         |        73,34 |             +2,06 |    4,76 | 0,3894 |
|         | **Sentinel** |        74,15 |             −0,16 |    1,73 | 0,3416 |
| **75**  | Random       |        61,92 |            +10,16 |   10,16 | 0,6015 |
|         | LLMLingua-2  |        66,65 |             +7,45 |    7,60 | 0,5291 |
|         | LEAN         |        72,69 |             +7,07 |    7,07 | 0,4557 |
|         | **Sentinel** |        74,01 |             +0,33 |    2,63 | 0,3463 |

### Kết quả tại ngưỡng confidence 0,8

| Xóa (%) | Method       | Coverage (%) | Accepted acc. (%) | Sai / accepted | Đổi trạng thái accept |
| :-----: | :----------- | -----------: | ----------------: | -------------: | --------------------: |
| 0       | **Original** |        48,24 |             95,04 |         19/383 |                     0 |
| **50**  | Random       |        31,74 |             92,06 |         20/252 |                   205 |
|         | LLMLingua-2  |        41,81 |             93,07 |         23/332 |                   123 |
|         | LEAN         |        47,36 |             91,76 |         31/376 |                    99 |
|         | **Sentinel** |        49,50 |             94,40 |         22/393 |                    52 |
| **75**  | Random       |        25,06 |             80,40 |         39/199 |                   274 |
|         | LLMLingua-2  |        32,37 |             88,33 |         30/257 |                   220 |
|         | LEAN         |        44,21 |             86,32 |         48/351 |                   152 |
|         | **Sentinel** |        48,24 |             94,52 |         21/383 |                    84 |

Sentinel hạ ECE ở cả hai mức, trong khi Brier tăng nhẹ. Ở mức 75%, Original và Sentinel accept cùng 383 câu nhưng **84 câu đổi trạng thái** (42 vào, 42 ra). Trong nhóm được accept, số câu sai tăng từ 19 lên 21. Sentinel ở mức 75% cũng có hai ca confidence ≥ 0,8 ở cả hai lần, từ đúng sang sai (ID 693 và 786). Kết quả ở ngưỡng 0,8 mô tả một policy cụ thể. Việc chọn ngưỡng cho triển khai cần đặt theo chi phí lỗi và coverage mục tiêu trên tập validation.

## 5. Đối chiếu văn bản trước và sau nén

Các ca dưới đây được chọn sau khi xem kết quả để minh họa cơ chế có thể quan sát trong log. Trích đoạn dùng văn bản `state` thực gửi tới Jev. Chữ A, B, C, D tương ứng với `o0`, `o1`, `o2`, `o3`. Mỗi bảng đánh giá dự đoán theo gold của dataset.

### 5.1. ID 162 · Từ khóa còn, quan hệ tham chiếu mất

Câu hỏi yêu cầu xác định “they” chỉ đối tượng nào trong ngữ cảnh luật vật lý và văn hóa phương Tây. Gold là **A — Practical crafts**, còn B là **Physical laws**.

| Run             | State token | P(A) | P(B) | Chọn |  TVD |
| :-------------- | ----------: | ---: | ---: | :--: | ---: |
| **Original**    |       4.976 | 0,43 | 0,42 | A    | 0,00 |
| Sentinel 75%    |       1.184 | 0,80 | 0,09 | A    | 0,37 |
| LEAN 75%        |       1.194 | 0,03 | 0,90 | B    | 0,49 |
| LLMLingua-2 75% |       1.091 | 0,20 | 0,34 | B    | 0,31 |

Original và Sentinel giữ câu “Practical crafts, as discussed in various Western settings, are shaped by physical laws that dictate their basic forms.” LEAN xóa cả câu. LLMLingua-2 giữ cụm “Practical crafts physical laws physics” nhưng xóa cấu trúc cho biết cái gì bị chi phối bởi cái gì. Ở mẫu này, kiểm tra sự có mặt của chuỗi tên đáp án sẽ đánh giá LLMLingua-2 là đã giữ từ khóa dù cấu trúc tham chiếu đã đổi.

### 5.2. ID 786 · Giữ thực thể nhưng xóa thuộc tính phân biệt

Câu hỏi yêu cầu chọn ngành có tốc độ tăng trưởng số doanh nghiệp mới cao nhất. Gold là **D — Digital Communication and Software Services**. Ở Original, câu về 146.700 doanh nghiệp mới của ngành D được nối bằng câu “This represented a substantial increase of 97.87% compared to the previous year.” Ngành B — Education and Training — tăng **86,17%** dù chỉ có 6.800 doanh nghiệp mới.

| Run          | State token | 97,87% của D | 86,17% của B | Chọn | Conf. |  TVD |
| :----------- | ----------: | :----------: | :----------: | :--: | ----: | ---: |
| **Original** |       4.814 | Có           | Có           | D    |  0,96 | 0,00 |
| Sentinel 50% |       2.303 | Có           | Có           | D    |  0,81 | 0,15 |
| Sentinel 75% |       1.167 | Mất          | Có           | B    |  0,98 | 0,96 |
| LEAN 75%     |       1.164 | Mất          | Có           | B    |  0,97 | 0,96 |

Hai bản nén 75% giữ câu có **146.700**, nhưng mất câu tiếp theo có **97,87%**. Số lượng doanh nghiệp mới thiếu thông tin để xếp hạng tốc độ tăng trưởng. Đây là trường hợp evidence cần hai câu nối với nhau, và câu chứa số quyết định chỉ nhắc thực thể qua đại từ “This”.

### 5.3. ID 794 · Mất giá trị của người thắng

Câu hỏi về người về nhất trong cuộc đua. Original ghi **Tom 12.56 s, Jack 13.28 s, Sam 12.61 s**. Gold là **A — Tom**, nhanh hơn Sam 0,05 s.

| Run             | State token | Thời gian Tom     | Thời gian Jack    | Thời gian Sam     | Chọn | Conf. |
| :-------------- | ----------: | :---------------: | :---------------: | :---------------: | :--: | ----: |
| **Original**    |       4.687 | Có                | Có                | Có                | A    |  1,00 |
| Sentinel 75%    |       1.144 | Có                | Có                | Có                | A    |  1,00 |
| LEAN 75%        |       1.126 | Mất               | Mất               | Có                | C    |  0,99 |
| LLMLingua-2 75% |       1.142 | Có, dạng `12. 56` | Có, dạng `13. 28` | Có, dạng `12. 61` | A    |  0,88 |

LEAN vẫn giữ câu liệt kê đủ ba người và câu ghi thời gian của Sam. Sentinel giữ cả ba cặp người–thời gian. LLMLingua-2 cho thấy số liệu và dự đoán có thể được giữ dù văn bản sau nén mất phần lớn cú pháp gốc. Một bộ đánh giá evidence số nên chuẩn hóa khoảng trắng quanh dấu thập phân để phân biệt mất giá trị với thay đổi định dạng.

### 5.4. ID 539 · Giữ top-1, mất phần ràng buộc của chuỗi suy luận

Câu hỏi tìm hai quả bóng nhẹ theo ba lần cân. Gold là **D — 4 and 5**. Original chứa kết quả lần cân đầu (*1 và 2 nặng hơn 3 và 4*) và phép so sánh ở lần cuối (*nhóm 1, 3, 5 cân bằng nhóm 2, 4, 8*). Sentinel 75% giữ cả hai kết quả. LEAN 75% giữ câu giới thiệu các lần cân và cách bố trí lần hai, đồng thời bỏ hai ràng buộc vừa nêu.

| Run          | P(A) | P(B) | P(C) | P(D) | Margin |  TVD |
| :----------- | ---: | ---: | ---: | ---: | -----: | ---: |
| **Original** | 0,01 | 0,02 | 0,06 | 0,91 |   0,85 | 0,00 |
| Sentinel 75% | 0,01 | 0,03 | 0,14 | 0,82 |   0,68 | 0,09 |
| LEAN 75%     | 0,29 | 0,22 | 0,13 | 0,36 |   0,07 | 0,55 |

Cả ba chọn D. Với ngưỡng 0,8, LEAN chuyển mẫu sang fallback. Dự đoán đúng ở ca này chỉ xác nhận option cuối trùng gold. Log văn bản đã chỉ ra các ràng buộc bị xóa, còn log xác suất cho thấy quyết định kém phân tách hơn.

### 5.5. ID 693 · Sentinel dẫn đầu trung bình, LEAN giữ được bằng chứng ở ca này

Gold là **B — Parcel courier business**, giảm **34,2%** về khối lượng xử lý. Original và Sentinel 50% giữ câu “This completion volume marks a dramatic year-on-year decrease of 34.2%.” và chọn B với confidence 1,00. Sentinel 75% giữ câu giới thiệu Parcel nhưng bỏ câu chứa 34,2%, rồi chọn D — Magazine delivery business — với confidence 0,88 (TVD 0,91). LEAN 75% giữ con số 34,2% và vẫn chọn B với confidence 0,97 (TVD 0,03). Hai bản có độ dài state gần nhau, lần lượt 1.151 và 1.139 token.

## 6. Hàm ý và giới hạn

- **Đơn vị cần giữ có thể là cụm bằng chứng.** Hai câu liền nhau có thể mang thực thể và đại lượng riêng biệt (ID 786, 693). Một lựa chọn cũng có thể phụ thuộc vào nhiều quan sát ở xa nhau (ID 794, 539). Để đo hiệu ứng trên toàn tập, cần gắn nhãn span theo vai trò, chẳng hạn cặp thực thể–giá trị, điều kiện loại trừ và tập tiền đề, rồi đo tỷ lệ giữ đủ cụm.
- **Kiểm chứng trực tiếp cơ chế mất bằng chứng.** Với các ca như 786 và 693, có thể khôi phục câu chứng cứ vào đúng vị trí, thay một đoạn không liên quan có độ dài tương đương, rồi chạy lại Jev. So sánh với bản nén nguyên trạng và đối chứng chèn câu trung tính cùng độ dài. Ablation này cho phép kiểm tra việc phục hồi câu bằng chứng có làm hồi phục xác suất gold hay không. Các run hiện có chỉ cho thấy phần văn bản đã đổi cùng với phần dự đoán đã đổi.
- **Kiểm chứng option conditioning ở ngân sách bằng nhau.** Code hiện tại dùng question cho LEAN và Sentinel. Có thể giữ nguyên checkpoint và cách chia đoạn, rồi so sánh question-only với question + options và một đối chứng options không liên quan cùng độ dài. So khớp input token API và đo paired accuracy, TVD cùng tỷ lệ giữ evidence phân biệt giữa các option.
- **Kết quả áp dụng cho cấu hình đã chạy.** Sentinel được xếp cao nhất về accuracy và fidelity trong tập run này. Pilot MMDM-long từng thấy LLMLingua-2 vượt LEAN trên Jev, còn LongReason cho thứ tự ngược lại. Dữ liệu, cấu hình và run khác nhau. LongReason ở đây có một split, một model, một provider ghi nhận, một lượt inference cho mỗi cấu hình và một baseline Original. Lặp Original và từng compressor, cùng cấu hình phục vụ khi có thể, sẽ giúp đo biến thiên tự nhiên của model và của Random. Các case study minh họa hiện tượng và chưa ước lượng tần suất mất từng loại bằng chứng.

## Nguồn và đối chiếu

- [Pilot MMDM-long](pilot_report.md) · [Nguồn và schema LongReason 8k](../data/long-reason/README.md) · [JSONL dùng để chấm và tra gold](../data/long-reason/long-reason-8k.jsonl)
- [Original predictions](../runs/long-reason/jev-1.14/original/predictions.jsonl) · [Original summary](../runs/long-reason/jev-1.14/original/summary.json)
- Predictions theo mức xóa 50% và 75% lần lượt cho [Random 50%](../runs/long-reason/jev-1.14/compressed=random/0.5x/predictions.jsonl), [Random 75%](../runs/long-reason/jev-1.14/compressed=random/0.75x/predictions.jsonl), [LLMLingua-2 50%](../runs/long-reason/jev-1.14/compressed=llmlingua2/0.5x/predictions.jsonl) và [LLMLingua-2 75%](../runs/long-reason/jev-1.14/compressed=llmlingua2/0.75x/predictions.jsonl).
- Các run theo câu hỏi gồm [LEAN 50%](../runs/long-reason/jev-1.14/compressed=lean/0.5x/predictions.jsonl), [LEAN 75%](../runs/long-reason/jev-1.14/compressed=lean/0.75x/predictions.jsonl), [Sentinel 50%](../runs/long-reason/jev-1.14/compressed=sentinel/0.5x/predictions.jsonl) và [Sentinel 75%](../runs/long-reason/jev-1.14/compressed=sentinel/0.75x/predictions.jsonl). ID trong các case study khớp trường `id` của JSONL.
- [Gateway và phạm vi nén](../decision_gateway/service/decision.py) · [Cách lưu prompt](../client/benchmark/runner.py) · [Cách chấm accuracy và ECE](../client/benchmark/mmdm/metrics.py)
