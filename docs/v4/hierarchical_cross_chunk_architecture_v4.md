# HiDCC — Hierarchical Decision-aware Context Compression

**Đề xuất kiến trúc — 30/12/2026**

## Executive summary

Các pilot cho thấy bốn điểm cần lưu ý khi nén state cho mô hình ra quyết định.

- **Cross-chunk dependency.** Synthetic Backward (50 counterfactual pairs) đạt Original 84%, LEAN 57%, LLMLingua-2 62%, Oracle 100%. Hai baseline không thay đổi việc giữ/bỏ hai target records khi remote selector thay đổi. Global ranking không tự cung cấp remote semantics cho local scores.
- **Full specification.** MMdM full có 1.224/5.448 full specifications vượt 512 tokens, nhưng chỉ 3 questions vượt 512 và 17 vượt 128. Options/criteria thường là phần dài. Vì thế encode specification riêng, lặp question ngắn vào state chunk, tránh lặp toàn bộ D và tránh bỏ options/criteria.
- **Decision-critical evidence.** BABILong Oracle Evidence đạt 94%, Oracle Facts 66%, Original 41%, LEAN 33%. Chọn đúng supporting evidence có thể giảm nhiễu, không chỉ giữ thật nhiều facts.
- **Task mix.** LEAN tốt hơn LLMLingua-2 trên LongReason, kém hơn trên MMdM-long aggregate nhưng khá ổn trong Tool-Mind pilot. Không quy toàn bộ suy giảm cho local chunking hoặc domain shift.

HiDCC mã hóa toàn bộ specification $D$ và state $S$ bằng hai nhánh dùng chung local encoder. Mỗi state chunk nhận thêm question prefix $q$. Nhánh specification tạo $k_D=16$ slot/chunk, bổ sung embedding vị trí thành $\widetilde Z^D$, rồi tính bộ query $\widehat Q_S$ một lần cho mỗi request. State dùng $k_S=16$ slot/chunk.

**Cross-Chunk Refinement Block** được xếp nối tiếp $N=2$ lần. Mỗi block gồm conditioned state pooling, joint global Transformer, token-level fusion và FFN. Fusion và FFN đều theo pre-norm: chuẩn hóa đầu vào, biến đổi, rồi cộng residual. Trọng số của các block độc lập với nhau.

**Token state nhận thông tin qua ba đường.**

- **Slot** truyền ngữ cảnh đã tóm tắt giữa các chunk. Một vài vector mỗi chunk dễ làm mất ID và giá trị chính xác.
- **Verbatim anchor** bù lại điểm này. Mỗi block chọn các câu nguyên vẹn quan trọng nhất của state, tối đa 64 token mỗi chunk, rồi cho token ở mọi chunk đọc trực tiếp. Anchor chỉ là bộ nhớ trung gian, không ép câu đó phải được giữ khi nén.
- **Đọc specification theo câu** đưa tiêu chí tới từng token. Trong mỗi block, mỗi câu state đọc bộ nhớ specification rút gọn. Kết quả vừa dùng để chấm điểm anchor, vừa được cộng vào mọi token của câu.

**Specification cũng được truyền bằng slot và anchor.** Bộ nhớ rút gọn gồm các slot $\widetilde Z^D$ và các câu luật nguyên văn được chọn theo question, tối đa 512 token cho cả request. Bộ nhớ này được tính một lần, không phụ thuộc state. Token state không attention trực tiếp lên toàn bộ specification; chỉ encoder và specification pooling đọc hết các token đó, trong phạm vi từng chunk.

Vì tiêu chí đã nằm trong biểu diễn token, bộ nhớ fusion chỉ cần global slots và anchor, không chứa token specification. Chi phí đọc specification tăng theo **số câu** của state và **số slot** của specification, thay vì tích số token của hai bên.

**Huấn luyện dùng ba loss:** KEEP/DROP cross-entropy, counterfactual hinge trên các cặp phản thực tế, và loss phụ cho bộ chọn anchor của state. Bộ chọn anchor của specification học qua gradient từ các loss này.

Mô hình có khoảng 236 triệu tham số, trong đó local encoder chiếm 177 triệu. Ở state 65.536 token, số cặp attention ước tính ít hơn dense attention 12 layer khoảng 30 lần (§6). Các số liệu ở §2 thuộc baseline và oracle, dùng để nêu vấn đề.

---

## 1. Problem formulation

### 1.1. Input và output

Một decision request gồm specification và state.

$$
D=(Q,O,R),\qquad S=(s_1,\ldots,s_L).
$$

| Ký hiệu | Ý nghĩa |
|---|---|
| $Q$ | Question hoặc decision instruction |
| $O$ | Các options/candidates, tên hoặc ID và mô tả cần thiết |
| $R$ | Criteria, tool parameters, constraints hoặc rubric |
| $S$ | State content (dữ liệu được phép nén) |
| $L$ | Số original state content tokens theo tokenizer của compressor |

Mô hình dự đoán xác suất KEEP $p_j$ cho từng token state gốc. Bộ chọn chuyển các điểm này thành mask nhị phân $m$ theo ngân sách.

$$
p_j=f_\theta(D,S)_j,\quad m_j\in\{0,1\},\quad S'=(s_j:m_j=1,\ j\text{ theo thứ tự gốc}).
$$

Input cho downstream decision model là $[D;S']$. Tên, ID, option order, criteria, instruction và schema của $D$ được truyền nguyên vẹn qua adapter. Việc serialize $D$ thành context của compressor không làm thay đổi request downstream. Các token trong $D$ không nằm trong loss hay compression budget của state.

Với deletion ratio $\rho\in[0,1]$, ngân sách giữ state tokens được xác định theo độ dài gốc.

$$
B_S=L-\lfloor \rho L\rfloor.
$$

Nếu có các span bắt buộc bảo toàn cấu trúc, giữ chúng trước rồi trừ chi phí khỏi $B_S$. Khi tổng chi phí bắt buộc vượt budget, báo rõ budget infeasible hoặc áp dụng quy tắc nới budget đã khai báo. Không coi input-token saving toàn API là tỷ lệ state compression. Specification cố định có thể chiếm phần lớn input.

### 1.2. Research questions

- **RQ1.** Global cross-chunk interaction trước token scoring có cải thiện joint evidence retention trên long state và remote specification không?
- **RQ2.** Question-conditioned local encoding kết hợp full specification stream có cải thiện lựa chọn evidence so với instruction-only local compression không? Hiệu quả thay đổi thế nào theo độ dài và vị trí của specification?
- **RQ3.** HiDCC đạt trade-off evidence quality, decision accuracy, compression ratio, latency và peak memory ra sao so với baseline?
- **RQ4.** Memory slots, verbatim anchors và local-to-global fusion bảo toàn thông tin định danh, quan hệ, cấu trúc và evidence phân tán đến mức nào?
- **RQ5.** Ở cùng ngân sách nén, việc pooling lại trên token đã nhận global context giúp giữ đủ chuỗi bằng chứng đến đâu? Khi cố định số block và chiều ẩn, trọng số độc lập ảnh hưởng thế nào đến chất lượng, số tham số và chi phí huấn luyện?
- **RQ6.** Cho token đọc trực tiếp câu nguyên văn từ chunk khác (anchor) có giúp mô hình học phụ thuộc liên chunk tốt hơn so với chỉ đọc slot nén không, và cần loss nào để đạt được điều đó?
- **RQ7.** Đọc specification qua slot và anchor, ở mức câu, có giữ được chất lượng so với đọc toàn bộ token specification không? Kết quả có ổn định khi điều khoản quyết định đổi vị trí, và chi phí giảm bao nhiêu khi specification dài?

---

## 2. Preliminary experiments và empirical motivation

### 2.1. Tóm tắt pilot

Bảng dưới tổng hợp các pilot trên baseline và oracle. Cấu hình nominal thường là loại bỏ 50% state. Actual retention, downstream checkpoint, task semantics và quy mô mẫu không đồng nhất giữa các benchmark. So sánh trong từng dòng, tránh suy kết luận từ việc cộng accuracy qua các tập.

| Benchmark | Cohort / metric | Original (%) | LEAN (%) | LLMLingua-2 (%) | Oracle (%) |
|---|---|---:|---:|---:|---:|
| LongReason 8K | 794 categorical hard, Jev | 75,19 | 71,28 | 67,51 | — |
| MMdM-Long | 196 categorical hard, Jev | 62,24 | 55,61 | 60,20 | — |
| MMdM full | 4.046 categorical hard, request hợp lệ, Jev | 67,82 | 49,04 | 51,51 | — |
| Tool-Mind | 270 choice | 80,74 | 77,78 | — | — |
| ContractNLI | 100 | 78 | 61 | 78 | — |
| OpenRubric-v2 | 100 | 97 | 75 | 89 | — |
| DC-Bench | 100 arms / 50 pairs | 58 | 36 | 39 | — |
| Synthetic Backward | 100 / 50 pairs, Clef Flash | 84 | 57 | 62 | 100 |
| MiniMuSiQue | 128, Clef Flash | 93,75 | 85,16 | — | — |
| BABILong 4K QA1–3 | 100, Clef Flash | 41 | 33 | — | 94 |

Full MMdM summary.json báo accuracy 66,73% / 48,25% / 50,68% (Original / LEAN / LLMLingua-2, 4.112 accuracy samples). Dòng categorical-hard dùng cohort 4.046 hợp lệ đã lọc, nên mẫu số khác. Full MMdM gồm 5.448 requests mỗi run, trong đó 94 requests có số options vượt giới hạn adapter/gateway và bị lỗi HTTP 422 ở cả ba thiết lập. Metric single-choice trong bảng không gộp set-hard hay Brier score của soft-label tasks. Các pilot chỉ cung cấp motivation. Chưa có controlled rerun cùng actual state budget trên tất cả baseline. Summary MMdM full, DC-Bench, ContractNLI, OpenRubric đã đối chiếu với logs local có sẵn. Synthetic Backward, MiniMuSiQue, BABILong và oracle lấy từ các pilot đã cung cấp trước đó, không phải rerun mới.

Dữ liệu full MMdM và code audit dùng snapshot [81feda495cf3f9a0b255d73751bd6d4a545c645e](https://github.com/thanhvinh0702/KLTN/tree/81feda495cf3f9a0b255d73751bd6d4a545c645e). Kết quả có thể đối chiếu tại [runs/MMdM/Jev-1.14](https://github.com/thanhvinh0702/KLTN/tree/main/runs/mmdm/jev-1.14); các pilot Oracle/Synthetic/MiniMuSiQue/BABILong phần còn lại từ logs đã cung cấp trong quá trình nghiên cứu.

### 2.2. Bằng chứng về cross-chunk dependency

Synthetic Backward gồm 50 cặp phản thực tế. Question, options và các bản ghi đầu giống nhau trong cùng cặp; chỉ mã được chỉ định ở state chunk cuối thay đổi và đáp án đảo ngược.

| Metric | Original | LEAN | LLMLingua-2 | Oracle |
|---|---:|---:|---:|---:|
| Accuracy (%) | 84 | 57 | 62 | 100 |
| Pair Accuracy (%) | 68 | 14 | 28 | 100 |
| Same-decision pairs (%) | 32 | 86 | 68 | 0 |
| Target evidence retention (%) | — | 50 | 100* | 100 |
| Opposite-target retention (%) | — | 50 | 100* | 0 |
| Selection Gap (pp) | — | 0 | 0* | 100 |

*LLMLingua-2 đo theo cặp số định danh–giá trị còn xuất hiện liên tiếp, không bảo đảm giữ nguyên câu hoặc quan hệ ngữ nghĩa. LEAN đo theo bản ghi nguyên văn. So sánh selection gap cùng định nghĩa retention khi rerun.*

LEAN giữ tập bản ghi giống nhau ở 42/50 cặp; Jaccard similarity trung bình 99,63%. Không cặp nào thay đổi việc giữ/bỏ hai target records khi selector đổi. Global budget selection có thể thay đổi ngưỡng keep; hiện tượng trên là quan sát từ output thực tế, không phải định lý về mọi local compressor.

Case ID 2/60: account 4705 có 264 dollars, account 1504 có 917 dollars, threshold 390. LEAN giữ account 4705 và bỏ account 1504 ở cả hai. Selector vẫn được giữ trong cả hai. Original đúng cả hai sample; LEAN dự đoán Decline ở cả hai. Đây là ví dụ về relevance phụ thuộc thông tin remote.

Desired behavior: khi cùng một chunk và cùng $q$ nhận được remote information khác nhau, global contextualization có thể thay đổi importance scores của token trong chunk đó.

### 2.3. Tiềm năng của evidence-aware compression

| BABILong, 100 samples | Accuracy (%) | Mean API input tokens | Input token saving (%) |
|---|---:|---:|---:|
| Original | 41 | 3.787,06 | — |
| LEAN | 33 | 1.976,23 | 47,82 |
| Oracle Facts | 66 | 367,44 | 90,30 |
| Oracle Evidence | 94 | 214,62 | 94,33 |

Oracle Facts giữ tất cả story facts bAbI và loại văn bản PG19. Oracle Evidence giữ đúng supporting facts được chú thích của bài toán (1, 2 hoặc 3 facts), theo thứ tự gốc. Hai oracle đều giữ question/options/labels. Chúng dùng gold evidence trong quá trình xây dựng state chỉ phục vụ đánh giá, nên không phải compressor deployment và không phải upper bound toán học cho mọi mô hình.

Accuracy của QA1/QA2/QA3 trong Oracle Evidence lần lượt 100%, 90,91%, 91,18%. Điều này cung cấp motivation về noise filtering và conditional relevance selection. Decision Flip Rate phải phân biệt đúng thành sai và sai thành đúng.

Synthetic Backward Oracle đạt 100% với 94,82% full API input token saving. Kết quả này khuyến khích đo evidence quality và accuracy, đồng thời giải thích vì sao việc bảo toàn mọi dự đoán Original không nhất thiết là mục tiêu cuối cùng.

### 2.4. Long specification trong MMdM — phân tích toàn bộ runs theo length strata

**Data audit (25/12/2026).** Đối chiếu 6 file predictions/summary của Original, LEAN 0.5x, LLMLingua-2 0.5x với GitHub tree [81feda495cf3f9a0b255d73751bd6d4a545c645e](https://github.com/thanhvinh0702/KLTN/tree/81feda495cf3f9a0b255d73751bd6d4a545c645e/runs/mmdm/jev-1.14); tất cả Git blob hashes trùng. Ghép dataset và predictions theo ID (5.448/5.448, state gốc trùng 100% ở cả ba runs). Cohort paired valid có 5.354 samples: 4.046 categorical-hard, 605 set-hard và 703 soft/ordinal. Cả ba runs cùng có 94 request errors, tất cả nằm trong D >8.192 (150 samples toàn bin). Vì thế báo riêng valid accuracy và status error; nhóm cực dài có selection bias. Không gộp soft-label metrics vào categorical accuracy.

**Định nghĩa length.** Full specification D là nối question, option names và criteria/descriptions theo định dạng của adapter bằng newline; không tính special tokens/JSON/API overhead. Đếm bằng LEAN tokenizer (đã tokenize lại và đối chiếu toàn bộ cached lengths). S là original state length theo cùng tokenizer. State retention tính bằng sum(tokenized compressed state)/sum(tokenized original state) trong cohort, không phải nominal deletion hoặc API retention. API retention lấy từ usage.input_tokens, gồm specification cố định và overhead.

| Ngưỡng | Full specification | Chỉ question |
|---|---:|---:|
| >128 | 2.751/5.448 | 17/5.448 |
| >512 | 1.224/5.448 | 3/5.448 |
| >1.024 | 740/5.448 | 0 |
| >2.048 | 415/5.448 | 0 |
| >4.096 | 278/5.448 | 0 |
| >8.192 | 150/5.448 | 0 |

Median D = 132, max = 50.448 tokens. D >512 chiếm 22,47%; phần dài chủ yếu do option descriptions, criteria, tool definitions, candidate plans/workflows. Implementation [LEAN wrapper](https://github.com/thanhvinh0702/KLTN/blob/81feda495cf3f9a0b255d73751bd6d4a545c645e/decision_gateway/service/compress/lean.py) chỉ lấy instructions (cap 128); [MMdM adapter](https://github.com/thanhvinh0702/KLTN/blob/81feda495cf3f9a0b255d73751bd6d4a545c645e/client/benchmark/mmdm/adapter.py) đặt option descriptions vào criteria. Missing O/R conditioning khác với truncation: O/R không được sử dụng ngay cả khi ngắn.

#### 2.4.1. Categorical-hard accuracy theo full specification length

Tất cả kết quả trên paired valid cohort; nominal state deletion = 50%.

| D tokens | Dataset n | Valid categorical n | Original acc (%) | LEAN acc (%) | LL2 acc (%) | LEAN Δ (pp) | LL2 Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ≤128 | 2.697 | 1.961 | 72,41 | 53,39 | 58,18 | −19,02 | −14,23 |
| 129–512 | 1.527 | 1.152 | 65,45 | 48,61 | 46,44 | −16,84 | −19,01 |
| 513–1.024 | 484 | 447 | 64,21 | 39,15 | 41,39 | −25,06 | −22,82 |
| 1.025–2.048 | 325 | 266 | 57,52 | 45,86 | 46,24 | −11,65 | −11,28 |
| 2.049–4.096 | 137 | 80 | 65,00 | 46,25 | 50,00 | −18,75 | −15,00 |
| 4.097–8.192 | 128 | 96 | 56,25 | 27,08 | 38,54 | −29,17 | −17,71 |
| >8.192 | 150 | 44 | 54,55 | 38,64 | 52,27 | −15,91 | −2,27 |
| **D ≤512** | 4.224 | **3.113** | **69,84** | **51,62** | **53,84** | **−18,21** | **−16,00** |
| **D >512** | 1.224 | **933** | **61,09** | **40,41** | **43,73** | **−20,69** | **−17,36** |

Original cũng thấp hơn ở nhóm D dài. Difference in paired accuracy loss (D>512 minus D≤512) với LEAN là +2,47 pp (95% bootstrap CI [−1,32; 6,31]), LL2 +1,37 pp ([−2,21; 4,96]). Bootstrap resample paired correctness deltas trong từng stratum, 20.000 repeats, seed 42; giả định độc lập theo ID, exploratory, không điều chỉnh clustering/multiple tests. Cả hai CI bao gồm 0. **Không có đủ bằng chứng về length effect đơn điệu hoặc causal effect từ D length.**

#### 2.4.2. Decision stability và actual budgets

| D tokens | LEAN / LL2 flip rate (%) | LEAN / LL2 TVD mean | LEAN / LL2 state retention (%) | LEAN / LL2 API retention (%) |
|---|---:|---:|---:|---:|
| ≤128 | 40,18 / 31,57 | 0,324 / 0,250 | 48,28 / 43,43 | 54,49 / 56,20 |
| 129–512 | 41,32 / 44,97 | 0,359 / 0,355 | 47,98 / 42,38 | 55,87 / 57,75 |
| 513–1.024 | 53,02 / 45,64 | 0,475 / 0,382 | 47,85 / 46,35 | 68,16 / 72,35 |
| 1.025–2.048 | 45,11 / 43,98 | 0,352 / 0,326 | 48,05 / 50,81 | 76,05 / 81,94 |
| 2.049–4.096 | 47,50 / 38,75 | 0,369 / 0,274 | 49,00 / 53,25 | 82,49 / 87,31 |
| 4.097–8.192 | 69,79 / 54,17 | 0,521 / 0,396 | 48,04 / 48,22 | 95,28 / 95,96 |
| >8.192 | 52,27 / 43,18 | 0,363 / 0,330 | 48,43 / 46,10 | 98,68 / 98,76 |
| D ≤512 | 40,60 / 36,52 | 0,337 / 0,289 | 48,15 / 42,96 | 55,13 / 56,91 |
| D >512 | 51,98 / 45,34 | 0,430 / 0,356 | 48,03 / 48,33 | 81,87 / 85,08 |

Flip rate là tỷ lệ selected option ID đổi so với Original. TVD là mean 0,5*sum(abs(p_original-p_compressed)) trên các option IDs. Flip không đồng nghĩa incorrect. Dài: trong số Original đúng, LEAN làm sai 41,93%, LL2 35,61%; D ngắn tương ứng 36,89% và 32,61%. Actual budgets không matched tuyệt đối. Đặc biệt D 4.097–8.192 state retention gần như bằng nhau nhưng LEAN giảm accuracy 29,17 pp và LL2 17,71 pp. Khi D chiếm phần lớn input, state deletion gần 50% chỉ giảm khoảng 1–5% total API tokens ở các bin rất dài; nén S không tự tiết kiệm chi phí của D.

#### 2.4.3. Tách long state khỏi long specification

Phân nhóm state theo proxy S+min(Q,128)+3 ≤512, bỏ qua separators giữa các câu; do đó đây là proxy window fit, không phải exact passage count của LEAN.

| D / State | n | Original | LEAN | LL2 | Δ LEAN / LL2 (pp) | State retention LEAN / LL2 (%) |
|---|---:|---:|---:|---:|---:|---:|
| D ngắn, S vừa window | 1.645 | 66,93 | 48,51 | 53,50 | −18,42 / −13,43 | 42,64 / 47,08 |
| D dài, S vừa window | 293 | 72,35 | 63,48 | 70,31 | −8,87 / −2,05 | 42,67 / 49,86 |
| D ngắn, S dài | 1.468 | 73,09 | 55,11 | 54,22 | −17,98 / −18,87 | 48,32 / 42,83 |
| D dài, S dài | 640 | 55,94 | 29,84 | 31,56 | −26,09 / −24,37 | 48,20 / 48,28 |

Nhóm D dài + S dài có giảm accuracy lớn nhất, flip 61,56%/58,13%, TVD 0,495/0,450. Nhóm D dài nhưng S vừa window không có suy giảm nghiêm trọng hơn D ngắn. Đây là association, không isolated causal interaction vì task mix khác nhau, Original accuracy khác nhau, state lengths/budgets cũng khác nhau. LEAN xóa sạch state không rỗng ở 368/3.113 mẫu D ngắn và 28/933 D dài. Empty state chủ yếu tập trung ở state ngắn do sentence budgeting; không quy lỗi này cho long specification.

#### 2.4.4. Within-category controls

| Category | D | n | Original | LEAN | LL2 | Δ LEAN / LL2 (pp) |
|---|---|---:|---:|---:|---:|---:|
| Agent state tracking | ≤512 | 288 | 57,29 | 28,47 | 26,39 | −28,82 / −30,90 |
| Agent state tracking | >512 | 247 | 43,32 | 16,19 | 13,36 | −27,13 / −29,96 |
| Tool skill selection | ≤512 | 40 | 95,00 | 75,00 | 75,00 | −20,00 / −20,00 |
| Tool skill selection | >512 | 224 | 91,96 | 74,55 | 86,16 | −17,41 / −5,80 |
| Workflow decision | ≤512 | 22 | 59,09 | 59,09 | 31,82 | 0 / −27,27 |
| Workflow decision | >512 | 139 | 53,24 | 26,62 | 17,27 | −26,62 / −35,97 |
| Answer preference | ≤512 | 78 | 82,05 | 52,56 | 65,38 | −29,49 / −16,67 |
| Answer preference | >512 | 155 | 60,65 | 64,52 | 61,29 | +3,87 / +0,65 |

Workflow decision đáng chú ý, nhưng nhóm ngắn nhỏ. Agent tracking giảm tương đương ở cả hai nhóm; answer preference còn đảo chiều. Intent routing D>512 Original 65,71% → LEAN 14,29% → LL2 62,86% (n=35), nhưng 27/35 state bị LEAN xóa sạch; không phải evidence thuần về long D.

**Tool Skill Selection exact one-passage:** chạy lại phép split theo regex và token cost của LEAN wrapper (tính separators, question cap), chọn valid hard samples. 141 samples D>512 gồm 99 categorical, 42 set-hard, khớp report trước. Gộp hard exact correctness chỉ trong cohort này:

| D tokens | n | Original (%) | LEAN (%) | LL2 (%) |
|---|---:|---:|---:|---:|
| ≤512 | 26 | 96,15 | 76,92 | 80,77 |
| 513–1.024 | 46 | 89,13 | 78,26 | 78,26 |
| 1.025–2.048 | 35 | 85,71 | 82,86 | 80,00 |
| 2.049–4.096 | 11 | 81,82 | 63,64 | 72,73 |
| 4.097–8.192 | 22 | 95,45 | 59,09 | 100,00 |
| >8.192 | 27 | 88,89 | 66,67 | 88,89 |
| >512 gộp | 141 | 88,65 | 73,05 | 83,69 |
| >4.096 gộp | 49 | 91,84 | 63,27 | 93,88 |

Trong D>4.096, state vừa một passage, LEAN giảm 28,57 pp, LL2 tăng 2,04 pp. Đây là cohort diagnostic đáng chú ý về question-only conditioning; LEAN không xóa sạch state ở nhóm D>512, song actual budgets, candidate types và scoring granularity vẫn khác nhau. D≤512 có 9/26 state rỗng (8/25 categorical); không dùng toàn bộ short-D cohort làm causal control nếu không kiểm soát empty state.

#### 2.4.5. Set-hard và soft scores

| D tokens | Set-hard n | Original exact | LEAN exact | LL2 exact |
|---|---:|---:|---:|---:|
| ≤128 | 36 | 8,33 | 27,78 | 5,56 |
| 129–512 | 372 | 13,98 | 6,18 | 8,87 |
| 513–1.024 | 37 | 54,05 | 35,14 | 43,24 |
| 1.025–2.048 | 59 | 67,80 | 52,54 | 55,93 |
| 2.049–4.096 | 57 | 15,79 | 8,77 | 14,04 |
| 4.097–8.192 | 32 | 31,25 | 18,75 | 40,62 |
| >8.192 | 12 | 58,33 | 25,00 | 58,33 |

700/703 soft-label/ordinal samples có D≤128, mean Brier Original 0,1005, LEAN 0,4948, LL2 0,2202. Ba mẫu còn lại D129–512; không có soft cohort D>512, không thể kết luận long-D effect với Brier.

#### 2.4.6. Kết luận và implications cho kiến trúc

- **Empirical fact mạnh nhất:** 22,47% D >512 nhưng question gần như luôn ngắn. Việc đưa toàn bộ D vào mỗi 512-token window không khả thi ở các samples này, còn lặp question ngắn khả thi với phần lớn dataset. HiDCC có cơ sở thiết kế để encode full D riêng và concat q tại state.
- **Performance evidence có điều kiện:** D dài hơn đi kèm flip/TVD cao hơn, nhưng accuracy loss không tăng đơn điệu. Difference-in-loss CI bao gồm 0. D dài + S dài là failure region rõ nhất; Tool Skill Selection one-passage D>4.096 tạo diagnostic cho vấn đề conditioning mà không cần cross-state chunking.
- **Không claim causal superiority:** LEAN wrapper không đọc options/criteria ở mọi length; task category, state length, sentence granularity, empty-state behavior, actual budgets và gateway failures là confounds. Long D không tự động gây failure.
- **Controlled test cần bổ sung:** cùng backbone/training data, exact state budget và fixed state chunking; giữ D downstream không đổi. So sánh compressor question-only, full-spec stream, no question concat, no conditioned pooling và no inter-state global. Tạo pairs giữ S và Q, thay option/criterion quyết định evidence; đo KEEP-score shift và all-critical-span recall. Để kiểm tra length effect riêng, thêm irrelevant option descriptions/criteria đã xác minh không làm đổi gold/evidence; kiểm tra trên cùng task category.
- **Efficiency:** nếu D rất dài, chỉ nén S có thể tiết kiệm rất ít downstream tokens. Đo latency cả compressor lẫn downstream; không kỳ vọng HiDCC giải quyết trực tiếp overhead của D.


### 2.5. OpenRubric-v2 và long question

Pilot OpenRubric-v2 đưa toàn bộ rubric vào question, trong khi options chỉ là hai response labels. 98/100 questions vượt 128 tokens, 37/100 vượt 512. LEAN và LLMLingua-2 giảm accuracy ở nominal deletion 50%; chưa cô lập nguyên nhân truncation. Trường hợp này cần cơ chế tiếp nhận toàn bộ instruction, gồm phần dài không thể lặp trong mỗi local window.

---


### 2.6. Diễn giải theo benchmark và confound

DC-Bench 58% → 36% / 39% trên 100 arms thuộc 50 pairs là benchmark decision-critical memory phù hợp cho diagnostic. Không phải mọi case đều chắc chắn có evidence vượt local window; phân tầng theo evidence positions. MiniMuSiQue 93,75% → 85,16% hỗ trợ đánh giá multi-hop natural evidence. Tool-Mind 80,74% → 77,78% trên 270 choice cho thấy decision domain tự nó không đủ giải thích suy giảm. ContractNLI 78% → 61% / 78% thích hợp kiểm tra phủ định, exceptions và span retention. OpenRubric-v2 (nominal deletion 75%) LEAN 66%, LLMLingua-2 59%; đây là long question khác với long O/R của Tool Skill Selection.

### 2.7. Accuracy và actual compression budget

| Xóa mục tiêu | Method      | LongReason Acc (%) | Input còn lại (%) | MMDM-long Acc (%) | Input còn lại (%) |
| :----------: | :---------- | -----------------: | ----------------: | -----------------: | ----------------: |
|      0%      | Original    |              75,19 |            100,00 |              62,24 |            100,00 |
|      50%     | Random      |              61,46 |             53,70 |              51,02 |             51,06 |
|              | LLMLingua-2 |              67,51 |             52,25 |          **60,20** |             50,83 |
|              | LEAN        |              71,28 |             50,81 |              55,61 |             48,84 |
|              | Sentinel    |              74,31 |             51,06 |              55,10 |             46,90 |
|              | Provence    |          **76,07** |             12,49 |              44,39 |             14,80 |
|      75%     | Random      |              51,76 |             30,46 |              42,35 |             26,83 |
|              | LLMLingua-2 |              59,19 |             30,11 |          **51,53** |             26,96 |
|              | LEAN        |              65,62 |             28,84 |              47,96 |             25,74 |
|              | Sentinel    |              73,68 |             29,21 |              48,47 |             25,18 |
|              | Provence    |          **76,45** |             12,48 |              44,39 |             14,80 |

**Lưu ý:** Provence sử dụng threshold-based pruning, dẫn đến tỷ lệ nén thực tế gần như không thay đổi giữa hai mức nén mục tiêu.

Retention = tổng input tokens API của run compressed / tổng input tokens API của Original cùng cohort. Đây không phải exact state-token matching; cần đo riêng state retention và full API retention trong experiments mới.

| Benchmark | Xóa | Δ LEAN − LL2 (pp) | 95% paired bootstrap CI (pp) | Exact McNemar p |
|:---|:---:|---:|:---:|---:|
| LongReason | 50% | +3,78 | [0,76; 6,80] | 0,01684 |
| LongReason | 75% | +6,42 | [2,77; 10,20] | 0,00082 |
| MMDM-long | 50% | −4,59 | [−11,22; 2,04] | 0,23269 |
| MMDM-long | 75% | −3,57 | [−10,71; 3,57] | 0,41875 |

Paired accuracy theo ID, 10.000 resamples, seed 42, exact McNemar từ discordant pairs; p-values exploratory, chưa multiple-comparison correction. MMDM-long toàn cohort chưa cho thấy chênh lệch có ý nghĩa thống kê. Không coi kết quả đảo chiều là chứng minh quan hệ nhân quả do chunking.

### 2.8. Hai confounds quan trọng
**Task mix:** ảnh hưởng trên MMDM-long không đồng nhất.

| MMDM single-choice category | n | LL2 −50% | LEAN −50% | Δ (pp) | LL2 −75% | LEAN −75% | Δ (pp) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Reading comprehension | 155 | 55,48 | 58,06 | +2,58 | 45,81 | 49,03 | +3,23 |
| Agent state tracking | 14 | 71,43 | 14,29 | −57,14 | 57,14 | 28,57 | −28,57 |
| Tool skill selection | 20 | 85,00 | 60,00 | −25,00 | 85,00 | 50,00 | −35,00 |
| Code/database | 5 | 60,00 | 60,00 | 0,00 | 60,00 | 40,00 | −20,00 |
| Intent routing / evidence validation | 2 | 100,00 | 100,00 | 0,00 | 100,00 | 100,00 | 0,00 |

Tại xóa 50%, reading comprehension đóng góp +4 câu đúng cho LEAN, agent tracking −8, tool selection −5. Đảo chiều aggregate chủ yếu đến từ hai nhóm structured tasks; sample sizes nhỏ. Domain shift, input structure, candidate conditioning và evidence dispersion là các hypotheses cạnh tranh.

---

## 3. Research gap và phạm vi đóng góp

### 3.1. Local contextualization trước relevance scoring

Với $C_i$ là chunk và $q$ là điều kiện cố định, baseline độc lập tính:

$$
r_{ij}=g_\theta(\operatorname{Encoder}([q;C_i]),j).
$$

Nếu chỉ thay đổi một chunk khác $C_l$, $r_{ij}$ trước global ranking không đổi khi local input giống nhau và inference deterministic. Global selection có thể thay đổi global threshold dựa trên score của chunk khác, nhưng không truyền semantic information trở lại local representation.

HiDCC cho phép thông tin ở xa ảnh hưởng đến cả điểm KEEP và cách một chunk tạo slot cho block kế tiếp. Khi giữ cố định $q,D,S_i$ và thay một selector ở $S_l$ với $l\ne i$, pooling lần đầu tại $S_i$ cho cùng kết quả ở chế độ đánh giá. Sau global attention và fusion, biểu diễn token tại $S_i$ có thể thay đổi. Pooling ở block thứ hai vì thế có thể chọn một quan hệ khác để truyền đi.

**Giới hạn của kênh slot.** Với cấu trúc chỉ dùng slot, selector ở $S_l$ phải đi qua $k_S$ vector nén trước khi tới $S_i$. Các bài toán như “đơn cần xét là A17” đòi hỏi so khớp chính xác một ID, nên một slot gần đúng không đủ. HiDCC dùng kênh slot để truyền ngữ cảnh tổng quát và kênh nguyên văn để truyền chi tiết chính xác.

**Tiêu chí cũng cần tới được token.** Khi câu hỏi và state giữ nguyên mà chỉ criteria đổi, vector local của state không đổi. Nếu kết quả đọc specification chỉ dùng để chọn anchor, nó dừng ở điểm của câu, còn token không biết tiêu chí nào đang áp dụng. HiDCC vì thế cộng kết quả đọc đó vào chính các token của câu.

Tăng số layer global cho phép xử lý sâu hơn trên các slot đã tạo. Tăng số block còn cho phép đọc lại từng token sau fusion. Để tách hai hiệu ứng, §8 so sánh các cấu hình có cùng tổng số layer global và đo riêng chi phí pooling cùng fusion.

### 3.2. Full decision-specification conditioning

Mục tiêu là sử dụng toàn bộ nội dung định nghĩa decision. Độ dài của question, options, criteria và state được phân biệt khi đánh giá. Với MMdM, question thường ngắn; options/criteria chiếm phần lớn specification dài. HiDCC encode full D bằng nhánh riêng thay vì lặp toàn bộ D trước từng state chunk. Chỉ lặp question prefix q.

Đối với long question, toàn bộ Q vẫn ở nhánh specification; suffix vượt prefix budget vẫn tới được state qua specification slots và, nếu được chọn, qua specification anchors. Việc encode đủ token không đồng nghĩa với việc có thể suy luận hoàn hảo: điều khoản không được chọn chỉ còn trong slot, và mỗi câu state chỉ giữ một vector kết quả. Cần đo conditioned evidence retention tương ứng.

### 3.3. Efficiency

HiDCC chạy local encoder một lần cho mỗi chunk. Anchor tái sử dụng vector token đã có, không encode lại câu được chọn. Mỗi câu state đọc specification một lần trong mỗi block, qua bộ nhớ có tối đa $Pk_D+512$ hàng thay vì $U$ hàng. Với câu dài trung bình 16 token và specification 4.096 token, số cặp attention với specification giảm khoảng 100 lần so với cho từng token đọc toàn bộ specification. Tốc độ thực giảm ít hơn nhiều vì encoder vẫn đọc hết specification. Với $N$ block, mô hình thực hiện $N$ lần state pooling, đọc specification theo câu, chọn anchor, global attention và fusion. Số tham số của phần refinement tăng tuyến tính theo $N$. Với System One, cần đánh giá cả độ chính xác sau nén, số token tiết kiệm trên toàn request và độ trễ đầu cuối.

### 3.4. Liên hệ trực tiếp giữa pilot và kiến trúc

| Quan sát | Cơ chế | Controlled test |
|---|---|---|
| Question thường ngắn | Concat q trước local encoding S | Bỏ prefix, giữ full D và same state boundaries |
| Options/criteria dài, bị wrapper bỏ qua | Full D stream + conditioned pooling + slot và anchor của specification | Full D vs question-only compressor input |
| Cùng question và state nhưng criteria khác | Cộng kết quả đọc specification của câu vào token | Cặp đổi tiêu chí, có và không có phép cộng |
| Specification dài có nhiều điều khoản không áp dụng | Chọn câu luật nguyên văn theo question | Đổi vị trí điều khoản quyết định, đo tỷ lệ được chọn và margin |
| Remote selector thay đổi target | Joint global bidirectional Transformer | Paired score shift và masked global |
| Quyết định phụ thuộc ID, giá trị chính xác mà slot nén dễ làm mất | Verbatim anchors trong bộ nhớ fusion | Cùng dữ liệu và loss, có và không có anchor |
| Span đổi nhãn theo selector chỉ chiếm phần nhỏ token, cross-entropy ít phạt khi bỏ qua | Counterfactual hinge loss | CE so với CE + CF, đo đúng hướng và margin |
| Oracle Evidence tốt hơn Oracle Facts | Supervised decision-critical evidence selection | Joint evidence recall, oracle controls |
| System One cần low overhead | Shared encoder, $k_D,k_S$ slots/chunk ngân sách 64 anchor token/chunk cho state và 512 anchor token cho specification | Matched budget, same hardware E2E latency |
| Chuỗi bằng chứng đi qua nhiều chunk | Pooling lại trên state tokens đã qua fusion | Đổi selector ở xa, đo đảo hạng evidence và all-hop retention |

Question prefix tác động từ local encoding. Specification conditioning hướng dẫn mỗi lần state pooling. Bước đọc theo câu lấy tiêu chí từ slot và anchor của specification rồi đưa vào từng token. Global attention truyền thông tin giữa các slot, anchor truyền nguyên văn các câu quan trọng, còn fusion cập nhật từng token. Đánh giá riêng các đường truyền này giúp xác định vị trí mô hình làm mất bằng chứng.

### 3.5. Related work và giới hạn novelty

| Công trình | Liên hệ |
|---|---|
| [LLMLingua-2](https://aclanthology.org/2024.findings-acl.57/) | Extractive token classification và supervised compression |
| [LEAN](https://arxiv.org/abs/2612.03679) | Question-conditioned local evidence scoring |
| [Provence](https://arxiv.org/abs/2501.16214) | Context pruning theo relevance |
| [R2C](https://aclanthology.org/2024.findings-emnlp.864/) | Multi-document reading cho prompt compression; liên hệ với evidence selection |
| [HAT](https://arxiv.org/abs/2210.05529) | Hierarchical segment và cross-segment encoders |
| [ETC](https://arxiv.org/abs/2004.08483) | Global-local attention |
| [LongT5](https://arxiv.org/abs/2112.07916) | Block-derived global tokens |
| [ModernBERT](https://arxiv.org/abs/2412.13663) | Efficient bidirectional encoder, đối chứng context window dài |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | Exact attention với tối ưu memory/IO |

Các công trình trên cung cấp cơ sở để thiết kế đối chứng. Giả thuyết cần kiểm chứng của HiDCC là việc tổng hợp lại state theo specification sau mỗi lần trao đổi liên chunk kèm theo các câu nguyên văn được chọn theo specification và tiêu chí được đọc ở mức câu từ một bộ nhớ specification rút gọn, giúp giữ đúng chuỗi bằng chứng khi ngân sách nén hạn chế.

---

## 4. HiDCC architecture

HiDCC là extractive context compressor cho các mô hình ra quyết định như TypeSafe Jev. Hai nhánh dùng chung local encoder. Nhánh trái tạo điều kiện từ specification, nhánh phải cập nhật biểu diễn của từng token state qua $N$ block. Bộ phân loại chỉ chạy sau block cuối.

![HiDCC — Hierarchical Decision-aware Context Compression](HiDCC_diagram.png)

*Hình 1. Đọc từ dưới lên. Màu tím là bước đọc specification theo câu và kênh verbatim anchor. $N\times$ biểu thị $N$ Cross-Chunk Refinement Block có cùng cấu trúc và trọng số độc lập, trừ các module màu tím dùng chung cho các block. Nhánh trái đưa $\widetilde Z^D$ và $\widehat Q_S$ vào mọi block; cạnh Specification Pooling, đường tím đi từ $H^D$ qua Spec Anchor Selection để tạo specification anchors $A^D$, ghép với $\widetilde Z^D$ thành $R^D$, rồi cấp K,V cho Sentence–Spec Attention. Kết quả $c_k$ rẽ thành hai: đi lên để chấm điểm và chọn anchor, và đi sang phải qua Linear để cộng vào mọi token của câu $k$, tạo $\widetilde H^{(b-1)}$. Kênh slot và kênh anchor gặp nhau ở Fusion memory $R^{(b)}$, là nguồn K,V cho mọi token state. Đường bên phải mang $\widetilde H^{(b-1)}$ tới fusion query và residual thứ nhất. Biểu đồ phía trên minh họa xác suất KEEP trước khi áp ngân sách.*

### 4.1. Input, chunking và question conditioning

Cho $D=(Q,O,R)$ dài $U$ tokens, state $S$ dài $L$ tokens. Serialize D nguyên vẹn theo question, option IDs/names, descriptions và criteria. Giữ canonical associations giữa options và criteria, không thêm gold answer. Full Q nằm trong D dù Q dài.

Chọn $q=Q_{1:\min(|Q|,b_q)}$, $b_q=128$ (MVP). Q ngắn được lặp đầy đủ, Q dài chỉ lặp prefix. Phần suffix vẫn được encode ở nhánh specification, không bị xóa hoặc chuyển sang compressed state. Giữ D nguyên văn khi gửi Jev.

Gọi local input window $W=512$ gồm specials, $s_D=2$, $s_S=3$ cho BERT single/pair format (xác minh tokenizer thực). Số token nội dung tối đa và số chunk được tính như sau.

$$
c_D=W-s_D,\quad c_S=W-|q|-s_S>0,\quad
P=\lceil U/c_D\rceil,\quad M=\lceil L/c_S\rceil.
$$

$$
D=[D_1;\dots;D_P],\quad S=[S_1;\dots;S_M].
$$

Công thức làm tròn lên áp dụng khi chia liên tiếp, không chồng lấn và lấp đầy mọi cửa sổ trừ cửa sổ cuối. Chia theo ranh giới trường có thể tăng số chunk. Lưu token ID, chỉ số và offset của mỗi token state gốc. Tiền tố lặp, padding và special tokens không tham gia state pooling hay KEEP/DROP. Nếu state rỗng hoặc ngân sách cho phép giữ toàn bộ, trả nguyên request. Nếu cần nén nhưng specification rỗng, báo lỗi đầu vào. Khi vượt giới hạn tài nguyên, báo rõ phần vượt giới hạn.

### 4.2. Shared pretrained local encoder

$$
T_p^D=[\mathrm{CLS};D_p;\mathrm{SEP}],\qquad
H_p^D=\mathrm{Encoder}_{\theta_{\mathrm{enc}}}(T_p^D)[\mathrm{content\ positions}]\in\mathbb R^{u_p\times d}.
$$

$$
T_i^S=[\mathrm{CLS};q;\mathrm{SEP};S_i;\mathrm{SEP}],
\qquad
H_i^{(0)}=\mathrm{Encoder}_{\theta_{\mathrm{enc}}}(T_i^S)[\mathrm{state\ positions}]\in\mathbb R^{l_i\times d}.
$$

$\sum_p u_p=U$, $\sum_i l_i=L$ (content tokens). Toàn bộ $[q; S_i]$ tham gia bidirectional self-attention. Chỉ lấy hidden states của original state tokens sau encoder; không lấy repeated question representations khi pooling hay fusion. Q ảnh hưởng local state representation từ các lớp đầu. Hai nhánh share encoder weights; có thể dùng LLMLingua-2 mBERT d=768 hoặc compatible lightweight encoder. Cho phép batching các chunks với attention masks; không cross-document attention. Khi ablate q, giữ cùng state boundaries để cô lập conditioning.

Ký hiệu $H^{(0)}=(H_1^{(0)},\ldots,H_M^{(0)})$ là tập các biểu diễn token state ngay sau encoder. Mỗi chunk chỉ qua encoder một lần. Phân biệt $q$ là chuỗi token, $Q_D,Q_S$ là các ma trận truy vấn học được, còn query trong fusion được chiếu từ từng token state của block hiện tại.

### 4.3. Specification-conditioned state pooling

Giả sử một chunk chứa cả số lần thắng và điểm tích lũy của từng người chơi. Cùng một state cần giữ các trường khác nhau tùy tiêu chí xếp hạng. HiDCC dùng nội dung $D$ để điều chỉnh truy vấn trước khi tổng hợp mỗi state chunk thành $k_S$ slot. Đặt $k_D=16$ và $k_S=16$ cho specification và state. Đây là hai hyperparameter độc lập.

Hai ma trận truy vấn $Q_D\in\mathbb R^{k_D\times d}$ và $Q_S\in\mathbb R^{k_S\times d}$ được học riêng. Trong các công thức sau, $\mathrm{MHA}(Q,K,V)$ bao gồm các phép chiếu query, key, value và đầu ra. Specification pooling, query conditioning và từng module state pooling có các bộ phép chiếu riêng.

#### 4.3.1. Tạo các slot của specification

Mỗi chunk $D_p$ dùng cùng bộ query $Q_D$ để đọc các token hợp lệ của nó.

$$
Z_p^D=\mathrm{MHA}_{D}(Q_D,H_p^D,H_p^D)
\in\mathbb R^{k_D\times d},\qquad
Z^D=[Z_1^D;\ldots;Z_P^D]\in\mathbb R^{Pk_D\times d}.
$$

Tính $Z^D$ một lần cho mỗi request. Trước query conditioning, bổ sung embedding vị trí chunk specification và chỉ số slot vào từng vector. Với $p=1,\ldots,P$ và $a=1,\ldots,k_D$:

$$
\widetilde z_{p,a}^D=z_{p,a}^D+e_{\mathrm{chunk},p}^D+e_{\mathrm{slot},a}^D,
\qquad
\widetilde Z^D=[\widetilde Z_1^D;\ldots;\widetilde Z_P^D]\in\mathbb R^{Pk_D\times d}.
$$

Hai bảng embedding học được có kích thước $P_{\max}\times d$ và $k_D\times d$, với $P_{\max}$ là giới hạn số specification chunk được cấu hình. Dùng chỉ số chunk theo thứ tự nguồn và chỉ số slot theo thứ tự của bộ query học được; slot ID không hàm ý một vị trí token cụ thể. Che mọi vị trí đệm. Các embedding này được tính và cộng một lần, dùng chung cho query conditioning và mọi refinement block. Chúng cung cấp cấu trúc vị trí liên chunk tường minh, bổ sung cho position embeddings cục bộ trong encoder. Nếu các slot raw chỉ bị hoán vị, attention conditioning trên $Z^D$ không phân biệt được thứ tự đó; $\widetilde Z^D$ giúp mô hình học phụ thuộc thứ tự. Không cộng lại chunk/slot embeddings của specification tại global Transformer.

#### 4.3.2. Chọn specification anchors

Slot tóm tắt tốt nội dung chung nhưng dễ làm mờ một con số, một phủ định hoặc một ngoại lệ. HiDCC giữ thêm một số câu luật nguyên văn.

**Chia câu.** Cắt văn bản $D$ đã serialize thành các đoạn $\tau_1,\ldots,\tau_{n_D}$ theo cùng quy tắc với state (§4.5.1): dấu xuống dòng, cuối câu, ranh giới chunk, hoặc khi đạt 64 token.

**Chấm điểm.** Gọi $\mathcal Q$ là các token thuộc question trong $D$. Mỗi đoạn được chấm từ vector trung bình của nó và vector trung bình của question.

$$
v_r=\mathrm{LN}_{\mathrm{D}}\Big(\tfrac1{|\tau_r|}\sum_{j\in\tau_r}h_j^D\Big),\qquad
v_Q=\mathrm{LN}_{\mathrm{D}}\Big(\tfrac1{|\mathcal Q|}\sum_{j\in\mathcal Q}h_j^D\Big),\qquad
s_r^D=\mathrm{MLP}_{\mathrm{D}}\big([v_r;v_Q]\big)\in\mathbb R.
$$

$\mathrm{MLP}_{\mathrm{D}}$ gồm LayerNorm, Linear $2d\rightarrow d$, GELU và Linear $d\rightarrow1$. Bước này không dùng attention.

**Chọn.** Duyệt các đoạn theo điểm giảm dần, nhận đoạn nguyên vẹn nếu tổng số token không vượt $B_D=512$ cho cả request. Đoạn không vừa thì bỏ qua và xét đoạn tiếp theo. Khi $U\le B_D$, mọi đoạn đều được giữ. Gọi $\mathcal A^D$ là tập token được chọn. Với token $j\in\mathcal A^D$ thuộc đoạn $r$ trong chunk $p$:

$$
a_j^D=2\,\mathrm{sigmoid}(s_r^D)\,\mathrm{LayerNorm}_{\mathrm{ancD}}(h_j^D)+e_{\mathrm{chunk},p}^D.
$$

Embedding vị trí chunk là bảng đã dùng cho $\widetilde Z^D$. **Bộ nhớ specification** ghép slot và anchor:

$$
\boxed{R^D=\big[\,\widetilde Z^D;\ A^D\,\big]\in\mathbb R^{J_D\times d}},\qquad J_D=Pk_D+|\mathcal A^D|\le Pk_D+B_D.
$$

$R^D$ được tính một lần cho mỗi request và dùng lại ở mọi block. Nó chỉ phụ thuộc $D$, nên có thể lưu lại khi nhiều state dùng cùng một question và specification.

**Cách học.** Phép chọn là rời rạc. Bộ chọn này không có nhãn riêng, chỉ nhận gradient từ loss chính qua hệ số $2\,\mathrm{sigmoid}(s_r^D)$ của các đoạn **được chọn**. Đoạn bị bỏ không nhận gradient trực tiếp, nên một điều khoản bị bỏ sót khó tự quay lại. Vì vậy cần theo dõi tỷ lệ điều khoản quyết định được chọn trong lúc huấn luyện (§7.3).

**Khác với nhánh state.** Hai nhánh dùng chung cách biểu diễn gồm slot và anchor. Anchor của specification được chọn theo question, một lần, còn anchor của state được chọn lại ở mỗi block theo specification.

#### 4.3.3. Điều chỉnh query của state theo specification

$$
\begin{aligned}
\Delta Q_S &= \mathrm{MHA}_{\mathrm{cond}}(Q_S,\widetilde Z^D,\widetilde Z^D),\\
\widehat Q_S &= \mathrm{LayerNorm}_{\mathrm{cond}}(Q_S+\Delta Q_S)
\in\mathbb R^{k_S\times d}.
\end{aligned}
$$

$\widehat Q_S$ được tính một lần rồi cấp cho tất cả $M$ state chunk ở cả $N$ block. Mỗi request trong batch có bộ slot và truy vấn riêng. Khi huấn luyện, gradient từ các block cùng truyền về nhánh specification và các bảng embedding vị trí qua $\widetilde Z^D$ và $\widehat Q_S$.

#### 4.3.4. Tóm tắt từng state chunk

Với $b=1,\ldots,N$, một **Cross-Chunk Refinement Block** thực hiện state pooling (§4.3.4), joint global Transformer (§4.4), đọc specification theo câu (§4.5.1), chọn anchor (§4.5.2), token fusion (§4.5.3) và FFN (§4.5.4).

$$
\boxed{H^{(b)}=\mathcal B_{\phi_b}
\left(H^{(b-1)},\widetilde Z^D,\widehat Q_S,R^D\right)}
$$

Mỗi $\phi_b$ là một bộ tham số độc lập, gồm state pooling, stream embeddings, state chunk/slot embeddings, global Transformer, fusion, token-level FFN và hai LayerNorm của block $b$. Bước đọc specification theo câu và bộ chọn anchor nằm ngoài $\phi_b$ và dùng chung cho các block. Trong cùng một block, các chunk dùng chung các module này. Các block nhận cùng các tensor điều kiện từ nhánh specification và học các phép biến đổi riêng.

$$
Z_i^{S,(b)}=\mathrm{MHA}_{\mathrm{pool},b}
(\widehat Q_S,H_i^{(b-1)},H_i^{(b-1)})
\in\mathbb R^{k_S\times d},\qquad i=1,\ldots,M.
$$

Ở một head của state pooling, các phép chiếu có dạng

$$
Q_{\mathrm{pool}}^{(b)}=\widehat Q_SW_{Q,\mathrm{pool}}^{(b)},\quad
K_{i,\mathrm{pool}}^{(b)}=H_i^{(b-1)}W_{K,\mathrm{pool}}^{(b)},\quad
V_{i,\mathrm{pool}}^{(b)}=H_i^{(b-1)}W_{V,\mathrm{pool}}^{(b)}.
$$

Dù $\widehat Q_S$ được tái sử dụng, mỗi block có thể chú ý đến một khía cạnh khác của specification qua $W_{Q,\mathrm{pool}}^{(b)}$. Từ block thứ hai, key và value còn phụ thuộc vào thông tin liên chunk mà token đã nhận qua fusion.

| Bước | Query | Key và value | Attention mỗi head | Đầu ra |
|:---|:---|:---|:---|:---|
| Pooling từng specification chunk | $Q_D$ | $H_p^D$ | $k_D\times u_p$ | $k_D\times d$ |
| Điều chỉnh query một lần | $Q_S$ | $\widetilde Z^D$ | $k_S\times(Pk_D)$ | $k_S\times d$ |
| Pooling từng state chunk ở block $b$ | $\widehat Q_S$ | $H_i^{(b-1)}$ | $k_S\times l_i$ | $k_S\times d$ |

Loại padding, special tokens và tiền tố lặp khỏi các vị trí được pooling. Bỏ qua chunk rỗng, che slot đệm và tách biệt các request trong cùng batch. Hoàn tất pooling cho tất cả chunk của một request trước bước global.

**Ablation.** Đặt $\widehat Q_S=Q_S$ ở mọi block để cô lập tác động của query conditioning. Khi đó thông tin về options và criteria vẫn có thể đi qua $\widetilde Z^D$ trong global Transformer và qua bước đọc specification theo câu.

**Giới hạn.** Nếu các query cùng chú ý đến một trường, cả specification và state slots vẫn có thể bỏ sót ID, giá trị, phủ định hoặc ngoại lệ dù tăng số slot. Specification anchors bù lại một phần cho nhánh specification. Pooling ở block kế tiếp chỉ có thể tìm lại chi tiết còn được lưu trong biểu diễn token. Đo độ phủ từng loại bằng chứng theo $k_D,k_S$ và $N$.

### 4.4. Joint Global Cross-Chunk Transformer

Trong block $b$, ghép các slot specification với các slot state vừa tạo. Gọi $J$ là tổng số slot toàn cục trong một request.

$$
Z^{(b)}=[\widetilde Z^D;Z_1^{S,(b)};\ldots;Z_M^{S,(b)}]
\in\mathbb R^{J\times d},\qquad J=Pk_D+Mk_S.
$$

Cộng embedding loại nhánh cho cả hai nhánh. Chỉ số slot specification chạy từ 1 đến $k_D$, còn chỉ số slot state chạy từ 1 đến $k_S$. State slots vừa được pooling ở block hiện tại nên nhận thêm embedding vị trí chunk và chỉ số slot của block đó. Specification slots đã nhận hai embedding vị trí ở §4.3.1.

$$
\begin{aligned}
z_{D,p,a}^{\prime(b)}&=\widetilde z_{p,a}^D+e_{\mathrm{stream},D}^{(b)},\\
z_{S,i,a}^{\prime(b)}&=z_{i,a}^{S,(b)}+e_{\mathrm{stream},S}^{(b)}+e_{\mathrm{chunk},i}^{S,(b)}+e_{\mathrm{slot},a}^{S,(b)},\\
Z^{\prime(b)}&=[Z_D^{\prime(b)};Z_S^{\prime(b)}]\in\mathbb R^{J\times d}.
\end{aligned}
$$

Tạo tensor mới ở mỗi block và giữ nguyên $\widetilde Z^D$ để tránh cộng dồn embedding. Specification position embeddings dùng chung toàn mô hình, còn stream embeddings và state chunk/slot embeddings thuộc từng block. Bảng state chunk position embedding của block cũng được dùng để tạo fusion query ở §4.5. Chỉ dùng thêm field embedding khi có ánh xạ rõ ràng giữa slot và trường dữ liệu. Mỗi block có $g$ layer self-attention hai chiều và FFN với tham số riêng.

$$
\begin{aligned}
G^{(b)}&=\mathrm{Transformer}_{\mathrm{global},b}(Z^{\prime(b)}),\\
G^{(b)}&=[G^{D,(b)};G_1^{S,(b)};\ldots;G_M^{S,(b)}]
\in\mathbb R^{J\times d}.
\end{aligned}
$$

$G^{D,(b)}$ có $Pk_D$ hàng và mỗi $G_i^{S,(b)}$ có $k_S$ hàng. Cả hai đã tương tác với các slot hợp lệ của cùng request. $G^{D,(b)}$ phụ thuộc vào state hiện tại và tham số của block, nên được tính lại ở mỗi block. Các slot và anchor của block trước chỉ tác động tới block sau qua $H^{(b)}$. Độ dài chuỗi global luôn bằng $J$ với một cách chia chunk cố định.

### 4.5. Đọc specification theo câu, Verbatim Anchors, Fusion và FFN

Slot tóm tắt một chunk thành vài vector, phù hợp để truyền ngữ cảnh chung nhưng dễ mất một ID, một con số hoặc một điều khoản. HiDCC thêm hai đường ở mức câu. Đường thứ nhất cho mỗi câu state đọc bộ nhớ specification $R^D$ và chuyển kết quả vào các token của câu. Đường thứ hai chọn một số câu nguyên vẹn để token ở mọi chunk đọc trực tiếp.

#### 4.5.1. Đọc specification theo câu

**Chia câu.** Cắt state thành các đoạn liên tiếp $\mathcal S=(\sigma_1,\ldots,\sigma_{n_{seg}})$ tại dấu xuống dòng, cuối câu (`.`, `!`, `?` theo sau là khoảng trắng), ranh giới chunk, hoặc khi đoạn đạt 64 token. Không đoạn nào vượt qua ranh giới chunk. Việc chia chỉ phụ thuộc văn bản nên làm một lần cho mỗi request.

**Đọc.** Ở block $b$, vector của đoạn $\sigma_k$ là trung bình các token hiện tại của nó. Vector này làm query để đọc bộ nhớ specification $R^D$ (§4.3.2).

$$
u_k^{(b)}=\mathrm{LayerNorm}_{\mathrm{sel}}\Big(\tfrac1{|\sigma_k|}\sum_{j\in\sigma_k}h_j^{(b-1)}\Big),\qquad
\boxed{c_k^{(b)}=\mathrm{MHA}_{\mathrm{sel}}\big(u_k^{(b)},R^D,R^D\big)\in\mathbb R^d}
$$

Các slot trong $R^D$ phủ mọi chunk specification, còn các anchor giữ nguyên văn những câu luật được chọn. Vector $c_k^{(b)}$ tóm tắt phần specification liên quan đến câu $k$.

**Cộng vào token.** Mọi token $j$ của câu $k$ nhận cùng một vector, qua một phép chiếu tuyến tính học được.

$$
\boxed{\tilde h_j^{(b-1)}=h_j^{(b-1)}+W_{\mathrm{s}}\,c_{k}^{(b)}+b_{\mathrm{s}},\qquad j\in\sigma_k}
$$

$W_{\mathrm{s}}\in\mathbb R^{d\times d}$ và $b_{\mathrm{s}}$ khởi tạo bằng 0. Ở bước đầu $\widetilde H^{(b-1)}=H^{(b-1)}$, nên đường mới không làm nhiễu biểu diễn từ encoder pretrained và được mở dần khi có gradient.

$\widetilde H^{(b-1)}$ dùng cho fusion query và residual thứ nhất (§4.5.3), nên tiêu chí đi tiếp vào $H^{(b)}$ và block sau. State pooling và bộ chọn anchor của block $b$ vẫn đọc $H^{(b-1)}$.

**Ví dụ.** Specification có luật “Với vùng Central, ưu tiên delay nhỏ hơn”. Câu state là “Ứng viên A ở Central: errors 3, delay 12”. Nếu câu luật này được chọn làm specification anchor, vector câu có thể khớp với “Central” và “delay” trong $R^D$, và $c_k$ mang tiêu chí này tới các token “delay”, “12”. Khi luật đổi sang errors, $c_k$ có cơ sở để đổi theo dù state giữ nguyên. Đây là luồng dự kiến theo thiết kế.

**Giới hạn.** $c_k$ dùng chung cho cả câu nên không chỉ ra token nào trong câu cần giữ. Việc phân biệt này dựa vào biểu diễn riêng của từng token, fusion và FFN. Một câu ngắn thiếu chủ thể cũng có thể tạo query không đủ rõ để tìm đúng điều khoản. Điều khoản không được chọn chỉ còn trong slot. Vì vậy cần so với đối chứng cho câu, và cho từng token, đọc toàn bộ $H^D$ (§8.3).

#### 4.5.2. Chọn verbatim anchors

**Chấm điểm.** Một MLP nhận vector câu và kết quả đọc specification, cho ra điểm liên quan.

$$
s_k^{(b)}=\mathrm{MLP}_{\mathrm{sel}}\big([u_k^{(b)};c_k^{(b)}]\big)\in\mathbb R.
$$

$\mathrm{MLP}_{\mathrm{sel}}$ gồm LayerNorm, Linear $2d\rightarrow d$, GELU và Linear $d\rightarrow1$.

**Chọn.** Duyệt các đoạn theo điểm giảm dần. Nhận một đoạn nếu tổng token đã chọn trong chunk của nó không vượt ngân sách $A=64$, nếu không thì bỏ qua và xét đoạn tiếp theo. Đoạn luôn được lấy nguyên vẹn. Gọi $\mathcal A^{(b)}$ là tập token được chọn, $|\mathcal A^{(b)}|\le MA$.

**Tạo anchor.** Với token $j\in\mathcal A^{(b)}$ thuộc đoạn $k$ trong chunk $i$:

$$
a_j^{(b)}=2\,\mathrm{sigmoid}\big(s_k^{(b)}\big)\,\mathrm{LayerNorm}_{\mathrm{anc}}\big(h_j^{(b-1)}\big)
+e_{\mathrm{chunk},i}^{S,(b)}+e_{\mathrm{stream},S}^{(b)}.
$$

Phép chọn là rời rạc nên không truyền gradient. Hệ số $2\,\mathrm{sigmoid}(s)$ giữ đường gradient từ loss chính về bộ chọn, bằng 1 khi điểm bằng 0. Bộ chọn còn được dạy trực tiếp bằng loss phụ ở §7.2.

Mỗi block đọc lại $R^D$ và chọn lại anchor từ $H^{(b-1)}$. Block 2 vì thế có thể chọn câu khác block 1, sau khi token đã nhận thông tin liên chunk và tiêu chí. $\mathrm{LayerNorm}_{\mathrm{sel}}$, $\mathrm{MHA}_{\mathrm{sel}}$, $W_{\mathrm{s}}$, $\mathrm{MLP}_{\mathrm{sel}}$ và $\mathrm{LayerNorm}_{\mathrm{anc}}$ dùng chung cho mọi block.

**Anchor không phải output.** Một câu được chọn làm anchor vẫn có thể bị DROP. Ví dụ, câu “Đơn cần xét là A17” có thể giúp token ở chunk khác đổi điểm mà không nhất thiết được giữ. Quyết định cuối cùng luôn thuộc classifier và ngân sách.

#### 4.5.3. Token-level Context Fusion

Ở block $b$, mỗi token trong chunk $i$ đọc bộ nhớ gồm toàn bộ $J$ slot của request và các anchor từ mọi chunk. Specification anchors không nằm trong bộ nhớ này; nội dung của chúng tới token qua $c_k$.

$$
\boxed{R^{(b)}=\big[\,G^{(b)};\ A^{(b)}\,\big]\in\mathbb R^{J_R\times d}},\qquad
J_R=J+|\mathcal A^{(b)}|\le J+MA.
$$

Kích thước bộ nhớ chỉ phụ thuộc specification qua $Pk_D$ slot. Ở window 512, mỗi 510 token specification thêm 16 hàng thay vì 510 hàng.

**Chunk-aware fusion query.** Tái sử dụng vector $e_{\mathrm{chunk},i}^{S,(b)}$ của state slots ở §4.4, broadcast cho mọi token trong chunk $i$. Cùng vector này cũng có mặt trong anchor, nên token có tín hiệu để phân biệt anchor của chunk mình với chunk khác. Query được chuẩn hóa trước khi vào attention (pre-norm).

$$
\bar H_i^{(b-1)}=\mathrm{LayerNorm}_{\mathrm{fusion},b}\left(\widetilde H_i^{(b-1)}+e_{\mathrm{chunk},i}^{S,(b)}\right)
\in\mathbb R^{l_i\times d}.
$$

Với head $a$ trong $h$ head và $d_h=d/h$, các phép chiếu dưới đây thuộc module fusion của block $b$.

$$
\begin{aligned}
&\boxed{Q_{ia}^{(b)}=\bar H_i^{(b-1)}W_{Q,a}^{(b)}},\\
K_a^{(b)}&=R^{(b)}W_{K,a}^{(b)},\qquad
V_a^{(b)}=R^{(b)}W_{V,a}^{(b)},\\
A_{ia}^{(b)}&=\mathrm{softmax}_{\mathrm{memory}}
\left(\frac{Q_{ia}^{(b)}(K_a^{(b)})^\top}{\sqrt{d_h}}\right),\\
\Delta H_i^{(b)}&=\mathrm{Concat}_{a=1}^{h}
\left(A_{ia}^{(b)}V_a^{(b)}\right)W_O^{(b)}.
\end{aligned}
$$

Mỗi ma trận attention có kích thước $l_i\times J_R$. Với mỗi head, $K_a^{(b)},V_a^{(b)}\in\mathbb R^{J_R\times d_h}$ dùng chung giữa các chunk và chỉ cần chiếu một lần trong block. Residual dùng $\widetilde H_i^{(b-1)}$, đã có tiêu chí nhưng chưa cộng chunk embedding và chưa chuẩn hóa.

$$
X_i^{(b)}=\widetilde H_i^{(b-1)}+\Delta H_i^{(b)}
\in\mathbb R^{l_i\times d}.
$$

#### 4.5.4. Token-level Feed-forward Network (FFN)

Sau cross-attention và residual thứ nhất, mỗi token được biến đổi độc lập bằng FFN hai lớp tuyến tính với GELU, expansion ratio 4. Các token và chunk trong một block dùng chung trọng số FFN; mỗi block có bộ trọng số riêng.

$$
\begin{aligned}
\mathrm{FFN}_b(X)&=\mathrm{GELU}(XW_{1,b}+c_{1,b})W_{2,b}+c_{2,b},\\
W_{1,b}&\in\mathbb R^{d\times4d},\quad W_{2,b}\in\mathbb R^{4d\times d},\\
c_{1,b}&\in\mathbb R^{4d},\quad c_{2,b}\in\mathbb R^{d}.
\end{aligned}
$$

Với $d=768$, FFN có kích thước $768\rightarrow3072\rightarrow768$. FFN cũng theo pre-norm, với một LayerNorm độc lập ở đầu vào.

$$
\boxed{
H_i^{(b)}=X_i^{(b)}+\mathrm{FFN}_b\left(\mathrm{LayerNorm}_{\mathrm{ffn},b}(X_i^{(b)})\right)
\in\mathbb R^{l_i\times d}
}
$$

FFN tăng năng lực biến đổi phi tuyến của từng token sau khi nhận thông tin liên chunk. Vì FFN chạy trên toàn bộ state, cần đo thêm compute, activation memory và latency tương ứng.

Tất cả chunk trong block $b$ cùng đọc $R^{(b)}$. Sau khi cập nhật đủ $M$ chunk, chuyển toàn bộ $H^{(b)}$ sang block tiếp theo. Ví dụ với $N=2$, pooling, bộ chọn anchor và bước đọc specification của block 2 nhận $H^{(1)}$, còn fusion query và residual thứ nhất dùng $\widetilde H^{(1)}$. Các token vẫn giữ nguyên chỉ số nguồn. Chỉ $H^{(N)}$ đi vào classifier.

**Các phép thử về phạm vi truy cập bộ nhớ của fusion**

| Phép thử | Memory tại block $b$ | Per-head matrix (mỗi chunk) | Ý nghĩa |
|:---|:---|:---|:---|
| F0 | Bỏ cả fusion, FFN và hai residual | — | Chấm điểm trực tiếp trên $H^{(0)}$ |
| F1 | $G_i^{S,(b)}$ | $l_i\times k_S$ | Nhận thông tin từ xa qua slot của chunk hiện tại |
| F2 | $[G^{D,(b)};G_i^{S,(b)}]$ | $l_i\times(Pk_D+k_S)$ | Đọc trực tiếp toàn bộ slot specification và slot của chunk hiện tại |
| F3 | $G^{(b)}$ | $l_i\times J$ | Đọc tất cả slot của request |
| **F3 + anchor (cấu hình chính)** | $[G^{(b)};A^{(b)}]$ | $l_i\times J_R$ | Đọc thêm câu nguyên văn từ mọi chunk |
| F3 + anchor + specification | $[G^{(b)};H^D;A^{(b)}]$ | $l_i\times(J_R+U)$ | Từng token đọc trực tiếp toàn bộ specification |
| F4 | $[G^{D,(b)};G_i^{S,(b)};G_{\mathrm{retrieve}}^{S,(b)}]$ | $l_i\times(Pk_D+(1+r)k_S)$ | Đọc thêm $r$ chunk khác qua retrieval |

HiDCC dùng F3 + anchor và FFN expansion ratio 4 ở mọi block. Giữ FFN, hai LayerNorm và bước đọc specification theo câu giống nhau giữa các phép thử F1–F4. Riêng F3 + anchor + specification là một đối chứng cho RQ7: bỏ phép cộng $c_k$ vào token và cho từng token tự đọc $H^D$ (§8.3). F4 truy xuất ở mức chunk, còn anchor truy xuất ở mức câu và giữ nguyên token.

### 4.6. Token classification và output mask

Sau block cuối, linear projection $d\rightarrow 2$ tạo hai logits cho mỗi token. Softmax chạy trên hai lớp KEEP và DROP của từng token.

$$
\ell_{ij}=W_c h_{ij}^{(N)}+b_c,\qquad
W_c\in\mathbb R^{2\times d},\quad b_c\in\mathbb R^2,\qquad
p_{ij}=\mathrm{softmax}(\ell_{ij})_{\mathrm{KEEP}}.
$$

Head có $2d+2$ tham số. Ánh xạ $p_{ij}$ về chỉ số nguồn tạo vector $p\in[0,1]^L$ ở đầu hình. Với các token độc lập và không có span bắt buộc, chọn $B_S$ vị trí có điểm cao nhất trên toàn state.

$$
m_j=\mathbf{1}[j\in\mathrm{TopK}(p,B_S)],\qquad m\in\{0,1\}^L.
$$

Khi bằng điểm, ưu tiên chỉ số gốc nhỏ hơn. Khôi phục thứ tự nguồn và dựng $S'$ bằng offsets. Nếu chọn theo từ hay span, trừ chi phí bắt buộc trước, chỉ nhận đơn vị vừa ngân sách còn lại và báo độ dài thực. Với chunk chồng lấn, gộp điểm trùng chỉ số trước khi xếp hạng. Đầu vào downstream là $[D;S']$.

---

## 5. Worked example và MVP

**Ví dụ về luồng thông tin.** Câu hỏi là “Đơn hàng được chỉ định có được hoàn phí không?”. Trong ba chunk chứa nhiều bản ghi, các dòng liên quan gồm:

| Chunk | Nội dung |
|---|---|
| $S_1$ | Chính sách P7 cho phép hoàn phí. P2 không cho phép hoàn phí. |
| $S_2$ | Đơn A17 áp dụng P7. Đơn B23 áp dụng P2. |
| $S_3$ | Đơn cần xét là A17. |

**Block 1.** Mỗi câu đọc bộ nhớ specification $R^D$, và kết quả được cộng vào các token của câu, nên token biết quyết định đang hỏi về hoàn phí. Kết quả này cũng dùng để chấm điểm từng câu. Nếu “Đơn cần xét là A17” được chọn ở $S_3$, các token của câu này vào bộ nhớ fusion nguyên vẹn. Token “A17” trong $S_2$ có thể so khớp trực tiếp với “A17” trong anchor, không phụ thuộc vào việc slot có giữ được ID hay không. Câu “Đơn A17 áp dụng P7” nhờ đó có cơ sở để tăng điểm.

**Block 2.** Anchor được chọn lại trên $H^{(1)}$, khi câu “Đơn A17 áp dụng P7” đã mang thông tin rằng nó liên quan. Nếu câu này là anchor, token “P7” trong $S_1$ có thể đọc nó và tăng điểm KEEP của điều khoản tương ứng. Đổi A17 thành B23 ở $S_3$ thì điểm phải chuyển sang P2 và từ “không”. Đây là hành vi mà counterfactual loss ở §7.2 dạy trực tiếp. Đây là luồng thông tin dự kiến theo thiết kế, không phải hành vi được bảo đảm.

**Ví dụ kích thước tensor.** State có 65.536 token, specification có 4.096 token và $q$ có 32 token. Dùng $W=512$, $d=768$, $k_D=16$, $k_S=16$, $A=64$, $B_D=512$, $a=12$ layer local, $N=2$ block, $g=2$ layer global mỗi block. Giả sử mỗi câu dài 16 token và cả hai nhánh dùng hết ngân sách anchor. Mỗi đầu vào specification và state lần lượt có 2 và 3 special token.

| Tensor / quantity | Value |
|---|---:|
| Spec capacity / chunks | 510 / 9 |
| State capacity / chunks | 477 / 138 |
| Last spec input (16 + 2) | 18 |
| Last state input (187 + 32 + 3) | 222 |
| Tổng local encoded positions (không pad) | 74.480 |
| Repeated q positions | 4.416 |
| $H_p^D$ mỗi chunk | $u_p\times768$ |
| $H_i^{(0)},H_i^{(1)},H_i^{(2)}$ mỗi chunk | $l_i\times768$ |
| $\widetilde Z^D$ dùng ở cả hai block | $144\times768$ |
| Specification anchors $A^D$, tối đa | $512\times768$ |
| Bộ nhớ specification $R^D$ dùng ở cả hai block | $656\times768$ |
| Conditioned state query $\widehat Q_S$ | $16\times768$ |
| State slots mỗi block | $138\times16\times768$ |
| Global slots $G^{(b)}$ mỗi block | $2.352\times768$ |
| Kết quả đọc specification $C^{(b)}$ mỗi block (một hàng mỗi câu) | $4.096\times768$ |
| Sentence–Spec attention mỗi head | $4.096\times656$ |
| Điểm câu mỗi block | $4.096$ |
| Anchor $A^{(b)}$ mỗi block, tối đa | $8.832\times768$ |
| Fusion query input có chunk embedding, full state chunk | $477\times768$ |
| Fusion memory K,V dùng chung, trước khi tách head | $11.184\times768$ |
| Fusion attention mỗi head, full state chunk | $477\times11.184$ |
| FFN hidden activations, full state chunk | $477\times3072$ |
| FFN output, full state chunk | $477\times768$ |
| Logits sau block cuối | $65{.}536\times2$ |
| KEEP probabilities / binary mask | 65.536 / 65.536 |
| State giữ 25% | 16.384 |
| Downstream D + S′ (không overhead) | 20.480 |

**Cấu hình MVP.** Shared mBERT (LLMLingua-2), $W=512$, $b_q=128$, $k_D=k_S=16$, $A=64$, $B_D=512$, 12 head, tối đa 512 chunk mỗi nhánh, hai block với hai layer global mỗi block, FFN $768\rightarrow3072\rightarrow768$ (GELU, pre-norm). Huấn luyện ở FP32, inference trên CUDA ở BF16. Các tham số cần quét: $A\in\{16,32,64,128\}$, $B_D\in\{128,256,512,1024\}$, $N\in\{1,2,3\}$, $k_S\in\{4,8,16,32\}$.

## 6. Computational complexity và efficiency

Gọi $a$ là số layer local, $g$ là số layer global trong mỗi block, $t_p=u_p+s_D$, $v_i=l_i+|q|+s_S$, $J=Pk_D+Mk_S$. Đếm số cặp query–key trên một head, chưa tính padding.

Phần thực hiện một lần cho mỗi request gồm local encoder, specification pooling, specification position embeddings, chọn specification anchors và query conditioning. Cộng embedding vị trí và chọn anchor không dùng attention nên không làm tăng số cặp query–key.

$$
A_{\mathrm{once}}=
a\left(\sum_p t_p^2+\sum_i v_i^2\right)+k_DU+Pk_Dk_S.
$$

Mỗi block thực hiện state pooling, đọc specification theo câu, global attention, fusion và token-level FFN. FFN không tạo cặp query–key mới. Gọi $n_{seg}$ là số câu của state và $J_D=Pk_D+|\mathcal A^D|$ là số hàng của $R^D$.

$$
A_{\mathrm{block}}=k_SL+n_{seg}J_D+gJ^2+L\,(J+MA),\qquad
A_{\mathrm{total}}=A_{\mathrm{once}}+N A_{\mathrm{block}}.
$$

Trong mỗi block, số token $U$ của specification không xuất hiện trực tiếp. Độ dài $D$ chỉ vào qua $P$, với 16 slot cho mỗi 510 token.

| Cách đọc specification, mỗi block | Số cặp | Ví dụ §5 |
|---|---:|---:|
| Từng token đọc toàn bộ $H^D$ | $LU$ | 268.435.456 |
| Từng câu đọc toàn bộ $H^D$ | $n_{seg}U$ | 16.777.216 |
| **Từng câu đọc $R^D$ (cấu hình chính)** | $n_{seg}J_D$ | **2.686.976** |

Khi $U\le B_D$, mọi token của $D$ đều được giữ và cách đọc này không tiết kiệm so với đọc $H^D$. Phần encoder cho specification không giảm ở bất kỳ độ dài nào, nên số cặp attention không đại diện cho độ trễ.

$64$ anchor token **cộng thêm** $MA$ hàng vào bộ nhớ fusion. Chúng không nhân chi phí của cả mô hình lên 64 lần, vì encoder không chạy lại.

Các phép nhân attention trên tất cả head có chi phí $O(d A_{\mathrm{total}})$. Cộng thêm chi phí các phép chiếu và FFN. Với FFN có chiều ẩn tỷ lệ với $d$ và tái sử dụng K,V của toàn bộ $R^{(b)}$ giữa các chunk trong cùng block, bậc chi phí phần này như sau, trong đó $n_D$ là số đoạn của specification

$$
O\!\left(d^2\left[
a\Big(\sum_p t_p+\sum_i v_i\Big)+U+Pk_D+k_S+n_D+
N\big(L+(g+1)J+J_D+MA+n_{seg}\big)\right]\right).
$$

| Stage, ví dụ §5 | Pair interactions |
|---|---:|
| Local 12 layers | 456.725.856 |
| Specification pooling | 65.536 |
| Query conditioning | 2.304 |
| State pooling, 2 block | 2.097.152 |
| Đọc specification theo câu, 2 block | 5.373.952 |
| Global attention, 2 block × 2 layers | 22.127.616 |
| Token fusion, 2 block | 1.465.909.248 |
| **Total** | **1.952.301.664** |
| Dense 69.635 tokens, 12 layers | 58.188.398.700 |
| Dense / HiDCC | ~29,8× |

Trong ví dụ này, fusion chiếm khoảng 75% tổng số cặp attention, và phần đọc anchor là lớn nhất. Nếu từng token đọc trực tiếp specification, fusion thêm 536.870.912 cặp, còn đọc $R^D$ theo câu chỉ cần 5.373.952 cặp. Khi $L$ tăng, $M$ tăng theo, nên thành phần $LMA$ tăng theo **bình phương** của $L$. Ở state ngắn, thành phần này nhỏ so với encoder.

Khi cần xử lý state rất dài, có thể đặt trần tổng số anchor cho toàn state (ví dụ 2.048 token điểm cao nhất) để thành phần anchor tăng tuyến tính. Thành phần slot $NgJ^2$ và $NLMk_S$ vẫn tăng theo bình phương, với hệ số nhỏ hơn.

Riêng token-level FFN bổ sung $8NLd^2$ MAC (multiply–accumulate) cho hai phép chiếu. Với ví dụ §5, hai block thực hiện khoảng 618,48 tỷ MAC (1,237 TFLOP nếu quy ước một MAC bằng hai FLOP), chưa tính GELU, bias, LayerNorm và residual. Tensor ẩn $L\times4d$ nếu materialize toàn bộ state chiếm 384 MiB mỗi block ở BF16, hoặc khoảng 2,80 MiB cho một full state chunk. Có thể xử lý FFN theo cùng nhóm query với fusion vì FFN độc lập theo token.

Mốc dense dùng $U+L+3$ vị trí trên một chuỗi và 12 layer. Tỷ lệ trên chỉ so sánh số cặp attention. Tốc độ thực còn phụ thuộc phép chiếu, FFN, batching, kernel và I/O. Fusion logits nếu materialize toàn bộ sẽ rất lớn ở state dài, nên dùng SDPA và xử lý query theo nhóm (2.048 token mỗi nhóm trong bản cài đặt) với K,V dùng chung.

**Số tham số.** Với các phép chiếu vuông $d\times d$ và FFN $d\rightarrow4d\rightarrow d$, mỗi MHA có $4d^2$ trọng số ma trận. Một global layer có $12d^2$ trọng số ma trận. Mỗi block có thêm một MHA pooling, một MHA fusion và token-level FFN với $8d^2$ trọng số ma trận.

$$
P_{\mathrm{block,mat}}=(16+12g)d^2,\qquad
P_{\mathrm{refine,mat}}=N(16+12g)d^2.
$$

Với $g=2$ và $d=768$, phần ma trận của mỗi block có 23.592.960 tham số, tổng hai block là 47.185.920. Riêng FFN thêm 4.718.592 trọng số ma trận mỗi block (9.437.184 cho hai block), cùng $5d$ bias và $2d$ tham số LayerNorm mới mỗi block. Phép đếm này bỏ qua bias, LayerNorm và structural embeddings. Chunk-aware fusion query dùng lại state chunk position embedding nên không tăng số tham số. Local encoder, $Q_D,Q_S$, specification pooling, specification position embeddings $(P_{\max}+k_D)d$, query conditioning và head $2d+2$ được tính riêng một lần trong tổng tham số mô hình. Với $P_{\max}=512$, $k_D=16$ và $d=768$, hai bảng vị trí specification có 405.504 tham số học được. Mỗi state slot chỉ cần $(1+N)d$ tham số cho learnable query và slot embedding của các block, nên với $k_S=16$ và $N=2$ là 36.864 tham số.

**Tổng tham số gồm backbone** ($P_{\max}=512$, tối đa 512 state chunk):

| Phần | Số tham số |
|---|---:|
| Local encoder dùng chung | 177.339.648 |
| Hai refinement block | 48.069.120 |
| Specification pooling, conditioning, slot queries, position embeddings, classifier | 5.157.890 |
| Sentence–Spec attention, MLP chấm điểm và $\mathrm{LayerNorm}_{\mathrm{anc}}$ | 3.549.697 |
| Linear $W_{\mathrm{s}},b_{\mathrm{s}}$ | 590.592 |
| Bộ chọn specification anchors và $\mathrm{LayerNorm}_{\mathrm{ancD}}$ | 1.187.329 |
| **Tổng** | **235.894.276** |

Các module ở mức câu chiếm khoảng 2,3% tổng số tham số. Chúng dùng chung giữa các block nên không tăng theo $N$.

---

## 7. Supervision và training plan

### 7.1. Data

Nhãn KEEP/DROP chỉ áp dụng cho state. Question, options và criteria cung cấp ngữ cảnh cho việc chọn bằng chứng.

| Nguồn | Vai trò | Dùng counterfactual loss |
|---|---|:---:|
| synthetic-hcc | Cặp phản thực tế có kiểm soát, giám sát selector và bằng chứng ở xa | Có |
| MMdM / OpenRubric (train split hoặc holdout hợp lệ) | Decision-conditioned relevance, option descriptions, rubric | Không |
| Tool-Mind, ContractNLI | Structured observations, legal evidence spans | Không |
| MuSiQue train | Natural multi-hop supporting evidence | Không |
| BABILong train hoặc sinh từ bAbI train | Gold supporting facts, cross-chunk reasoning | Không |

Counterfactual loss chỉ tính được khi có cặp case ghép đôi kèm nhãn của cùng một span ở cả hai phía. Các nguồn khác vẫn dùng cross-entropy và loss bộ chọn.

**synthetic-hcc** gồm 250 cặp (500 case): 200 cặp train, 25 validation, 25 test. Trong đó 179, 23 và 23 cặp có span đổi nhãn; các cặp còn lại là đối chứng bất biến. State dài 365–8.046 token (trung vị khoảng 1.160), tỷ lệ KEEP khoảng 3%. Mỗi cặp giữ gần như toàn bộ nội dung, chỉ đổi một selector hoặc điều kiện ở xa, làm đổi câu cần giữ. Các mẫu phụ thuộc: backward selector, forward selector, multi-hop join, temporal override, constraint comparison và specification switch.

**Giới hạn của nhóm specification switch.** Trong dữ liệu hiện tại, điều khoản quyết định luôn là câu cuối của $D$, vùng được hỏi luôn là `Central`, còn các điều khoản gây nhiễu dùng tên `Region-xxx`. Mô hình có thể học theo vị trí hoặc theo từ khóa thay vì đối chiếu với question. Dữ liệu huấn luyện cần đặt điều khoản quyết định ở vị trí ngẫu nhiên và dùng cùng kiểu tên cho mọi vùng. Khi đánh giá, chuyển điều khoản này tới đầu, giữa và cuối $D$ rồi báo riêng từng vị trí.

Giữ các test/public pilot và mọi variant của cùng original question/trajectory ngoài training. Group split theo original ID, template family hoặc source question. Nếu dùng MMdM chính để đánh giá, giữ hẳn split độc lập. Với teacher compression, kiểm tra extractive alignment và dựng lại từ source spans, không thêm token mới ngoài dữ liệu gốc.

### 7.2. Loss

Loss tổng cho một cặp $(a,b)$ là

$$
\boxed{\mathcal L=\mathcal L_{\mathrm{token}}+\lambda_{\mathrm{cf}}\mathcal L_{\mathrm{cf}}+\lambda_{\mathrm{sel}}\mathcal L_{\mathrm{sel}}},\qquad \lambda_{\mathrm{cf}}=1,\quad\lambda_{\mathrm{sel}}=0{,}5.
$$

**Token loss.** Cross-entropy có trọng số trên token state của cả hai case.

$$
\mathcal L_{\mathrm{token}}=-\frac1{|\mathcal V|}
\sum_{j\in\mathcal V}\left[
w_1y_j\log p_j+w_0(1-y_j)\log(1-p_j)
\right].
$$

$\mathcal V$ chỉ gồm valid original state content positions. $y_j$ lấy từ supporting spans hoặc distillation mask. Padding, repeated question, full specification (gồm Q/O/R) và markers đều ignore. Trọng số $w_1,w_0$ tỷ lệ nghịch với tần suất KEEP và DROP trên tập train. Global top-budget dùng tại inference; không cần backprop qua top-k với supervised scoring.

**Counterfactual loss.** Cross-entropy có thể giảm sâu mà mô hình vẫn cho cùng điểm ở hai case của một cặp, vì span đổi nhãn chỉ chiếm phần nhỏ token. Loss này ép điểm phải đổi đúng hướng. Với span $s$ đổi nhãn, đặt $\delta_s=+1$ nếu $s$ chuyển từ DROP ở $a$ sang KEEP ở $b$ và $-1$ nếu ngược lại.

$$
r_x(s)=\frac1{|s|}\sum_{j\in s}\big(\ell^{x}_{j,\mathrm{KEEP}}-\ell^{x}_{j,\mathrm{DROP}}\big),\qquad
\mathcal L_{\mathrm{cf}}=\frac1{|\mathcal T|}\sum_{s\in\mathcal T}\max\big(0,\ \gamma-\delta_s\,[r_b(s)-r_a(s)]\big),\quad\gamma=1.
$$

$\mathcal L_{\mathrm{cf}}=1$ nghĩa là điểm không đổi giữa hai case. $\mathcal L_{\mathrm{cf}}=0$ nghĩa là mọi span đổi đúng hướng với khoảng cách ít nhất $\gamma$. Cặp không có span đổi nhãn không đóng góp vào loss này.

**Loss bộ chọn anchor.** Câu $\sigma_k$ có nhãn $y_k=1$ nếu chứa token KEEP của case hiện tại, hoặc chứa span đổi nhãn trong cặp. Điều kiện thứ hai dạy bộ chọn giữ cả hai ứng viên cạnh tranh, để token có đủ thông tin so sánh.

$$
\mathcal L_{\mathrm{sel}}=\frac1N\sum_{b=1}^N\mathrm{BCE}\big(s^{(b)},y;\ \text{pos\_weight}=10\big),
$$

rồi lấy trung bình trên hai case của cặp. Nhãn này chỉ dùng khi huấn luyện; inference không cần. Loss này chỉ áp dụng cho anchor của state. Với specification, nhãn câu luật chưa có sẵn ở phần lớn nguồn dữ liệu; các cặp chỉ khác một điều khoản có thể cung cấp nhãn này và là một ablation ở §8.3.

Do state labels có thể sparse, báo cáo evidence precision, recall và AUPRC, không chỉ token accuracy. Khi gold evidence dài hơn budget, all-evidence retention = 0 là giới hạn của budget; phân nhóm samples theo gold evidence cost. Vary budget khi đánh giá để tạo accuracy/evidence curves.

Tính token loss và counterfactual loss một lần trên logits của $H^{(N)}$; loss bộ chọn tính ở mọi block. Backpropagation đi qua toàn bộ $N$ block. Mỗi bộ $\phi_b$ nhận gradient riêng. Giữ kết nối gradient giữa các block và qua hai tensor điều kiện dùng lại. Khi freeze encoder, các module specification pooling, specification position embeddings, bộ chọn specification anchors và query conditioning vẫn được huấn luyện.

### 7.3. Training curriculum

**Cấu hình huấn luyện**

| Thiết lập | Giá trị |
|---|---|
| Đơn vị cập nhật | 1 cặp phản thực tế mỗi bước; với dữ liệu không có cặp, 2 case mỗi bước |
| Learning rate | $5\times10^{-5}$ cho hierarchy, $2\times10^{-5}$ cho encoder |
| Lịch learning rate | Warmup 5% số bước, sau đó cosine về 0,1 lần |
| Optimizer | AdamW, weight decay 0,01, cắt gradient ở 1,0 |
| Dropout | Tắt |
| Khởi tạo $Q_D,Q_S$ | Trực giao, nhân $\sqrt d$ |
| Khởi tạo $W_{\mathrm{s}},b_{\mathrm{s}}$ | Bằng 0 |
| Precision | FP32 (TF32 cho phép nhân ma trận) |
| Số epoch | 7 với synthetic-hcc, điều chỉnh theo validation |
| Tối ưu tốc độ | Encode theo batch, mỗi chunk trùng trong cặp chỉ encode một lần |
| Chọn checkpoint | AP cao nhất trên validation, kèm kiểm tra riêng nhóm đổi tiêu chí |

**Theo dõi nhóm đổi tiêu chí.** AP có thể cao trong khi model vẫn chưa phản ứng với tiêu chí, vì span đổi nhãn chiếm tỷ lệ nhỏ. Báo riêng tỷ lệ đúng hướng và đạt margin của nhóm specification switch ở mỗi epoch. Nếu nhóm này còn ở mức 50%, kéo dài huấn luyện trước khi kết luận về kiến trúc. Với các cặp chỉ khác một điều khoản, đo thêm tỷ lệ điều khoản đó nằm trong $\mathcal A^D$. Nếu tỷ lệ này thấp, lỗi nằm ở bộ chọn; nếu cao mà margin vẫn thấp, lỗi nằm ở bước đọc $R^D$.

**Lộ trình huấn luyện**

- Khởi tạo local encoder từ checkpoint. Tạo riêng từng block và đăng ký tất cả module với optimizer. Đầu tiên freeze backbone để kiểm tra gradient ở mỗi block, sau đó thử mở các layer trên cùng hoặc fine-tune toàn bộ theo kết quả validation.
- Bắt đầu với short inputs và evidence annotation chính xác. Tăng tỷ lệ multi-chunk examples, độ dài option/criteria, distractor density và remote dependency.
- Dùng paired synthetic examples có local chunk giống nhau nhưng remote selector thay đổi, ground-truth relevance phải thay đổi theo. Tạo matched control khi sửa irrelevant fields không đổi labels.
- Đưa các trường hợp question overflow, option description dài và structured tool data vào train. Không dừng ở dữ liệu lookup template duy nhất.
- Train baselines trên cùng supervision, số optimizer updates, backbone initialization và validation protocol khi muốn quy đóng góp cho architecture. Baselines public checkpoint giữ làm comparison riêng.
- Phase hiện tại tập trung vào kiến trúc và evidence supervision. Decision flip/TVD/Brier dùng để đánh giá; downstream-aware loss, distillation distribution, RL và reward là hướng tiếp theo.

---

## 8. Experimental design

### 8.1. Kiểm chứng global interaction

- Synthetic Backward/Forward/Local, paired choices và Oracle control. Cùng state, specification, labels, budget; chỉ thay đổi evidence layout khi so sánh dependency. Đo target retention, both evidence retention, pair accuracy, selection gap.
- MiniMuSiQue (public reasoning) và BABILong QA1/2/3 với Oracle Facts/Evidence để phân biệt noise filtering và reasoning. Đo số gold supporting facts còn giữ, all-hop retention và dropout theo vị trí chunk.
- DC-Bench kiểm tra decision-critical memory trong trajectories. Không mặc định mọi counterfactual pair đều có backward dependency. Phân loại bằng evidence annotations và kiểm tra chunk positions.
- MMdM và MMdM-Long làm downstream benchmark chính. QA benchmarks hỗ trợ diagnostic, không định nghĩa toàn bộ downstream objective.

**Đối chứng causal global.** Trong mọi layer của mọi block, state chunk $i$ chỉ được đọc specification và state chunk $j\le i$. Với đối chứng không trao đổi liên chunk, chỉ cho phép $j=i$. Cả hai đối chứng đều giới hạn specification slot chỉ đọc specification để tránh truyền state gián tiếp qua $G^{D,(b)}$. Áp cùng giới hạn lên fusion, gồm cả slot và anchor, bằng attention mask cho từng state chunk, kể cả khi dùng chung K,V. Với F4, áp giới hạn cả khi chọn và đọc memory. Giữ nguyên local encoding, chunking, loss và ngân sách.

**Kiểm tra tín hiệu từ xa.** Giữ nguyên $D,q,S_1,S_2$ và thay selector ở $S_3$ như §5. So sánh thứ hạng hai điều khoản trong $S_1$ trước khi chọn theo budget. Trong đối chứng causal, thay đổi ở $S_3$ phải giữ nguyên logits của $S_1$ ở chế độ đánh giá, trong sai số số học. Với attention hai chiều, đo tỷ lệ đảo hạng đúng và tỷ lệ giữ đủ chuỗi bằng chứng ở cả hai mẫu.

### 8.2. Kiểm chứng specification conditioning

- Full MMdM: phân nhóm theo $|Q|$, $|O,R|$, $|S|$, số options, category, actual state retention và label semantics. Giữ separate single-choice và set-hard metrics.
- MMdM Tool Skill Selection subset 141 là điểm đối chiếu với existing results; vì $D$ dài nhưng $S$ vừa một passage LEAN, có thể kiểm tra full specification contextualization. Không gán toàn bộ error cho length; giữ cùng S budget và dùng matched cohorts.
- OpenRubric-v2: kiểm tra question overflow, rubric coverage và relevance. Giữ rubric và candidates downstream nguyên vẹn.
- Synthetic matched conditions: giữ state và task cố định khi thay đổi vị trí relevant instruction trong Q (trong hoặc ngoài prefix) hoặc thay đổi remote option descriptions. Nếu dùng catalog retrieval, không claim mọi catalog rule là một constraint bắt buộc; kiểm tra trên native decision specifications. So sánh với Oracle có cùng D và chỉ đúng evidence S.
- Đối chứng cung cấp đầy đủ options/criteria cho compressor trong nhánh riêng nhưng kiểm soát cross-state attention trước scoring; điều này phân biệt missing conditioning với global interaction. Không chuyển options/criteria vào compressed downstream state hoặc làm mất options. State budget chỉ tính original S.

### 8.3. Ablation matrix

| Experiment | Thay đổi | Câu hỏi |
|---|---|---|
| Original | Không nén | Downstream capacity |
| Public LEAN / LLMLingua-2 / CPC / Sentinel / Provence | Checkpoint + wrapper đã công bố hoặc tái hiện | Baseline quality/cost hiện có |
| Local classifier cùng data | Cùng local encoding $[q;S_i]$, trực tiếp score state tokens | Lợi ích của global interaction |
| HiDCC no cross-state global | D slots chỉ đọc D; mỗi state chunk chỉ đọc D + own slots trong global attention và fusion F3 có mask | Inter-chunk semantic exchange |
| HiDCC causal global | Causal state mask trong global attention và fusion F3 + ngăn relay qua D | Lợi ích bidirectional context |
| HiDCC full | $N=2$, $g=2$, $k_D=k_S=16$, $A=64$, $B_D=512$, đọc $R^D$ theo câu, F3 + anchor, FFN expansion ratio 4, hai bộ tham số độc lập | Chất lượng và độ trễ của cấu hình chính |
| Không cộng $c_k$ vào token | $\widetilde H^{(b-1)}=H^{(b-1)}$, bộ chọn anchor vẫn đọc $R^D$ | Tiêu chí có cần tới từng token không |
| Câu state đọc toàn bộ specification | Thay $R^D$ bằng $H^D$ trong Sentence–Spec attention | Slot và anchor có đủ thay cho full token (RQ7) |
| Từng token đọc specification | Bộ nhớ $[G^{(b)};H^D;A^{(b)}]$, không cộng $c_k$ | Mức câu có đủ so với mức token (RQ7) |
| Chỉ slot / chỉ anchor của specification | $R^D=\widetilde Z^D$ hoặc $R^D=A^D$ | Đóng góp của từng phần trong bộ nhớ specification |
| Ngân sách specification anchor | $B_D=128,256,512,1024$ | Độ phủ điều khoản so với chi phí |
| Bộ chọn câu luật | Ngẫu nhiên / học không nhãn (cấu hình chính) / học có nhãn / oracle | Bộ chọn quan trọng đến đâu, có cần nhãn không |
| Vị trí điều khoản quyết định | Đầu, giữa, cuối $D$; giữ nguyên nội dung | Mô hình tìm điều khoản theo nội dung hay theo vị trí |
| Không anchor | Bộ nhớ chỉ có $G^{(b)}$, vẫn cộng $c_k$ vào token | Đóng góp của câu nguyên văn |
| Token specification, không anchor | Bộ nhớ $[G^{(b)};H^D]$ | Tách đóng góp của specification khỏi anchor |
| Anchor ngẫu nhiên / oracle | Thay bộ chọn bằng câu ngẫu nhiên hoặc câu gold | Chất lượng bộ chọn quan trọng đến đâu |
| Ngân sách anchor | $A=16,32,64,128$ và trần tổng cho toàn state | Chất lượng so với chi phí bậc hai |
| Loss | CE; CE + sel; CE + CF + sel | Loss nào dạy được phụ thuộc liên chunk |
| Block depth | $N=1,2,3,4$, giữ $g,k_D,k_S,d$ | Lợi ích biên của từng block |
| Global depth | $(N,g)=(1,4)$ và $(2,2)$ | Pooling lại có ích khi cùng tổng số layer global? |
| Block input for pooling | Block 2 lấy K,V của pooling từ $H^{(0)}$, giữ query fusion và residual từ $H^{(1)}$ | Tác dụng của việc đọc lại token đã nhận global context |
| Weight sharing | Cố định $N,g,k_D,k_S,d$ và buộc các block dùng cùng bộ tham số trong đối chứng | Đóng góp của tham số độc lập ở cùng độ sâu |
| Instruction-only context | Chỉ Q trong nhánh specification, giữ D downstream | Contribution of specification conditioning |
| Repeated full D + global | Lặp full D trên mỗi state chunk chỉ với các D vừa window | So sánh direct local D–S interaction |
| Specification slot sweep | $k_D=4,8,16,32$, giữ $k_S=16$ | Specification bottleneck, độ phủ criteria và chi phí |
| State slot sweep | $k_S=1,2,4,8,16,32$, giữ $k_D=16$ | State pooling bottleneck |
| Fusion access | F1 / F2 / F3 / F3 + anchor (cấu hình chính) / F4 (retrieval), giữ FFN | Độ quan trọng direct global retrieval |
| Token-level FFN | Expansion ratio 0 (bỏ FFN và residual thứ hai), 1, 2, 4 (cấu hình chính) | Chất lượng/latency và số tham số tăng thêm |
| Fusion query position | $\widetilde H_i^{(b-1)}$ / $\widetilde H_i^{(b-1)}+e_{\mathrm{chunk},i}^{S,(b)}$ (cấu hình chính); giữ cùng memory, residual và FFN | Tác dụng của chunk identity trong query |
| Question prefix | Cap khác nhau, full Q luôn trong D | Long-question handling |
| No question concat | Giữ D, conditioning và same state boundaries | Tác động q trước pooling |
| Ordinary state pooling | Query $Q_S$ thay cho conditioned query; giữ q, D, global/fusion | Tác động O/R trước pooling |
| Specification position trong conditioning | Dùng $Z^D$ raw cho query conditioning, giữ $\widetilde Z^D$ trong global Transformer | Lợi ích của thứ tự specification trước state pooling |
| Unified context | q lặp, O/R/S unified, own-slot fusion | Trade-off tách stream |

Huấn luyện riêng từng cấu hình. Giữ cố định backbone, dữ liệu, số optimizer updates, ngân sách, tokenizer và tập đánh giá. So sánh các block độc lập với đối chứng dùng chung trọng số ở cùng số vòng giúp giữ gần tương đương số phép tính. Báo riêng số tham số trainable và bộ nhớ. Hai cấu hình có cùng $Ng$ vẫn khác số lần pooling và fusion, nên cần đo thêm latency thực tế.

Tái huấn luyện/reproduce LEAN, LLMLingua-2 và local token classifier trên cùng training split của HiDCC (project labels theo scoring granularity và document alignment thích hợp). Báo riêng checkpoint public vs same-data training. So sánh kiến trúc chỉ ở matched tokenizer/budget khi khả thi, giữ cả downstream model và evaluation cohort. Đây là control cần thiết để phân biệt kiến trúc với domain adaptation.

Đối chứng global disabled dùng mask cross-state attention và ngăn relay qua specification thay vì chỉ bỏ module để giữ tham số và local transformations gần tương đương. Full-spec concat có feasibility constraint; chỉ báo trên giao các samples mà D vừa local window, hoặc ghi rõ truncation. Khi phân tích biểu diễn và tốc độ, baseline có câu hỏi, schema và output format như HiDCC, so sánh cùng tokenizer state budget khi khả thi.

### 8.4. Metrics

- Decision accuracy categorical, exact match trên set-hard, Brier/TVD cho soft scores.
- Decision Flip Rate; correct→incorrect, incorrect→correct. TVD trên distributions có cùng option IDs.
- Evidence Recall/Precision, all-hop/all-critical-span retention; paired Selection Gap = target retention trừ opposite-target retention. Dùng cùng definition (exact span / aligned tokens), tránh so numeric presence với full semantic evidence.
- State retention theo compressor tokenizer và downstream tokenizer. Input API saving theo usage. Tính total prompt retention riêng vì D không nén.
- Wall-clock compressor latency, downstream latency, end-to-end latency, p50/p95, peak memory, throughput. Đo bootstrap/paired uncertainty theo original ID, paired examples group theo pair_id.
- Đo chênh lệch logit KEEP và DROP trên các span mục tiêu trước Top-K, tỷ lệ đảo hạng đúng khi đổi selector và tỷ lệ giữ đủ chuỗi sau Top-K. Phân tầng theo số chunk chứa bằng chứng và chi phí giữ toàn bộ bằng chứng.

### 8.5. Efficiency profiling protocol

Ghi hardware, encoder checkpoint, dtypes, local window, q cap, number of chunks, $k_D,k_S,N,g$, số tham số toàn mô hình và số tham số trainable, batch size/concurrency, torch/runtime, warmup and measured repeats. Tách preprocessing/tokenization, local encode, specification pooling, specification position embeddings, chọn specification anchors, query conditioning, state pooling/đọc specification theo câu/chọn anchor/global/fusion/FFN theo từng block, head, selection/decode, gateway và downstream request. Dùng cùng hardware và độ dài; CUDA synchronize trước/sau khi timing GPU. Không quy chênh lệch provider latency cho compressor.

Điều kiện để HiDCC giảm độ trễ đầu cuối là

$$
T_{compress}+T_{decision}(D,S')<T_{decision}(D,S).
$$

Benchmark với nhiều deletion budgets và context ranges; khi D chiếm phần lớn total input, state compression chỉ tiết kiệm lượng token hữu hạn. Báo quality–latency Pareto frontier và actual state retention để so sánh công bằng.

---

## 9. Pseudocode triển khai

Mã giả cho một request, lược bỏ batch dimension và padding masks. Khởi tạo mô hình một lần. Mỗi lần gọi constructor trong danh sách tạo một block sở hữu tham số riêng; bước đọc specification theo câu và hai bộ chọn anchor thuộc mô hình và dùng chung. RefinementBlock dùng `k_S` để định hình state slots và nhận số hàng specification `P*k_D` khi ghép embeddings. Trong RefinementBlock, `ffn = nn.Sequential(nn.Linear(d, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d))`, `fusion_norm = nn.LayerNorm(d)` và `ffn_norm = nn.LayerNorm(d)`.

~~~python
class HiDCC(nn.Module):
    def __init__(self, encoder, N=2, g=2, d=768, k_D=16, k_S=16, heads=12,
                 max_spec_chunks=512, anchor_budget=64, spec_anchor_budget=512):
        super().__init__()
        self.encoder = encoder
        self.k_D = k_D
        self.k_S = k_S
        self.Q_D = learned_queries(k_D, d)
        self.Q_S = learned_queries(k_S, d)
        self.spec_pool = MHA(d, heads)
        self.spec_chunk_embedding = nn.Embedding(max_spec_chunks, d)
        self.spec_slot_embedding = nn.Embedding(k_D, d)
        self.condition = MHA(d, heads)
        self.cond_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([
            RefinementBlock(d=d, k_S=k_S, heads=heads, global_layers=g, ffn_dim=4*d)
            for _ in range(N)
        ])
        self.classifier = nn.Linear(d, 2)
        # Sentence-level specification reading and anchor selector, shared by all blocks.
        self.anchor_budget = anchor_budget
        self.sel_norm = nn.LayerNorm(d)
        self.sel_attn = MHA(d, heads)
        self.sent_out = nn.Linear(d, d)  # c_k -> token stream, starts at zero
        nn.init.zeros_(self.sent_out.weight)
        nn.init.zeros_(self.sent_out.bias)
        self.sel_mlp = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1)
        )
        self.anchor_norm = nn.LayerNorm(d)
        # Rule-sentence selector: runs once per request, never sees the state.
        self.spec_anchor_budget = spec_anchor_budget
        self.spec_sel_norm = nn.LayerNorm(d)
        self.spec_sel_mlp = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1)
        )
        self.spec_anchor_norm = nn.LayerNorm(d)

    def select_spec_anchors(self, H_D, spec_segments, n_question):
        # spec_segments: whole rule sentences in flat specification-token coordinates.
        v = self.spec_sel_norm(segment_mean(H_D, spec_segments))  # [n_D, d]
        v_q = self.spec_sel_norm(H_D[:n_question].mean(dim=0))    # question tokens come first in D
        score = self.spec_sel_mlp(torch.cat([v, v_q.expand_as(v)], dim=-1)).squeeze(-1)
        # Best score first; one budget for the whole request.
        picked = greedy_whole_segments_total(score, spec_segments, self.spec_anchor_budget)
        tokens, owner, chunk = expand_tokens(picked, spec_segments)
        weight = 2 * torch.sigmoid(score[owner])[:, None]
        return self.spec_anchor_norm(H_D[tokens]) * weight + self.spec_chunk_embedding(chunk)

    def read_specification(self, H_flat, R_D, segments):
        # segments: whole sentences in flat token coordinates, one chunk each.
        u = self.sel_norm(segment_mean(H_flat, segments))  # [n_seg, d]
        c = self.sel_attn(u, R_D, R_D)                     # [n_seg, d]
        return u, c

    def select_anchors(self, block, H_flat, u, c, segments):
        score = self.sel_mlp(torch.cat([u, c], dim=-1)).squeeze(-1)
        # Best score first; keep a sentence only if it still fits its chunk.
        picked = greedy_whole_segments(score, segments, self.anchor_budget)
        tokens, owner, chunk = expand_tokens(picked, segments)
        weight = 2 * torch.sigmoid(score[owner])[:, None]
        anchors = self.anchor_norm(H_flat[tokens]) * weight
        anchors = anchors + block.state_chunk_embedding(chunk) + block.stream_embedding.weight[1]
        return anchors, score  # score feeds the selector loss during training

    def forward(self, D_ids, S_ids, q, segments, spec_segments, n_question, W=512):
        D_chunks = split_contiguous(D_ids, W - 2)
        S_chunks = split_with_indices(S_ids, W - len(q) - 3)

        P = len(D_chunks)
        if P > self.spec_chunk_embedding.num_embeddings:
            raise ValueError("Specification exceeds chunk capacity")
        Z_D, H_D = [], []
        for Dp in D_chunks:
            t, pos = build_single_input(Dp)
            HD = self.encoder(t)[pos]
            Z_D.append(self.spec_pool(self.Q_D, HD, HD))
            H_D.append(HD)
        H_D = torch.cat(H_D, dim=0)  # [U, d], raw specification tokens
        Z_D = torch.stack(Z_D, dim=0)  # [P, k_D, d]
        chunk_ids = torch.arange(P, device=Z_D.device)
        slot_ids = torch.arange(self.k_D, device=Z_D.device)
        Z_D_pos = (Z_D + self.spec_chunk_embedding(chunk_ids)[:, None, :]
                   + self.spec_slot_embedding(slot_ids)[None, :, :])
        Z_D_pos = Z_D_pos.flatten(0, 1)  # [P*k_D, d]
        # Specification memory: slots and chosen rule sentences, shared by all blocks.
        A_D = self.select_spec_anchors(H_D, spec_segments, n_question)
        R_D = torch.cat([Z_D_pos, A_D], dim=0)  # [P*k_D + at most 512, d]
        Q_hat = self.cond_norm(
            self.Q_S + self.condition(self.Q_S, Z_D_pos, Z_D_pos)
        )

        H, indices = [], []
        for Si, idx in S_chunks:
            t, state_pos = build_pair_input(q, Si)
            H.append(self.encoder(t)[state_pos])
            indices.append(idx)

        for block in self.blocks:
            Z_S = [block.state_pool(Q_hat, Hi, Hi) for Hi in H]
            Z = torch.cat([Z_D_pos, *Z_S], dim=0)
            # Pass specification slot count P*k_D; state uses k_S slots/chunk.
            # Uses block.state_chunk_embedding for state slot positions.
            # Stream type for both branches; chunk/slot positions for state only.
            Z = block.add_stream_and_state_embeddings(Z, P*self.k_D, len(S_chunks))
            G = block.global_transformer(Z)
            lengths = [Hi.shape[0] for Hi in H]
            H_flat = torch.cat(H, dim=0)
            # Each sentence reads the specification memory, not all specification tokens.
            u, c = self.read_specification(H_flat, R_D, segments)
            anchors, _ = self.select_anchors(block, H_flat, u, c, segments)
            # Every token of sentence k receives the same projected c_k.
            H_tilde = H_flat + self.sent_out(c)[segments.token_owner]
            # Every state token reads slots and anchors; no specification tokens here.
            R = torch.cat([G, anchors], dim=0)
            chunk_ids = torch.arange(len(H), device=H_flat.device)
            chunk_pos = torch.repeat_interleave(
                block.state_chunk_embedding(chunk_ids),
                torch.tensor(lengths, device=H_flat.device), dim=0,
            )
            # Pre-norm fusion and FFN.
            X = H_tilde + block.fusion(block.fusion_norm(H_tilde + chunk_pos), R, R)
            H_out = X + block.ffn(block.ffn_norm(X))
            H = list(H_out.split(lengths, dim=0))

        logits = self.classifier(torch.cat(H, dim=0))
        return restore_source_order(logits, indices, len(S_ids))


def compress(model, request, rho):
    D, S = extract_original_fields(request)
    Q, O, R = parse_specification(D)
    q = tokenize_question(Q)[:128]
    D_text = serialize_full_specification(Q, O, R)  # question first
    D_ids, D_offsets = tokenize_specification(D_text)
    S_ids, offsets = tokenize_state(S)
    budget = len(S_ids) - floor(rho * len(S_ids))
    if budget == len(S_ids):
        return request
    if not len(D_ids):
        raise ValueError("Empty specification")
    segments = split_sentences(S, offsets, chunk_size=512 - len(q) - 3, limit=64)
    spec_segments = split_sentences(D_text, D_offsets, chunk_size=512 - 2, limit=64)
    n_question = count_question_tokens(D_offsets, Q)
    logits = model(D_ids, S_ids, q, segments, spec_segments, n_question)
    scores = logits.softmax(dim=-1)[:, KEEP]
    mask = top_budget_mask(scores, budget, tie_break="original_index")
    S_prime = reconstruct_from_source(S, S_ids, offsets, mask)
    return rebuild_request(request, original_spec=D, new_state=S_prime)
~~~

Fusion trong pseudocode dùng chung toàn bộ K,V. Khi triển khai trên state dài, có thể chia query theo nhóm chunk và tái sử dụng K,V đã chiếu trong block, kết hợp SDPA và chạy FFN theo cùng nhóm query. Với dữ liệu có ràng buộc cấu trúc, thay `top_budget_mask` bằng bộ chọn theo span ở §4.6. Khi training, dùng logits trả về từ `forward` và điểm câu của từng block để tính ba loss ở §7.2.

**Sanity checks**

- Kiểm tra số token mỗi đầu vào không vượt $W$, mỗi chỉ số state xuất hiện một lần và logits có shape $L\times2$. Không gán nhãn cho prefix, specification, special tokens hay padding.
- Kiểm tra các tập tham số của từng cặp block không giao nhau. Kiểm tra gradient của state pooling, global Transformer, fusion và FFN tại từng block trên batch có nhãn.
- Xác nhận encoder chạy một lần trên mỗi chunk, $Z^D$, $\widetilde Z^D$, $R^D$ và $\widehat Q_S$ được tạo một lần, specification position embeddings không được cộng lại trong block, state pooling chạy $N$ lần trên mỗi chunk. Mọi block trả lại đúng $L$ vị trí. Kiểm tra query của fusion dùng chunk embedding từ đúng bảng của state slots trong block, mỗi token nhận đúng chunk ID và residual lấy $\widetilde H_i^{(b-1)}$ trước chuẩn hóa. Kiểm tra fusion nhận đúng $J_R$ hàng K,V cho mỗi token, dùng cùng memory trong một block và kết quả xử lý từng nhóm query khớp với xử lý toàn bộ query ở chế độ đánh giá.
- Kiểm tra lúc khởi tạo, logits khi bật và tắt phép cộng $c_k$ trùng nhau trong sai số số học, và $W_{\mathrm{s}}$ nhận gradient khác 0. Sau vài bước huấn luyện, đổi criteria mà giữ nguyên question và state phải làm $\widetilde H$ thay đổi. Kiểm tra mọi token trong một câu nhận cùng vector cộng thêm và bộ nhớ fusion không chứa hàng nào từ $H^D$.
- Kiểm tra $R^D$ có $Pk_D+|\mathcal A^D|$ hàng với $|\mathcal A^D|\le B_D$, không đổi khi thay state, và chứa toàn bộ token của $D$ khi $U\le B_D$. Kiểm tra câu luật được chọn không bị cắt và $\mathrm{MLP}_{\mathrm{D}}$ nhận gradient khác 0.
- Kiểm tra các câu phủ kín state, không chồng lấn và không vượt ranh giới chunk; tổng anchor mỗi chunk không quá $A$ token; câu được chọn không bị cắt. Kiểm tra bộ chọn nhận gradient từ cả loss chính và loss phụ.
- Kiểm tra không có hàng attention bị che toàn bộ, không đọc chéo request và không rò rỉ thông tin ở các đối chứng causal. Xác nhận $D$ nguyên vẹn, thứ tự nguồn của $S'$ và ngân sách sau khi dựng lại văn bản.

## 10. Risks và research positioning

| Risk | Hướng kiểm chứng |
|---|---|
| q repetition tăng local positions/M | Profile prefix length và matched boundaries |
| Full Q suffix chỉ tới state qua slot và anchor của specification | Long question handling, OpenRubric |
| Một vector cho cả câu làm mất điều khoản chính xác | Cặp đổi tiêu chí, so với đối chứng từng token đọc specification, phân tầng theo độ dài $D$ |
| Bộ chọn bỏ sót câu luật quyết định, và câu bị bỏ không nhận gradient | Đo tỷ lệ câu luật quyết định nằm trong $\mathcal A^D$ theo độ dài $D$, so với bộ chọn có nhãn và oracle |
| Mô hình tìm điều khoản theo vị trí thay vì nội dung | Chuyển điều khoản tới đầu, giữa, cuối $D$; huấn luyện với vị trí ngẫu nhiên |
| Nhiều điều khoản cùng áp dụng, vượt ngân sách $B_D$ | Quét $B_D$, phân tầng theo tổng độ dài các điều khoản áp dụng |
| Vector câu không đủ rõ để tìm đúng điều khoản trong $R^D$ | Xem trọng số Sentence–Spec attention trên điều khoản gold, thử câu thiếu chủ thể |
| Phản ứng với tiêu chí được học muộn | Theo dõi nhóm specification switch theo epoch, tăng số epoch |
| Conditioned pooling dư thừa sau concat | Ordinary pooling ablation |
| Remote state lost qua state slots | Verbatim anchors; đo all-hop retention khi có và không có anchor |
| Bộ chọn bỏ sót câu quan trọng | Đo anchor recall trên token KEEP và span đổi nhãn, so với anchor oracle |
| Câu dài hơn 64 token bị chia, hoặc văn bản không có dấu câu | Quét $A$, thử trên JSON, log và văn xuôi dài |
| Counterfactual loss chỉ học mẹo của dữ liệu tổng hợp | Đánh giá trên benchmark tự nhiên và template chưa thấy khi train |
| Kết quả dao động theo seed | Lặp lại ít nhất 3 seed cho cấu hình chính và đối chứng |
| Fusion query thiếu thông tin chunk nguồn | Ablation chunk-aware query, đo evidence retention khi hoán đổi vị trí chunk |
| P/M lớn làm fusion đắt, chi phí anchor tăng bậc hai theo $L$ | Tái sử dụng K,V, chia nhóm query, dùng SDPA; đặt trần tổng số anchor; đo theo độ dài D/S |
| JSON/entity-value bị đứt | Structure-aware span retention và parse checks |
| Domain shift/training mismatch | Same-data baselines, grouped split |
| Decision capacity/budget mismatch | Original/Oracle controls, actual budgets |
| Downstream D vẫn dài | Report total prompt savings riêng |
| Các block chỉ lặp lại cùng thông tin | Đo lợi ích biên theo $N$ và đối chứng dùng $H^{(0)}$ cho pooling ở block 2 |
| Trọng số độc lập làm tăng bộ nhớ và nguy cơ overfit | Theo dõi train/validation gap, số tham số và peak memory theo $N$ |
| FFN tăng compute và activation memory trên toàn state | Profile FFN theo độ dài state, xử lý theo nhóm chunk, ablation expansion ratio |
| Token mất chi tiết qua nhiều lần fusion | Đo recall của ID, giá trị và phủ định theo độ sâu, thử gated residual |

HiDCC kết hợp question-conditioned local encoding, full specification, nhiều lần tổng hợp state, đọc tiêu chí theo câu từ bộ nhớ specification rút gọn và trao đổi câu nguyên văn giữa các chunk. Mục tiêu thực nghiệm là xác định liệu mỗi lần đọc lại token có giúp giữ đủ bằng chứng cho quyết định hay không, với mức tăng chi phí nào. Lợi ích triển khai còn phụ thuộc tỷ trọng của $D$ trong toàn bộ request vì mô hình chỉ nén $S$.

---

## References và dữ liệu thực nghiệm

- [KLTN benchmark runs](https://github.com/thanhvinh0702/KLTN/tree/main/runs)
- [MMdM benchmark](https://github.com/mmdm-benchmark/mmdm)
- [DC-Bench dataset](https://huggingface.co/datasets/dc-bench-memory/dc-bench)
- [OpenRubric-v2](https://huggingface.co/datasets/OpenRubrics/OpenRubric-v2)
- [MuSiQue](https://github.com/stonybrooknlp/musique), [MiniMuSiQue](https://huggingface.co/datasets/morph-labs/MiniMuSiQue)
- [BABILong](https://arxiv.org/abs/2406.10149), [bAbI](https://arxiv.org/abs/1502.05698), [BABILong dataset](https://huggingface.co/datasets/RMT-team/babilong)
- [LongReason](https://arxiv.org/abs/2501.15089)
- [ContractNLI](https://stanfordnlp.github.io/contract-nli/)

- [Archived KLTN snapshot](https://github.com/thanhvinh0702/KLTN/tree/2c41ec032de7fcff3836adc0dd0ae5d826eb0a90)

