# HCC-Dual — Hierarchical Cross-Chunk Prompt Compression for System One Models

**Đề xuất kiến trúc — 25/12/2026**

## Executive summary

Các pilot cho thấy ba động lực chính:

- **Cross-chunk dependency.** Synthetic Backward (50 counterfactual pairs) đạt Original 84%, LEAN 57%, LLMLingua-2 62%, Oracle 100%. Hai baseline không thay đổi việc giữ/bỏ hai target records khi remote selector thay đổi. Global ranking không tự cung cấp remote semantics cho local scores.
- **Full specification.** MMdM full có 1.224/5.448 full specifications vượt 512 tokens, nhưng chỉ 3 questions vượt 512 và 17 vượt 128. Options/criteria thường là phần dài. Vì thế encode specification riêng, lặp question ngắn vào state chunk, tránh lặp toàn bộ D và tránh bỏ options/criteria.
- **Decision-critical evidence.** BABILong Oracle Evidence đạt 94%, Oracle Facts 66%, Original 41%, LEAN 33%. Chọn đúng supporting evidence có thể giảm nhiễu, không chỉ giữ thật nhiều facts.
- **Task mix.** LEAN tốt hơn LLMLingua-2 trên LongReason, kém hơn trên MMdM-long aggregate nhưng khá ổn trong Tool-Mind pilot. Không quy toàn bộ suy giảm cho local chunking hoặc domain shift.

HCC-Dual dùng full specification stream, shared local encoder, question-conditioned state representations, learnable specification pooling, specification-conditioned state pooling, joint bidirectional global Transformer, và token-level fusion đọc all global D slots + own state slots. Giữ conditioned state pooling trong kiến trúc chính để bảo toàn thiết kế gốc; đánh giá ordinary state pooling như ablation để xem nó còn cần thiết sau question concat hay không.

Giai đoạn architecture chỉ huấn luyện supervised KEEP/DROP mask. Decision Flip Rate, TVD, accuracy và latency dùng để đánh giá; decision-level optimization là hướng tiếp theo. Các pilot là baseline/oracle đã chạy, không phải kết quả HCC-Dual.

---

## 1. Problem formulation

### 1.1. Input và output

Cho một decision request:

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

Model dự đoán mask nhị phân trên state gốc:

$$
p_j=f_\theta(D,S)_j,\quad m_j\in\{0,1\},\quad S'=(s_j:m_j=1,\ j\text{ theo thứ tự gốc}).
$$

Input cho downstream decision model là $[D;S']$. Tên, ID, option order, criteria, instruction và schema của $D$ được truyền nguyên vẹn qua adapter. Việc serialize $D$ thành context của compressor không làm thay đổi request downstream. Các token trong $D$ không nằm trong loss hay compression budget của state.

Với deletion ratio $\rho\in[0,1]$, ngân sách giữ state tokens là:

$$
B_S=L-\lfloor \rho L\rfloor.
$$

Nếu có các span bắt buộc bảo toàn cấu trúc, giữ chúng trước rồi trừ chi phí khỏi $B_S$. Khi tổng chi phí bắt buộc vượt budget, báo rõ budget infeasible hoặc áp dụng quy tắc nới budget đã khai báo. Không coi input-token saving toàn API là tỷ lệ state compression. Specification cố định có thể chiếm phần lớn input.

### 1.2. Research questions

- **RQ1.** Global cross-chunk interaction trước token scoring có cải thiện joint evidence retention trên long state và remote specification không?
- **RQ2.** Question-conditioned local encoding kết hợp full specification stream có cải thiện lựa chọn evidence so với instruction-only local compression không? Hiệu quả thay đổi thế nào theo độ dài và vị trí của specification?
- **RQ3.** HCC-Dual đạt trade-off evidence quality, decision accuracy, compression ratio, latency và peak memory ra sao so với baseline?
- **RQ4.** Memory slots và local-to-global fusion bảo toàn thông tin định danh, quan hệ, cấu trúc và evidence phân tán đến mức nào?

---

## 2. Preliminary experiments và empirical motivation

### 2.1. Tóm tắt pilot

Bảng tổng hợp dưới đây là các kết quả đã chạy trước khi đề xuất HCC-Dual. Cấu hình nominal thường là loại bỏ 50% state. Actual retention, downstream checkpoint, task semantics và quy mô mẫu không đồng nhất giữa các benchmark. So sánh trong từng dòng, tránh suy kết luận từ việc cộng accuracy qua các tập.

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

- **Empirical fact mạnh nhất:** 22,47% D >512 nhưng question gần như luôn ngắn. Việc đưa toàn bộ D vào mỗi 512-token window không khả thi ở các samples này, còn lặp question ngắn khả thi với phần lớn dataset. HCC-Dual có cơ sở thiết kế để encode full D riêng và concat q tại state.
- **Performance evidence có điều kiện:** D dài hơn đi kèm flip/TVD cao hơn, nhưng accuracy loss không tăng đơn điệu. Difference-in-loss CI bao gồm 0. D dài + S dài là failure region rõ nhất; Tool Skill Selection one-passage D>4.096 tạo diagnostic cho vấn đề conditioning mà không cần cross-state chunking.
- **Không claim causal superiority:** LEAN wrapper không đọc options/criteria ở mọi length; task category, state length, sentence granularity, empty-state behavior, actual budgets và gateway failures là confounds. Long D không tự động gây failure. HCC-Dual cũng chưa được chạy.
- **Controlled test cần bổ sung:** cùng backbone/training data, exact state budget và fixed state chunking; giữ D downstream không đổi. So sánh compressor question-only, full-spec stream, no question concat, no conditioned pooling và no inter-state global. Tạo pairs giữ S và Q, thay option/criterion quyết định evidence; đo KEEP-score shift và all-critical-span recall. Để kiểm tra length effect riêng, thêm irrelevant option descriptions/criteria đã xác minh không làm đổi gold/evidence; kiểm tra trên cùng task category.
- **Efficiency:** nếu D rất dài, chỉ nén S có thể tiết kiệm rất ít downstream tokens. Đo latency cả compressor lẫn downstream; không kỳ vọng HCC-Dual giải quyết trực tiếp overhead của D.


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

HCC-Dual đưa global interaction vào trước token scoring, nên token scores có khả năng phụ thuộc remote state và remote options/criteria. Tính chính xác phụ thuộc thông tin còn được biểu diễn trong pooled slots.

### 3.2. Full decision-specification conditioning

Mục tiêu là sử dụng toàn bộ nội dung định nghĩa decision. Độ dài của question, options, criteria và state được phân biệt khi đánh giá. Với MMdM, question thường ngắn; options/criteria chiếm phần lớn specification dài. HCC-Dual encode full D bằng nhánh riêng thay vì lặp toàn bộ D trước từng state chunk. Chỉ lặp question prefix q.

Đối với long question, toàn bộ Q vẫn ở nhánh specification; suffix vượt prefix budget có đường tới conditioned pooling và fusion qua specification slots. Việc tiếp nhận đủ token không đồng nghĩa với việc có thể suy luận hoàn hảo qua memory bottleneck. Cần đo conditioned evidence retention tương ứng.

### 3.3. Efficiency

System One yêu cầu low latency. HCC-Dual hướng tới pretrained encoder nhỏ, local batches có kích thước hữu hạn, global attention chỉ trên slots và fusion cho mỗi state token đọc all global specification slots cùng own global state slots. Cần báo cáo cả state token saving, total prompt saving, compressor latency, end-to-end latency và memory. Số attention interactions là phân tích lý thuyết; tốc độ thực tế phụ thuộc hardware và triển khai.

### 3.4. Liên hệ trực tiếp giữa pilot và kiến trúc

| Quan sát | Cơ chế | Controlled test |
|---|---|---|
| Question thường ngắn | Concat q trước local encoding S | Bỏ prefix, giữ full D và same state boundaries |
| Options/criteria dài, bị wrapper bỏ qua | Full D stream + conditioned pooling + direct Gᴰ fusion | Full D vs question-only compressor input |
| Remote selector thay đổi target | Joint global bidirectional Transformer | Paired score shift và masked global |
| Oracle Evidence tốt hơn Oracle Facts | Supervised decision-critical evidence selection | Joint evidence recall, oracle controls |
| System One cần low overhead | Shared encoder và k slots/chunk | Matched budget, same hardware E2E latency |

Question concat giúp trước pooling, specification-conditioned pooling dùng thêm O/R, global Transformer trao đổi slots sau pooling. Các cơ chế khác nhau và phải ablate độc lập. Không đảm bảo khôi phục remote evidence bị mất.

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

Các tài liệu liên quan kế thừa từ research proposal cũ và các trao đổi nghiên cứu. Đây là danh sách định hướng, chưa phải systematic novelty review. Hierarchical attention, pooling và token-level fusion đều có tiền lệ. Đóng góp cần chứng minh bằng thiết kế và evaluation cho decision-conditioned extractive compression, không claim riêng cơ chế global attention là mới.

---

## 4. HCC-Dual architecture
HCC-Dual là extractive prompt compressor dùng lightweight bidirectional encoder cho decision models như TypeSafe Jev. Thiết kế giữ hai nhánh specification/state, bổ sung question-conditioned local encoding ở nhánh state. Toàn bộ specification được giữ nguyên khi gửi downstream. Report tập trung vào architecture và empirical motivation; chưa có kết quả training hoặc benchmark HCC-Dual.

![HCC-Dual architecture](hcc_dual_question_architecture.png)

*Hình 1. Đường xanh lá mới lặp question prefix q vào mỗi state chunk. Đường cam điều chỉnh state pooling queries theo specification slots. Đường xanh dương giữ full state-token representations cho fusion; nét đứt bảo toàn D và original state token IDs.*

### 4.1. Input, chunking và question conditioning

Cho $D=(Q,O,R)$ dài $U$ tokens, state $S$ dài $L$ tokens. Serialize D nguyên vẹn theo question, option IDs/names, descriptions và criteria. Giữ canonical associations giữa options và criteria, không thêm gold answer. Full Q nằm trong D dù Q dài.

Chọn $q=Q_{1:\min(|Q|,b_q)}$, $b_q=128$ (MVP). Q ngắn được lặp đầy đủ, Q dài chỉ lặp prefix. Phần suffix vẫn được encode ở nhánh specification, không bị xóa hoặc chuyển sang compressed state. Giữ D nguyên văn khi gửi Jev.

Gọi local input window $W=512$ gồm specials, $s_D=2$, $s_S=3$ cho BERT single/pair format (xác minh tokenizer thực). Capacities:

$$
c_D=W-s_D,\quad c_S=W-|q|-s_S>0,\quad
P=\lceil U/c_D\rceil,\quad M=\lceil L/c_S\rceil.
$$

$$
D=[D_1;\dots;D_P],\quad S=[S_1;\dots;S_M].
$$

Ceil áp dụng split contiguous non-overlap. Field-aware boundaries có thể tăng số chunks. State mapping giữ original token IDs/indices/offsets. Repeated q, padding, specials không có state index, không tham gia pooling ở state branch hoặc KEEP/DROP. Empty S/keep all bypass; empty D cần explicit null memory/bypass, không all-masked attention. Không truncate D/S âm thầm nếu vượt resource cap.

### 4.2. Shared pretrained local encoder

$$
T_p^D=[\mathrm{CLS};D_p;\mathrm{SEP}],\qquad
H_p^D=\mathrm{Encoder}_\theta(T_p^D)[\mathrm{content\ positions}]\in\mathbb R^{u_p\times d}.
$$

$$
T_i^S=[\mathrm{CLS};q;\mathrm{SEP};S_i;\mathrm{SEP}],
\qquad
H_i^S=\mathrm{Encoder}_\theta(T_i^S)[\mathrm{state\ positions}]\in\mathbb R^{l_i\times d}.
$$

$\sum_p u_p=U$, $\sum_i l_i=L$ (content tokens). Full [q; S_i] tham gia bidirectional self-attention. Chỉ lấy hidden states của original state tokens sau encoder; không lấy repeated question representations khi pooling hay fusion. Q ảnh hưởng local state representation từ các lớp đầu. Hai nhánh share encoder weights; có thể dùng LLMLingua-2 mBERT d=768 hoặc compatible lightweight encoder. Cho phép batching các chunks với attention masks; không cross-document attention. Khi ablate q, giữ cùng state boundaries để cô lập conditioning.

Ba loại query cần phân biệt: q là **token sequence**; $Q_D,Q_S$ là **learnable pooling query banks**; $Q_i$ là **projected token queries** trong fusion.

### 4.3. Specification-conditioned state pooling

Giả sử một chunk chứa cả số lần thắng lẫn điểm tích lũy của từng người chơi. Với cùng một state, câu hỏi về người thắng nhiều nhất và câu hỏi về người có tổng điểm cao nhất cần giữ các trường khác nhau. HCC-Dual đưa thông tin từ specification vào **trước khi** rút mỗi state chunk xuống $k$ slot. Lợi ích của bước này cần được kiểm chứng trên các cặp giữ nguyên state và thay đổi tiêu chí.

Hai nhánh có hai bộ query học được riêng biệt $Q_D,Q_S\in\mathbb{R}^{k\times d}$. Trong cấu hình dùng để tính chi phí ở §6, hai nhánh dùng chung các phép chiếu của attention pooling $\mathrm{MHA}_{\mathrm{pool}}$. Khối điều chỉnh query $\mathrm{MHA}_{\mathrm{cond}}$ có bộ phép chiếu riêng. Mỗi phép multi-head attention (MHA) dưới đây nhận lần lượt query, key và value, bao gồm cả phép chiếu đầu ra.

#### 4.3.1. Tạo các slot của specification

Mỗi chunk $D_p$ dùng cùng $Q_D$ để đọc các token hợp lệ của chính nó. Nhánh này không nhận thông tin từ state ở giai đoạn pooling.

$$
Z_p^D=\mathrm{MHA}_{\mathrm{pool}}(Q_D,H_p^D,H_p^D)
\in\mathbb{R}^{k\times d},\qquad
Z^D=[Z_1^D;\ldots;Z_P^D]\in\mathbb{R}^{Pk\times d}.
$$

Giữ toàn bộ $Pk$ slot cho cả bước điều chỉnh query và Joint Global Transformer. $Z^D$ được tạo trước khi hai nhánh trao đổi thông tin. $G^D$ ở §4.4 là các slot sau khi đã trao đổi thông tin.

#### 4.3.2. Điều chỉnh query của state theo specification

Dùng $Q_S$ làm query và toàn bộ $Z^D$ làm key và value. Kết nối residual giữ thành phần học được ban đầu của $Q_S$.

$$
\begin{aligned}
\Delta Q_S &= \mathrm{MHA}_{\mathrm{cond}}(Q_S,Z^D,Z^D),\\
\widehat Q_S &= \mathrm{LayerNorm}_{\mathrm{cond}}(Q_S+\Delta Q_S)
\in\mathbb{R}^{k\times d}.
\end{aligned}
$$

Tính $\widehat Q_S$ **một lần cho mỗi cặp state và specification** rồi dùng chung cho $M$ state chunks. Mỗi head có ma trận attention $k\times(Pk)$. Khi xử lý nhiều tài liệu cùng lúc, query của mỗi tài liệu chỉ đọc các slot specification thuộc tài liệu đó.

#### 4.3.3. Tóm tắt từng state chunk

$$
Z_i^S=\mathrm{MHA}_{\mathrm{pool}}(\widehat Q_S,H_i^S,H_i^S)
\in\mathbb{R}^{k\times d},\qquad i=1,\ldots,M.
$$

Mỗi chunk cung cấp key và value riêng cho cùng bộ query $\widehat Q_S$. Khi giữ nguyên $S$ và $q$ nhưng thay đổi options/criteria trong $D$, các token local $H_i^S$ vẫn giữ nguyên ở chế độ đánh giá, còn các slot $Z_i^S$ có thể thay đổi ngay tại bước pooling. Fusion ở §4.5 sử dụng lại $H_i^S$ để cập nhật từng token.

| Bước | Query | Key và value | Attention mỗi head | Đầu ra |
|:---|:---|:---|:---|:---|
| Pooling từng specification chunk | $Q_D$ | $H_p^D$ | $k\times u_p$ | $k\times d$ |
| Điều chỉnh query một lần | $Q_S$ | $Z^D$ | $k\times(Pk)$ | $k\times d$ |
| Pooling từng state chunk | $\widehat Q_S$ | $H_i^S$ | $k\times l_i$ | $k\times d$ |

Loại padding và special tokens khỏi key/value khi pooling. Bỏ qua các chunk rỗng trước khi tạo slot. Với batch nhiều tài liệu, dùng mask cho các slot đệm. Thông tin về thứ tự chunk được bổ sung ở §4.4. Bước điều chỉnh query ở trên đọc nội dung các slot và chưa có vị trí tuyệt đối của từng chunk. Nếu thứ tự phương án quan trọng, có thể thử thêm embedding vị trí vào key của bước này.

**Ablation.** Dùng ordinary learnable state pooling bằng cách đặt $\widehat Q_S=Q_S$. Kiểm tra lợi ích tăng thêm của O/R conditioning sau khi q đã condition local state representations. Nếu q thay đổi, cả $H_i^S$ cũng có thể thay đổi.

**Giới hạn.** Một chi tiết đã mất trong $Z^D$ không thể hướng dẫn bước pooling state. Với $k$ nhỏ, các query cũng có thể tập trung vào cùng một trường. Đo độ phủ của ID, giá trị, phủ định và ngoại lệ theo $k$ trên các cặp thay đổi tiêu chí.

### 4.4. Joint Global Cross-Chunk Transformer

Concatenate:

$$
Z=[Z_1^D;\ldots;Z_P^D;Z_1^S;\ldots;Z_M^S]
\in\mathbb{R}^{N\times d},\quad N=(P+M)k.
$$

Thêm positional/structural embeddings:

$$
z_{i,a}^{\prime}=z_{i,a}+e_{\mathrm{stream}}
+e_{\mathrm{chunkpos}(i)}+e_{\mathrm{slot}(a)}+e_{\mathrm{field}(i,a)},
$$

field embedding tùy chọn; nếu một chunk chứa nhiều fields thì cần khai báo mapping/encoding chứ không gán một nhãn sai cho cả chunk. Use stream identity, chunk relative/absolute position và slot ID trong MVP; vị trí local token resets không đủ phân biệt chunk position.

$$
G=\mathrm{Transformer}_{global}(Z^\prime).
$$

Có thể dùng bidirectional self-attention 2 layers. Output $G\in\mathbb{R}^{N\times d}$ được split thành $G^D$ (all specification slots) và $G_i^S$ (state slots tương ứng từng chunk). Sequence length $N$ thay đổi theo input; Transformer yêu cầu embedding dimension tương thích, không bắt buộc N cố định. Batch nhiều documents bằng padding/mask riêng; tránh cross-document attention, và chọn positional method có capacity phù hợp length test.

Sau global self-attention, $G_i^S$ có khả năng chứa thông tin liên chunks và specification. Điều này là **capacity**, không đảm bảo model tự học quan hệ cần thiết nếu training labels không khuyến khích.

### 4.5. Token-level Context Fusion

Trong state chunk $i$, ta cần một representation enriched cho **mỗi state token**. Giữ:

$$
Q_i=H_i^SW_Q,\qquad H_i^S\in\mathbb{R}^{l_i\times d}.
$$

Memory của chunk:

$$
E_i=[G^D;G_i^S]\in\mathbb{R}^{(Pk+k)\times d},\qquad
K_i=E_iW_K,\quad V_i=E_iW_V.
$$

Global specification memory được dùng chung cho mọi state chunk; own global state slots thay đổi theo $i$. $W_Q,W_K,W_V$ là các learned projections riêng. Trong multi-head attention, mỗi head có $d_h=d/h$, softmax theo các memory positions:

$$
A_i^h=\mathrm{softmax}\left(\frac{Q_i^h(K_i^h)^\top}{\sqrt{d_h}}\right),
\qquad
\Delta H_i=\mathrm{Concat}_h(A_i^h V_i^h)W_O.
$$

Attention matrix từng head có shape $l_i\times(Pk+k)$, output fusion có $l_i$ rows. **Output sequence length bằng Query length**: local state tokens là Queries để nhận một updated representation/token. Nếu global summaries làm Queries thì output có số rows bằng summaries, không đủ để directly score every original state token.

Residual path:

$$
\widetilde H_i^S=\mathrm{LayerNorm}(H_i^S+\Delta H_i).
$$

Có thể thử $\mathrm{LN}(H_i^S+\alpha\Delta H_i)$ hoặc gated residual/zero-init output projection để hạn chế phá pretrained local representations lúc khởi tạo. Với architecture có pretrained head, kiểm tra behavior khi residual gate gần 0; LayerNorm vẫn có thể đổi distribution. Attention weights **không phải** KEEP scores, chỉ định hướng tổng hợp memory. Classification head học cách dùng fused features.

**Các phép thử về phạm vi truy cập bộ nhớ của fusion**

| Phép thử | Memory | Per-head matrix (mỗi chunk) | Ý nghĩa |
|:---|:---|:---|:---|
| F0 | Không fusion | — | Đối chứng để đo đóng góp của fusion |
| F1 | $G_i^S$ | $l_i\times k$ | Global context gián tiếp |
| F2 (HCC-Dual) | $[G^D;G_i^S]$ | $l_i\times(Pk+k)$ | Đọc trực tiếp toàn bộ slot specification và slot của chunk hiện tại |
| F3 | $[G^D;G^S]$ | $l_i\times N$ | Direct access toàn global summaries |
| F4 | $[G_i^S;G^D;G_{\mathrm{retrieve}}^S]$ | $l_i\times(Pk+k+rk)$ | Thử truy xuất thêm $r$ chunk liên quan |

HCC-Dual dùng F2. Trong phép thử F1, thông tin từ $D$ vẫn đi qua $\widehat Q_S$ ở bước pooling và qua global Transformer. So sánh F1 với F2 giúp đo lợi ích của việc đọc trực tiếp $G^D$ tại fusion. So sánh F2 với F3 cho biết liệu token có cần đọc trực tiếp slot của các state chunk khác hay không. Nếu cần, F4 cho phép thử truy xuất một số chunk để giới hạn chi phí.

### 4.6. Token classification và output mask

$$
\ell_{ij}=W_c\widetilde h_{ij}+b_c,\quad
W_c\in\mathbb{R}^{2\times d},\quad
p_{ij}=\mathrm{softmax}(\ell_{ij})_{\mathrm{KEEP}}.
$$

Head có $2d+2$ parameters, không phụ thuộc input length. Hoặc dùng một logit + sigmoid; cần thống nhất trong baselines.

Flatten valid state content positions bằng original-token mapping; scores có độ dài $L$. Top-K selection với $B$ là target keep budget, khôi phục source order:

$$
m_j=\mathbf{1}[j\in\mathrm{TopK}(p,B)].
$$

Mask là $L$ chứ không phải $N$; output compressed state gồm source tokens tương ứng. Không chọn padding/specials. Giữ mapping và decode/reconstruct bằng original source offsets nếu tokenizer word/subword logic yêu cầu. Với whole-word/span selection, chọn theo cost của unit, có thể không đạt chính xác B; báo cáo actual lengths. Nếu overlapping chunks, aggregate duplicate original positions (max/mean là ablation) trước ranking; không double-count tokens.

---

## 5. Worked example và MVP

Ví dụ state 65.536 tokens, D 4.096 tokens, q 32 tokens, W 512, d 768, k 4, local 12 layers, global 2 layers. Không tính markers ngoài các lengths. Với specials 2/3:

| Tensor / quantity | Value |
|---|---:|
| Spec capacity / chunks | 510 / 9 |
| State capacity / chunks | 477 / 138 |
| Last spec input (16 + 2) | 18 |
| Last state input (187 + 32 + 3) | 222 |
| Tổng local encoded positions (không pad) | 74.480 |
| Repeated q positions | 4.416 |
| Hᴰ mỗi chunk | u_p × 768 |
| Hˢ mỗi chunk | l_i × 768 |
| Zᴰ all slots | 36 × 768 |
| Conditioned state query | 4 × 768 |
| Zˢ | 138 × 4 × 768 |
| Global memory N | 588 × 768 |
| Fusion K,V mỗi chunk | 40 × 768 |
| Fusion attention mỗi head, full state chunk | 477 × 40 |
| Flat state logits / mask | 65.536 positions |
| State giữ 25% | 16.384 |
| Downstream D + S′ (không overhead) | 20.480 |

MVP: shared mBERT hoặc compatible lightweight encoder, W=512, q cap 128, k=4, 12 heads, 2 global layers, 1 fusion layer, BF16, local batch 16, keep rates 50%/25%. Thử k=1/2/4/8/16/32, q cap 32/64/128/256, encoder freeze/unfreeze. Không coi đây là tuned hyperparameters.

## 6. Computational complexity và efficiency

Đặt $a$ local depth, $g$ global depth, $N=(P+M)k$, $t_p=u_p+s_D$, $v_i=l_i+|q|+s_S$.

Attention pair interactions (một head, chưa nhân d):

$$
A_{\mathrm{local}}=a\left(\sum_p t_p^2+\sum_i v_i^2\right),\quad
A_{\mathrm{pool}}=k(U+L),\quad A_{\mathrm{cond}}=Pk^2,
$$

$$
A_{\mathrm{global}}=gN^2,\qquad A_{\mathrm{fusion}}=L(Pk+k).
$$

Attention matmul cost $O(d\sum A)$. Cần cộng projections, FFN, activation compute; local linear/FFN cost $O(ad^2(\sum_p t_p+\sum_i v_i))$. Global FFN/projections $O(gNd^2)$. Fusion có thể reuse projected common Gᴰ thay vì materialize nhiều copies.

| Stage, ví dụ §5 | Pair interactions |
|---|---:|
| Local 12 layers | 456.725.856 |
| Pooling | 278.528 |
| Query conditioning | 144 |
| Global 2 layers | 691.488 |
| Token fusion | 2.621.440 |
| Total | 460.317.456 |
| Dense 69.635 tokens, 12 layers | 58.188.398.700 |
| Dense / HCC-Dual | ~126,4× |

Không padding trong tính toán. Đây là tỷ lệ attention pairs, không phải FLOPs toàn model hay speedup. Dense comparator cần đủ 68K total; sparse/windowed attention và FlashAttention có cost khác. Standard global logits BF16 12 heads khoảng 7,9 MiB/layer; cached state hidden states 96 MiB, chưa gồm weights/other activations/gradients/optimizer. Chunk batching giảm memory inference, training cần đo riêng. 

Full-D concat có thể không vừa W. Unified context + own-slot fusion có chi phí thấp hơn $O(Lkd)$ nhưng không direct access all D slots. HCC-Dual giữ direct access với cost $O(L(P+1)kd)$; P rất lớn có thể là bottleneck. q repetition làm giảm c_S, tăng M. Đo compressor latency, decision latency, end-to-end latency cùng hardware, dtype, warmup và actual budgets. Chỉ có lợi ích latency khi $T_{compress}+T_{decision}(D,S')<T_{decision}(D,S)$. D không nén, nên nếu D chiếm gần hết prompt thì total input saving bị giới hạn.

---

## 7. Supervision và training plan

### 7.1. Data

Dùng supervision trên state positions; question, options, criteria là conditioning context, không có KEEP/DROP label. Nguồn khả dụng:

| Nguồn | Vai trò |
|---|---|
| MMdM / OpenRubric (train split hoặc holdout hợp lệ) | Decision-conditioned relevance, option descriptions, rubric |
| Tool-Mind, ContractNLI | Structured observations, legal evidence spans |
| MuSiQue train | Natural multi-hop supporting evidence |
| BABILong train hoặc sinh từ bAbI train | Gold supporting facts, cross-chunk reasoning |
| Synthetic cross-chunk pairs mới | Controlled remote selector/evidence supervision |

Giữ các test/public pilot và mọi variant của cùng original question/trajectory ngoài training. Group split theo original ID, template family hoặc source question; tránh train trên 100 Synthetic Backward test, MiniMuSiQue evaluation và BABILong 100 pilot. Nếu dùng MMdM chính để đánh giá, giữ hẳn split độc lập; không huấn luyện trên toàn bộ evaluation cohort. Nguồn gold supporting facts có thể được projected thành exact spans; với teacher compression, kiểm tra extractive alignment và dựng lại từ source spans, không thêm token mới ngoài dữ liệu gốc. Downstream validation có thể dùng riêng như kiểm tra chất lượng teacher labels, không đưa decision outputs vào loss ở phase này.

### 7.2. Token loss

$$
\mathcal L_{\mathrm{token}}=-\frac1{|\mathcal V|}
\sum_{j\in\mathcal V}\left[
w_1y_j\log p_j+w_0(1-y_j)\log(1-p_j)
\right].
$$

$\mathcal V$ chỉ gồm valid original state content positions. $y_j$ lấy từ supporting spans hoặc distillation mask. Padding, repeated question, full specification (gồm Q/O/R) và markers đều ignore. Weight theo class frequencies hoặc validation. Global top-budget dùng tại inference; không cần backprop qua top-k với supervised scoring.

Do state labels có thể sparse, báo cáo evidence precision, recall và AUPRC, không chỉ token accuracy. Khi gold evidence dài hơn budget, all-evidence retention = 0 là giới hạn của budget; phân nhóm samples theo gold evidence cost. Vary budget khi đánh giá để tạo accuracy/evidence curves.

### 7.3. Training curriculum

- Khởi tạo pretrained local encoder và init pooling/query conditioning/global/fusion/head. Freeze backbone ở bước thử nghiệm đầu để học adapter modules và kiểm tra gradient; thử unfreeze top layers hoặc full finetune tùy validation.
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

Ablation causal global: mask slot của chunk sau khỏi chunk trước, trong cùng chunk cho phép tương tác bidirectional. Bidirectional global dùng tất cả valid slots. Giữ local encoding, pooling, loss, chunking và budget giống nhau. Với state-token fusion, D slots vẫn được đọc trực tiếp; cần mask D slots không đọc future state, tránh relay qua D làm leak future. Own state slots đọc theo causal mask. Forward/backward là matched intervention trên cùng examples.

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
| HCC-Dual no cross-state global | D slots chỉ đọc D; mỗi state chunk đọc D + own slots, giữ số layer/fusion | Inter-chunk semantic exchange |
| HCC-Dual causal global | Causal state mask + ngăn relay qua D | Lợi ích bidirectional context |
| HCC-Dual full bidirectional | Kiến trúc chính | Chất lượng/latency của proposal |
| Instruction-only context | Chỉ Q trong nhánh specification, giữ D downstream | Contribution of specification conditioning |
| Repeated full D + global | Lặp full D trên mỗi state chunk chỉ với các D vừa window | So sánh direct local D–S interaction |
| $k$ sweep | 1, 2, 4, 8, 16, 32 | Pooling bottleneck |
| Fusion access | Own state slots / all spec + own state slots / all slots | Độ quan trọng direct global retrieval |
| Question prefix | Cap khác nhau, full Q luôn trong D | Long-question handling |
| No question concat | Giữ D, conditioning và same state boundaries | Tác động q trước pooling |
| Ordinary state pooling | Query Q_S thay cho conditioned query; giữ q, D, global/fusion | Tác động O/R trước pooling |
| Unified context | q lặp, O/R/S unified, own-slot fusion | Trade-off tách stream |

Tái huấn luyện/reproduce LEAN, LLMLingua-2 và local token classifier trên cùng training split của HCC-Dual (project labels theo scoring granularity và document alignment thích hợp). Báo riêng checkpoint public vs same-data training. So sánh kiến trúc chỉ ở matched tokenizer/budget khi khả thi, giữ cả downstream model và evaluation cohort. Đây là control cần thiết để phân biệt kiến trúc với domain adaptation.

Đối chứng global disabled dùng mask cross-state attention và ngăn relay qua specification thay vì chỉ bỏ module để giữ tham số và local transformations gần tương đương. Full-spec concat có feasibility constraint; chỉ báo trên giao các samples mà D vừa local window, hoặc ghi rõ truncation. Khi phân tích biểu diễn và tốc độ, baseline có câu hỏi, schema và output format như HCC-Dual, so sánh cùng tokenizer state budget khi khả thi.

### 8.4. Metrics

- Decision accuracy categorical, exact match trên set-hard, Brier/TVD cho soft scores.
- Decision Flip Rate; correct→incorrect, incorrect→correct. TVD trên distributions có cùng option IDs.
- Evidence Recall/Precision, all-hop/all-critical-span retention; paired Selection Gap = target retention trừ opposite-target retention. Dùng cùng definition (exact span / aligned tokens), tránh so numeric presence với full semantic evidence.
- State retention theo compressor tokenizer và downstream tokenizer. Input API saving theo usage. Tính total prompt retention riêng vì D không nén.
- Wall-clock compressor latency, downstream latency, end-to-end latency, p50/p95, peak memory, throughput. Đo bootstrap/paired uncertainty theo original ID, paired examples group theo pair_id.

### 8.5. Efficiency profiling protocol

Ghi hardware, encoder checkpoint, dtypes, local window, q cap, number of chunks, k, global layers, batch size/concurrency, torch/runtime, warmup and measured repeats. Tách preprocessing/tokenization, local encode, pooling, global, token fusion/head, selection/decode, gateway và downstream request. Dùng cùng hardware và độ dài; CUDA synchronize trước/sau khi timing GPU. Không quy chênh lệch provider latency cho compressor.

HCC-Dual chỉ thực sự cải thiện tốc độ hệ thống nếu:

$$
T_{compress}+T_{decision}(D,S')<T_{decision}(D,S).
$$

Benchmark với nhiều deletion budgets và context ranges; khi D chiếm phần lớn total input, state compression chỉ tiết kiệm lượng token hữu hạn. Báo quality–latency Pareto frontier và actual state retention để so sánh công bằng.

---

## 9. Pseudocode triển khai

Mã giả một document, lược bỏ batch dimension, dtype, attention masks và empty-input fallback. Mọi source positions được map về state gốc.

~~~python
D, S = extract_original_fields(request)
Q, O, R = parse_specification(D)
q = tokenize_question(Q)[:128]
D_ids = serialize_full_specification(Q, O, R)
S_ids, offsets = tokenize_state(S)
P_chunks = split_contiguous(D_ids, W - spec_specials)
M_chunks = split_contiguous(S_ids, W - len(q) - pair_specials)

Z_D = []
for Dp in P_chunks:
    t, content_pos = build_single_input(Dp)
    HD = encoder(t)[content_pos]
    Z_D.append(mha_pool(Q_D, HD, HD))
Z_D = concat(Z_D)
Q_hat = condition_norm(Q_S + mha_cond(Q_S, Z_D, Z_D))

Z_S, cached = [], []
for Si in M_chunks:
    t, state_pos, original_idx = build_pair_input(q, Si)
    HS = encoder(t)[state_pos]  # exclude q & specials
    Z_S.append(mha_pool(Q_hat, HS, HS))
    cached.append((original_idx, HS))

Z = add_stream_chunk_slot_embeddings(concat(Z_D, concat(Z_S)))
G = joint_global_transformer(Z)
G_D, G_S = split_spec_state_slots(G, len(Z_D), k)

scores = empty_vector(len(S_ids))
for i, (idx, HS) in enumerate(cached):
    E = concat(G_D, G_S[i])
    fused = fusion_norm(HS + mha_fusion(HS, E, E))
    scores[idx] = keep_probability(fused)
mask = top_budget_mask(scores, budget, tie_break="original_index")
S_prime = reconstruct_from_source(S, S_ids, offsets, mask)
return rebuild_request(request, original_spec=D, new_state=S_prime)
~~~

Sanity checks: assert local lengths <= W, exactly L state scores and each index once; no q/spec targets; no full-masked rows; verify gradients to two streams; compare D byte/field equality; actual budget after decode/retokenize; protect structured spans where needed and log budget infeasibility.

## 10. Risks và research positioning

| Risk | Hướng kiểm chứng |
|---|---|
| q repetition tăng local positions/M | Profile prefix length và matched boundaries |
| Full Q suffix chỉ condition qua D slots | Long question handling, OpenRubric |
| Spec slots mất exact rule | k sweep, paired criterion edit |
| Conditioned pooling dư thừa sau concat | Ordinary pooling ablation |
| Remote state lost qua k slots | All-slot/retrieval fusion ablation |
| P lớn làm fusion đắt | Reuse K/V; long-D latency curves |
| JSON/entity-value bị đứt | Structure-aware span retention và parse checks |
| Domain shift/training mismatch | Same-data baselines, grouped split |
| Decision capacity/budget mismatch | Original/Oracle controls, actual budgets |
| Downstream D vẫn dài | Report total prompt savings riêng |

Hierarchical/global-local attention đã có tiền lệ. Đóng góp dự kiến là tích hợp question-aware local state encoding, full specification stream, condition trước pooling và global-to-local extractive scoring cho lightweight decision compressor. Không claim novelty tuyệt đối, accuracy hay latency khi chưa có evidence của HCC-Dual. Nếu D chiếm phần lớn prompt, nén S không xử lý trực tiếp downstream cost của D. Nén D là bài toán khác có rủi ro đổi decision contract.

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

Sơ đồ đi kèm: [PNG](hcc_dual_question_architecture.png), [SVG](hcc_dual_question_architecture.svg). Giữ cùng thư mục để Markdown hiển thị ảnh.
