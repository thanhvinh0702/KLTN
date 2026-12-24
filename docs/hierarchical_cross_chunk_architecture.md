# HCC-Dual — Hierarchical Cross-Chunk Prompt Compression for System One Models

**Architecture research proposal — 24/12/2026**

**Phạm vi.** Báo cáo trình bày kiến trúc HCC-Dual để nén state theo câu hỏi, phương án và tiêu chí ra quyết định. Nghiên cứu tập trung vào cách giữ bằng chứng khi tóm tắt từng chunk và cách kết nối bằng chứng giữa các chunk. Jev được dùng để đánh giá, không cung cấp tín hiệu huấn luyện cho compressor.

**Nguồn thực nghiệm:** KLTN repository, snapshot [2c41ec032de7fcff3836adc0dd0ae5d826eb0a90](https://github.com/thanhvinh0702/KLTN/tree/2c41ec032de7fcff3836adc0dd0ae5d826eb0a90). Tổng hợp từ [Pilot report](pilot_report.md), [LongReason report](long_reason_report.md), [Cross-benchmark report](cross_benchmark_report.md), prediction logs và code đã audit. Các bảng pilot là số liệu đã có; kiến trúc, FLOPs và VRAM bên dưới là **đề xuất và ước lượng lý thuyết, chưa phải kết quả benchmark của model mới**.

---

## Executive summary

Các lightweight prompt compressors thường dùng pretrained encoder với inference window ngắn rồi chia long input thành các chunks/passages độc lập. Cách này giảm attention cost, nhưng mỗi local scoring head không nhìn thấy thông tin nằm ngoài chunk. Global ranking sau scoring không tự khắc phục giới hạn representation đó. Đối với System One Models, một khó khăn khác là phần input mô tả question, options và criteria có thể dài hơn window của encoder, hoặc không được đưa đầy đủ vào compressor.

Kết quả pilot hiện tại cho thấy:

- Trên LongReason 8k (794 mẫu single-choice; mean API input 5.476 tokens), LEAN vượt LLMLingua-2 +3,78 pp khi xóa mục tiêu 50% và +6,42 pp khi xóa 75%.
- Trên MMDM-long (203 mẫu, 196 single-choice; mean API input 28.787 tokens), chênh lệch đảo thành −4,59 pp và −3,57 pp. Sự đảo chiều tập trung ở agent state tracking và tool skill selection; trong reading comprehension, LEAN vẫn nhỉnh hơn LLMLingua-2. Do đó không thể quy mọi suy giảm cho context length.
- Trong implementation hiện tại, LEAN và Provence chỉ lấy instruction, bỏ phần options/criteria ở trường riêng. LEAN cap instruction 128; Provence cap 256. Trong MMDM-long, 34/203 full specifications vượt 512 tokens, nhưng chỉ 10/203 raw instructions vượt 128 theo LEAN tokenizer. Vấn đề là **incomplete input conditioning**, không đơn thuần truncate question.
- LEAN/Provence đã có global candidate selection, nhưng relevance scores được tính từ passages độc lập. Đây là bằng chứng implementation cho research gap về **cross-chunk contextualization trước token scoring**.

Báo cáo đề xuất **Hierarchical Cross-Chunk Compressor (HCC-Dual)**. Nhánh specification dùng learnable attention pooling để tạo các slot $Z^D$. Trước khi tóm tắt state, mô hình dùng $Z^D$ để điều chỉnh các query pooling của state một lần cho mỗi tài liệu. Mỗi state chunk dùng chung bộ query đã điều chỉnh để chọn thông tin đưa vào các slot của mình. Joint Global Transformer kết nối các slot của cả hai nhánh. Context Fusion đưa thông tin toàn cục về từng token state để phân loại KEEP/DROP. Chỉ state bị nén khi gửi sang Jev.

Với ví dụ 64K state + 4K specification, chunk size 512, d=768, k=4, encoder 12 layers, global Transformer 2 layers và 1 bước điều chỉnh query và 1 fusion layer, số attention interactions của thiết kế giảm khoảng **135×** so với dense full-context encoder 12 layers. Khi tính thêm linear projections và FFN theo giả định Transformer tiêu chuẩn, ước lượng compute giảm khoảng **14,1×**. Đây không phải wall-clock speedup. Peak memory có thể giảm nhờ chunk batching và giảm attention matrices, nhưng cần so sánh với FlashAttention và long-context baselines trên cùng hardware.

Mục tiêu nghiên cứu của phase này là xác minh liệu **global contextualization và full specification conditioning ở cấp kiến trúc** có cải thiện khả năng giữ evidence ở cùng compression budget hay không, đồng thời duy trì lợi thế về inference cost. Không đưa downstream decision feedback vào huấn luyện phase này.

---

## 1. Background & problem formulation

### 1.1. Hard prompt compression với lightweight encoder

Cho state input $S=(s_1,\ldots,s_L)$ và specification $D=(q,O,R)$, trong đó $q$ là instruction/question, $O$ là options và $R$ là criteria hoặc mô tả lựa chọn. Với QA thông thường, $D$ có thể chỉ là question và một tập đáp án ngắn. Với structured decision APIs, $D$ có thể chứa tool schemas dài, rubric, exception rules, hoặc candidate catalogs.

Compressor tạo binary mask trên **state content tokens**:

$$
m = f_{\theta}(S,D)\in\{0,1\}^{L},\qquad
S'= (s_j: m_j=1,\;j\text{ theo thứ tự tăng dần}).
$$

Với ngân sách $B$, cần $\sum_j m_j\le B$ ở tokenizer đang dùng để selection. Specification giữ nguyên khi gửi downstream; không có mask áp lên options/criteria. Mức compression ở phase này là một tham số do người dùng/evaluator đặt, không phải model downstream reward.

Vấn đề kỹ thuật: một encoder có local window $W$ chỉ nhìn thấy một đoạn state, hoặc phải chia sẻ $W$ với query. Nếu cho cả $S$ và $D$ vào dense Transformer, attention cost tăng quadratic theo tổng số tokens. Ta cần representation giúp local token scorer nhận thêm remote information mà không chạy full token-to-token attention.

### 1.2. Research questions

- **RQ1 — Cross-chunk information:** Hierarchical global contextualization có cải thiện joint evidence retention so với independent chunk scoring ở cùng backbone, granularity và budget không?
- **RQ2 — Long specification conditioning:** Tách specification thành stream riêng có xử lý full question/options/criteria dài hơn local window và cải thiện evidence selection so với instruction-only không?
- **RQ3 — Efficiency:** So với tăng context window trực tiếp, hierarchical model đạt quality–latency–memory trade-off như thế nào?
- **RQ4 — Bottleneck.** Khi giữ nguyên state và thay đổi tiêu chí, các slot state có ưu tiên đúng bằng chứng cần cho quyết định mới không? Khả năng giữ trọn bằng chứng thay đổi ra sao theo số slot, độ sâu global Transformer và cách kết nối fusion?

### 1.3. Phạm vi kết quả

Đây là research proposal về **architecture**, không phải claim đã xây dựng một model hoạt động. HCC-Dual chưa được huấn luyện hoặc đo hiệu năng suy luận. Hiệu quả accuracy, evidence retention, latency và VRAM cần đo sau huấn luyện. Phase này dùng evidence/token annotations và task-agnostic hoặc question/specification-conditioned supervised training; downstream model chỉ dùng trong đánh giá accuracy, không tạo reward huấn luyện.

---

## 2. Preliminary experiments & empirical motivation

### 2.1. Experimental setup

| Thiết lập | LongReason | MMDM-long |
|:---|:---|:---|
| Dataset subset | LongReason `8k` | MMDM-long subset từ repo |
| Sample count | 794 | 203 |
| Single-choice dùng cho accuracy | 794 | 196 |
| Set-hard (metric riêng) | 0 | 7 |
| Downstream model | `typesafe/jev-1.14-20261014` | `typesafe/jev-1.14-20261014` |
| Provider trong logs audit | TypeSafe | TypeSafe |
| Nominal deletion | 0%, 50%, 75% | 0%, 50%, 75% |
| State được nén | Background | State/context |
| Fixed input | Question + options/criteria | Question + options/criteria |
| Mean total input tokens (Jev usage) | 5.476,05 | 28.787,40 |

Full input tokens theo usage gồm state, fixed fields và API overhead; không đồng nhất với số tokens theo tokenizer của compressor.

Cohort Jev đều hoàn thành (794/794, 203/203). Accuracy dưới đây tính trên single-choice; không gộp 7 set-hard vào mẫu số. Phân tích hồi cứu từ các logs đã có; chưa có controlled reruns.

### 2.2. Baseline configurations

| Method | Backbone / scoring unit | Conditioning trong wrapper | Inference window |
|:---|:---|:---|:---:|
| Random | Random token selection | None | — |
| LLMLingua-2 | `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`; token/word | None | Backbone 512 |
| LEAN | `nlpai-lab/LEAN-base`, ModernBERT + sentence pooling/classifier | Instructions | 512, instruction cap 128 |
| Provence | `naver/provence-reranker-debertav3-v1`; token → sentence majority vote | Instructions | 512, instruction cap 256 |
| Sentinel | Qwen2.5-0.5B attention probe; span | Instructions | Default repo 32768 |

Sentinel/CPC không phải cùng nhóm 512-window; có ích như đối chứng nhưng không cô lập 512-token bottleneck. Các settings mô tả repo snapshot, cần manifest để xác nhận runtime flags của mỗi run.

### 2.3. Accuracy và actual compression budget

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

### 2.4. Hai confounds quan trọng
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

## 3. Research gaps

### 3.1. Gap A — Local context fragmentation

Trong thiết lập independent chunk encoding, gọi $C_i$ là chunk $i$. Với một local scorer:

$$
H_i=\mathrm{Encoder}(C_i),\qquad r_{ij}=g_\theta(H_i,j)
$$

hoặc với QA-style conditioning:

$$
H_i=\mathrm{Encoder}([q;C_i]).
$$

Với model window ngắn, $r_{ij}$ không phụ thuộc trực tiếp vào nội dung chunk $C_\ell$ khác $i$. Nếu relation giữa một identifier và value nằm ở hai chunk, local scorer có thể đánh giá một trong hai là không quan trọng dù chúng cần được giữ cùng nhau.

Ví dụ minh họa:

| Chunk xa nhau | Evidence |
|:---|:---|
| State chunk 1 | Mô tả mapping option B ↔ player_3 |
| State chunk 28 | Các utility records của player_3 |
| State chunk 79 | Utility records của player khác cần để so sánh |

Giá trị của chunk 28 cần được hiểu cùng mapping và những records đối chứng. Lexical relevance riêng lẻ không đủ cho joint evidence selection.

**Implementation evidence:** [LEAN](https://github.com/thanhvinh0702/KLTN/blob/2c41ec032de7fcff3836adc0dd0ae5d826eb0a90/decision_gateway/service/compress/lean.py) và [Provence](https://github.com/thanhvinh0702/KLTN/blob/2c41ec032de7fcff3836adc0dd0ae5d826eb0a90/decision_gateway/service/compress/provence.py) encode passages độc lập. Nhưng [sentence_budget.py](https://github.com/thanhvinh0702/KLTN/blob/2c41ec032de7fcff3836adc0dd0ae5d826eb0a90/decision_gateway/service/compress/sentence_budget.py) thực hiện sorting trên tất cả candidates bằng score trước budget selection.

| Local token contextualization | Global candidate selection | Cross-chunk contextualization trước scoring |
|:---:|:---:|:---:|
| Có | Có (LEAN/Provence wrapper) | Không |

Research gap chính xác là **thiếu inter-chunk contextualization ở representation/scoring stage**, không phải mặc định thiếu global ranking.

### 3.2. Gap B — Full specification không vừa local window

[MMDM adapter](https://github.com/thanhvinh0702/KLTN/blob/2c41ec032de7fcff3836adc0dd0ae5d826eb0a90/client/benchmark/mmdm/adapter.py#L9-L32) đặt question vào `instructions`, options và mô tả vào `criteria`. LEAN/Provence chỉ lấy instructions:

```python
# LEAN wrapper
MAX_SEQUENCE_TOKENS = 512
MAX_QUESTION_TOKENS = 128
query_ids = tokenizer.encode(instruction, add_special_tokens=False)[:128]
```

Khi concatenate question vào mỗi chunk, state capacity xấp xỉ $W-|q|-s$, với $s$ là special/separator tokens. Nếu full specification $D$ dài gần hoặc lớn hơn $W$, không thể concatenate nguyên vẹn. Lặp lại query dài cũng làm tăng redundant encoder computation.

**Tokenizer audit:**

| Thống kê (LEAN tokenizer, không special tokens) | LongReason (794) | MMDM-long (203) |
|:---|---:|---:|
| Instruction mean | 26,88 | 41,24 |
| Instruction median | 26 | 24 |
| Instruction max | 83 | 441 |
| Instruction >128 | 0 | 10 |
| Instruction >512 | 0 | 0 |
| Full specification mean | 73,75 | 359,61 |
| Full specification max | 188 | 2.423 |
| Specification >512 | 0 | 34 |
| Specification >1.024 | 0 | 19 |

LongReason instruction ước lượng từ tách option markers của `final_inquiry`; MMDM specification đo bằng nối question + option names/descriptions, không gồm JSON overhead. Đây là text-length proxy, không phải serialized request length.

| MMDM subset (single-choice) | n | LL2 −50% | LEAN −50% | LL2 −75% | LEAN −75% |
|:---|---:|---:|---:|---:|---:|
| Specification ≤512 | 168 | 58,33 | 55,95 | 47,62 | 48,21 |
| Specification >512 | 28 | 71,43 | 53,57 | 75,00 | 46,43 |

Group >512 có 20 tool selection và 8 reading comprehension; độ dài và task category confounded. Trong 186 mẫu có instruction ≤128, LEAN vẫn kém LL2 tại −50% (55,91% vs 60,75%). Vì vậy, tăng instruction cap không đủ giải quyết vấn đề thiếu full specification. Không khẳng định length tự nó gây ra giảm accuracy.

### 3.3. Evidence trong logs

- **MMDM ID 4920 (agent state tracking):** Provence giữ nhiều câu về utility nhưng chuỗi `"utility"` giảm từ 30 lần xuống 1, `You gained` từ 200 xuống 1; các player IDs được tham chiếu bởi options không còn. Original và LL2 −75% đúng, LEAN −75% và Provence sai.
- **MMDM ID 5134 (tool selection):** instruction ngắn, full specification khoảng 2.367 tokens. Provence làm mất các literal `hotel_id`, `sort_option_id` và `sort_most_relevant` trong compressed state. Original và LL2 −75% chọn đúng tool; LEAN và Provence chọn sai.

Các cases minh họa missing relational evidence và structured evidence. Chỉ Provence có actual before/after texts trong các MMDM logs này; không suy ra mask của LEAN hoặc LL2 từ correctness. Case studies được chọn hậu nghiệm, không đo tần suất failure modes.

### 3.4. Gap C — Efficiency ở long context

Đơn thuần tăng local window lên 64K có thể giải quyết một phần fragmentation nhưng dense attention computation tăng quadratic. Mặt khác, các encoder dùng sliding-window, sparse attention, FlashAttention hoặc long-context pretraining làm cho việc so sánh với "64K model" không đơn giản. Kiến trúc phân cấp cần chứng minh **quality–efficiency trade-off** ở cùng input và hardware, không chỉ tính $O(T^2)$ cho baseline bất kỳ.

**Liên hệ thực tiễn:** LEAN-base dùng ModernBERT có config max_position_embeddings=8192, nhưng wrapper và model card sử dụng 512 (question + passage). Thử LEAN-1024/2048/4096/8192 bằng cùng checkpoint là đối chứng quan trọng. Window dài hơn có thể cần điều chỉnh hoặc fine-tune; không mặc định hoạt động tốt do positional capacity.

### 3.5. Gap matrix và giới hạn novelty

| Research gap | Cơ chế đề xuất | Controlled test |
|:---|:---|:---|
| Local span không nhìn remote evidence | Global summary contextualization | Grouped vs distributed evidence, remote counterfactual |
| Specification dài và thiếu options/criteria | Separate specification stream | Instruction-only vs full specification cùng state/budget |
| Global scores không có global contextualized features | Context Fusion từ global memory về token states | Local/global selection vs local/global representation |
| Dense full-context có chi phí cao | k summaries/chunk, chunk batching | Matched long-window/sparse baselines và latency/VRAM |
| Mất bằng chứng khi tóm tắt chunk | Điều chỉnh query theo specification trước khi pooling state | Giữ nguyên state, thay đổi tiêu chí và đo khả năng giữ trọn bằng chứng ở cùng số slot |

Hierarchical encoders và global-local attention đã được nghiên cứu. Novelty **không** nằm ở claim phát minh hierarchical attention. Cần định vị đóng góp là cách tích hợp lightweight pretrained compressor với long specification và cross-chunk representations để xuất extractive token mask, cùng một protocol đánh giá có kiểm soát. Mức độ mới của thiết kế so với prior prompt-compression literature cần được kiểm tra có hệ thống trước khi claim novelty.

---

## 4. Related architectural work

| Work | Ý tưởng liên quan | Vai trò đối với HCC-Dual |
|:---|:---|:---|
| [LLMLingua-2, 2024](https://aclanthology.org/2024.findings-acl.57/) | Task-agnostic extractive token classification, data distillation | Pretrained local backbone + token head, baseline |
| [LEAN, 2026](https://arxiv.org/abs/2612.03679) | Question-conditioned sentence evidence extraction | Baseline joint question/passages; local instruction budget |
| [Provence, 2025](https://arxiv.org/abs/2501.16214) | QA relevance-based context pruning | Adaptive pruning và fixed-budget đối chứng |
| [HAT, 2022](https://arxiv.org/abs/2210.05529) | Segment-wise encoders và cross-segment encoders | Prior hierarchical contextualization; không claim novelty riêng global block |
| [ETC, 2020](https://arxiv.org/abs/2004.08483) | Global-local attention cho long/structured inputs | Prior global memory để kết nối tokens xa |
| [LongT5, 2022](https://arxiv.org/abs/2112.07916) | Transient Global Attention với block-derived global tokens | Prior local-global interaction; đối chứng bottleneck |
| [ModernBERT, 2024](https://arxiv.org/abs/2412.13663) | Efficient encoder với native 8192 sequence length | Long-window encoder baseline |
| [FlashAttention, 2022](https://arxiv.org/abs/2205.14135) | Exact attention tối ưu IO, không materialize full matrix | Memory-efficient dense baseline |

Đây là shortlist kiến trúc liên quan, không phải systematic literature review hay novelty clearance.

---

## 5. Kiến trúc Hierarchical Cross-Chunk Compressor (HCC-Dual)

### 5.1. Tổng quan

HCC-Dual nhận hai đầu vào là specification $D$ và state $S$. Hai nhánh chia đầu vào thành các chunk riêng và dùng chung local encoder. Nhánh specification tóm tắt câu hỏi, phương án và tiêu chí thành các slot $Z^D$. Nhánh state dùng các slot này để điều chỉnh query trước khi tóm tắt từng chunk.

Việc điều chỉnh query giúp mô hình ưu tiên thông tin liên quan đến quyết định khi chỉ có $k$ slot cho mỗi chunk. Joint Global Transformer sau đó kết nối bằng chứng giữa các chunk thông qua các slot đã tạo. Nếu một chi tiết chỉ xuất hiện ở một chunk và bị bỏ sót khi pooling, các chunk khác khó sử dụng chi tiết đó. Các token gốc của chunk vẫn có đường truyền trực tiếp đến fusion.

![HCC-Dual với learnable pooling trên specification và specification-conditioned pooling trên state](hcc_dual_architecture.webp)

*Hình 1. Đường màu cam biểu diễn cách $Z^D$ điều chỉnh query pooling của state. Đường xanh dương đưa trực tiếp các token $H_i^S$ đến fusion. Hai đường nét đứt đưa specification gốc và token state gốc đến bước tạo đầu vào Jev.*

Cần phân biệt hai loại query. Pooling dùng $k$ query để tạo $k$ slot cho mỗi chunk. Fusion dùng từng token state làm query để thu được một vector cho mỗi vị trí cần chấm điểm. Mask cuối cùng chọn token từ state gốc theo thứ tự ban đầu.

### 5.2. Input representation và chunking

Cho state $S$ dài $L$ tokens và specification $D$ dài $U$ tokens. Chunk size ký hiệu $C$ là số content tokens tối đa trong ví dụ, không vượt model window sau khi trừ specials.

$$
S=[S_1,\dots,S_M],\quad
D=[D_1,\dots,D_P],\quad
M=\left\lceil L/C\right\rceil,\quad
P=\left\lceil U/C\right\rceil.
$$

Các công thức ceil là trường hợp split token-wise không overlap, chunks packed đều; field-aware chunking/overlap có thể tạo nhiều chunks hơn. $C_i$ là độ dài content thực của từng chunk.

- Specification gồm field labels question, option ID/name, criterion và instructions. Ưu tiên giữ field/option boundary, split dài hơn window có kiểm soát. Không đưa answer/gold vào representation.
- State giữ original token offsets/chunk mapping. Với JSON, code, tool history, nghiên cứu structure-aware splitting như ablation, không bắt buộc cho version đầu.
- Mỗi chunk có padding mask, special-token mask và original position mapping. Không rank padding/specials. Với mBERT/XLM-R, 512 model-input tokens thường chỉ có 510 content slots nếu dùng 2 special tokens; xác nhận theo tokenizer thực.
- Giữ nguyên $D$ khi gửi sang Jev. HCC-Dual cần ít nhất một chunk specification có nội dung hợp lệ. Kiểm tra điều kiện này trước khi tính attention.

### 5.3. Shared pretrained local encoder

$$
H_i^D=\mathrm{Enc}_\theta(D_i),\qquad
H_i^S=\mathrm{Enc}_\theta(S_i).
$$

Với local hidden dimension $d$:

$$
H_i^D\in\mathbb{R}^{C_i^D\times d},
\qquad H_i^S\in\mathbb{R}^{C_i^S\times d}.
$$

MVP đề xuất dùng LLMLingua-2 mBERT checkpoint, cùng d=768 như baseline repo. HCC-Dual có thể dùng XLM-R large (hidden size khác, cần chỉnh d/projections) hoặc ModernBERT. LEAN/Provence weights cũng không tự trở thành token classification head tương thích: LEAN head sentence-level, Provence token score/postprocessing khác. Cần thiết kế controlled baselines và head initialization phù hợp, không mặc định mọi pretrained compression head interchangeable.

Sharing encoder weights giảm số parameters so với 2 encoder riêng. Local chunks có thể batch chung dù thuộc streams khác nhau, nhưng attention mask phải loại padding và không cho tương tác giữa documents độc lập. State token hidden states dùng tiếp ở fusion; specification full states có thể giải phóng sau pooling khi inference.

### 5.4. Specification-conditioned state pooling

Giả sử một chunk chứa cả số lần thắng lẫn điểm tích lũy của từng người chơi. Với cùng một state, câu hỏi về người thắng nhiều nhất và câu hỏi về người có tổng điểm cao nhất cần giữ các trường khác nhau. HCC-Dual đưa thông tin từ specification vào **trước khi** rút mỗi state chunk xuống $k$ slot. Lợi ích của bước này cần được kiểm chứng trên các cặp giữ nguyên state và thay đổi tiêu chí.

Hai nhánh có hai bộ query học được riêng biệt $Q_D,Q_S\in\mathbb{R}^{k\times d}$. Trong cấu hình dùng để tính chi phí ở §7, hai nhánh dùng chung các phép chiếu của attention pooling $\mathrm{MHA}_{\mathrm{pool}}$. Khối điều chỉnh query $\mathrm{MHA}_{\mathrm{cond}}$ có bộ phép chiếu riêng. Mỗi phép multi-head attention (MHA) dưới đây nhận lần lượt query, key và value, bao gồm cả phép chiếu đầu ra.

#### 5.4.1. Tạo các slot của specification

Mỗi chunk $D_p$ dùng cùng $Q_D$ để đọc các token hợp lệ của chính nó. Nhánh này không nhận thông tin từ state ở giai đoạn pooling.

$$
Z_p^D=\mathrm{MHA}_{\mathrm{pool}}(Q_D,H_p^D,H_p^D)
\in\mathbb{R}^{k\times d},\qquad
Z^D=[Z_1^D;\ldots;Z_P^D]\in\mathbb{R}^{Pk\times d}.
$$

Giữ toàn bộ $Pk$ slot cho cả bước điều chỉnh query và Joint Global Transformer. $Z^D$ được tạo trước khi hai nhánh trao đổi thông tin. $G^D$ ở §5.5 là các slot sau khi đã trao đổi thông tin.

#### 5.4.2. Điều chỉnh query của state theo specification

Dùng $Q_S$ làm query và toàn bộ $Z^D$ làm key và value. Kết nối residual giữ thành phần học được ban đầu của $Q_S$.

$$
\begin{aligned}
\Delta Q_S &= \mathrm{MHA}_{\mathrm{cond}}(Q_S,Z^D,Z^D),\\
\widehat Q_S &= \mathrm{LayerNorm}_{\mathrm{cond}}(Q_S+\Delta Q_S)
\in\mathbb{R}^{k\times d}.
\end{aligned}
$$

Tính $\widehat Q_S$ **một lần cho mỗi cặp state và specification** rồi dùng chung cho $M$ state chunks. Mỗi head có ma trận attention $k\times(Pk)$. Khi xử lý nhiều tài liệu cùng lúc, query của mỗi tài liệu chỉ đọc các slot specification thuộc tài liệu đó.

#### 5.4.3. Tóm tắt từng state chunk

$$
Z_i^S=\mathrm{MHA}_{\mathrm{pool}}(\widehat Q_S,H_i^S,H_i^S)
\in\mathbb{R}^{k\times d},\qquad i=1,\ldots,M.
$$

Mỗi chunk cung cấp key và value riêng cho cùng bộ query $\widehat Q_S$. Khi giữ nguyên $S$ và thay đổi tiêu chí trong $D$, các token local $H_i^S$ vẫn giữ nguyên ở chế độ đánh giá, còn các slot $Z_i^S$ có thể thay đổi ngay tại bước pooling. Fusion ở §5.6 sử dụng lại $H_i^S$ để cập nhật từng token.

| Bước | Query | Key và value | Attention mỗi head | Đầu ra |
|:---|:---|:---|:---|:---|
| Pooling từng specification chunk | $Q_D$ | $H_p^D$ | $k\times C_p^D$ | $k\times d$ |
| Điều chỉnh query một lần | $Q_S$ | $Z^D$ | $k\times(Pk)$ | $k\times d$ |
| Pooling từng state chunk | $\widehat Q_S$ | $H_i^S$ | $k\times C_i^S$ | $k\times d$ |

Loại padding và special tokens khỏi key/value khi pooling. Bỏ qua các chunk rỗng trước khi tạo slot. Với batch nhiều tài liệu, dùng mask cho các slot đệm. Thông tin về thứ tự chunk được bổ sung ở §5.5. Bước điều chỉnh query ở trên đọc nội dung các slot và chưa có vị trí tuyệt đối của từng chunk. Nếu thứ tự phương án quan trọng, có thể thử thêm embedding vị trí vào key của bước này.

**Giới hạn.** Một chi tiết đã mất trong $Z^D$ không thể hướng dẫn bước pooling state. Với $k$ nhỏ, các query cũng có thể tập trung vào cùng một trường. Đo độ phủ của ID, giá trị, phủ định và ngoại lệ theo $k$ trên các cặp thay đổi tiêu chí.

### 5.5. Joint Global Cross-Chunk Transformer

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

### 5.6. Token-level Context Fusion

Trong state chunk $i$, ta cần một representation enriched cho **mỗi state token**. Giữ:

$$
Q_i=H_i^SW_Q,\qquad H_i^S\in\mathbb{R}^{C_i\times d}.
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

Attention matrix từng head có shape $C_i\times(Pk+k)$, output fusion có $C_i$ rows. **Output sequence length bằng Query length**: local state tokens là Queries để nhận một updated representation/token. Nếu global summaries làm Queries thì output có số rows bằng summaries, không đủ để directly score every original state token.

Residual path:

$$
\widetilde H_i^S=\mathrm{LayerNorm}(H_i^S+\Delta H_i).
$$

Có thể thử $\mathrm{LN}(H_i^S+\alpha\Delta H_i)$ hoặc gated residual/zero-init output projection để hạn chế phá pretrained local representations lúc khởi tạo. Với architecture có pretrained head, kiểm tra behavior khi residual gate gần 0; LayerNorm vẫn có thể đổi distribution. Attention weights **không phải** KEEP scores, chỉ định hướng tổng hợp memory. Classification head học cách dùng fused features.

**Các phép thử về phạm vi truy cập bộ nhớ của fusion**

| Phép thử | Memory | Per-head matrix (mỗi chunk) | Ý nghĩa |
|:---|:---|:---|:---|
| F0 | Không fusion | — | Đối chứng để đo đóng góp của fusion |
| F1 | $G_i^S$ | $C_i\times k$ | Global context gián tiếp |
| F2 (HCC-Dual) | $[G^D;G_i^S]$ | $C_i\times(Pk+k)$ | Đọc trực tiếp toàn bộ slot specification và slot của chunk hiện tại |
| F3 | $[G^D;G^S]$ | $C_i\times N$ | Direct access toàn global summaries |
| F4 | $[G_i^S;G^D;G_{\mathrm{retrieve}}^S]$ | $C_i\times(Pk+k+rk)$ | Thử truy xuất thêm $r$ chunk liên quan |

HCC-Dual dùng F2. Trong phép thử F1, thông tin từ $D$ vẫn đi qua $\widehat Q_S$ ở bước pooling và qua global Transformer. So sánh F1 với F2 giúp đo lợi ích của việc đọc trực tiếp $G^D$ tại fusion. So sánh F2 với F3 cho biết liệu token có cần đọc trực tiếp slot của các state chunk khác hay không. Nếu cần, F4 cho phép thử truy xuất một số chunk để giới hạn chi phí.

### 5.7. Token classification và output mask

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

## 6. Detailed tensor example & configurations

### 6.1. Worked example (bỏ qua specials/padding để dễ tính)

| Parameter | Ký hiệu | Giá trị |
|:---|:---:|---:|
| State length | L | 65.536 (64 Ki tokens) |
| Specification length | U | 4.096 |
| Total input | T=L+U | 69.632 (68 Ki tokens) |
| Local content chunk | C | 512 |
| State chunks | M | 128 |
| Specification chunks | P | 8 |
| Summary slots/chunk | k | 4 |
| Hidden size | d | 768 |
| Attention heads | h | 12 (64 dims/head) |
| Global depth | g | 2 |
| Local depth (FLOPs minh họa) | a | 12 |
| Fusion depth | f | 1 |
| Example keep rate | r | 25% state |

| Stage / tensor | Shape |
|:---|:---|
| Specification token IDs | 8 × 512 |
| State token IDs | 128 × 512 |
| Hᴰ | 8 × 512 × 768 |
| Hˢ | 128 × 512 × 768 |
| $Q_D$ và $Q_S$ | Mỗi bộ 4 × 768 |
| $Z^D$ sau khi nối các slot của 8 chunk | 32 × 768 |
| Attention điều chỉnh query, 12 heads | 12 × 4 × 32 |
| $\widehat Q_S$ dùng chung cho 128 state chunks | 4 × 768 |
| $Z^S$ sau khi pooling bằng $\widehat Q_S$ | 128 × 4 × 768 |
| Concatenated summaries | 544 × 768 |
| Global output G | 544 × 768 |
| Gᴰ | 32 × 768 |
| Gˢ | 128 × 4 × 768 |
| Fusion Q (before heads) | 128 × 512 × 768 |
| Fusion K,V (before heads) | 128 × 36 × 768 |
| Fusion attention map, all heads | 128 × 12 × 512 × 36 |
| Enriched token states | 128 × 512 × 768 |
| KEEP/DROP logits | 128 × 512 × 2 |
| Flat valid scores | 65.536 |
| Selection mask | 65.536 |
| Compressed state (exact token top-k) | 16.384 |
| Input to downstream (excluding overhead) | 4.096 + 16.384 = 20.480 |

$G^D$ được broadcast logic tới 128 chunks; không bắt buộc materialize 128 bản copy. Nếu implementation concat sau expand thì E_i/K,V có tensors batched, có thể precompute common decision projections và sử dụng fusion mini-batches.

Full dense comparator phải chứa **68K total tokens**, không phải 64K. Nếu baseline chỉ hỗ trợ 64K total, dùng một ví dụ state 60K + specification 4K hoặc subset chung, không truncate comparator âm thầm.

### 6.2. MVP configuration & search space

| Hyperparameter | MVP | Ablation |
|:---|:---|:---|
| Backbone | LLMLingua-2 mBERT, d=768 | ModernBERT; matched encoder |
| Window | 512 input tokens gồm specials | 256, 512; long-window nếu backbone support |
| State pooling | Query $\widehat Q_S$ được điều chỉnh theo $Z^D$ | Thay đổi tiêu chí và giữ nguyên state |
| Query và projection | $Q_D$, $Q_S$ riêng, dùng chung projection pooling | Tách projection hai nhánh |
| Pool slots | 4 | 1, 2, 4, 8, 16 |
| Global layers | 2 | 0, 1, 2, 4 |
| Global heads | 12 | 8, 12 (d divisible) |
| Fusion | F2, 1 layer | F0/F1/F3; depth 1,2 |
| Train encoder | Frozen warm-up | top layers unfreeze / full fine-tune nếu đủ VRAM |
| Budget keep fraction | 0,5 / 0,25 | 0,125 và variable lengths |
| Chunk batch | 16 inference | 1, 8, 16, 32, all feasible |
| Precision | BF16 nếu hỗ trợ | FP16/FP32 sanity |

Các lựa chọn là initial hypotheses, không phải hyperparameters đã tune. Không tune trên test set. Match tokenizer, chunk budget và selection granularity để so sánh module additions; nếu đổi backbone thì báo cáo riêng.

---

## 7. Computational complexity and theoretical peak memory

### 7.1. Attention complexity và scaling

Ký hiệu $T=L+U$, $C$ local content budget, $M,P,k,d$ như trên. Bỏ qua padding, projections, FFN và số layers, dot-product attention interaction complexity:

| Module | Attention complexity |
|:---|:---|
| Dense full-context | $O(T^2d)$ |
| Local encoder | $O(TCd)$ |
| Pooling hai nhánh | $O(Tkd)$ |
| Điều chỉnh query state một lần | $O(Pk^2d)$ |
| Global Transformer | $O((P+M)^2k^2d)$ |
| Fusion F2 | $O(L(P+1)kd)$ |
| Fusion F3 | $O(L(P+M)kd)$ |

Global stage vẫn quadratic theo số summaries; nếu $C,k$ cố định thì $N\approx Tk/C$, nên quadratic coefficient nhỏ hơn full attention nhưng không phải true linear scaling. Fusion F2 có thể tăng khi specification rất dài. Chunk batching làm giảm peak memory, không làm giảm số interactions lý thuyết của cùng input.

### 7.2. Attention interaction count cho ví dụ 68K

| Module | Per-stage layer interactions |
|:---|---:|
| Dense full-context, 1 layer | 4.848.615.424 |
| Local encoder, 1 layer | 35.651.584 |
| Pooling hai nhánh | 278.528 |
| Điều chỉnh query state, $k(Pk)=4\times32$ | 128 |
| Global Transformer, 1 layer | 295.936 |
| Context Fusion F2, 1 layer | 2.359.296 |
| Hierarchical, mỗi module 1 layer | 38.585.472 |

Tỷ số 125,66× nếu chỉ đếm một layer của mỗi stage. Với 12 local layers, 2 global layers, pooling hai nhánh, một bước điều chỉnh query và một fusion layer, tỷ số là

$$
R_{att}=
\frac{12T^2}{12TC+Tk+Pk^2+2N^2+L(Pk+k)}
\approx134,98.
$$

Đếm các query–key pairs cho một head (tỷ số không đổi nếu cùng số heads), không phải FLOPs hoặc speedup. So với F2, F3 có $L N=35.651.584$ interactions tại fusion, khoảng 15,1×, cho khả năng truy cập trực tiếp mọi summary slots.

### 7.3. FLOPs toàn encoder (dense standard Transformer approximation)

Với hidden width d, FFN intermediate $4d$, multiply-add tính 2 FLOPs, full bidirectional self-attention; bỏ bias, norms, activation, softmax, classifier, tokenizer và kernel overhead:

$$
F_{\mathrm{self}}(n,a)\approx4ad+24nd^2,
$$

trong đó $n$ là input token count, $a$ là query–key pair count. $4ad$ gồm QKᵀ và AV; $8nd^2$ cho 4 dense projections, $16nd^2$ cho 2 FFN matrices. Dense $a=T^2$; local chunk $a\approx TC$, cùng token count $n=T$.

Tỷ số encoder-only layer:

$$
\frac{4T^2d+24Td^2}{4TCd+24Td^2}
=\frac{T+6d}{C+6d}=14,5.
$$

Pooling, điều chỉnh query và fusion đều dùng cross-attention với phép chiếu Q và đầu ra trên query, phép chiếu K/V trên memory. Ba bước này không dùng FFN. Ước lượng FLOPs tương ứng là

$$
\begin{aligned}
F_{pool}&\approx4(N+T)d^2+4Tkd,\\
F_{\mathrm{cond}}&\approx4(k+Pk)d^2+4Pk^2d,\\
F_{fusion}&\approx4(L+M(Pk+k))d^2+4L(Pk+k)d.
\end{aligned}
$$

Chi phí điều chỉnh query chỉ tính một lần cho mỗi tài liệu. Với $P=8$, $k=4$ và $d=768$, bước này thêm 85.327.872 FLOPs, xấp xỉ 0,000085 TFLOPs. Phép tính fusion giả định chiếu lại K/V của specification cho mỗi chunk. Có thể lưu kết quả chiếu để giảm chi phí này.

| Component | Approx TFLOPs / document |
|:---|---:|
| Dense full encoder, 12 layers | 190,568 |
| Local encoder, 12 layers | 13,143 |
| Global encoder, 2 layers | 0,017 |
| Attention pooling hai nhánh | 0,166422 |
| Điều chỉnh query state | 0,000085 |
| Context fusion | 0,173 |
| Tổng hierarchical (không head/overhead) | ≈13,499 |

**Tỷ số theoretical compute ≈14,12×**, khác xa 135× attention interactions, vì FFN/projection vẫn xử lý mọi local token. Đây không áp dụng nguyên xi cho ModernBERT có mixed local/global attention, gated FFN khác width hay các sparse encoders. FLOPs không chuyển trực tiếp sang latency. Benchmark thực tế phải dùng model cùng capacity hoặc công bố mismatch, đo throughput và overhead.

### 7.4. Peak memory: standard attention

Giả sử BF16/FP16, 2 bytes, 12 heads, một attention-score tensor materialized, không tính softmax copy, backward hay workspace:

$$
\mathrm{Mem}_{A}=2hN_qN_k\text{ bytes}.
$$

| Tensor / stage | Memory |
|:---|---:|
| Dense 68K full attention, 1 layer | 108,375 GiB |
| Dense 64K total full attention, 1 layer | 96 GiB |
| Local all 136 chunks, 1 layer | 816 MiB |
| Local batch 16 chunks, 1 layer | 96 MiB |
| Local batch 1 chunk, 1 layer | 6 MiB |
| Điều chỉnh query, $12\times4\times32$ phần tử | 3 KiB |
| Global 544 slots, 1 layer | 6,77 MiB |
| Fusion F2 all 128 chunks | 54 MiB |
| Fusion F2 batch 16 chunks | 6,75 MiB |

Đây là kích thước **một attention-score tensor**, không phải peak VRAM tổng cộng. Tensors ở các stages không nhất thiết cùng tồn tại. Standard attention có thể giữ thêm probability tensors/scratch. Full-context với FlashAttention sẽ không materialize tensor 108 GiB đó.

### 7.5. Peak memory: FlashAttention và cached hidden states

FlashAttention exact dense attention sử dụng tiled computation để giảm quadratic materialized attention memory, nhưng vẫn thực hiện dense quadratic compute. Vì vậy không được khẳng định full 68K encoder cần 108 GiB khi dùng FlashAttention.

| Tensor riêng lẻ, BF16 | Dense 68K | HCC-Dual local batch 16 |
|:---|---:|---:|
| Layer hidden states, T×d hoặc 16×512×d | 102 MiB | 12 MiB |
| Q, K, V (ba projections) | 306 MiB | 36 MiB |
| FFN intermediate 4d | 408 MiB | 48 MiB |
| Retained full state Hˢ | Không có riêng cache | 96 MiB |
| Global summary sequence (544×768) | — | 0,797 MiB |

- Full state cache $L d\times2=96$ MiB; không cần giữ full specification states (6 MiB) sau pooling khi inference.
- Batched F2 memory (128×36×768×2) nếu materialize ≈6,75 MiB trước projections; có thể cache common decision projection/batch fusion.
- Tensor sizes không cộng lại để claim peak; layer activations có thể được tái sử dụng, allocator/temporary workspace phụ thuộc kernel và hardware.
- Nếu cần giảm thêm VRAM, offload state cache sang CPU hoặc recompute local states sau global stage. Recomputation thêm local passes, trade-off latency.

**Số tham số bổ sung.** Với $d=768$, hai global layers có khoảng $24d^2$ trọng số. Ba khối attention gồm pooling dùng chung, điều chỉnh query và fusion đóng góp thêm $12d^2$. Cộng hai bộ query và classifier KEEP/DROP, tổng là $36d^2+2kd+2d+2=21.241.346$ tham số khi $k=4$, xấp xỉ 40,5 MiB ở BF16. Ước lượng bỏ qua embedding bổ sung, LayerNorm và bias ngoài classifier. Riêng khối điều chỉnh query chiếm khoảng $4d^2$ trọng số, tức 2,36 triệu. Nếu tách phép chiếu pooling của hai nhánh, cần cộng thêm $4d^2$ nữa.

### 7.6. Inference vs training memory

**Inference.** Pool nhánh specification trước để tính $\widehat Q_S$ một lần. Sau đó có thể encode và pool các state chunk theo mini-batch, giữ $H^S$ cho fusion. Khi có đủ các slot, chạy global Transformer rồi thực hiện fusion và scoring theo mini-batch. Nếu encode đồng thời hai nhánh, cần giữ $H^S$ cho đến khi có $\widehat Q_S$.

Training end-to-end: autograd có thể giữ activations của tất cả local chunks tới backward sau global/fusion; chia mini-batch trong forward không tự giải phóng các saved tensors. Nếu freeze encoder, detach local states, giảm training memory. Unfreeze top layers hoặc gradient checkpointing nếu cần; optimizer states/gradients và mixed precision có overhead riêng.

**Measurement proposal:** báo cáo `torch.cuda.max_memory_allocated()` và `max_memory_reserved()` (reset peaks trước từng run, synchronize thiết bị, nói rõ cold/warm start), peak memory tổng lẫn theo stages; dùng cùng cache regime. Không đưa số peak VRAM của proposed model trước khi đo.

---

## 8. Training plan (architecture phase)

### 8.1. Initialization và learning signal

Pooling, global Transformer và fusion không tự học được cross-chunk evidence chỉ vì có attention connections. Cần evidence supervision để remote information thực sự tác động score. MVP dùng pretrained local encoder và huấn luyện pooling, khối điều chỉnh query, global Transformer và fusion. Khi freeze local encoder, vẫn giữ đường gradient từ $Z_i^S$ qua $\widehat Q_S$ về $Z^D$. Token head từ LLMLingua-2 có thể reuse nếu hidden shape và label convention khớp; kiểm tra head behavior trước khi thêm residual/global modules, hoặc train token head mới trên cùng labels cho cả baseline/proposal. Freeze local encoder đầu tiên, sau đó thử unfreeze top layers nếu global adapter chưa đủ.

Training label $y_j\in\{0,1\}$ biểu diễn evidence/supporting content trên original state tokens, có thể lấy từ:

1. **Task-agnostic token labels** từ một tập extractive-compression supervision phù hợp (cùng target cho local-only và HCC-Dual). Baseline này kiểm tra retention thông tin chung nhưng có thể không dạy được dependence vào remote specification.
2. **Question/specification-conditioned evidence annotations** từ dữ liệu train độc lập: supporting spans, structured key–value records, multi-hop evidence sets. Dùng labels theo từng token hoặc span-to-token projection. Đối với structured state, annotate entity ID và value relation, không dùng chỉ lexical keywords.
3. **Controlled synthetic paired samples** chứa remote clues: cùng local chunk, thay đổi mapping/instruction ở remote context để label relevance của target token thực sự thay đổi. Đây là supervision trực tiếp cho long-range contextualization, không phụ thuộc downstream outputs.

Cần xác minh labels/provenance và dataset license. Không train bằng gold của test set, không đưa reference answer/analysis vào scorer input, không split cùng example variants vào train/test. Data không đủ evidence labels thì tạo controlled train subset và annotate trước, không khẳng định đã có training corpus sẵn.

### 8.2. Loss và objectives trong phase này

Dùng supervised token classification, chẳng hạn weighted BCE trên logits một chiều:

$$
\mathcal{L}_{token}=-\frac{1}{|\mathcal V|}\sum_{j\in\mathcal V}
\left[w_+ y_j\log p_j+w_-(1-y_j)\log(1-p_j)\right],
$$

với $\mathcal V$ là valid state content token positions. Nếu dùng 2-class head thì weighted cross-entropy tương đương. Chọn weights theo train set; dùng cùng loss/labels cho local vs global variants. Global top-k là deterministic selection ở inference; không cần backprop qua top-k cho supervised scoring. Objectively đánh giá evidence retention tại ngân sách B, không dùng downstream response làm training target. Nếu labels có nhiều positive tokens hơn B, báo cáo oracle evidence coverage dưới ngân sách để không đòi hỏi giữ đủ evidence khi bất khả thi.

**Training curriculum:**

- Huấn luyện trên các cặp $(S,D)$ ngắn với local encoder đóng băng. Kiểm tra kích thước tensor, mask và gradient qua cả hai nhánh.
- Train trên controlled multi-chunk examples, tăng length/dispersion, balance samples có relevant vs irrelevant remote changes.
- Tăng độ dài specification và số phương án. Dùng các cặp giữ nguyên state nhưng thay tiêu chí, có nhãn bằng chứng tương ứng. Không đưa đáp án đúng vào đầu vào của mô hình.
- Unfreeze top encoder layers nếu validation cho thấy cần; ghi learning rates theo module, batch size theo tokens, checkpoint selection dựa trên held-out evidence validation.
- Test held-out lengths 8K/16K/32K/64K và field layouts; không claim arbitrarily long generalization.

---

## 9. Experimental design & evaluation

### 9.1. Đánh giá khả năng kết nối bằng chứng giữa các chunk

Benchmark đầu tiên: LongReason, vì public split variants dùng cùng example_idx và có evidence phân tán trong distractors. [Paper](https://arxiv.org/html/2501.15089v2) Figure 5 so sánh grouped/distributed clues. LongReason bắt nguồn từ short reasoning problems, không buộc hiểu toàn bộ context; đây là lợi thế để tạo controlled variants, đồng thời là hạn chế khi suy rộng sang structured decisions.

- Dùng cùng example_idx ở 8k/16k/32k/64k; check downstream Original từng dài, chỉ so sánh cohorts hỗ trợ. Khi cần, tạo cùng lengths theo compressor tokenizer; label tên split không phải exact token length.
- Grouped vs distributed: giữ question/options, supporting set, distractors, length và budget giống nhau; chỉ thay đổi clue positions/distances. Grouped dataset không phải split công khai riêng đã xác nhận; phải reconstruct/annotate rồi verify gold và boundary alignment.
- Counterfactual remote clue: giữ target chunk và q cố định, sửa mapping/key ở remote chunk và xác định expected label. Independent scorer phải bất biến với input local không đổi (eval deterministic); proposed model cần đổi score đúng hướng. Dùng control sửa remote distractor nhưng không đổi label.
- Giữ nguyên cả hai nhánh và cùng $D$ khi đo tác động của tương tác liên chunk. Trong phép đối chứng, mỗi state chunk chỉ đọc các slot của chính nó và của specification. Các slot specification chỉ đọc lẫn nhau để tránh truyền thông tin gián tiếp giữa các state chunk. Giữ nguyên backbone, nhãn, cách chia chunk, fusion và ngân sách toàn cục.

### 9.2. Đánh giá vai trò của specification trong HCC-Dual

Dùng MMDM-long và các tập bổ sung có nhiều loại tác vụ trong cùng khoảng độ dài specification. Phân tầng theo độ dài câu hỏi, độ dài toàn bộ $D$, số phương án, loại tác vụ và độ dài state. Trong pilot, 34/203 mẫu có specification dài hơn 512 token và phần lớn thuộc nhóm chọn công cụ. Cần so sánh trong từng nhóm tác vụ để hạn chế ảnh hưởng của khác biệt này.

| Mục tiêu | Thiết kế phép thử | Đại lượng cần đo |
|:---|:---|:---|
| Đo đóng góp của phương án và tiêu chí | Giữ nguyên state, so sánh khi compressor nhận câu hỏi với khi nhận đủ $D$. Jev luôn nhận đầy đủ $D$ của mẫu | Joint evidence recall và accuracy ở cùng ngân sách |
| Kiểm tra phản ứng với tiêu chí | Ghép hai mẫu có cùng state, đổi một tiêu chí làm thay đổi bằng chứng cần giữ. Xác minh nhãn riêng cho từng mẫu | Hướng thay đổi điểm KEEP trước top-k và tỷ lệ giữ đủ bằng chứng sau top-k |
| Kiểm tra độ ổn định | Thay đổi chi tiết không ảnh hưởng đến quyết định, giữ nguyên tập bằng chứng cần thiết | Mức thay đổi điểm KEEP trên các bằng chứng đó |

Để kiểm tra riêng đường truyền từ $Z^D$ tới $\widehat Q_S$, chỉ thay các slot đọc ở bước điều chỉnh query bằng slot từ một specification khác có cùng số chunk. Global Transformer và fusion vẫn nhận specification đúng. Phép thử này đo độ nhạy với nội dung ở bước pooling. Cần đối chiếu với kết quả trên các cặp thay đổi tiêu chí hợp lệ để đánh giá mô hình có ưu tiên đúng bằng chứng hay không.

### 9.3. Ablation matrix

| ID | Biến thay đổi chính | RQ |
|:---|:---|:---|
| A1 | Local score + local budget vs local score + global budget | RQ1 |
| A2 | Giữ nguyên hai nhánh và ngân sách toàn cục, kiểm soát tương tác liên chunk theo §9.1 | RQ1 |
| A3 | Non-overlap vs overlap cùng tokenizer, merge duplicate indices | RQ1 |
| A4 | Grouped vs distributed evidence cùng length/content | RQ1 |
| A5 | Đo đóng góp của phương án và tiêu chí theo §9.2 | RQ2 |
| A6 | Thay đổi $k$ trong 1, 2, 4, 8, 16. Kiểm tra độ nhạy của pooling với nội dung specification theo §9.2 | RQ4 |
| A7 | F0/F1/F2/F3 và global depth | RQ4 |
| A8 | Local window 512/1024/2048/4096/8192 (compatible checkpoint) | RQ3 |
| A9 | Dense full-context / sparse long-context matched capacity | RQ3 |
| A10 | Inference chunk batch 1/8/16/32/all; Flash vs standard | RQ3 |
| A11 | Freeze vs unfreeze encoder | Training cost vs quality |

Không gọi A8 trên backbone positional capacity 512 mà chưa có phương pháp extension được đánh giá. Cần native long-context encoder hoặc ModernBERT/LEAN compatible variant. Đối chứng 64K/68K phải dùng model hỗ trợ toàn input hoặc khai báo actual cap, truncation/coverage; không truy cập hidden benchmark answers làm teacher.

### 9.4. Metrics và success criteria

| Mục tiêu | Metric |
|:---|:---|
| Compression quality | Evidence-span recall, joint-support recall, evidence density, matched-budget downstream accuracy |
| Cross-chunk sensitivity | Correct-direction score shift trên paired remote-clue counterfactual, invariance với irrelevant controls |
| Specification conditioning | Recall của option/criterion-discriminating evidence, matched task/length accuracy |
| Compression efficiency | State-token retention, API input retention, latency compressor và E2E |
| Memory | Peak allocated/reserved GPU memory, training peak, model weight footprint |
| Scalability | Quality và latency curves theo state/specification length, chunk count và batch |
| Structure preservation | Entity–value binding, order, record coverage, JSON/code span preservation |

Joint-support recall có thể định nghĩa tỷ lệ samples mà **mọi evidence span cần thiết** được giữ đủ theo annotation rule đã công bố; report span coverage và token-level recall riêng. Không chỉ đếm keyword. Với impossible budget, report oracle coverage. Accuracy dùng same original question/options và cùng downstream model/version, paired by example. Không dùng accuracy của compressed state để huấn luyện phase này.

**Thành công của phase kiến trúc** cần bằng chứng ít nhất rằng (i) global contextualization tăng joint evidence retention hoặc accuracy ở cùng budget trên distributed evidence, (ii) full specification stream có lợi ích trên controlled conditioning test, và (iii) trade-off latency/memory là khả thi so với baseline tăng window. Không đặt ngưỡng improved accuracy tùy tiện trước khi biết baseline variance; nên pre-register practical margins sau pilot và report CI.

### 9.5. Efficiency profiling protocol

- Match backbone, dtype, attention kernel, hardware, runtime versions, graph compilation, batch/concurrency. Tách comparisons standard dense vs FlashAttention/sparse. Record parameter count và checkpoint revisions.
- Warm-up, synchronize CUDA trước/sau timing, ghi batch wall time và per-document throughput. Report p50, p95; phân biệt cold model loading với steady-state.
- Đo riêng tokenization, local encoder, pooling hai nhánh, điều chỉnh query, global block, fusion, scoring/selection và downstream. Report end-to-end latency bao gồm overhead.
- Reset peak GPU stats và capture allocated/reserved; tránh coi kích thước tensor lý thuyết là peak memory. Chạy mỗi method riêng để giảm CUDA allocator contamination hoặc báo cáo policy.
- Match actual token budget/retention tolerance trước khi so accuracy; nếu whole-sentence vs token granularity khác, báo cáo thêm granularity ablations. Provence adaptive/fixed-budget curves tách riêng.
- Report paired bootstrap CI, McNemar cho accuracy, evidence metrics theo same IDs; dùng adjusted tests cho hypotheses đã đăng ký. Random seeds/repeated Original để đánh giá downstream variance. Giữ test set chưa sử dụng khi chọn architecture.

---

## 10. Practical implementation roadmap

| Milestone | Deliverable | Acceptance check |
|:---|:---|:---|
| M0 — Baselines | Reproducible local/global rank, long-window tests | Matched budgets, logs trước/sau, version manifest |
| M1 — HCC-Dual | Triển khai hai nhánh, conditioned state pooling, global Transformer, fusion và bộ chọn token | Đọc đủ $D$ dài hơn 512 token, tính $\widehat Q_S$ một lần mỗi tài liệu và chỉ áp mask lên state |
| M2 — Huấn luyện | Đóng băng local encoder lúc đầu, huấn luyện các khối còn lại trên cùng nhãn với baseline | Theo dõi loss và evidence recall trên tập validation, kiểm tra gradient qua $Z^D$ |
| M3 — Kiểm tra có kiểm soát | Tạo cặp thay đổi bằng chứng ở xa và cặp thay đổi tiêu chí theo §9.1–9.2 | Đo hướng thay đổi điểm KEEP, độ ổn định khi thay nhiễu và joint evidence recall |
| M4 — Ablations | k, depth, fusion, window, overlap | Paired evidence/accuracy và CI trên held-out examples |
| M5 — Profiling | Latency/VRAM curves | Matched hardware/precision/data length; compare FlashAttention |
| M6 — Final analysis | Architecture report with measured results | Phân biệt empirical improvements và hypotheses |

### Mã giả cho pooling, xử lý toàn cục và fusion trên một tài liệu

Các khối attention dùng định dạng batch-first. Mask Boolean đánh dấu các token nội dung hợp lệ. Trước khi chạy, loại các chunk chỉ chứa padding hoặc special tokens và cập nhật position map. Nếu state rỗng, trả về state rỗng. Đoạn mã dưới đây xử lý một tài liệu có $M>0$ và kiểm tra điều kiện $P>0$ trước khi pooling.

```python
# H_spec [P, C, d], H_state [M, C, d], Q_D and Q_S [k, d].
# pool, condition and fusion use batch_first=True.
P, M = H_spec.size(0), H_state.size(0)
k, d = Q_S.shape
if P == 0:
    raise ValueError("HCC-Dual requires a non-empty specification")

z_spec, _ = pool(
    Q_D.unsqueeze(0).expand(P, -1, -1), H_spec, H_spec,
    key_padding_mask=~valid_spec, need_weights=False
)
z_spec = z_spec.reshape(1, P*k, d)

# Condition once and reuse the queries across all M state chunks.
q_base = Q_S.unsqueeze(0)                         # [1, k, d]
dq, _ = condition(q_base, z_spec, z_spec, need_weights=False)
q_state = norm_cond(q_base + dq)

z_state, _ = pool(
    q_state.expand(M, -1, -1), H_state, H_state,
    key_padding_mask=~valid_state, need_weights=False
)
z = torch.cat([z_spec, z_state.reshape(1, M*k, d)], dim=1)
g = global_encoder(z + structural_embeddings(P, M, k))
G_spec = g[0, :P*k]                               # [P*k, d]
G_state = g[0, P*k:].reshape(M, k, d)             # [M, k, d]

out_scores = []

for h, g, valid, original_idx in iter_state_batches(
    H_state, G_state, valid_state, position_map
):
    b = h.shape[0]
    # logical broadcast; implementation may cache projection of G_spec
    spec = G_spec.unsqueeze(0).expand(b, -1, -1)
    memory = torch.cat([spec, g], dim=1)
    # Real code must apply memory padding masks if docs/slots padded.
    # Here assume one document, valid summary slots only.
    delta, _ = fusion(
        query=h, key=memory, value=memory, need_weights=False
    )
    fused = norm(h + delta)
    keep_prob = classifier(fused).softmax(-1)[..., 1]
    out_scores.append((original_idx[valid], keep_prob[valid]))

# Merge to original state positions (deduplicate if overlapping chunks)
scores = restore_original_order(out_scores, state_length=L)
mask = global_budget_mask(scores, budget=B)  # valid positions only
compressed_state = gather_original_state(S, mask, preserve_order=True)
# Original D is unchanged.
```

Đây là pseudocode, không phải implementation hoàn chỉnh. Cần define multi-document masks, source offsets, tokenizer special handling, deduplication, precision/device, deterministic budget ties và unit tests. Với GPU batched MHA inference, `need_weights=False` tránh trả dense attention weight arrays; kernel thực tế do backend/compiler quyết định.

**Kiểm tra bước điều chỉnh query.** Xác nhận khối điều chỉnh query chạy đúng một lần cho mỗi tài liệu và mọi state chunk của tài liệu đều dùng cùng $\widehat Q_S$. Khi giữ nguyên state và thay tiêu chí ở chế độ đánh giá, kiểm tra $H_i^S$ không đổi. Đo mức thay đổi của $Z_i^S$ và hướng thay đổi điểm KEEP trên bằng chứng liên quan. Dùng cặp chỉ thay đổi nhiễu để kiểm tra độ ổn định.

**Kiểm thử tối thiểu.** Kiểm tra state rỗng, specification không có token hợp lệ, specification dài hơn 512 token, chunk cuối ngắn và các tài liệu có số chunk khác nhau trong cùng batch. Xác nhận mask không chứa padding, không đếm trùng token ở vùng chồng lấn, giữ thứ tự nguồn và tuân thủ ngân sách. Kết quả phải nhất quán trong sai số số học khi thay đổi kích thước mini-batch.

---

## 11. Risks, limitations & research positioning

| Risk | Hệ quả | Mitigation/test |
|:---|:---|:---|
| Slot bottleneck | Mất rare numbers, exception hoặc remote link | k sweep, F2/F3, retrieval/structure-aware variants |
| Global slots $N$ tăng dài | Quadratic summary attention | Measure scaling; tăng C/k trade-off có kiểm chứng |
| Specification rất dài | Fusion memory Pk lớn | Ablate bounded/direct memory, option/field grouping; không truncate mù |
| Pretrained distribution drift | Head không thích fused features | Residual gating, frozen warm-up, same-label baselines |
| Training labels không chứa remote dependency | Global block học local redundancy | Controlled paired evidence supervision, remote controls |
| Chunk boundary phá JSON/coreference | Evidence bị ngắt | Structure-aware splitting/overlap, mapping và unit tests |
| Runtime kernel overhead | FLOPs giảm nhưng latency không giảm tương ứng | Batch size, profiling, long-context Flash/sparse baselines |
| Task/evidence confounding | Kết luận sai về nguyên nhân pilot | Matched IDs, stratification, grouped/distributed controls |
| Trainable parameter count lớn hơn baseline | Gap có thể do capacity | Match/factor parameter controls, identity/extra-local-layer baseline |
| Novelty overlap | Hierarchical/global-local attention đã có prior work | Systematic related-work review, claim đúng phạm vi extractive architecture |

**Đánh giá tiềm năng:** mạnh ở động lực thực nghiệm và khả năng xây dựng từ pretrained lightweight encoders, nhưng quan trọng nhất là chứng minh inter-chunk representations cải thiện joint evidence selection ở controlled setting. Nếu encoder 8K đơn thuần đạt chất lượng và latency tốt hơn, HCC-Dual phải có lợi thế ở dài hơn hoặc memory/conditioning. Báo cáo chưa có evidence model HCC-Dual đã chạy nhanh hơn hay accuracy tốt hơn. Các lý thuyết ở §7 chỉ là upper-level compute/memory estimates theo assumptions.

**Research statement:**

> Lightweight extractive prompt compressors score long inputs through independently encoded chunks. Global token selection cannot recover dependencies that were absent from local representations, and concatenating long query or option specifications into every chunk consumes the available local context budget. We first pool the specification with learned queries and use its summaries to condition the pooling queries shared across state chunks. A bidirectional Transformer then contextualizes both sets of summaries. Each original state token attends to this memory before budgeted extractive selection. We propose to evaluate evidence retention, downstream accuracy, latency and memory under controlled context dispersion, specification length and compression budgets.

**Kết luận.** HCC-Dual dùng specification để hướng dẫn việc tạo slot state, kết nối bằng chứng giữa các chunk qua global Transformer và đưa thông tin đó trở lại từng token qua fusion. Cần đánh giá cả khả năng giữ trọn bằng chứng lẫn accuracy của Jev ở cùng ngân sách, đồng thời đo độ trễ và bộ nhớ thực tế.

---

## References & artifacts

Các đường dẫn tương đối dùng khi thêm file vào `reports/` của KLTN. Có thể truy cập toàn bộ nguồn bằng [repository snapshot](https://github.com/thanhvinh0702/KLTN/tree/2c41ec032de7fcff3836adc0dd0ae5d826eb0a90).

- [Pilot report](pilot_report.md) · [LongReason report](long_reason_report.md) · [Cross-benchmark report](cross_benchmark_report.md) (phân tích trước đó; đặt cùng file này nếu muốn dùng relative links)
- [LongReason runs](../runs/long-reason/jev-1.14/) · [MMDM-long runs](../runs/mmdm-long/jev-1.14/)
- [MMDM adapter](../client/benchmark/mmdm/adapter.py) · [LEAN wrapper](../decision_gateway/service/compress/lean.py) · [Provence wrapper](../decision_gateway/service/compress/provence.py) · [LLMLingua-2 wrapper](../decision_gateway/service/compress/llmlingua2.py) · [Global sentence budget](../decision_gateway/service/compress/sentence_budget.py)

### Bibliography

1. Pan et al. (2024). *LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression.* [ACL Findings](https://aclanthology.org/2024.findings-acl.57/).
2. Lee et al. (2026). *LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training.* [arXiv:2612.03679](https://arxiv.org/abs/2612.03679) · [Model card](https://huggingface.co/nlpai-lab/LEAN-base) · [Config](https://huggingface.co/nlpai-lab/LEAN-base/blob/main/config.json).
3. Chirkova et al. (2025). *Provence: efficient and robust context pruning for retrieval-augmented generation.* [arXiv:2501.16214](https://arxiv.org/abs/2501.16214) · [Checkpoint](https://huggingface.co/naver/provence-reranker-debertav3-v1).
4. Chalkidis et al. (2022). *An Exploration of Hierarchical Attention Transformers for Efficient Long Document Classification.* [arXiv:2210.05529](https://arxiv.org/abs/2210.05529) · [Code](https://github.com/coastalcph/hierarchical-transformers).
5. Ainslie et al. (2020). *ETC: Encoding Long and Structured Inputs in Transformers.* [arXiv:2004.08483](https://arxiv.org/abs/2004.08483).
6. Guo et al. (2022). *LongT5: Efficient Text-To-Text Transformer for Long Sequences.* [arXiv:2112.07916](https://arxiv.org/abs/2112.07916).
7. Warner et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference.* [arXiv:2412.13663](https://arxiv.org/abs/2412.13663).
8. Dao et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* [arXiv:2205.14135](https://arxiv.org/abs/2205.14135). Dao (2023). *FlashAttention-2.* [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
9. Ling et al. (2025). *LongReason: A Synthetic Long-Context Reasoning Benchmark via Context Expansion.* [arXiv:2501.15089](https://arxiv.org/abs/2501.15089) · [Dataset](https://huggingface.co/datasets/lz1bytedance/LongReason).
10. Shen et al. (2026). *MMDM: Measuring Massive Multitask Decision Making.* [arXiv:2611.14309](https://arxiv.org/abs/2611.14309) · [Evaluation toolkit](https://github.com/mmdm-benchmark/mmdm).

