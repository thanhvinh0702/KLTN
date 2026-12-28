# HCC-Dual — Training corpus

Corpus phục vụ huấn luyện decision-aware extractive prompt compression theo [thiết kế xây dựng dữ liệu HCC-Dual](../../docs/HCC_Dual_training_data_construction%282%29.md). Dữ liệu được thu thập mới từ upstream hoặc sinh mới đối với Synthetic HCC. Đơn vị đếm là một decision case (một arm đối với counterfactual pair).

**25.000 cases** gồm **20.000 train**, **2.501 validation** và **2.499 test**. Quota 20.000 áp dụng cho các case ứng viên train đã chuẩn hóa. Giai đoạn hiện tại có reference answer từ nguồn hoặc solver. KEEP/DROP mask, teacher alignment và downstream Jev validation thuộc giai đoạn tiếp theo.

Tập train có tổng cộng **59.396.840 state tokens**, **16.021.158 specification tokens** và **75.417.998 visible task tokens** theo tokenizer mBERT.

Seed thu thập và chia nhóm là `736119`. Nguồn, revision, checksum của từng file, cross-tab độ dài và trạng thái kiểm định được lưu trong [manifest.json](manifest.json).

## 1. Thành phần corpus

| Dataset | Train | Validation | Test | Tổng | Tỷ lệ train | Vai trò |
| --- | --- | --- | --- | --- | --- | --- |
| [Synthetic HCC](synthetic-hcc/) | 6.000 | 750 | 750 | 7.500 | 30,00% | Counterfactual remote dependencies, specification switching |
| [ToolMind](toolmind/) | 5.000 | 625 | 625 | 6.250 | 25,00% | Tool selection, workflow, agent state tracking |
| [ContractNLI](contract-nli/) | 2.500 | 313 | 312 | 3.125 | 12,50% | Entailment, contradiction, exceptions và negation |
| [OpenRubric-v2](openrubric-v2/) | 1.500 | 188 | 187 | 1.875 | 7,50% | So sánh hai response theo rubric |
| [HotpotQA](hotpotqa/) | 2.000 | 250 | 250 | 2.500 | 10,00% | Multi-hop QA với supporting facts và distractors |
| [MuSiQue](musique/) | 2.000 | 250 | 250 | 2.500 | 10,00% | Multi-hop QA 2–4 hops |
| [BABILong](babilong/) | 1.000 | 125 | 125 | 1.250 | 5,00% | Temporal state, fact tracking trong long context |
| **Tổng** | **20.000** | **2.501** | **2.499** | **25.000** | **100%** |  |

Mỗi thư mục chứa hai file JSONL có cùng số records và cùng trường `id` theo thứ tự dòng.

- `raw.jsonl` chứa các records nguồn đã chọn và metadata truy xuất.
- `decision.jsonl` chứa các decision case đã chuẩn hóa theo schema MMDM của benchmark runner.

## 2. Nguồn và quyết định chuyển đổi

### 2.1. Synthetic HCC

Sinh 3.750 cặp độc lập, gồm 3.000 cặp train. Các arm được giữ cùng split. Template families và miền nghiệp vụ được tách giữa train, validation và test. Solver xác định reference answer, kiểm tra local target chunk và biến thay đổi theo từng pattern.

- State $S$ gồm các record quan sát, selector, cập nhật, quan hệ hoặc nhiễu. Có 4 kiểu biểu diễn prose, JSONL, table và log.
- Specification $D$ gồm instruction, lựa chọn và shared criteria. Với specification-switch, question và state giữ nguyên trong hai arm, criteria thay đổi.
- 1.176 cặp remote được chèn thêm distractor theo nguyên chunk để đạt mục tiêu state dài. Cả hai arm giữ nguyên dữ kiện quyết định và đáp án của chúng.

| Pattern | Train cases | Toàn bộ cases |
| --- | --- | --- |
| backward_selector | 900 | 1.124 |
| forward_selector | 700 | 876 |
| multi_hop_join | 1.000 | 1.252 |
| temporal_override | 800 | 1.000 |
| constraint_comparison | 800 | 1.000 |
| specification_switch | 1.200 | 1.500 |
| irrelevant_perturbation | 600 | 748 |

| Kiểu biểu diễn S | Cases |
| --- | --- |
| prose | 1.910 |
| jsonl | 1.894 |
| log | 1.874 |
| table | 1.822 |

### 2.2. ToolMind

Nguồn [Nanbeige/ToolMind](https://huggingface.co/datasets/Nanbeige/ToolMind) tại revision `8020ed1c03c367e4eb720ac3828ab4b0b95d8baf`, lấy từ `graph_syn_datasets/graphsyn.jsonl`. Chọn các trajectory graph-based có final tool calls tương thích schema, lấy mẫu từ các byte range phân tán trên file upstream.

- State là lịch sử tương tác quan sát trước target call, gồm các messages và tool outputs đã có. Các đoạn reasoning ẩn được loại khỏi decision state.
- Question là yêu cầu user mới nhất. Options chứa tên các tools và schema đầy đủ trong criteria.
- Reference là tool hoặc tập tool được ghi nhận trong nguồn. Corpus có 5.022 single-choice và 1.228 set-valued multichoice cases.
- Group split theo hash của tập tool schemas. Giấy phép nguồn Apache-2.0.

### 2.3. ContractNLI

Nguồn [ContractNLI](https://stanfordnlp.github.io/contract-nli/) official train của release v1, CC BY 4.0. Mỗi case gồm toàn bộ contract trong state, hypothesis trong question, ba options Entailment, Contradiction và NotMentioned cùng định nghĩa label.

Raw giữ document, hypothesis và annotation gốc. Group được xác định theo contract ID. Các claims thuộc cùng contract được xếp chung một split.

| Nhãn gốc | Số cases |
| --- | --- |
| Entailment | 1.153 |
| NotMentioned | 1.143 |
| Contradiction | 829 |

### 2.4. OpenRubric-v2

Nguồn [OpenRubrics/OpenRubric-v2](https://huggingface.co/datasets/OpenRubrics/OpenRubric-v2) tại revision `d1048e9e0375034d1dafb53392789cd368424861`. Chọn các cặp A/B có winner hợp lệ, instruction, rubric và hai responses đầy đủ.

- State gồm Response A và Response B có ranh giới rõ.
- Question chứa instruction gốc và yêu cầu so sánh. Options chứa shared rubric trong criteria.
- Reference là winner do nguồn ghi nhận. Raw giữ judge metadata phục vụ audit. Group split theo instruction.
- Dataset card chưa khai báo rõ license, thông tin provenance được ghi trong manifest.

| Nhóm nguồn | Cases |
| --- | --- |
| ultrafeedback | 977 |
| magpie | 516 |
| skywork | 382 |

### 2.5. HotpotQA

Nguồn [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa), revision `1908d6afbbead072334abe2965f91bd2709910ab`, config distractor, official train, CC BY-SA 4.0.

State chứa tiêu đề và câu văn của các context paragraphs. Question giữ câu hỏi gốc. Options được tạo theo loại đáp án, dùng lựa chọn so sánh rõ ràng khi có thể. Raw giữ original answer và supporting-fact annotations. Các supporting pages được gán vào cùng split trong phạm vi dataset.

| Loại câu hỏi / độ khó | Cases |
| --- | --- |
| bridge_medium | 566 |
| bridge_easy | 483 |
| comparison_medium | 479 |
| bridge_hard | 468 |
| comparison_hard | 269 |
| comparison_easy | 235 |

### 2.6. MuSiQue

Nguồn [bản mirror MuSiQue-Ans](https://huggingface.co/datasets/dgslibisey/MuSiQue) tại revision `c8f4f8c9465fb69d31a8eae894c3fd509c4ca321`, file `musique_ans_v1.0_train.jsonl`. [Dự án MuSiQue chính thức](https://github.com/StonyBrookNLP/musique) công bố CC BY 4.0.

Chọn answerable train rows. State gồm các paragraphs có title, question gốc và MC options dựa trên answer type. Raw giữ question decomposition, answer aliases và supporting-paragraph IDs. Các supporting pages được gán vào cùng split trong phạm vi dataset.

| Số hops | Cases |
| --- | --- |
| 2-hop | 1.150 |
| 3-hop | 1.118 |
| 4-hop | 232 |

### 2.7. BABILong

Nguồn [RMT-team/babilong-train-5k-samples](https://huggingface.co/datasets/RMT-team/babilong-train-5k-samples), revision `b3513ef7c25c54ce706054530d47668c532019d6`. Chọn một length variant trên mỗi underlying bAbI story và đối chiếu story, câu hỏi và đáp án với bAbI en-10k official train.

State gồm story facts xen lẫn PG-19 background. Question giữ câu hỏi gốc. Options thuộc tập locations, yes/no hoặc yes/no/maybe tùy task. Raw giữ release record, supporting-fact IDs gốc và offsets của các facts trong long context. Đã kiểm tra thứ tự và khả năng ánh xạ các facts. Dataset card của release chưa khai báo rõ license và không cung cấp background book IDs.

| Task | Cases |
| --- | --- |
| qa1 | 227 |
| qa10 | 195 |
| qa2 | 225 |
| qa3 | 212 |
| qa6 | 194 |
| qa9 | 197 |

| Length variant upstream | Cases |
| --- | --- |
| 0k | 280 |
| 1k | 342 |
| 2k | 1 |
| 4k | 421 |
| 8k | 206 |

## 3. Decision schema

Các decision có cấu trúc tương thích với client benchmark MMDM. ID là số nguyên duy nhất trong từng dataset. `source_id` nhận diện raw record hoặc arm gốc. Join raw và decision theo `id` trong cùng thư mục.

| Trường | Ý nghĩa |
| --- | --- |
| `id`, `source_id`, `source`, `source_revision` | Định danh và provenance |
| `group_id`, `split` | Group và split (train / validation / test) |
| `state` | State S, phần nội dung được phép nén |
| `question` | Instruction Q đầy đủ |
| `options[]` | ID, name và criteria của từng lựa chọn |
| `task`, `label_semantics` | choice / categorical_hard hoặc multichoice / set_hard |
| `correct_option_ids`, `answer`, `gold` | Reference answer và phân phối xác suất gold theo thứ tự options |
| `category`, `task_category`, `task_subcategory` | Phân loại nhiệm vụ và reasoning pattern |
| `format_policy` | Dạng state (plain_text, record_text, jsonl, response_pair) |
| `lengths` | Thống kê số token và số state chunks |

`answer`, `gold`, `correct_option_ids`, ID, split và metadata nguồn chỉ phục vụ supervision/đánh giá. Input model gồm `question`, `options` và `state`.

Trong ToolMind, `correct_option_ids` có thể chứa nhiều tools. `gold` phân phối đều trên tập tools đó.

## 4. Quy ước thống kê token

Mọi số liệu dưới đây được tính từ các `decision.jsonl` cuối cùng và đối chiếu checksum trong manifest. Tokenizer là `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`, revision `5f0c82792b7ea14c6484e015b6a072009496b7f2`.

Đơn vị là content subword tokens của mBERT. Các độ dài chưa tính special tokens, padding hoặc repeated question prefix. P25, P50, P75 và P95 dùng phân vị nội suy tuyến tính trên các cases. P50 là median. Các số trung bình và phân vị được làm tròn đến một chữ số thập phân.

| Trường `lengths` | Cách tính |
| --- | --- |
| `state_tokens` | L = tokenize(S) |
| `question_tokens` | Q = tokenize(question) đầy đủ, trước khi giới hạn prefix |
| `option_name_tokens` | Tổng token của các option names |
| `option_criteria_tokens` | Tổng token của criteria của tất cả options |
| `specification_tokens` | U = tokenize(question + option names + option criteria), theo serialization trong collector |
| `state_question_tokens` | Token của S và Q |
| `visible_task_tokens` | L + U, độ dài content của toàn bộ decision |
| `state_capacity` | 512 − 3 − min(Q, 128) |
| `state_chunks` | ceil(L / state_capacity), với contiguous non-overlap chunking |

Criteria dùng chung ở Synthetic HCC và OpenRubric-v2 xuất hiện trong từng option theo decision schema. Số token U ở đây đo specification dạng flat thực tế của decision file. Serializer canonical chỉ lưu shared criteria một lần có thể cho U nhỏ hơn. Token usage từ API downstream được đo riêng.

## 5. Thống kê độ dài trên toàn bộ 25.000 cases

### 5.1. State S

| Dataset | Min | Mean | P25 | P50 | P75 | P95 | Max | Tổng token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic HCC | 423 | 5.436,1 | 1.894,0 | 4.058,5 | 9.038,0 | 10.988,0 | 23.917 | 40.770.846 |
| ToolMind | 67 | 1.860,1 | 269,2 | 783,5 | 2.323,8 | 7.540,6 | 33.091 | 11.625.811 |
| ContractNLI | 377 | 2.766,3 | 1.627,0 | 2.449,0 | 3.315,0 | 5.445,0 | 13.181 | 8.644.673 |
| OpenRubric-v2 | 10 | 530,3 | 203,5 | 368,0 | 737,5 | 1.538,6 | 2.885 | 994.260 |
| HotpotQA | 93 | 1.295,5 | 1.038,0 | 1.259,0 | 1.511,2 | 2.028,1 | 3.550 | 3.238.745 |
| MuSiQue | 879 | 2.272,5 | 1.895,8 | 2.239,5 | 2.587,0 | 3.146,3 | 4.202 | 5.681.298 |
| BABILong | 12 | 2.767,5 | 677,0 | 2.097,5 | 3.838,0 | 8.154,6 | 8.624 | 3.459.419 |
| **Toàn bộ** | 10 | 2.976,6 | 728,8 | 1.891,0 | 3.760,0 | 10.030,0 | 33.091 | 74.415.052 |

### 5.2. Question Q

| Dataset | Min | Mean | P25 | P50 | P75 | P95 | Max | Tổng token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic HCC | 15 | 17,7 | 15,0 | 17,0 | 19,0 | 23,0 | 28 | 132.900 |
| ToolMind | 24 | 100,6 | 52,0 | 67,0 | 94,0 | 253,0 | 2.260 | 628.682 |
| ContractNLI | 32 | 41,1 | 37,0 | 40,0 | 46,0 | 50,0 | 57 | 128.312 |
| OpenRubric-v2 | 18 | 82,6 | 29,0 | 40,0 | 72,0 | 286,4 | 1.698 | 154.912 |
| HotpotQA | 6 | 23,0 | 15,0 | 19,0 | 25,0 | 54,0 | 127 | 57.433 |
| MuSiQue | 6 | 21,0 | 16,0 | 20,0 | 25,0 | 33,0 | 52 | 52.537 |
| BABILong | 4 | 6,3 | 5,0 | 6,0 | 7,0 | 10,0 | 11 | 7.849 |
| **Toàn bộ** | 4 | 46,5 | 17,0 | 25,0 | 49,0 | 114,0 | 2.260 | 1.162.625 |

### 5.3. Full specification D

| Dataset | Min | Mean | P25 | P50 | P75 | P95 | Max | Tổng token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic HCC | 77 | 547,7 | 79,0 | 97,0 | 141,0 | 4.043,0 | 7.322 | 4.107.584 |
| ToolMind | 391 | 2.291,7 | 1.058,0 | 1.749,0 | 3.331,2 | 5.317,6 | 8.962 | 14.323.214 |
| ContractNLI | 83 | 92,1 | 88,0 | 91,0 | 97,0 | 101,0 | 108 | 287.687 |
| OpenRubric-v2 | 137 | 502,8 | 393,0 | 465,0 | 569,0 | 802,3 | 2.010 | 942.836 |
| HotpotQA | 10 | 31,7 | 21,0 | 28,0 | 37,0 | 64,0 | 139 | 79.237 |
| MuSiQue | 12 | 31,3 | 25,0 | 31,0 | 36,0 | 46,0 | 72 | 78.315 |
| BABILong | 9 | 13,3 | 10,0 | 14,0 | 15,0 | 20,0 | 21 | 16.637 |
| **Toàn bộ** | 9 | 793,4 | 77,0 | 97,0 | 867,2 | 4.057,0 | 8.962 | 19.835.510 |

### 5.4. Options, criteria và total visible task

| Dataset | Options min–max | Options mean | Name tokens mean | Criteria tokens mean | Visible mean | Visible P50 | Visible P95 | Visible max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic HCC | 2–2 | 2,0 | 5,9 | 524,0 | 5.983,8 | 4.476,0 | 11.111,0 | 24.014 |
| ToolMind | 2–19 | 7,4 | 44,2 | 2.147,0 | 4.151,8 | 3.224,5 | 10.665,2 | 33.883 |
| ContractNLI | 3–3 | 3,0 | 9,0 | 42,0 | 2.858,4 | 2.535,0 | 5.530,4 | 13.289 |
| OpenRubric-v2 | 2–2 | 2,0 | 4,0 | 416,2 | 1.033,1 | 855,0 | 2.160,9 | 3.552 |
| HotpotQA | 2–4 | 3,3 | 8,7 | 0,0 | 1.327,2 | 1.290,0 | 2.064,1 | 3.577 |
| MuSiQue | 2–4 | 4,0 | 10,3 | 0,0 | 2.303,8 | 2.268,5 | 3.176,7 | 4.224 |
| BABILong | 2–6 | 4,3 | 7,0 | 0,0 | 2.780,8 | 2.111,5 | 8.170,2 | 8.640 |
| **Toàn bộ** | 2–19 | 3,9 | 16,5 | 730,4 | 3.770,0 | 2.333,0 | 10.564,0 | 33.883 |

Total visible bao gồm cả state và specification. Các độ dài question và options có thể tăng mạnh trong ToolMind do yêu cầu và tool schemas. Synthetic specification-switch và rubric response comparison cung cấp các trường hợp D dài.

### 5.5. Question vượt question-prefix cap 128

| Dataset | Q > 128 (toàn bộ) | Tỷ lệ | Q > 128 (train) | Tỷ lệ train |
| --- | --- | --- | --- | --- |
| Synthetic HCC | 0 | 0,00% | 0 | 0,00% |
| ToolMind | 795 | 12,72% | 619 | 12,38% |
| ContractNLI | 0 | 0,00% | 0 | 0,00% |
| OpenRubric-v2 | 203 | 10,83% | 163 | 10,87% |
| HotpotQA | 0 | 0,00% | 0 | 0,00% |
| MuSiQue | 0 | 0,00% | 0 | 0,00% |
| BABILong | 0 | 0,00% | 0 | 0,00% |
| **Toàn bộ** | 998 | 3,99% | 782 | 3,91% |

Với HCC-Dual, prefix cục bộ nhận tối đa 128 question tokens. Full Q vẫn thuộc specification branch.

## 6. Thống kê phục vụ training

### 6.1. Độ dài theo nguồn trên riêng 20.000 train cases

Trong bảng này, mỗi ô S/Q/D hiển thị Mean / P50 / P95 theo đơn vị mBERT tokens.

| Dataset | Train cases | S mean / P50 / P95 | Q mean / P50 / P95 | D mean / P50 / P95 | Visible mean |
| --- | --- | --- | --- | --- | --- |
| Synthetic HCC | 6.000 | 5.444,8 / 4.063,0 / 10.973,1 | 17,7 / 17,0 / 23,0 | 562,2 / 94,5 / 4.044,0 | 6.006,9 |
| ToolMind | 5.000 | 1.836,2 / 782,5 / 7.478,8 | 99,2 / 66,0 / 242,1 | 2.304,8 / 1.760,0 / 5.323,0 | 4.141,0 |
| ContractNLI | 2.500 | 2.777,6 / 2.440,0 / 5.669,0 | 41,1 / 40,0 / 50,0 | 92,1 / 91,0 / 101,0 | 2.869,7 |
| OpenRubric-v2 | 1.500 | 518,6 / 366,5 / 1.450,1 | 82,5 / 39,0 / 292,0 | 503,8 / 469,0 / 802,0 | 1.022,4 |
| HotpotQA | 2.000 | 1.295,8 / 1.255,5 / 2.037,4 | 22,8 / 19,0 / 53,0 | 31,6 / 28,0 / 63,0 | 1.327,3 |
| MuSiQue | 2.000 | 2.263,0 / 2.228,0 / 3.132,5 | 21,0 / 20,0 / 33,0 | 31,1 / 31,0 / 45,0 | 2.294,1 |
| BABILong | 1.000 | 2.707,8 / 1.933,0 / 8.124,1 | 6,3 / 6,0 / 9,0 | 13,2 / 14,0 / 19,0 | 2.721,0 |
| **Toàn bộ** | 20.000 | 2.969,8 / 1.891,5 / 10.030,0 | 46,1 / 24,0 / 113,0 | 801,1 / 97,0 / 4.086,1 | 3.770,9 |

### 6.2. Độ dài tổng hợp theo split

| Split | Cases | S mean | S P95 | Q mean | Q P95 | D mean | D P95 | Tổng S tokens | Tổng visible tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 20.000 | 2.969,8 | 10.030,0 | 46,1 | 113,0 | 801,1 | 4.086,1 | 59.396.840 | 75.417.998 |
| validation | 2.501 | 3.009,1 | 10.015,0 | 48,4 | 119,0 | 772,8 | 4.038,0 | 7.525.820 | 9.458.670 |
| test | 2.499 | 2.998,2 | 10.355,2 | 47,6 | 117,0 | 752,9 | 4.040,0 | 7.492.392 | 9.373.894 |
| all | 25.000 | 2.976,6 | 10.030,0 | 46,5 | 114,0 | 793,4 | 4.057,0 | 74.415.052 | 94.250.562 |

### 6.3. Phân bổ state chunks theo nguồn trên tập train

| Dataset | 1 chunk | 2–4 chunks | 5–16 chunks | >16 chunks |
| --- | --- | --- | --- | --- |
| Synthetic HCC | 694 | 838 | 1.956 | 2.512 |
| ToolMind | 2.045 | 1.224 | 1.380 | 351 |
| ContractNLI | 34 | 750 | 1.651 | 65 |
| OpenRubric-v2 | 996 | 477 | 27 | 0 |
| HotpotQA | 31 | 1.810 | 159 | 0 |
| MuSiQue | 0 | 600 | 1.400 | 0 |
| BABILong | 200 | 300 | 427 | 73 |
| **Tổng** | **4.000** | **5.999** | **7.000** | **3.001** |
| Tỷ lệ thực tế | 20,00% | 30,00% | 35,00% | 15,01% |
| Design target | 20% | 30% | 35% | 15% |

Các trường hợp >16 chunks gồm natural long contexts và synthetic remote pairs được tăng khoảng cách bằng nhiễu chung. Nhóm state một chunk được cân bằng từ các record ngắn và response/tool histories ngắn.

### 6.4. Full specification length theo nguồn trên tập train

| Dataset | ≤512 tokens | 513–2.048 tokens | >2.048 tokens |
| --- | --- | --- | --- |
| Synthetic HCC | 5.288 | 260 | 452 |
| ToolMind | 55 | 2.841 | 2.104 |
| ContractNLI | 2.500 | 0 | 0 |
| OpenRubric-v2 | 932 | 568 | 0 |
| HotpotQA | 2.000 | 0 | 0 |
| MuSiQue | 2.000 | 0 | 0 |
| BABILong | 1.000 | 0 | 0 |
| **Tổng** | **13.775** | **3.669** | **2.556** |
| Tỷ lệ thực tế | 68,88% | 18,34% | 12,78% |
| Design target | 70% | 20% | 10% |

### 6.5. Cross-tab state chunks × specification length

| State chunks | D ≤512 | D 513–2.048 | D >2.048 | Tổng |
| --- | --- | --- | --- | --- |
| 1 | 1.331 | 1.813 | 856 | 4.000 |
| 2-4 | 4.325 | 1.090 | 584 | 5.999 |
| 5-16 | 5.469 | 657 | 874 | 7.000 |
| >16 | 2.650 | 109 | 242 | 3.001 |

Các cases có S một chunk và D dài là nhóm kiểm chứng cho specification conditioning. Các cases có S nhiều chunks và D ngắn phục vụ kiểm chứng remote-state interaction.

### 6.6. Số chunk thực tế trên tập train

Với state branch, M được lấy từ trường state_chunks. Với specification branch, P = ceil(U / 510), sử dụng window 512 và hai special tokens.

| Dataset | M mean | M P50 | M P95 | M max | P mean | P P50 | P P95 | P max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic HCC | 11,7 | 9,0 | 23,0 | 49 | 1,8 | 1,0 | 8,0 | 15 |
| ToolMind | 5,0 | 2,0 | 19,0 | 75 | 5,0 | 4,0 | 11,0 | 16 |
| ContractNLI | 6,4 | 6,0 | 12,0 | 30 | 1,0 | 1,0 | 1,0 | 1 |
| OpenRubric-v2 | 1,6 | 1,0 | 4,0 | 7 | 1,4 | 1,0 | 2,0 | 4 |
| HotpotQA | 3,2 | 3,0 | 5,0 | 8 | 1,0 | 1,0 | 1,0 | 1 |
| MuSiQue | 5,1 | 5,0 | 7,0 | 9 | 1,0 | 1,0 | 1,0 | 1 |
| BABILong | 6,0 | 4,5 | 17,0 | 18 | 1,0 | 1,0 | 1,0 | 1 |
| **Toàn bộ** | 6,8 | 5,0 | 22,0 | 75 | 2,3 | 1,0 | 9,0 | 16 |

### 6.7. Cross-chunk evidence

| Split | Cases | Structural remote-state | Long D specification-switch | Tổng proxy | Tỷ lệ |
| --- | --- | --- | --- | --- | --- |
| train | 20.000 | 7.794 | 712 | 8.506 | 42,53% |
| validation | 2.501 | 952 | 86 | 1.038 | 41,50% |
| test | 2.499 | 978 | 72 | 1.050 | 42,02% |

Remote-state evidence được đếm từ counterfactual remote-state pairs hoặc source supporting evidence xuất hiện ở các state chunks khác nhau. Nhóm specification-switch với D dài hơn 512 tokens được thống kê bổ sung. Đây là chỉ báo cấu trúc về dependency. Sufficiency và decision preservation cần kiểm định riêng.

## 7. Kiểm định và phạm vi sử dụng

- 25.000/25.000 records tương thích với MMDM request adapter và scoring bằng response tham chiếu chạy cục bộ.
- Mỗi dataset có raw/decision cùng ID, exact dedup theo nội dung decision và group split isolation trong dataset.
- Counterfactual pairs đầy đủ hai arm. Factual solver xác minh reference và các kiểm tra chunk mục tiêu trong quá trình sinh.
- ToolMind giữ reference tool call gốc và lọc các case khớp mẫu credential. Reasoning ẩn được loại khỏi decision state.
- QA alternatives sinh bằng quy tắc theo loại đáp án và đối chiếu lựa chọn rõ ràng. Audit ngữ nghĩa về tính duy nhất của đáp án, near-duplicate/semantic audit và full PII audit vẫn cần thực hiện.
- Dữ liệu ở giai đoạn chuẩn hóa raw candidates. Teacher extraction, alignment, token labels KEEP/DROP và Jev validation thuộc pipeline huấn luyện tiếp theo.

Mọi revision nguồn, giấy phép được công bố, checksum và thống kê phân tầng chi tiết nằm trong [manifest.json](manifest.json). Script thu thập và chuẩn hóa là [collect.py](collect.py).
