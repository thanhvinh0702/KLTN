# Decision Gateway

Gateway nhận `POST /v1/systemone` và yêu cầu `model_name` hoặc trường `model`
hiện có. Tên dạng `openrouter/<tác-giả>/<model>` chọn OpenRouter. Gateway bỏ
tiền tố `openrouter/` và gửi model ID gốc trong trường `model` đến OpenRouter.

```text
DecisionClient → API → DecisionService → UpstreamRepository → model endpoint
```

- `api/routes.py` nhận request, ánh xạ lỗi gateway sang mã HTTP và trả response.
- `api/console.py` cung cấp API đăng nhập và quản lý key, provider, danh sách model.
- `api/pages.py` phục vụ landing page và từng trang console.
- `middleware/request_logging.py` ghi log HTTP cho mỗi request System One.
- `service/decision.py` kiểm tra cấu trúc request và chọn provider.
- `models/console.py` định nghĩa schema request cho phần quản trị.
- `models/settings.py` định nghĩa cấu hình đã được nạp của gateway.
- `models/request_metrics.py` lưu thông tin định tuyến, nén và token cho log.
- `service/compress/` định nghĩa interface nén state và các bộ nén Random, LLMLingua-2, LEAN, Sentinel, CPC, Provence, HCC-Dual và HiDCC.
- `repository/upstream.py` gửi HTTP POST, dùng chung HTTP client cho các request.
- `repository/console.py` lưu cấu hình và phiên đăng nhập trong PostgreSQL.
- `config/settings.py` đọc cấu hình gateway.
- `main.py` khởi tạo API và các lớp phụ thuộc.

Gateway giữ nguyên `questions` và các trường bổ sung khi chuyển tiếp.
`state` chỉ thay đổi khi request bật nén.
Gateway giữ mã HTTP và `Content-Type` của upstream. Với response JSON dạng
object, gateway thêm `prompt_before` và `prompt_after` ở cấp ngoài, cùng cấp
với các trường upstream như `answers` và `usage`. Hai trường này là `state`
nhận vào và `state` thực sự gửi đến model. Nếu
upstream không kết nối được, gateway trả 502. Nếu upstream hết thời gian chờ,
gateway trả 504. `GET /health` kiểm tra tiến trình gateway.

Gateway ghi một dòng `decision_request` ở mức INFO cho mỗi `POST /v1/systemone`.
Log gồm mã HTTP, tên model, chiến thuật nén đã chọn, tỷ lệ nén, số ký tự
`state` trước và sau, thời gian nén và thời gian chờ upstream. `input_tokens`
lấy từ `usage` do model trả về. Log chỉ chứa số liệu và cấu hình request.

## Nén state

Gửi `compress: true`, `compression_ratio` từ 0 đến 1 và `compression_strategy`
để chọn bộ nén cho request. Ví dụ, `0.3` đặt mục tiêu bỏ 30% token của `state`.
Nếu request bỏ qua `compression_strategy`, gateway dùng
`GATEWAY_COMPRESSION_STRATEGY`, mặc định là `random`.

- `random` mặc định dùng `tiktoken` với `cl100k_base`, làm tròn số token cần
  bỏ xuống và giữ thứ tự các token còn lại.
- `llmlingua2` dùng checkpoint mBERT của Microsoft và chuyển `0.3` thành
  `rate=0.7`. Cài thêm `python -m pip install llmlingua`. Model được tải khi
  có request đầu tiên chọn `llmlingua2` và dùng chung trong mỗi tiến trình.
  `GATEWAY_LLMLINGUA_CHECKPOINT` chọn Hugging Face model ID, thư mục model
  đã export hoặc file `best.pt`/`last.pt` từ notebook full fine-tuning
  LLMLingua-2. Mặc định là checkpoint Microsoft gốc. Ví dụ
  `models/llmlingua2/synthetic-hcc-full-finetune-3epochs/best_model` hoặc
  `models/llmlingua2/synthetic-hcc-full-finetune-3epochs/best.pt`.
  Các đường dẫn tương đối tính từ thư mục gốc project. Gateway sử dụng
  tokenizer local tương ứng với checkpoint.
  Với PyTorch hỗ trợ CUDA, đặt `GATEWAY_LLMLINGUA_DEVICE=cuda` để dùng GPU.
  `GATEWAY_LLMLINGUA_BATCH_SIZE` đặt số đoạn xử lý mỗi lượt trong một request.
  Trên GPU 4 GB có thể bắt đầu với batch `8` và chạy benchmark ở concurrency `1`.
- `llmlingua2-prefix` dùng export từ notebook LLMLingua2 có conditioning.
  `GATEWAY_LLMLINGUA_PREFIX_CHECKPOINT` nhận thư mục run hoặc thư mục
  `best_model`. Gateway lấy tối đa 128 token đầu của specification từ
  câu hỏi, các phương án và tiêu chí, rồi đặt prefix trước từng chunk state.
  Ngân sách nén tính theo token mBERT của state. Strategy này dùng chung
  cấu hình thiết bị và batch size với `llmlingua2`.
- `lean` dùng checkpoint công khai `nlpai-lab/LEAN-base`. Cần `torch`,
  `transformers` và `huggingface_hub` trong môi trường Python. Gateway chỉ tải
  checkpoint ở request đầu tiên chọn LEAN. `GATEWAY_LEAN_DEVICE` mặc định là `cpu`
  và có thể đặt `cuda` nếu môi trường hỗ trợ CUDA.
  LEAN dùng `questions[*].instructions` để chấm độ liên quan của từng câu trong
  `state`. Mỗi câu hỏi dùng tối đa 128 token và mỗi lượt chấm dùng tối đa
  512 token kể cả câu hỏi. Gateway chọn các câu theo ngân sách `cl100k_base`
  và ghép lại theo thứ tự gốc. Các phương án trong `criteria` được chuyển nguyên
  sang decision model.
- `sentinel` dùng Qwen2.5-0.5B-Instruct và probe logistic regression công khai
  của nhóm tác giả. Proxy chạy local và chỉ được nạp ở request Sentinel đầu tiên.
  Gateway đọc hàng attention cuối của mỗi head, chấm câu trong `state` theo
  `questions[*].instructions` rồi giữ câu theo ngân sách `cl100k_base`.
  Cửa sổ mặc định là 32.768 token theo giới hạn của proxy, tính cả câu hỏi
  và template. `GATEWAY_SENTINEL_WINDOW_TOKENS` đặt cửa sổ nhỏ hơn khi cần.
  State được tách theo dấu kết câu và xuống dòng. Đoạn dài hơn 128 token không có
  chỗ tách (như JSON nén) được cắt nhỏ, ưu tiên cắt ở khoảng trắng hoặc dấu phân cách.
  `GATEWAY_SENTINEL_DEVICE` mặc định là `cpu` và có thể đặt `cuda`.
  Cần PyTorch và Transformers 5.x (`python -m pip install torch 'transformers>=5,<6'`).
  Hệ số probe được chuyển từ checkpoint công khai sang JSON và lưu cùng code.
  `GATEWAY_SENTINEL_PROBE` chọn probe khác, ví dụ
  `models/sentinel/synthetic-hcc-7epochs/probe_all_cases.json` do
  `notebooks/modal_train_sentinel.py` huấn luyện.
  [Paper Sentinel](https://arxiv.org/abs/2505.23277) · [Checkpoint probe](https://huggingface.co/ReRaWo/Sentinel)
- `cpc` dùng Llama 3.2 1B và LoRA CPC-1.0 công khai. Cài thêm
  `python -m pip install 'transformers>=5,<6' 'peft>=0.18,<1' 'sentence-splitter>=1.4,<2'`
  trong môi trường có PyTorch. Gateway nạp checkpoint ở request CPC đầu tiên.
  Đặt `GATEWAY_CPC_DEVICE=cuda` để dùng GPU. Mặc định là `cpu`.
  CPC mã hóa riêng `questions[*].instructions` và từng cửa sổ state tối đa 6.144
  token Llama bằng attention hai chiều. CPC lấy trung bình embedding theo câu rồi
  dùng cosine similarity để xếp hạng. Gateway chọn câu theo ngân sách
  `cl100k_base` và ghép theo thứ tự ban đầu.
  [Paper CPC](https://arxiv.org/abs/2409.01227) · [Checkpoint CPC 1B](https://huggingface.co/deadcode99/cpc-1.0-llama-1b-ds-v5-iter66-lora-bidirectional-attn)
- `provence` dùng checkpoint DeBERTa-v3 của NAVER, khoảng 430 triệu tham số, tải
  khi có request Provence đầu tiên. Dùng PyTorch, Transformers 5.x và
  `sentence-splitter`. Đặt `GATEWAY_PROVENCE_DEVICE=cuda` để dùng GPU.
  Model đọc `questions[*].instructions` cùng từng đoạn state. Mỗi lượt tối đa
  512 token, bao gồm tối đa 256 token câu hỏi và các token phân cách.
  Mặc định một câu đủ điều kiện nếu hơn nửa số token của nó có xác suất giữ
  lớn hơn `GATEWAY_PROVENCE_THRESHOLD=0.1`. Gateway dùng điểm trung bình của
  các token trong câu để chọn các câu đủ điều kiện dưới trần ngân sách
  `cl100k_base` do `compression_ratio` xác định. Tỷ lệ xóa thực tế có thể cao
  hơn mục tiêu. Đặt threshold về `0` để chọn câu theo điểm và ngân sách khi
  benchmark cần so sánh ở tỷ lệ nén gần nhau.
  [Paper Provence](https://arxiv.org/abs/2501.16214) · [Checkpoint và giấy phép](https://huggingface.co/naver/provence-reranker-debertav3-v1)
- `hcc` chạy HCC-Dual v1.
  Cần `torch`, `transformers`, `tokenizers` và `huggingface_hub` trong môi trường Python.
  Gateway nạp checkpoint `models/hcc-dual/synthetic-hcc-3epochs/best.pt` và
  shared LLMLingua-2 encoder từ Hugging Face cache local trong request HCC đầu tiên.
  Với checkpoint full fine-tuning, gateway nạp thêm `encoder_state_dict`
  để sử dụng trọng số shared encoder đã được fine-tune.
  Đặt `GATEWAY_HCC_DEVICE=cuda` để dùng GPU. Mặc định là `cpu`.
  Có thể đổi checkpoint qua `GATEWAY_HCC_CHECKPOINT`.
  HCC sử dụng full specification, question prefix tối đa 128 token, global
  cross-chunk attention và token-level KEEP scores. Với nhiều câu hỏi, lấy
  điểm KEEP lớn nhất trên mỗi state token. Chọn token theo ngân sách
  mBERT `1 - compression_ratio` và dựng lại nội dung theo offsets gốc.
  Nén mức token có thể cắt các record JSONL. Bộ nén giới hạn số chunk theo
  positional capacity của checkpoint.
  [Notebook huấn luyện](../notebooks/hcc_dual_training.ipynb).
- `hidcc` chạy HiDCC v2 với các refinement blocks và F3 fusion. Đặt
  `GATEWAY_HIDCC_DEVICE=cuda` để dùng GPU.
  `GATEWAY_HIDCC_CHECKPOINT` mặc định là
  `models/hidcc-v2/synthetic-hcc-full-finetune-3epochs/best.pt`.
  Đặt `DECISION_COMPRESSION_STRATEGY=hidcc` trong client để chạy benchmark.
  [Notebook huấn luyện HiDCC v2](../notebooks/hidcc_v2_training.ipynb).
- `hidcc-anchor` chạy HiDCC v2 có thêm anchor. Mỗi chunk chọn các câu hoặc record
  quan trọng nhất, tối đa 64 token, để token ở mọi chunk đọc trực tiếp cùng với
  các slot và toàn bộ token của specification. Anchor chỉ là bộ nhớ trao đổi giữa
  các chunk, nên một câu được chọn làm anchor vẫn có thể bị bỏ khi nén.
  Đặt `GATEWAY_HIDCC_ANCHOR_DEVICE=cuda` để dùng GPU.
  `GATEWAY_HIDCC_ANCHOR_CHECKPOINT` mặc định là
  `models/hidcc-v2-anchor/synthetic-hcc-joint-postnorm-7epochs/best.pt`.
  Checkpoint phải có `config`, `norm`, `anchor_budget` và thông tin encoder.
  Trên CUDA, model chạy bf16 như `hidcc` (fp16 nếu GPU không hỗ trợ bf16).
- `hidcc-spec-anchor` chọn anchor của state như `hidcc-anchor`, và rút gọn cả
  specification. Gateway chọn các câu luật liên quan nhất tới question, tối đa 512
  token cho cả specification, rồi ghép với các slot. Mỗi câu của state đọc phần
  rút gọn này, và kết quả được cộng vào mọi token của câu. State không đọc trực
  tiếp toàn bộ token specification.
  Đặt `GATEWAY_HIDCC_SPEC_ANCHOR_DEVICE=cuda` để dùng GPU.
  `GATEWAY_HIDCC_SPEC_ANCHOR_CHECKPOINT` mặc định là
  `models/hidcc-v2-anchor/synthetic-hcc-spec-anchor-prenorm-7epochs/best.pt`.
  Checkpoint cần các trường như `hidcc-anchor` và thêm `spec_anchor_budget`.
  [Kiến trúc](../docs/v4/hierarchical_cross_chunk_architecture_v4.md).

Số token đo bởi model có thể khác vì backend dùng tokenizer riêng.

Nén áp dụng cho `state` dạng chuỗi. Khi bỏ cờ nén hoặc đặt `compress: false`,
gateway giữ nguyên state, kể cả JSON hoặc null. Gateway bỏ các trường cấu hình
nén trước khi gửi request lên model. Khi bật nén, strategy không hợp lệ trả 400,
còn lỗi khởi tạo bộ nén trả 503.

```python
from client import DecisionClient

with DecisionClient("http://127.0.0.1:8000/v1/systemone", api_key="dg_your_gateway_key") as client:
    result = client.system_one(
        "The customer was charged twice for the same order.",
        {"duplicate": {"type": "noul", "instructions": "Was the customer charged twice?"}},
        model_name="openrouter/cloudflare/clef-flash",
        compress=True,
        compression_ratio=0.3,
        compression_strategy="llmlingua2",
    )
```

## Chạy từ thư mục gốc

```bash
source .venv/bin/activate
python -m pip install -r decision_gateway/requirements.txt
docker compose up -d --wait postgres
python -m uvicorn decision_gateway.main:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000` để xem landing page và chọn **Open console** để vào
`/console`. Console dùng một tài khoản
quản trị với mật khẩu mặc định `123123123`, hiển thị ngay trên trang đăng nhập.
Cấu hình `GATEWAY_ADMIN_PASSWORD` để đổi mật khẩu trước khi mở gateway ra mạng.
`GATEWAY_DATABASE_URL` mặc định trỏ đến PostgreSQL của Compose. Có thể cấu hình
một PostgreSQL khác trong `decision_gateway/.env` hoặc biến môi trường. Bản mẫu
nằm ở `decision_gateway/.env.example`.

Sidebar điều hướng giữa **Overview** (`/console`), **Providers**
(`/console/providers`) và **API keys** (`/console/keys`).

### Kết nối OpenRouter

1. Vào **Providers → OpenRouter** và lưu API key ở **Connections**.
2. Dùng tên model có tiền tố, ví dụ `openrouter/cloudflare/clef-flash`.
   **Available Models** có tên để sao chép và cho phép lưu thêm model để dùng lại.
3. Vào **API keys** và tạo gateway key. Sao chép key ngay khi nó hiện ra.
4. Đặt cấu hình client rồi chạy benchmark.

```dotenv
DECISION_BASE_URL=http://127.0.0.1:8000/v1/systemone
DECISION_API_KEY=dg_your_gateway_key
DECISION_MODEL=openrouter/cloudflare/clef-flash
```

Mọi `POST /v1/systemone` yêu cầu `Authorization: Bearer <gateway key>`.
Gateway gửi request đến `https://openrouter.ai/api/alpha/decisions` với model ID
và credential OpenRouter đã lưu. Model hợp lệ có thể gọi ngay cả khi chưa lưu
vào **Available Models**. OpenRouter xử lý việc kiểm tra model có phục vụ hay không.

PostgreSQL lưu hash của gateway key và phiên đăng nhập, cùng với danh sách model và
credential OpenRouter đã mã hóa. Sao lưu cả PostgreSQL và file
`decision_gateway/.secrets/provider.key` để khôi phục provider credential.
