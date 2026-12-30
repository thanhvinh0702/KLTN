# Decision client

DecisionClient gửi HTTP POST đến endpoint cấu hình và trả về response JSON.
`system_one()` tạo payload gồm `state`, `questions` và các trường bổ sung
do caller truyền vào. Client dùng Python 3.10+, `python-dotenv`, `tqdm` và `httpx`.

## Cấu trúc client

```text
client/
├── __init__.py         # Export DecisionClient cho notebook và Python
├── __main__.py         # Điểm vào của python3 -m client
├── cli.py              # Đọc tham số và gọi client hoặc benchmark
├── client/
│   └── decision.py     # API công khai DecisionClient
├── service/
│   └── decision.py     # Kiểm tra payload và gọi repository
├── repository/
│   └── http.py         # Gửi HTTP POST và đọc response JSON
├── config/
│   └── settings.py     # Nạp URL và API key từ đối số, môi trường, .env
├── benchmark/
│   ├── interface.py    # Interface chung cho các benchmark JSONL
│   ├── runner.py       # Đọc JSONL, gọi client, đo thời gian và ghi kết quả
│   └── mmdm/
│       ├── implementation.py  # Điều phối cách chấm MMDM
│       ├── adapter.py         # Chuyển đổi request và xác suất
│       └── metrics.py         # Tính các chỉ số của MMDM
├── example.json
├── .env
├── .env.example
└── README.md
```

Luồng gọi là `DecisionClient → DecisionService → HttpDecisionRepository`.
`DecisionClient` tạo payload từ các tham số gọi hàm. Service kiểm tra schema
request và repository xử lý phần HTTP.

## Chạy từ thư mục gốc project

Cài dependency vào môi trường Python dùng để chạy client.

```bash
python3 -m pip install -r client/requirements.txt
```

Đặt URL đầy đủ của endpoint trong `DECISION_BASE_URL` ở `client/.env`.
Ví dụ dùng `http://127.0.0.1:9931/v1/systemone` cho llama-server ở port 9931
hoặc `http://127.0.0.1:8000/v1/systemone` cho gateway ở port 8000.

```bash
python3 -m client
```

Nếu cần tạo lại file, chạy `cp client/.env.example client/.env`.
Điền `DECISION_API_KEY` nếu API cần Bearer token. Git bỏ qua `client/.env`.

Thứ tự ưu tiên là tham số Python → biến môi trường → `client/.env`.
Khi không có URL cấu hình, client dùng `http://127.0.0.1:8080/v1/systemone`.

Khi trỏ đến decision gateway, có thể đặt mặc định cho mọi request, gồm cả benchmark:

```dotenv
DECISION_MODEL=d1-2b
DECISION_COMPRESS=true
DECISION_COMPRESSION_RATIO=0.30
DECISION_COMPRESSION_STRATEGY=llmlingua2
```

`DECISION_MODEL` là tên model gửi lên endpoint. Khi gọi gateway, dùng tên có
tiền tố provider, ví dụ `openrouter/cloudflare/clef-flash`.
`DECISION_COMPRESS` nhận `true` hoặc `false`, mặc định là `false`.
Tỷ lệ nén từ 0 đến 1 và biểu thị phần token bỏ đi. Giá trị truyền trực tiếp
trong payload ưu tiên hơn cấu hình mặc định.
Đặt `DECISION_COMPRESSION_STRATEGY` thành `random`, `llmlingua2`, `llmlingua2-prefix`, `lean`, `sentinel`, `cpc`, `provence`, `hcc`, `hidcc`, `hidcc-anchor` hoặc `hidcc-spec-anchor` để chọn
cho cả benchmark. Để trống để dùng mặc định của endpoint. Khi gọi từ Python,
có thể truyền `compression_strategy="llmlingua2"` vào `system_one()`.

Khi gửi một request, CLI nhận `--input` là đường dẫn file JSON và dùng
`client/example.json` nếu bỏ qua. Các trường bổ sung như `model` có thể đặt
trực tiếp trong file request.

Response JSON được in ra stdout hoặc lưu vào file chỉ định bằng `--output`.
Thời gian HTTP round-trip được in ra stderr
(bao gồm network, hàng đợi, gateway và inference; không phải thời gian model thuần).
Có thể lưu response bằng `python3 -m client > result.json`.
Lỗi HTTP hiển thị status và nội dung lỗi từ server, chương trình trả exit code 1.
Client tái sử dụng kết nối HTTP nếu server cho phép. Mỗi mẫu được gửi một lần
để tránh lặp inference và làm sai số liệu pilot.

## Dùng trong notebook

```python
from client import DecisionClient

client = DecisionClient(timeout=120)
result = client.system_one(
    state="I was charged twice this month.",
    questions={
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this request?",
            "criteria": {
                "billing": "Charges and refunds",
                "technical": "App or site faults",
            },
        }
    },
)
result
```

Có thể đọc toàn bộ request từ file rồi gọi `client.send(payload)`.
`state` có thể là chuỗi, JSON hoặc `None`; `questions` là dictionary có tên cho
từng câu hỏi. Các trường bổ sung được chuyển nguyên đến server.

## Pilot với MMDM

Chạy benchmark qua URL đã cấu hình trong `client/.env`.

```bash
python3 -m client run_benchmark \
  --input data/mmdm/mmdm.jsonl \
  --output runs/d1-benchmark
```

Benchmark chạy toàn bộ mẫu trong file JSONL đầu vào. Thanh tiến độ hiển thị số
mẫu đã xử lý, tốc độ và thời gian còn lại ước tính. Để chạy pilot nhỏ,
tạo một file JSONL chỉ chứa các mẫu muốn thử và truyền file đó vào `--input`.
Mỗi lần chạy dùng một thư mục output mới.

Đặt `DECISION_BENCHMARK_CONCURRENCY=4` trong `client/.env` hoặc biến môi
trường để gửi tối đa 4 request cùng lúc. Dùng `1` để chạy tuần tự, cũng là
giá trị mặc định khi bỏ cấu hình. Mỗi request vẫn chứa một mẫu.
`summary.json` ghi `concurrency` và `samples_per_second` để so sánh tốc độ.
Benchmark ghi lỗi kết nối và lỗi HTTP theo từng mẫu rồi tiếp tục với mẫu kế tiếp.

Để thêm benchmark JSONL, tạo một lớp theo interface `Benchmark` trong package
riêng. Viết `metadata()` để nhận diện mẫu, `build_request()` để chuyển dòng
đầu vào thành request, `score()` để chấm response và `summarize()` để tổng
hợp các chỉ số. Truyền instance qua `run_benchmark(..., benchmark=MyBenchmark())`.
Runner xử lý các phần chung như tiến độ, lỗi, thời gian, token và file output.
CLI tiếp tục mặc định chạy MMDM.

- `predictions.jsonl` lưu ID mẫu, kết quả chấm, độ trễ và nội dung model
  trong `response`. Các trường trùng với kết quả chấm được bỏ khỏi `response`.
  `usage` chỉ lưu ở cấp ngoài. Lỗi HTTP có mã riêng trong `http_status`.
- Khi gateway trả prompt, `prompt_before` lưu `state` đầu vào và
  `prompt_after` lưu state đã gửi lên model. Nếu có `prompt_before` mà thiếu
  `prompt_after`, hai giá trị giống nhau và file chỉ lưu một bản.
- `summary.json` lưu số mẫu, accuracy cho nhãn hard single, exact Top-N match
  cho nhãn tập hợp và Brier score cho nhãn mềm. Top-N dùng kích thước tập đáp án
  ở bước chấm. Đồng điểm ở ranh giới Top-N được tính là sai.
  Accuracy và Top-N tính mẫu lỗi là sai.
- ECE dùng 10 bin theo xác suất của phương án được chọn trên các mẫu hard
  single chấm được. Với `score` và `noul`, phương án có xác suất lớn nhất được
  dùng để tính accuracy và ECE. Brier score đi kèm tỷ lệ mẫu mềm chấm được.
- Độ trễ trung bình và P95 tính trên request chấm được. Token usage lấy từ
  backend khi có, kèm số mẫu có báo cáo token.

Benchmark gửi `state` và câu hỏi đã chuyển đổi qua `DecisionClient`. Nhãn chỉ
được dùng để chấm ở client. Khi pilot trên backend chỉ hỗ trợ một số task,
chuẩn bị file đầu vào gồm các task đó. Lỗi của backend xuất hiện trong kết quả.

Ví dụ chuyển một bản ghi **single choice** từ DataFrame:

```python
row = df[df["task"] == "choice"].iloc[0]
result = client.system_one(
    state=row["state"],
    questions={
        "decision": {
            "type": "choice",
            "instructions": row["question"],
            "criteria": {
                option["id"]: f'{option["name"]}: {option["criteria"]}'
                for option in row["options"]
            },
        }
    },
)
```

Giữ ID và thứ tự options để đối chiếu với nhãn. Không đưa `gold`,
`correct_option_ids` hoặc `answer` vào request. Lấy token sử dụng từ response
backend khi có; số token trong `df['lengths']` dùng tokenizer khác.

Với MMDM `multichoice`, benchmark gửi `type: "choice"` và lấy toàn bộ
`probabilities` để xếp hạng. Thứ hạng Top-N được chấm bằng nhãn tại client.
Độ dài input cũng phải phù hợp với context và batch của model server.
