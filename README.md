# EduTutor AI Backend API

Backend REST API xây dựng bằng **FastAPI** phục vụ web demo **EduTutor** (trợ giảng AI cá nhân hóa dựa trên RAG & Persona Modeling).

Hệ thống chạy **LLM (`qwen3:8b`)** và **Embedding (`bge-m3`)** hoàn toàn **local qua Ollama**, đồng thời bọc lớp API Gateway chuẩn production với:

- **Xác thực API key** (`X-API-Key` hoặc `Authorization: Bearer <key>`, so sánh constant-time).
- **CORS** cấu hình theo từng môi trường qua `.env`.
- **Rate limiting** theo từng API key hoặc IP (tích hợp `slowapi`, sẵn sàng nâng cấp Redis).
- **Bảo mật API key LLM tuyệt đối ở backend** — không lộ ra frontend hoặc GitHub (`.env` nằm trong `.gitignore`).
- **Chuyển đổi linh hoạt Local ↔ Cloud** (Ollama local → Gemini / OpenAI / vLLM cloud) chỉ bằng cách sửa `.env`, không đổi code.
- **Sẵn sàng Docker & triển khai Cloud** (`Dockerfile` + `docker-compose.yml` + `/health`, `/health/ready`).

---

## 1. Kiến trúc luồng API

```text
Frontend (React / Next.js / Streamlit)
        │  HTTPS + X-API-Key (hoặc Authorization: Bearer)
        ▼
FastAPI Backend (CORS + Auth + Rate Limit + Validation)
        │  LLM_API_KEY chỉ nằm trong .env ở server
        ▼
Upstream OpenAI-Compatible API
  ├── Local dev: Ollama (127.0.0.1:11434/v1) -> qwen3:8b & bge-m3
  └── Cloud:     Gemini / OpenAI / vLLM GPU server
```

---

## 2. Chạy nhanh trên localhost (macOS Apple Silicon)

### Bước 1: Đảm bảo Ollama đang chạy và đã có model

```bash
# Khởi chạy Ollama (nếu chưa chạy)
ollama serve

# Kiểm tra model đã tải
ollama list
# Nếu chưa có:
ollama pull qwen3:8b
ollama pull bge-m3
```

### Bước 2: Cấu hình biến môi trường `.env`

```bash
cp .env.example .env
# Tạo API key ngẫu nhiên cho APP_API_KEYS trong .env:
python3 -c "import secrets; print('edu_' + secrets.token_urlsafe(32))"
```

> **Lưu ý bảo mật:** File `.env` đã có trong `.gitignore`. Không bao giờ commit `.env` lên GitHub.

### Bước 3: Cài đặt và chạy FastAPI

```bash
uv sync
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Swagger UI (chỉ bật ở `development`): `http://127.0.0.1:8000/docs`
- Healthcheck: `http://127.0.0.1:8000/health` và `http://127.0.0.1:8000/health/ready`

---

## 3. Các endpoint REST API

| Method | Endpoint | Auth | Mô tả |
|---|---|---|---|
| `GET` | `/health` | Public | Liveness probe cho Docker/Cloud |
| `GET` | `/health/ready` | Public | Kiểm tra kết nối Ollama và trạng thái `qwen3:8b`, `bge-m3` |
| `GET` | `/api/v1/models` | Required | Trả về model đang kích hoạt và danh sách model sẵn có |
| `POST` | `/api/v1/chat` | Required | Sinh câu trả lời từ LLM (hỗ trợ `enable_thinking` cho Qwen3) |
| `POST` | `/api/v1/chat/stream` | Required | Stream token thời gian thực qua Server-Sent Events (SSE) |
| `POST` | `/api/v1/embeddings` | Required | Tạo vector embedding (`bge-m3`, 1024 chiều) cho pipeline RAG |
| `GET` | `/api/v1/tutor/subjects` | Required | Danh sách 3 môn AI, 6 persona giảng viên và số chunk đã index |
| `POST` | `/api/v1/tutor/chat` | Required | Dual-Retrieval Persona-Aware RAG (`M1`–`M5`) + Groundedness & Code Math Verification |
| `POST` | `/api/v1/tutor/compare` | Required | So sánh 2 Persona giảng viên song song trên cùng 1 Knowledge Context |
| `GET` | `/api/v1/eval/summary` | Required | Báo cáo benchmark `M1`–`M5`, phân vị độ trễ và live runtime telemetry cho Evaluation Dashboard |

### Ví dụ gọi API bằng `curl`

```bash
export EDU_KEY="<giá-trị-APP_API_KEYS-trong-.env>"

# 1. Chat với Qwen3 8B
curl -s http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $EDU_KEY" \
  -d '{
    "system_prompt": "Bạn là trợ giảng môn Mạng nơ-ron và ứng dụng. Trả lời ngắn gọn, chính xác bằng tiếng Việt.",
    "messages": [{"role": "user", "content": "Mạng Hopfield dùng để làm gì?"}],
    "temperature": 0.3,
    "enable_thinking": false
  }'

# 2. Stream SSE (cho web demo)
curl -N http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $EDU_KEY" \
  -d '{
    "messages": [{"role": "user", "content": "Giải thích ngắn gọn hàm kích hoạt sigmoid."}]
  }'

# 3. Tạo Embedding BGE-M3
curl -s http://127.0.0.1:8000/api/v1/embeddings \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $EDU_KEY" \
  -d '{
    "texts": ["Mạng Hopfield nhận dạng mẫu", "Mạng nhớ liên kết hai chiều BAM"]
  }'
```

### Ví dụ gọi trực tiếp Ollama OpenAI-compatible API từ Python (nếu dùng trong script RAG/RAGAS)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")

resp = client.chat.completions.create(
    model="qwen3:8b",
    messages=[{"role": "user", "content": "Xin chào!"}],
    extra_body={"reasoning_effort": "none"},
)
print(resp.choices[0].message.content)
```

---

## 4. Đóng gói Docker & Triển khai Public / Cloud

### Chạy Docker trên máy Mac (tận dụng Metal GPU của Ollama native trên host)

```bash
docker compose up --build
```

`docker-compose.yml` mặc định trỏ tới `http://host.docker.internal:11434/v1` để tận dụng Apple Silicon Metal GPU của Ollama đang chạy trên macOS.

### Chạy trên Linux Cloud VM (có kèm container Ollama)

```bash
DOCKER_LLM_BASE_URL=http://ollama:11434/v1 \
DOCKER_OLLAMA_NATIVE_URL=http://ollama:11434 \
docker compose --profile local-ollama up -d --build
```

### Chuyển sang Cloud LLM (ví dụ Google Gemini) khi triển khai public không có GPU

Xem hướng dẫn chi tiết từng bước triển khai 24/7 miễn phí trên Render + Gemini + Qdrant Cloud tại [docs/deployment.md](docs/deployment.md).

Chỉ cần cập nhật biến môi trường trên Cloud (Cloud Run / Railway / Render / Fly.io / VPS):

```env
APP_ENV=production
ENABLE_DOCS=false
AUTH_ENABLED=true
APP_API_KEYS=<strong-random-key>
CORS_ALLOW_ORIGINS=https://edututor.yourdomain.com
TRUST_PROXY_HEADERS=true
RATE_LIMIT_STORAGE_URI=redis://your-redis:6379/0

LLM_PROVIDER=gemini
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_API_KEY=<your-gemini-api-key-only-on-server>
LLM_MODEL=gemini-2.5-flash
OLLAMA_NATIVE_URL=
```

---

## 5. Kiểm thử tự động, Đánh giá (Benchmark M1–M5) & Load Testing

```bash
# Unit & API tests
uv run pytest -v

# Chạy benchmark tự động M1–M5 (RAG Retrieval, Persona Rubric, Latency P50/P95/P99, TTFT, Safety)
uv run python -m scripts.eval.run_benchmark --env-file .env.production --modes M1 M2 M5 --limit-per-subject 6
```

Xem chi tiết quy trình đánh giá, cách chạy Locust Load Test (1 / 10 / 50 người dùng đồng thời) và tab **Đánh giá hệ thống (Evaluation Dashboard)** tại [docs/evaluation.md](docs/evaluation.md).
