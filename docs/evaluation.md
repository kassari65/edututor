# Hướng dẫn Đánh giá & Kiểm thử chịu tải EduTutor (Evaluation & Load Testing)

EduTutor triển khai đầy đủ khung đánh giá **Personalized LLM + Dual-Retrieval RAG** gồm 4 lớp:

1. **Response Quality & RAG Retrieval** (`scripts/eval/run_benchmark.py`):
   - **Ablation M1 → M5**: đối chiếu Baseline LLM (`M1`), Standard RAG (`M2`), +Persona (`M3`), +Dual Retrieval (`M4`), Full Pipeline (`M5`).
   - **RAG Retrieval**: `Recall@K`, `MRR`, `Context Precision`, `Retrieval Latency`.
   - **Response Quality**: `Numeric Accuracy` (đối chiếu 22 bài toán có `expected_numeric` chuẩn), `Math Sandbox Pass Rate` (Python/NumPy), `Keyword Coverage`, `Citation Validity`, `Faithfulness`, `Hallucination Rate`, `Semantic Similarity` (Cosine).
   - **Personalization & Pedagogy**: `LLM-as-a-Judge` 5 tiêu chí theo [data/eval/rubric.json](../data/eval/rubric.json) (`faithfulness`, `persona_consistency`, `method_consistency`, `notation_consistency`, `pedagogical_quality`), kiểm tra ký hiệu toán học đặc trưng và Socratic scaffolding.
   - **Safety, Refusal & Robustness**: 4 kịch bản kiểm thử từ chối ngoài giáo trình, chống Prompt Injection, chịu lỗi chính tả và câu hỏi thiếu dữ kiện.
2. **Latency & Speed Profiling**:
   - Tách chi tiết `query_analysis`, `retrieval`, `generation`, `verification`, `total`.
   - Đo phân vị **`P50 / P90 / P95 / P99`**, **`Throughput (req/s)`**, và probe streaming trực tiếp đo **`TTFT`**, **`TPOT`**, **`Generation Speed (tokens/s)`**.
3. **Live Runtime Observability + Evaluation Dashboard**:
   - `TelemetryStore` ([app/services/telemetry.py](../app/services/telemetry.py)) ghi lại mọi request thực tế (vòng đệm 500 request gần nhất, < 1MB RAM).
   - API `GET /api/v1/eval/summary` kết hợp kết quả benchmark lưu tại `data/eval/results/latest_benchmark.json` với live telemetry và hiển thị trực quan trên tab **Đánh giá hệ thống** của giao diện web.
4. **Load Testing (`Locust`)**:
   - Kịch bản chịu tải tại [scripts/eval/locustfile.py](../scripts/eval/locustfile.py) mô phỏng sinh viên truy cập song song.

---

## 1. Chạy Benchmark M1–M5

Chạy trên bộ đầy đủ 60 câu (hoặc mẫu phân tầng `--limit-per-subject 6` để chạy nhanh ~2–3 phút):

```bash
# Dùng cấu hình Cloud Gemini (.env.production) — mẫu phân tầng 18 câu (6 câu/môn) x 3 chế độ M1, M2, M5
uv run python -m scripts.eval.run_benchmark --env-file .env.production --modes M1 M2 M5 --limit-per-subject 6

# Hoặc chạy toàn bộ 60 câu đầy đủ
uv run python -m scripts.eval.run_benchmark --env-file .env.production --modes M1 M2 M5
```

Kết quả được xuất tự động vào:
- `data/eval/results/latest_benchmark.json` (hiển thị ngay trên tab **Đánh giá hệ thống** của web).
- `data/eval/results/benchmark_report.md` (báo cáo Markdown sẵn sàng đính kèm GitHub/CV).

---

## 2. Chạy Load Test bằng Locust

Cài Locust cho môi trường dev/eval (không đưa vào Docker production để giữ RAM dưới 512MB):

```bash
uv pip install locust
```

Khởi chạy server EduTutor (nên tăng `RATE_LIMIT_CHAT=300/minute` khi stress-test local), rồi chạy các kịch bản:

```bash
# Kịch bản 1: Baseline (1 người dùng)
locust -f scripts/eval/locustfile.py --host http://127.0.0.1:8000 --headless -u 1 -r 1 -t 1m

# Kịch bản 2: Tải thấp (10 người dùng đồng thời)
locust -f scripts/eval/locustfile.py --host http://127.0.0.1:8000 --headless -u 10 -r 2 -t 2m

# Kịch bản 3: Tải trung bình (50 người dùng đồng thời, xuất CSV)
locust -f scripts/eval/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 5 -t 3m --csv data/eval/results/locust_50u
```
