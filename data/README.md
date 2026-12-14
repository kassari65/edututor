# EduTutor Multi-Subject Data Layer

Tài liệu mô tả nguồn dữ liệu công khai, giấy phép, quy trình tái lập và cấu trúc dữ liệu cho **3 môn AI chuyên sâu** (kèm kho chiến lược sư phạm **MathDial**).

> **Nguyên tắc bản quyền & tái lập:** Thư mục `data/raw/` và `data/processed/` nằm trong `.gitignore` (không phân phối lại file gốc của các trường đại học trên GitHub). Toàn bộ dữ liệu được tải và xử lý tái lập 100% qua các script trong `scripts/data/` cùng file cấu hình `subjects/*.yaml`.
>
> **Disclaimer mô phỏng:** Các hồ sơ trong `data/personas/*.json` chỉ là mô phỏng phong cách giảng dạy bằng AI dựa trên tài liệu học thuật công khai cho mục đích nghiên cứu/giáo dục, không đại diện cho phát ngôn thực tế của bất kỳ giảng viên nào.

---

## 1. Danh mục 3 môn học & nguồn công khai

| Môn học (`subject_id`) | Vai trò | Knowledge Base & Nguồn Persona A | Nguồn Persona B | Tập Eval |
|---|---|---|---|---|
| **`machine_learning`** | **Chính** (Ablation M1–M5 đầy đủ) | **Stanford CS229** (`main_notes.pdf`, trang 7–79 & 115–146) → `ml_andrew_ng` | **Cornell CS4780** (12 bài giảng HTML+MathJax) → `ml_kilian_weinberger` | 30 câu (10 khái niệm, 10 tính toán verify bằng code, 5 gợi ý/sửa lỗi, 5 so sánh persona) |
| **`deep_learning`** | **Phụ đầy đủ** (M1, M2, M5) | **Stanford CS231n** (7 bài Markdown+LaTeX) → `dl_karpathy_cs231n` | **Dive into Deep Learning (`d2l-ai/d2l-en`)** (`CC BY-SA 4.0`, 11 bài DL) → `dl_d2l_textbook` | 15 câu (6 khái niệm, 6 tính toán, 3 gợi ý/sửa lỗi/so sánh) |
| **`nlp_llm`** | **Phụ rút gọn** (Sát JD LLM) | **Stanford CS224n** (4 readings PDF: Word2Vec, GloVe, RNN/LM, Transformers) → `nlp_cs224n` | **Dive into Deep Learning (`d2l-ai/d2l-en`)** (`CC BY-SA 4.0`, 10 bài Attention/Transformer/BERT/LLM) → `nlp_d2l_socratic` | 15 câu (6 khái niệm, 6 tính toán, 3 gợi ý/sửa lỗi/so sánh) |
| **`pedagogy` (dùng chung)** | **Chiến lược sư phạm** | **MathDial** (`eth-nlped/mathdial`, EMNLP 2023, `CC BY 4.0`) — 800 lượt hội thoại cân bằng theo 4 nhãn `focus`, `probing`, `telling`, `generic` | — | Áp dụng cho nhóm câu `hint` & `check_error` |

*(Ghi chú kiểm tra chất lượng: quá trình audit dữ liệu thô phát hiện bản `d2l-ai/d2l-vi` chứa nhiều đoạn dịch máy sai thuật ngữ như Dropout → "Bỏ học", Transformer → "Máy biến áp", nên hệ thống dùng bản gốc chuẩn `d2l-ai/d2l-en` và thực hiện **Cross-lingual RAG** qua `bge-m3` + `qwen3:8b`.)*

---

## 2. Lệnh tái lập toàn bộ dữ liệu

```bash
# Bước 1: Tải 47 tệp nguồn công khai vào data/raw/ (tạo manifest + SHA-256)
uv run python -m scripts.data.fetch_sources

# Bước 2: Trích xuất, làm sạch PDF/HTML(MathJax)/Markdown (giữ nguyên LaTeX, lọc bỏ tab framework trùng lặp)
uv run python -m scripts.data.parse_and_clean

# Bước 3: Chunking có cấu trúc (không cắt ngang công thức/code) -> Dual-Retrieval datasets + MathDial
uv run python -m scripts.data.build_datasets

# Bước 4: Kiểm tra chất lượng và thống kê toàn bộ dữ liệu
uv run python -m scripts.data.inspect_quality
```

---

## 3. Cấu trúc tệp đầu ra

```text
data/
├── README.md
├── raw/                                # Gitignored (47 files + manifest.json)
├── processed/                          # Gitignored (generated JSONL)
│   ├── machine_learning/
│   │   ├── parsed_docs.jsonl
│   │   ├── knowledge_chunks.jsonl      # 255 chunks
│   │   └── persona_exemplars.jsonl     # 120 exemplars (60 CS229 + 60 CS4780)
│   ├── deep_learning/
│   │   ├── parsed_docs.jsonl
│   │   ├── knowledge_chunks.jsonl      # 393 chunks
│   │   └── persona_exemplars.jsonl     # 120 exemplars (60 CS231n + 60 D2L)
│   ├── nlp_llm/
│   │   ├── parsed_docs.jsonl
│   │   ├── knowledge_chunks.jsonl      # 264 chunks
│   │   └── persona_exemplars.jsonl     # 118 exemplars (60 CS224n + 58 D2L)
│   └── pedagogy/
│       └── mathdial_moves.jsonl        # 800 balanced moves (200/nhãn)
├── personas/                           # Committed JSON profiles (6 personas)
└── eval/                               # Committed benchmark (60 items + rubric.json)
```
