# Hướng dẫn Deploy Public 24/7 — Không cần thẻ tín dụng (Render Free + Gemini API)

Triển khai web demo **EduTutor AI** công khai 24/7 hoàn toàn miễn phí (**0đ, không cần thẻ tín dụng, không cần Qdrant Cloud**):

```text
Trình duyệt người dùng / Nhà tuyển dụng (HTTPS)
        │  https://edututor-ai.onrender.com
        ▼
Render Web Service (Docker Free — FastAPI + Frontend AutoDL-vibe + Embedded Qdrant + BM25)
  ├── Tự động bootstrap dữ liệu 3 môn lần đầu qua `AUTO_BOOTSTRAP_DATA=true` (~60–90s)
  ├── Bảo vệ bằng `APP_API_KEYS` (X-API-Key) + Rate Limit (15 req/phút)
  └── LLM & Embedding ──► Google Gemini API (`gemini-3.1-flash-lite` + `gemini-embedding-001`)
```

---

## Bước 1: Lấy 1 khóa duy nhất từ Google AI Studio (~30 giây)

- Vào [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey) → bấm **Create API key** → copy key (`AIza...` hoặc `AQ....`).

---

## Bước 2: Đẩy mã nguồn sạch lên GitHub

Kiểm tra chắc chắn không có `.env`, `.env.production`, `data/raw/`, `data/processed/`, `data/qdrant/` trong git:

```bash
git status
git push -u origin main
```

---

## Bước 3: Deploy 1-click lên Render.com (Miễn phí, không cần thẻ)

1. Vào [https://dashboard.render.com](https://dashboard.render.com) → đăng nhập bằng GitHub.
2. Chọn **New +** → **Blueprint** → chọn repo GitHub `edututor`.
3. Render tự đọc [render.yaml](../render.yaml) và chỉ hỏi **2 biến bí mật**:
   - **`LLM_API_KEY`**: dán key Google Gemini của bạn.
   - **`APP_API_KEYS`**: dán key đăng nhập web demo (lấy ở dòng `APP_API_KEYS=` trong `.env.production` hoặc sinh mới bằng `python3 -c "import secrets; print('edu_' + secrets.token_urlsafe(32))"`).
4. Bấm **Apply** → chờ ~3 phút Render build Docker image và chạy `/health`.
5. Khi lần đầu mở web (`https://edututor-ai.onrender.com/`):
   - Nhập `APP_API_KEYS` vào nút **Nhập API Key**.
   - Trong ~60–90 giây đầu tiên, server tự tải tài liệu công khai và nạp vector vào Qdrant nhúng (giao diện sẽ hiện thông báo tự làm mới). Sau đó toàn bộ 3 môn, 6 Persona, So sánh song song và Kiểm chứng toán NumPy hoạt động mượt ~3–4 giây/lượt!

*(Lưu ý: Gói Free của Render sẽ đưa container vào chế độ ngủ sau 15 phút không có truy cập; sau khi thức dậy nó tự bootstrap lại trong ~60–90s. Nếu muốn không phải bootstrap lại khi thức dậy, có thể điền thêm `QDRANT_URL` + `QDRANT_API_KEY` của bất kỳ Qdrant server nào vào Environment Variables trên Render.)*
