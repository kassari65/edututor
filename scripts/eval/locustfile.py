"""Locust load testing script for EduTutor AI API.

Simulates concurrent student traffic across health checks, subject listing,
RAG tutoring chat, and side-by-side lecturer comparison.

Install Locust (dev/eval only, not in production Docker image):
    uv pip install locust

Run examples:
  1) Baseline (1 user, 1 minute):
     locust -f scripts/eval/locustfile.py --host http://127.0.0.1:8000 --headless -u 1 -r 1 -t 1m

  2) Low concurrency (10 concurrent users):
     locust -f scripts/eval/locustfile.py --host http://127.0.0.1:8000 --headless -u 10 -r 2 -t 2m

  3) Medium concurrency (50 concurrent users, with CSV export):
     locust -f scripts/eval/locustfile.py --host http://127.0.0.1:8000 \
       --headless -u 50 -r 5 -t 3m --csv data/eval/results/locust_50u

Optional env var when AUTH_ENABLED=true:
    export EDUTUTOR_API_KEY="edu_..."
"""

from __future__ import annotations

import os
import random

from locust import HttpUser, between, task

API_KEY = os.environ.get("EDUTUTOR_API_KEY", "").strip()

SAMPLE_CHAT_REQUESTS = [
    {
        "subject_id": "machine_learning",
        "persona_id": "ml_andrew_ng",
        "question": "Phân biệt functional margin và geometric margin trong SVM.",
        "pipeline_mode": "M5",
        "max_tokens": 1024,
        "run_verification": False,
    },
    {
        "subject_id": "machine_learning",
        "persona_id": "ml_kilian_weinberger",
        "question": (
            "Trong SVM có siêu phẳng chuẩn hóa w = [3, 4], b = -1. "
            "Tính khoảng cách lề hình học."
        ),
        "pipeline_mode": "M5",
        "max_tokens": 1024,
        "run_verification": True,
    },
    {
        "subject_id": "deep_learning",
        "persona_id": "dl_karpathy_cs231n",
        "question": (
            "Một lớp Conv2D ảnh 32x32, kernel 5x5, padding 2, stride 1. "
            "Tính kích thước đầu ra."
        ),
        "pipeline_mode": "M5",
        "max_tokens": 1024,
        "run_verification": True,
    },
    {
        "subject_id": "nlp_llm",
        "persona_id": "nlp_cs224n",
        "question": (
            "Trong Scaled Dot-Product Attention, tại sao phải chia Q K^T "
            "cho căn bậc hai của d_k?"
        ),
        "pipeline_mode": "M5",
        "max_tokens": 1024,
        "run_verification": False,
    },
]

SAMPLE_COMPARE_REQUESTS = [
    {
        "subject_id": "machine_learning",
        "question": "Giải thích trực giác và cách thiết lập bài toán Support Vector Machine (SVM).",
        "pipeline_mode": "M5",
        "max_tokens": 1200,
        "run_verification": False,
    },
    {
        "subject_id": "nlp_llm",
        "question": "So sánh Word2Vec Skip-Gram và GloVe trong biểu diễn từ nhúng.",
        "pipeline_mode": "M5",
        "max_tokens": 1200,
        "run_verification": False,
    },
]


class EduTutorStudentUser(HttpUser):
    """Simulates a student browsing subjects and asking tutoring questions."""

    wait_time = between(2.0, 6.0)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if API_KEY:
            headers["X-API-Key"] = API_KEY
        return headers

    @task(2)
    def check_health(self) -> None:
        self.client.get("/health", name="GET /health")

    @task(3)
    def load_subjects(self) -> None:
        self.client.get(
            "/api/v1/tutor/subjects",
            headers=self._headers(),
            name="GET /tutor/subjects",
        )

    @task(5)
    def ask_tutor(self) -> None:
        payload = random.choice(SAMPLE_CHAT_REQUESTS)
        with self.client.post(
            "/api/v1/tutor/chat",
            json=payload,
            headers=self._headers(),
            name="POST /tutor/chat",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                body = resp.json()
                if not body.get("answer"):
                    resp.failure("Empty answer payload")
            elif resp.status_code == 429:
                # Rate limit triggered as designed under heavy load
                resp.failure("Rate limited (HTTP 429)")
            else:
                resp.failure(f"HTTP {resp.status_code}")

    @task(1)
    def compare_lecturers(self) -> None:
        payload = random.choice(SAMPLE_COMPARE_REQUESTS)
        with self.client.post(
            "/api/v1/tutor/compare",
            json=payload,
            headers=self._headers(),
            name="POST /tutor/compare",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
