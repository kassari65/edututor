(() => {
  "use strict";

  const STARTER_QUESTIONS = {
    machine_learning: [
      {
        tag: "Bài tập tính toán",
        q: "Trong SVM có siêu phẳng chuẩn hóa w = [3, 4], b = -1. Tính khoảng cách lề hình học γ = 1 / ||w||_2 và độ rộng toàn phần 2 / ||w||_2.",
      },
      {
        tag: "Giải thích khái niệm",
        q: "Phân biệt functional margin và geometric margin trong Support Vector Machines (SVM).",
      },
      {
        tag: "Gợi ý làm bài",
        q: "Em đang làm bài tối ưu hóa SVM có ràng buộc y_i(w^T x_i + b) >= 1 nhưng chưa biết bước đầu chuyển sang bài toán đối ngẫu. Gợi ý giúp em chứ đừng giải hết nhé.",
      },
      {
        tag: "Kiểm tra bài làm",
        q: "Em cập nhật Gradient Descent để tối thiểu hóa J(θ) bằng công thức θ := θ + α ∇J(θ) nhưng thấy hàm mất mát cứ tăng mãi. Em sai ở đâu?",
      },
    ],
    deep_learning: [
      {
        tag: "Bài tập tính toán",
        q: "Một lớp Conv2D nhận ảnh đầu vào 32x32, kernel F = 5x5, padding P = 2, stride S = 1. Tính kích thước đầu ra và tổng số tham số nếu có 3 kênh vào, 16 bộ lọc ra.",
      },
      {
        tag: "Lan truyền ngược",
        q: "Cho biểu thức f(x, y, z) = (x + y) * z tại x = -2, y = 5, z = -4. Thực hiện forward pass và backward pass để tính f, df/dx, df/dy, df/dz.",
      },
      {
        tag: "Giải thích khái niệm",
        q: "Dropout hoạt động khác nhau thế nào giữa lúc huấn luyện và lúc suy luận? Tại sao cần inverted dropout scaling?",
      },
      {
        tag: "Kiểm tra lỗi",
        q: "Em khởi tạo toàn bộ trọng số W của mạng MLP nhiều lớp bằng 0 rồi train bằng SGD nhưng mạng không học được. Em sai ở đâu?",
      },
    ],
    nlp_llm: [
      {
        tag: "Bài tập tính toán",
        q: "Một mô hình ngôn ngữ gán xác suất cho 3 token của một câu lần lượt là 0.5, 0.25 và 0.125. Tính Perplexity của câu này.",
      },
      {
        tag: "Cơ chế Attention",
        q: "Trong Scaled Dot-Product Attention, tại sao phải chia tích vô hướng Q K^T cho căn bậc hai của d_k (√d_k)?",
      },
      {
        tag: "Gợi ý trực quan",
        q: "Em hơi mơ hồ vai trò khác nhau của Query, Key và Value trong Attention. Gợi ý bằng một ví dụ trực quan chứ đừng giải hết nhé.",
      },
      {
        tag: "So sánh kiến trúc",
        q: "So sánh kiến trúc và mục tiêu tiền huấn luyện của BERT (Encoder-only) và GPT (Decoder-only).",
      },
    ],
  };

  const COMPARE_PRESETS = {
    machine_learning: [
      "Giải thích trực giác và cách thiết lập bài toán Support Vector Machine (SVM).",
      "Viết quy tắc cập nhật Gradient Descent cho Logistic Regression và so sánh với Linear Regression.",
      "Giải thích Bias-Variance Tradeoff và vai trò của điều chuẩn L2.",
    ],
    deep_learning: [
      "Giải thích bản chất thuật toán lan truyền ngược (Backpropagation) và cách tính gradient từng lớp.",
      "So sánh hàm kích hoạt ReLU và Sigmoid khi huấn luyện mạng nơ-ron sâu.",
    ],
    nlp_llm: [
      "Giải thích cơ chế Scaled Dot-Product Self-Attention và vai trò của Q, K, V trong Transformer.",
      "So sánh Word2Vec Skip-Gram và GloVe trong biểu diễn từ nhúng.",
    ],
  };

  const AVATAR_MAP = {
    ml_andrew_ng: "AN",
    ml_kilian_weinberger: "KW",
    dl_karpathy_cs231n: "AK",
    dl_d2l_textbook: "DL",
    nlp_cs224n: "NL",
    nlp_d2l_socratic: "SC",
  };

  const state = {
    subjects: [],
    activeSubjectId: "machine_learning",
    activePersonaId: "ml_andrew_ng",
    studyMode: "standard", // "standard" | "socratic" | "fast"
    compareSubjectId: "machine_learning",
    catalogSubjectFilter: "all",
    history: [],
    isSending: false,
    isComparing: false,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderRichMarkdown(container, markdownText) {
    const raw = String(markdownText || "");
    if (window.marked && typeof window.marked.parse === "function") {
      const placeholders = [];
      const protectedText = raw.replace(
        /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^$\n]+\$)/g,
        (match) => {
          const idx = placeholders.push(match) - 1;
          return `@@MATH_${idx}@@`;
        }
      );
      let html = window.marked.parse(protectedText, { breaks: true, gfm: true });
      html = html.replace(/@@MATH_(\d+)@@/g, (_, idx) => escapeHtml(placeholders[Number(idx)]));
      html = html.replace(/\[S(\d+)\]/g, '<span class="cite-pill">[$1]</span>');
      container.innerHTML = html;
    } else {
      container.innerHTML = escapeHtml(raw).replace(/\n/g, "<br>");
    }

    if (typeof window.renderMathInElement === "function") {
      try {
        window.renderMathInElement(container, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "$", right: "$", display: false },
            { left: "\\(", right: "\\)", display: false },
            { left: "\\[", right: "\\]", display: true },
          ],
          throwOnError: false,
        });
      } catch (_err) {
        // Keep readable text fallback
      }
    }
  }

  async function apiFetch(path, options = {}) {
    const headers = new Headers(options.headers || {});
    if (options.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const resp = await fetch(path, { ...options, headers });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `Lỗi kết nối (${resp.status})`);
    }
    return data;
  }

  function getActiveSubject() {
    return state.subjects.find((s) => s.subject_id === state.activeSubjectId) || state.subjects[0];
  }

  function getActivePersona() {
    const sub = getActiveSubject();
    if (!sub) return null;
    return sub.personas.find((p) => p.persona_id === state.activePersonaId) || sub.personas[0];
  }

  function switchTab(tabName) {
    $$(".tab-panel").forEach((el) => el.classList.toggle("active", el.id === `tab-${tabName}`));
    $$(".nav-item[data-tab]").forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.tab === tabName)
    );
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ---------- Health & Bootstrap Status ----------
  async function checkHealth() {
    const dot = $("#healthDot");
    const text = $("#healthText");
    try {
      const data = await apiFetch("/health/ready");
      if (data.status === "ready") {
        dot.className = "status-dot ok";
        text.textContent = "Đang trực tuyến";
      } else {
        dot.className = "status-dot";
        text.textContent = "Đang khởi động...";
      }
    } catch (_err) {
      dot.className = "status-dot err";
      text.textContent = "Tạm gián đoạn";
    }
  }

  async function loadSubjects() {
    try {
      const data = await apiFetch("/api/v1/tutor/subjects");
      state.subjects = data.subjects || [];

      if (data.bootstrap_state === "running") {
        $("#announcementText").textContent =
          "Hệ thống đang chuẩn bị giáo trình 3 môn lần đầu (khoảng 1 phút)... Trang sẽ tự sẵn sàng ngay khi hoàn tất.";
        $("#healthDot").className = "status-dot";
        $("#healthText").textContent = "Đang tải giáo trình...";
        setTimeout(() => loadSubjects(), 6000);
      } else if (data.bootstrap_state === "failed") {
        $("#announcementText").textContent =
          "Hệ thống gặp lỗi khi nạp giáo trình khởi tạo. Vui lòng kiểm tra cấu hình khóa dịch vụ trên máy chủ và khởi động lại.";
        $("#healthDot").className = "status-dot err";
        $("#healthText").textContent = "Lỗi khởi tạo";
      } else {
        $("#announcementText").textContent =
          "EduTutor hỗ trợ ôn tập & giải bài tập theo phong cách giảng viên từ tài liệu học thuật công khai (CS229, CS4780, CS231n, D2L, CS224n).";
        checkHealth();
      }

      if (state.subjects.length) {
        if (!state.subjects.some((s) => s.subject_id === state.activeSubjectId)) {
          state.activeSubjectId = state.subjects[0].subject_id;
        }
        const sub = getActiveSubject();
        if (sub && !sub.personas.some((p) => p.persona_id === state.activePersonaId)) {
          state.activePersonaId = sub.personas[0].persona_id;
        }
        state.compareSubjectId = state.activeSubjectId;
      }

      renderSidebar();
      renderActiveHeader();
      renderStarterQuestions();
      renderCompareSubjects();
      renderCatalog();
    } catch (err) {
      $("#sidebarSubjectPills").innerHTML = `<div class="skeleton-line">${escapeHtml(err.message)}</div>`;
    }
  }

  // ---------- Sidebar & Active Lecturer ----------
  function renderSidebar() {
    const subBox = $("#sidebarSubjectPills");
    subBox.innerHTML = state.subjects
      .map(
        (s) => `
        <button
          type="button"
          class="subject-pill-btn ${s.subject_id === state.activeSubjectId ? "active" : ""}"
          data-sid="${escapeHtml(s.subject_id)}"
        >
          <span>${escapeHtml(s.display_name_vi)}</span>
        </button>
      `
      )
      .join("");

    $$(".subject-pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeSubjectId = btn.dataset.sid;
        const sub = getActiveSubject();
        if (sub?.personas?.length) {
          state.activePersonaId = sub.personas[0].persona_id;
        }
        renderSidebar();
        renderActiveHeader();
        renderStarterQuestions();
      });
    });

    const sub = getActiveSubject();
    const lecBox = $("#sidebarLecturerList");
    if (!sub) return;
    lecBox.innerHTML = sub.personas
      .map((p) => {
        const shortSource = (p.inspired_by_source || "").split("(")[0].trim();
        return `
          <button
            type="button"
            class="lecturer-option ${p.persona_id === state.activePersonaId ? "active" : ""}"
            data-pid="${escapeHtml(p.persona_id)}"
          >
            <div class="lecturer-opt-name">${escapeHtml(p.display_name)}</div>
            <div class="lecturer-opt-style">${escapeHtml(shortSource)}</div>
          </button>
        `;
      })
      .join("");

    $$(".lecturer-option").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activePersonaId = btn.dataset.pid;
        renderSidebar();
        renderActiveHeader();
      });
    });
  }

  function renderActiveHeader() {
    const sub = getActiveSubject();
    const persona = getActivePersona();
    if (!sub || !persona) return;
    $("#activeLecturerAvatar").textContent = AVATAR_MAP[persona.persona_id] || "ET";
    $("#activeLecturerName").textContent = persona.display_name;
    $("#activeLecturerSub").textContent = `${sub.display_name_vi} · ${persona.inspired_by_source || ""}`;
    $("#composerDisclaimer").textContent =
      persona.simulation_disclaimer || "Câu trả lời có trích dẫn giáo trình và đối chiếu số học tự động.";
  }

  function renderStarterQuestions() {
    const grid = $("#starterGrid");
    if (!grid) return;
    const items = STARTER_QUESTIONS[state.activeSubjectId] || [];
    grid.innerHTML = items
      .map(
        (item, idx) => `
        <button type="button" class="starter-card" data-starter-idx="${idx}">
          <div class="starter-tag">${escapeHtml(item.tag)}</div>
          <div class="starter-text">${escapeHtml(item.q)}</div>
        </button>
      `
      )
      .join("");

    $$(".starter-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const chosen = items[Number(btn.dataset.starterIdx)];
        if (chosen) {
          $("#chatInput").value = chosen.q;
          $("#chatForm").requestSubmit();
        }
      });
    });
  }

  function renderHistory() {
    const box = $("#chatHistoryList");
    if (!state.history.length) {
      box.innerHTML = '<div class="history-empty">Chưa có câu hỏi nào.</div>';
      return;
    }
    box.innerHTML = state.history
      .slice()
      .reverse()
      .map(
        (q, idx) =>
          `<button type="button" class="history-item" data-hidx="${idx}" title="${escapeHtml(q)}">${escapeHtml(q)}</button>`
      )
      .join("");
    $$(".history-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rev = state.history.slice().reverse();
        $("#chatInput").value = rev[Number(btn.dataset.hidx)] || "";
        $("#chatInput").focus();
      });
    });
  }

  function resetChatFeed() {
    $("#chatFeed").innerHTML = `
      <div class="welcome-box" id="chatWelcome">
        <div class="welcome-badge">Trợ giảng học tập 24/7</div>
        <h1 class="welcome-heading">Hôm nay bạn muốn ôn tập chủ đề nào?</h1>
        <p class="welcome-desc">
          Đặt câu hỏi về khái niệm, công thức, bài tập tính toán hoặc gửi bài làm của bạn để được hướng dẫn theo đúng phong cách giảng viên và trích dẫn giáo trình.
        </p>
        <div class="starter-grid" id="starterGrid"></div>
      </div>
    `;
    renderStarterQuestions();
  }

  // ---------- Chat Send & Render ----------
  function appendUserMessage(text) {
    const welcome = $("#chatWelcome");
    if (welcome) welcome.remove();
    const row = document.createElement("div");
    row.className = "msg-row user";
    row.innerHTML = `<div class="msg-bubble">${escapeHtml(text).replace(/\n/g, "<br>")}</div>`;
    $("#chatFeed").appendChild(row);
    $("#chatFeed").scrollTop = $("#chatFeed").scrollHeight;
  }

  function appendLoadingMessage(persona) {
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    const initials = AVATAR_MAP[persona?.persona_id] || "ET";
    row.innerHTML = `
      <div class="msg-avatar">${escapeHtml(initials)}</div>
      <div class="msg-bubble">
        <span class="spinner"></span>
        <span>${escapeHtml(persona?.display_name || "Trợ giảng")} đang soạn câu trả lời...</span>
      </div>
    `;
    $("#chatFeed").appendChild(row);
    $("#chatFeed").scrollTop = $("#chatFeed").scrollHeight;
    return row;
  }

  function populateAssistantMessage(row, data) {
    const bubble = row.querySelector(".msg-bubble");
    const ver = data.verification;
    const tags = [];
    if (ver?.math_verification_ran && ver?.math_verified) {
      tags.push('<span class="tag-ok">✓ Đã kiểm tra phép tính</span>');
    }
    if (data.query_analysis?.intent === "hint") {
      tags.push('<span class="tag-hint">Chế độ gợi mở</span>');
    }

    bubble.innerHTML = `
      <div class="msg-top">
        <strong>${escapeHtml(data.persona_display_name)}</strong>
        <div class="msg-tags">${tags.join("")}</div>
      </div>
      <div class="md-body"></div>
    `;
    renderRichMarkdown(bubble.querySelector(".md-body"), data.answer);

    // Clean student-friendly extras: References & Math Check (collapsed by default)
    const hasRefs = Array.isArray(data.citations) && data.citations.length > 0;
    const hasMath = Boolean(ver?.math_verification_ran && ver?.math_output);
    if (hasRefs || hasMath) {
      const extras = document.createElement("div");
      extras.className = "msg-extras";

      if (hasRefs) {
        const refItems = data.citations
          .map(
            (c, idx) => `
            <div class="ref-item">
              <div class="ref-title">[${idx + 1}] ${escapeHtml(c.source_title)} — ${escapeHtml(c.section || c.chapter)}${c.page_start ? ` (tr. ${c.page_start})` : ""}</div>
              <div class="ref-snippet">${escapeHtml(c.snippet)}...</div>
            </div>
          `
          )
          .join("");
        extras.innerHTML += `
          <details class="extra-details">
            <summary>Tài liệu tham khảo (${data.citations.length} nguồn)</summary>
            <div class="ref-list">${refItems}</div>
          </details>
        `;
      }

      if (hasMath) {
        extras.innerHTML += `
          <details class="extra-details">
            <summary>${ver.math_verified ? "Xem chi tiết kiểm tra phép tính" : "Xem kết quả đối chiếu số học"}</summary>
            <div class="math-check-box">
              <div>Kết quả kiểm tra: <code>${escapeHtml(ver.math_output)}</code></div>
              ${ver.math_code ? `<pre>${escapeHtml(ver.math_code)}</pre>` : ""}
            </div>
          </details>
        `;
      }
      bubble.appendChild(extras);
    }

    $("#chatFeed").scrollTop = $("#chatFeed").scrollHeight;
  }

  async function handleChatSubmit(evt) {
    evt.preventDefault();
    if (state.isSending) return;
    const input = $("#chatInput");
    const rawQuestion = input.value.trim();
    if (!rawQuestion) return;

    const persona = getActivePersona();
    appendUserMessage(rawQuestion);
    state.history.push(rawQuestion);
    if (state.history.length > 15) state.history.shift();
    renderHistory();

    input.value = "";
    input.style.height = "auto";
    state.isSending = true;
    $("#chatSendBtn").disabled = true;

    const questionToSend =
      state.studyMode === "socratic"
        ? `${rawQuestion}\n(Hãy gợi ý từng bước để em tự suy nghĩ, đừng đưa ngay đáp án cuối.)`
        : rawQuestion;

    const loadingRow = appendLoadingMessage(persona);
    try {
      const data = await apiFetch("/api/v1/tutor/chat", {
        method: "POST",
        body: JSON.stringify({
          subject_id: state.activeSubjectId,
          persona_id: state.activePersonaId,
          question: questionToSend,
          pipeline_mode: "M5",
          temperature: 0.25,
          max_tokens: 600,
          enable_thinking: false,
          run_verification: state.studyMode !== "fast",
        }),
      });
      populateAssistantMessage(loadingRow, data);
    } catch (err) {
      loadingRow.querySelector(".msg-bubble").innerHTML = `
        <span style="color:var(--red-err)"><strong>Không gửi được câu hỏi:</strong> ${escapeHtml(err.message)}</span>
      `;
    } finally {
      state.isSending = false;
      $("#chatSendBtn").disabled = false;
      input.focus();
    }
  }

  // ---------- TAB 2: SO SÁNH 2 GIẢNG VIÊN ----------
  function renderCompareSubjects() {
    const box = $("#compareSubjectPills");
    box.innerHTML = state.subjects
      .map(
        (s) => `
        <button
          type="button"
          class="filter-pill ${s.subject_id === state.compareSubjectId ? "active" : ""}"
          data-cmp-sid="${escapeHtml(s.subject_id)}"
        >
          ${escapeHtml(s.display_name_vi)}
        </button>
      `
      )
      .join("");
    $$("[data-cmp-sid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.compareSubjectId = btn.dataset.cmpSid;
        renderCompareSubjects();
        renderComparePresets();
      });
    });
    renderComparePresets();
  }

  function renderComparePresets() {
    const items = COMPARE_PRESETS[state.compareSubjectId] || [];
    const input = $("#compareQuestionInput");
    const current = input.value.trim();
    const allPresets = Object.values(COMPARE_PRESETS).flat();
    if (items.length && (!current || allPresets.includes(current))) {
      input.value = items[0];
    }
    $("#comparePresets").innerHTML = items
      .map(
        (q, idx) =>
          `<button type="button" class="preset-chip" data-cp-idx="${idx}">${escapeHtml(q.slice(0, 62))}${q.length > 62 ? "..." : ""}</button>`
      )
      .join("");
    $$("[data-cp-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#compareQuestionInput").value = items[Number(btn.dataset.cpIdx)];
      });
    });
  }

  async function handleCompareSubmit(evt) {
    evt.preventDefault();
    if (state.isComparing) return;
    const question = $("#compareQuestionInput").value.trim();
    if (!question) return;

    state.isComparing = true;
    $("#compareRunBtn").disabled = true;
    $("#compareRefsBox").classList.add("hidden");
    $("#compareResultsGrid").innerHTML = `
      <div class="compare-empty">
        <span class="spinner"></span>
        Đang hỏi cùng lúc 2 giảng viên — vui lòng chờ vài giây...
      </div>
    `;

    try {
      const data = await apiFetch("/api/v1/tutor/compare", {
        method: "POST",
        body: JSON.stringify({
          subject_id: state.compareSubjectId,
          question,
          pipeline_mode: "M5",
          temperature: 0.3,
          max_tokens: 500,
          run_verification: false,
        }),
      });

      const grid = $("#compareResultsGrid");
      grid.innerHTML = "";
      for (const res of data.results) {
        const card = document.createElement("article");
        card.className = "compare-card";
        card.innerHTML = `
          <div class="compare-card-head">
            <h3>${escapeHtml(res.persona_display_name)}</h3>
            <div style="font-size:12px;color:var(--text-muted)">${escapeHtml(res.simulation_disclaimer || "")}</div>
          </div>
          <div class="compare-card-body md-body"></div>
        `;
        renderRichMarkdown(card.querySelector(".md-body"), res.answer);
        grid.appendChild(card);
      }

      if (data.shared_citations?.length) {
        const refBox = $("#compareRefsBox");
        refBox.classList.remove("hidden");
        refBox.innerHTML = `
          <div style="font-weight:700;font-size:13px;margin-bottom:8px;color:var(--text-main)">
            Tài liệu tham khảo chung (${data.shared_citations.length} nguồn)
          </div>
          <div class="ref-list">
            ${data.shared_citations
              .map(
                (c, i) => `
                <div class="ref-item">
                  <div class="ref-title">[${i + 1}] ${escapeHtml(c.source_title)} — ${escapeHtml(c.section || c.chapter)}${c.page_start ? ` (tr. ${c.page_start})` : ""}</div>
                </div>
              `
              )
              .join("")}
          </div>
        `;
      }
    } catch (err) {
      $("#compareResultsGrid").innerHTML = `
        <div class="compare-empty" style="color:var(--red-err)">
          Không thể so sánh: ${escapeHtml(err.message)}
        </div>
      `;
    } finally {
      state.isComparing = false;
      $("#compareRunBtn").disabled = false;
    }
  }

  // ---------- TAB 3: MÔN HỌC & GIẢNG VIÊN (AutoDL Image 2 Cards) ----------
  function renderCatalog() {
    const list = $("#catalogList");
    const rows = [];
    for (const sub of state.subjects) {
      if (state.catalogSubjectFilter !== "all" && sub.subject_id !== state.catalogSubjectFilter) {
        continue;
      }
      for (const persona of sub.personas) {
        rows.push({ sub, persona });
      }
    }

    if (!rows.length) {
      list.innerHTML = '<div class="compare-empty">Không có giảng viên phù hợp bộ lọc.</div>';
      return;
    }

    list.innerHTML = rows
      .map(({ sub, persona }) => {
        const notations = Object.entries(persona.notation_preferences || {})
          .slice(0, 3)
          .map(([k, v]) => `<div class="spec-line"><strong>${escapeHtml(k)}:</strong> ${escapeHtml(v)}</div>`)
          .join("");
        return `
          <article class="spec-card">
            <div class="spec-top">
              <div>
                <div class="spec-meta">${escapeHtml(sub.display_name_vi)}</div>
                <div class="spec-title">${escapeHtml(persona.display_name)}</div>
              </div>
            </div>
            <div class="spec-body">
              <div>
                <div class="spec-col-label">Nguồn giáo trình &amp; phong cách</div>
                <div class="spec-line">${escapeHtml(persona.inspired_by_source || sub.display_name)}</div>
                <div class="spec-line" style="color:var(--text-muted);font-size:12px">${escapeHtml(sub.description)}</div>
              </div>
              <div>
                <div class="spec-col-label">Ký hiệu toán thường dùng</div>
                ${notations || '<div class="spec-line">Chuẩn giáo trình đại học</div>'}
              </div>
              <div class="spec-action">
                <div class="spec-status">Sẵn sàng dạy</div>
                <button
                  type="button"
                  class="btn-primary btn-start-lecturer"
                  data-sid="${escapeHtml(sub.subject_id)}"
                  data-pid="${escapeHtml(persona.persona_id)}"
                >
                  Bắt đầu học
                </button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    $$(".btn-start-lecturer").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeSubjectId = btn.dataset.sid;
        state.activePersonaId = btn.dataset.pid;
        renderSidebar();
        renderActiveHeader();
        renderStarterQuestions();
        switchTab("chat");
      });
    });
  }

  // ---------- Events ----------
  function bindEvents() {
    $$(".nav-item[data-tab]").forEach((btn) =>
      btn.addEventListener("click", () => switchTab(btn.dataset.tab))
    );
    $("#brandHomeLink").addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("chat");
    });

    $("#topNewChatBtn").addEventListener("click", () => {
      resetChatFeed();
      switchTab("chat");
      $("#chatInput").focus();
    });
    $("#clearChatBtn").addEventListener("click", resetChatFeed);
    $("#clearHistoryBtn").addEventListener("click", () => {
      state.history = [];
      renderHistory();
    });

    $("#quickCompareBtn").addEventListener("click", () => {
      state.compareSubjectId = state.activeSubjectId;
      renderCompareSubjects();
      switchTab("compare");
    });

    $$("#studyModeSelector .mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#studyModeSelector .mode-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.studyMode = btn.dataset.studyMode;
      });
    });

    $$("#catalogSubjectPills .filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#catalogSubjectPills .filter-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.catalogSubjectFilter = btn.dataset.subject;
        renderCatalog();
      });
    });

    $("#chatForm").addEventListener("submit", handleChatSubmit);
    const chatInput = $("#chatInput");
    chatInput.addEventListener("input", () => {
      chatInput.style.height = "auto";
      chatInput.style.height = Math.min(140, chatInput.scrollHeight) + "px";
    });
    chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("#chatForm").requestSubmit();
      }
    });

    $("#compareForm").addEventListener("submit", handleCompareSubmit);
  }

  async function init() {
    bindEvents();
    await checkHealth();
    await loadSubjects();
  }

  init();
})();
