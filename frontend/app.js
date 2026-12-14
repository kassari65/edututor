(() => {
  "use strict";

  const STORAGE_KEY = "edututor_api_key";

  const PRESETS_BY_SUBJECT = {
    machine_learning: [
      {
        label: "Tính lề SVM (Verify NumPy)",
        q: "Trong SVM có siêu phẳng chuẩn hóa w = [3, 4], b = -1. Tính khoảng cách lề hình học γ = 1 / ||w||_2 và độ rộng toàn phần 2 / ||w||_2.",
      },
      {
        label: "Khái niệm SVM & Margin",
        q: "Phân biệt functional margin và geometric margin trong Support Vector Machines (SVM).",
      },
      {
        label: "Xin gợi ý (MathDial)",
        q: "Em đang làm bài tối ưu hóa SVM có ràng buộc y_i(w^T x_i + b) >= 1 nhưng chưa biết bước đầu tiên để sang bài toán đối ngẫu. Gợi ý giúp em chứ đừng giải hết nhé.",
      },
      {
        label: "Kiểm tra lỗi Gradient Descent",
        q: "Em cập nhật Gradient Descent để tối thiểu hóa J(θ) bằng công thức θ := θ + α ∇J(θ) nhưng thấy hàm mất mát cứ tăng mãi. Em sai ở đâu?",
      },
    ],
    deep_learning: [
      {
        label: "Tính Conv2D Output (Verify NumPy)",
        q: "Một lớp Conv2D nhận ảnh đầu vào 32x32, kernel F = 5x5, padding P = 2, stride S = 1. Tính kích thước đầu ra và số tham số nếu C_in = 3, C_out = 16.",
      },
      {
        label: "Backprop đồ thị tính toán",
        q: "Cho đồ thị tính toán f(x, y, z) = (x + y) * z tại x = -2, y = 5, z = -4. Thực hiện forward pass và backward pass để tính f, df/dx, df/dy, df/dz.",
      },
      {
        label: "Dropout & Inverted Scaling",
        q: "Dropout hoạt động khác nhau thế nào giữa lúc huấn luyện và lúc suy luận? Tại sao cần inverted dropout scaling?",
      },
    ],
    nlp_llm: [
      {
        label: "Tính Perplexity (Verify NumPy)",
        q: "Một mô hình ngôn ngữ gán xác suất cho 3 token của một câu lần lượt là 0.5, 0.25 và 0.125. Tính Perplexity của câu này.",
      },
      {
        label: "Tại sao chia √d_k?",
        q: "Trong Scaled Dot-Product Attention, tại sao phải chia tích vô hướng Q K^T cho căn bậc hai của d_k (√d_k)?",
      },
      {
        label: "Gợi ý Query-Key-Value (MathDial)",
        q: "Em hơi mơ hồ vai trò khác nhau của Query, Key và Value trong Attention. Gợi ý bằng ví dụ trực quan chứ đừng giải hết nhé.",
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

  const TIER_LABELS = {
    primary: "Môn chính · M1–M5",
    secondary_full: "Phụ đầy đủ · M1/M2/M5",
    secondary_compact: "Phụ rút gọn · Sát JD LLM",
  };

  const state = {
    apiKey: localStorage.getItem(STORAGE_KEY) || "",
    subjects: [],
    pedagogyCount: 0,
    activeTab: "overview",
    catalogSubjectFilter: "all",
    catalogMode: "M5",
    isSendingChat: false,
    isComparing: false,
  };

  // ---------- DOM Helpers ----------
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
      // Protect LaTeX blocks from marked underscore/backslash mangling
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
      // Highlight inline citations [S1], [S2]...
      html = html.replace(
        /\[S(\d+)\]/g,
        '<span class="mini-badge">[S$1]</span>'
      );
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
        // Keep plain text fallback if KaTeX fails
      }
    }
  }

  // ---------- API Layer (key sent strictly via X-API-Key header) ----------
  async function apiFetch(path, options = {}) {
    const headers = new Headers(options.headers || {});
    if (state.apiKey) {
      headers.set("X-API-Key", state.apiKey);
    }
    if (options.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const resp = await fetch(path, { ...options, headers });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const err = new Error(data.detail || `HTTP ${resp.status}`);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  // ---------- Navigation ----------
  function switchTab(tabName) {
    state.activeTab = tabName;
    $$(".tab-panel").forEach((el) => el.classList.toggle("active", el.id === `tab-${tabName}`));
    $$(".nav-item[data-tab]").forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.tab === tabName)
    );
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function updateAuthButton() {
    const btn = $("#openAuthModalBtn");
    const label = $("#authBtnLabel");
    if (state.apiKey) {
      btn.classList.add("authenticated");
      label.textContent = "Đã xác thực · Đổi Key";
    } else {
      btn.classList.remove("authenticated");
      label.textContent = "Nhập API Key";
    }
  }

  function openAuthModal(message = "") {
    $("#apiKeyInput").value = state.apiKey;
    const fb = $("#authModalFeedback");
    fb.textContent = message;
    fb.className = "modal-feedback" + (message ? " err" : "");
    $("#authModal").classList.remove("hidden");
    setTimeout(() => $("#apiKeyInput").focus(), 50);
  }

  function closeAuthModal() {
    $("#authModal").classList.add("hidden");
  }

  // ---------- Health & Initial Data ----------
  async function checkHealth() {
    const dot = $("#healthDot");
    const text = $("#healthText");
    try {
      const data = await apiFetch("/health/ready");
      if (data.status === "ready") {
        dot.className = "status-dot ok";
        text.textContent = `${data.llm_model} + ${data.embedding_model} sẵn sàng`;
      } else {
        dot.className = "status-dot err";
        text.textContent = "Ollama chưa sẵn sàng";
      }
    } catch (_err) {
      dot.className = "status-dot err";
      text.textContent = "Mất kết nối server";
    }
  }

  async function loadSubjects() {
    if (!state.apiKey) {
      const promptHtml = `
        <div class="empty-state">
          <p style="margin:0 0 12px">Cần nhập <strong>Backend API Key</strong> (<code>APP_API_KEYS</code> trong <code>.env</code>) để tải danh sách môn học và sử dụng trợ giảng AI.</p>
          <button class="btn-primary" type="button" id="inlineAuthPromptBtn">Nhập API Key ngay</button>
        </div>
      `;
      $("#overviewSubjectsGrid").innerHTML = promptHtml;
      $("#catalogPersonaList").innerHTML = promptHtml;
      $$("#inlineAuthPromptBtn").forEach((b) => b.addEventListener("click", () => openAuthModal()));
      return false;
    }

    try {
      const data = await apiFetch("/api/v1/tutor/subjects");
      state.subjects = data.subjects || [];
      state.pedagogyCount = data.pedagogy_moves_indexed || 0;

      const totalChunks = state.subjects.reduce((acc, s) => acc + (s.knowledge_chunks_indexed || 0), 0);
      $("#heroChunkCount").textContent = String(totalChunks);

      if (data.bootstrap_state === "running") {
        $("#announcementText").textContent =
          "Hệ thống đang tự động khởi tạo kho dữ liệu 3 môn lần đầu trên Cloud (~60–90 giây)... Trang sẽ tự làm mới khi hoàn tất.";
        setTimeout(() => loadSubjects(), 6000);
      }

      renderOverviewCards();
      renderCatalogRows();
      populateTutorControls();
      populateCompareControls();
      return true;
    } catch (err) {
      if (err.status === 401) {
        openAuthModal("API Key chưa đúng hoặc hết hiệu lực. Kiểm tra lại APP_API_KEYS trong .env.");
      } else {
        const errBox = `<div class="empty-state">Không tải được dữ liệu môn học: ${escapeHtml(err.message)}</div>`;
        $("#overviewSubjectsGrid").innerHTML = errBox;
        $("#catalogPersonaList").innerHTML = errBox;
      }
      return false;
    }
  }

  // ---------- Render Tab 1: Overview Subject Cards ----------
  function renderOverviewCards() {
    const grid = $("#overviewSubjectsGrid");
    if (!state.subjects.length) {
      grid.innerHTML = '<div class="empty-state">Chưa có môn học nào được cấu hình.</div>';
      return;
    }
    grid.innerHTML = state.subjects
      .map((s) => {
        const personaNames = s.personas.map((p) => p.persona_id).join(" · ");
        return `
          <article class="subject-card">
            <div>
              <h3 class="subject-card-title">${escapeHtml(s.display_name_vi)}</h3>
              <div class="subject-card-sub">
                ${escapeHtml(s.display_name)} · ${s.personas.length} Persona (${escapeHtml(personaNames)})
              </div>
              <p class="subject-card-desc">${escapeHtml(s.description)}</p>
            </div>
            <div class="subject-card-footer">
              <div>
                <span class="metric-orange">${s.knowledge_chunks_indexed} <small>chunks</small></span>
                <span class="tier-pill">${escapeHtml(TIER_LABELS[s.tier] || s.tier)}</span>
              </div>
              <button class="btn-primary btn-open-subject" data-subject-id="${escapeHtml(s.subject_id)}">
                Mở môn
              </button>
            </div>
          </article>
        `;
      })
      .join("");

    $$(".btn-open-subject").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sid = btn.dataset.subjectId;
        $("#tutorSubjectSelect").value = sid;
        onTutorSubjectChange();
        switchTab("tutor");
      });
    });
  }

  // ---------- Render Tab 2: Catalog Dense Spec Rows (AutoDL Image 2) ----------
  function renderCatalogRows() {
    const list = $("#catalogPersonaList");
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
      list.innerHTML = '<div class="empty-state">Không có giảng viên nào khớp bộ lọc hiện tại.</div>';
      return;
    }

    list.innerHTML = rows
      .map(({ sub, persona }) => {
        const notations = Object.entries(persona.notation_preferences || {})
          .slice(0, 3)
          .map(([k, v]) => `<div class="spec-col-line"><strong>${escapeHtml(k)}:</strong> ${escapeHtml(v)}</div>`)
          .join("");
        const perPersonaCount = Math.round((sub.persona_exemplars_indexed || 0) / Math.max(1, sub.personas.length));

        return `
          <article class="spec-row-card">
            <div class="spec-row-top">
              <div>
                <div class="spec-row-meta">
                  ${escapeHtml(sub.display_name_vi)} / ${escapeHtml(TIER_LABELS[sub.tier] || sub.tier)} · ID: <code>${escapeHtml(persona.persona_id)}</code>
                </div>
                <div class="spec-row-title">${escapeHtml(persona.display_name)}</div>
              </div>
              <div class="spec-row-count">
                Knowledge / Exemplars: <strong>${sub.knowledge_chunks_indexed}</strong> / ${perPersonaCount}
              </div>
            </div>

            <div class="spec-row-body">
              <div>
                <div class="spec-col-label">Hệ ký hiệu đặc trưng</div>
                ${notations || '<div class="spec-col-line">Chuẩn tài liệu môn học</div>'}
              </div>
              <div>
                <div class="spec-col-label">Nguồn tài liệu mô phỏng</div>
                <div class="spec-col-line">${escapeHtml(persona.inspired_by_source || sub.display_name)}</div>
                <div class="spec-col-line" style="color:var(--text-muted);font-size:12px">
                  ${escapeHtml(persona.simulation_disclaimer || "")}
                </div>
              </div>
              <div>
                <div class="spec-col-label">Cấu hình chạy</div>
                <div class="spec-col-line">Chế độ: <strong>${escapeHtml(state.catalogMode)}</strong></div>
                <div class="spec-col-line">RAG: Hybrid BM25 + BGE-M3</div>
                <div class="spec-col-line">Verify: Groundedness + NumPy</div>
              </div>
              <div class="spec-col-action">
                <div class="spec-action-badge">${escapeHtml(state.catalogMode)} Sẵn sàng</div>
                <div class="spec-action-sub">Local GPU · 0₫ chi phí API</div>
                <button
                  class="btn-primary btn-launch-persona"
                  data-subject-id="${escapeHtml(sub.subject_id)}"
                  data-persona-id="${escapeHtml(persona.persona_id)}"
                >
                  Mở phòng học
                </button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    $$(".btn-launch-persona").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#tutorSubjectSelect").value = btn.dataset.subjectId;
        onTutorSubjectChange(btn.dataset.personaId);
        $("#tutorModeSelect").value = state.catalogMode;
        $("#tutorVerifyCheck").checked = $("#chkVerifyGlobal").checked;
        switchTab("tutor");
      });
    });
  }

  // ---------- Tab 3: Tutor Workspace ----------
  function populateTutorControls() {
    const subSel = $("#tutorSubjectSelect");
    subSel.innerHTML = state.subjects
      .map((s) => `<option value="${escapeHtml(s.subject_id)}">${escapeHtml(s.display_name_vi)}</option>`)
      .join("");
    onTutorSubjectChange();
  }

  function onTutorSubjectChange(preferredPersonaId = null) {
    const sid = $("#tutorSubjectSelect").value;
    const sub = state.subjects.find((s) => s.subject_id === sid);
    const pSel = $("#tutorPersonaSelect");
    if (!sub) return;

    pSel.innerHTML = sub.personas
      .map((p) => `<option value="${escapeHtml(p.persona_id)}">${escapeHtml(p.display_name)}</option>`)
      .join("");
    if (preferredPersonaId && sub.personas.some((p) => p.persona_id === preferredPersonaId)) {
      pSel.value = preferredPersonaId;
    }
    updateActiveTutorHeader();
    renderTutorPresets(sid);
  }

  function updateActiveTutorHeader() {
    const sid = $("#tutorSubjectSelect").value;
    const pid = $("#tutorPersonaSelect").value;
    const sub = state.subjects.find((s) => s.subject_id === sid);
    const persona = sub?.personas.find((p) => p.persona_id === pid);
    if (!sub || !persona) return;
    $("#activeTutorTitle").textContent = `${sub.display_name_vi} — ${persona.display_name}`;
    $("#activeTutorDisclaimer").textContent = persona.simulation_disclaimer || "";
  }

  function renderTutorPresets(subjectId) {
    const box = $("#tutorPresets");
    const items = PRESETS_BY_SUBJECT[subjectId] || [];
    box.innerHTML = items
      .map(
        (item, idx) =>
          `<button type="button" class="preset-chip" data-preset-idx="${idx}">${escapeHtml(item.label)}</button>`
      )
      .join("");
    $$("#tutorPresets .preset-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = items[Number(btn.dataset.presetIdx)];
        if (preset) {
          $("#chatInput").value = preset.q;
          $("#chatInput").focus();
        }
      });
    });
  }

  function appendUserBubble(text) {
    const welcome = $(".chat-welcome");
    if (welcome) welcome.remove();
    const el = document.createElement("div");
    el.className = "msg-bubble msg-user";
    el.textContent = text;
    $("#chatMessages").appendChild(el);
    $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
  }

  function appendLoadingBubble(label) {
    const el = document.createElement("div");
    el.className = "msg-bubble msg-assistant";
    el.innerHTML = `<span class="spinner"></span> ${escapeHtml(label)}`;
    $("#chatMessages").appendChild(el);
    $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
    return el;
  }

  function renderAssistantBubble(el, data) {
    const ver = data.verification;
    const badges = [
      `<span class="mini-badge">${escapeHtml(data.pipeline_mode)}</span>`,
      `<span class="mini-badge">${escapeHtml(data.query_analysis.intent)}</span>`,
    ];
    if (ver && ver.groundedness_score !== null && ver.groundedness_score !== undefined) {
      const okCls = ver.groundedness_score >= 0.7 ? "ok" : "warn";
      badges.push(`<span class="mini-badge ${okCls}">Grounded: ${Math.round(ver.groundedness_score * 100)}%</span>`);
    }
    if (ver && ver.math_verification_ran) {
      badges.push(
        ver.math_verified
          ? '<span class="mini-badge ok">✓ Đã verify NumPy</span>'
          : '<span class="mini-badge warn">⚠ Cần đối chiếu số</span>'
      );
    }

    const totalSec = ((data.latency_ms?.total || 0) / 1000).toFixed(1);
    el.innerHTML = `
      <div class="msg-meta">
        <strong>${escapeHtml(data.persona_display_name)}</strong>
        <div class="msg-badges">
          ${badges.join("")}
          <span>${totalSec}s</span>
        </div>
      </div>
      <div class="md-body"></div>
    `;
    renderRichMarkdown(el.querySelector(".md-body"), data.answer);

    if (ver && ver.math_verification_ran && ver.math_code) {
      const card = document.createElement("div");
      card.className = "math-inline-card" + (ver.math_verified ? "" : " warn");
      card.innerHTML = `
        <div><strong>${ver.math_verified ? "✓ Kiểm chứng tính toán (Python/NumPy sandbox): Khớp chính xác" : "⚠ Kết quả kiểm chứng tính toán (Python/NumPy)"}</strong></div>
        <div style="margin-top:4px">Output: <code>${escapeHtml(ver.math_output || "")}</code></div>
        <details style="margin-top:6px">
          <summary style="cursor:pointer;color:var(--blue-primary)">Xem mã Python đã chạy trong AST sandbox</summary>
          <pre>${escapeHtml(ver.math_code)}</pre>
        </details>
      `;
      el.appendChild(card);
    }

    $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
  }

  function updateInspector(data) {
    const qa = data.query_analysis;
    const lat = data.latency_ms || {};
    $("#inspectorQueryBox").className = "inspector-body";
    $("#inspectorQueryBox").innerHTML = `
      <div class="kv-line"><span>Intent</span><strong>${escapeHtml(qa.intent)}</strong></div>
      <div class="kv-line"><span>Pedagogical Move</span><strong>${escapeHtml(qa.pedagogical_move)}</strong></div>
      <div class="kv-line"><span>Math Verify</span><strong>${qa.needs_math_verification ? "Có" : "Không"}</strong></div>
      <div class="kv-line"><span>BM25 English Query</span><span style="text-align:right"><code>${escapeHtml(qa.english_query)}</code></span></div>
      <div class="kv-line"><span>Latency (QA / Ret / Gen / Ver)</span><span>${Math.round(lat.query_analysis || 0)} / ${Math.round(lat.retrieval || 0)} / ${Math.round(lat.generation || 0)} / ${Math.round(lat.verification || 0)} ms</span></div>
    `;

    const verBox = $("#inspectorVerifyBox");
    verBox.className = "inspector-body";
    if (!data.verification) {
      verBox.innerHTML = '<span style="color:var(--text-muted)">Verification đang tắt ở chế độ này.</span>';
    } else {
      const v = data.verification;
      verBox.innerHTML = `
        <div class="kv-line"><span>Groundedness</span><strong>${v.groundedness_score !== null ? v.groundedness_score : "N/A"}</strong></div>
        <div class="kv-line"><span>Citations hợp lệ</span><strong>${v.citations_valid ? "Có" : "Không"} (${(v.cited_indices || []).map((i) => "S" + i).join(", ") || "—"})</strong></div>
        <div class="kv-line"><span>Python Math Check</span><strong>${v.math_verification_ran ? (v.math_verified ? "Khớp" : "Lệch / Cần xem") : "Không cần"}</strong></div>
        ${v.math_output ? `<div class="kv-line"><span>Math Output</span><code>${escapeHtml(v.math_output)}</code></div>` : ""}
        ${v.unsupported_claims?.length ? `<div style="margin-top:6px;color:var(--orange-accent)">Cảnh báo claim: ${escapeHtml(v.unsupported_claims.join("; "))}</div>` : ""}
      `;
    }

    const citeBox = $("#inspectorCitationsBox");
    citeBox.className = "inspector-body";
    if (!data.citations?.length) {
      citeBox.innerHTML = '<span style="color:var(--text-muted)">Không sử dụng ngữ cảnh RAG (Baseline M1).</span>';
    } else {
      citeBox.innerHTML = data.citations
        .map(
          (c) => `
          <div class="cite-box">
            <div class="cite-head">
              <span>[${escapeHtml(c.cite_id)}] ${escapeHtml(c.section || c.chapter)}</span>
              <span>${c.score}</span>
            </div>
            <div style="font-size:11px;color:var(--text-muted);margin-bottom:4px">
              ${escapeHtml(c.source_title)}${c.page_start ? ` · tr. ${c.page_start}` : ""}
            </div>
            <div class="cite-snippet">${escapeHtml(c.snippet)}...</div>
          </div>
        `
        )
        .join("");
    }

    const exBox = $("#inspectorExemplarsBox");
    exBox.className = "inspector-body";
    if (!data.persona_exemplars_used?.length) {
      exBox.innerHTML = '<span style="color:var(--text-muted)">Không truy xuất Persona Exemplars ở chế độ này.</span>';
    } else {
      exBox.innerHTML = data.persona_exemplars_used
        .map(
          (e, i) => `
          <div class="cite-box">
            <div class="cite-head">
              <span>[E${i + 1}] ${escapeHtml(e.intent)} · ${escapeHtml(e.section || e.persona_id)}</span>
              <span>${e.score}</span>
            </div>
            <div style="font-size:11px;color:var(--text-muted);margin-bottom:4px">
              Ký hiệu: ${escapeHtml((e.notations_used || []).join(", ") || "standard")}
            </div>
            <div class="cite-snippet">${escapeHtml(e.snippet)}...</div>
          </div>
        `
        )
        .join("");
    }
  }

  async function handleChatSubmit(evt) {
    evt.preventDefault();
    if (state.isSendingChat) return;
    if (!state.apiKey) {
      openAuthModal("Vui lòng nhập Backend API Key trước khi chat.");
      return;
    }

    const input = $("#chatInput");
    const question = input.value.trim();
    if (!question) return;

    const subjectId = $("#tutorSubjectSelect").value;
    const personaId = $("#tutorPersonaSelect").value;
    const mode = $("#tutorModeSelect").value;
    const runVerification = $("#tutorVerifyCheck").checked;

    appendUserBubble(question);
    input.value = "";
    state.isSendingChat = true;
    $("#chatSendBtn").disabled = true;

    const loadingEl = appendLoadingBubble(
      `Đang chạy ${mode} (${personaId}) trên local GPU — vui lòng chờ 20–60 giây...`
    );

    try {
      const data = await apiFetch("/api/v1/tutor/chat", {
        method: "POST",
        body: JSON.stringify({
          subject_id: subjectId,
          persona_id: personaId,
          question,
          pipeline_mode: mode,
          temperature: 0.25,
          max_tokens: 550,
          enable_thinking: false,
          run_verification: runVerification,
        }),
      });
      renderAssistantBubble(loadingEl, data);
      updateInspector(data);
    } catch (err) {
      if (err.status === 401) openAuthModal("API Key không hợp lệ.");
      loadingEl.innerHTML = `<span style="color:var(--red-err)"><strong>Lỗi:</strong> ${escapeHtml(err.message)}</span>`;
    } finally {
      state.isSendingChat = false;
      $("#chatSendBtn").disabled = false;
    }
  }

  // ---------- Tab 4: Side-by-Side Compare 2 Personas ----------
  function populateCompareControls() {
    const sel = $("#compareSubjectSelect");
    sel.innerHTML = state.subjects
      .map((s) => `<option value="${escapeHtml(s.subject_id)}">${escapeHtml(s.display_name_vi)}</option>`)
      .join("");
    renderComparePresets(sel.value);
  }

  function renderComparePresets(subjectId) {
    const box = $("#comparePresets");
    const items = COMPARE_PRESETS[subjectId] || [];
    box.innerHTML = items
      .map(
        (q, idx) =>
          `<button type="button" class="preset-chip" data-cmp-idx="${idx}">${escapeHtml(q.slice(0, 58))}${q.length > 58 ? "..." : ""}</button>`
      )
      .join("");
    $$("#comparePresets .preset-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#compareQuestionInput").value = items[Number(btn.dataset.cmpIdx)];
      });
    });
  }

  async function handleCompareSubmit(evt) {
    evt.preventDefault();
    if (state.isComparing) return;
    if (!state.apiKey) {
      openAuthModal("Vui lòng nhập Backend API Key trước khi chạy so sánh.");
      return;
    }

    const subjectId = $("#compareSubjectSelect").value;
    const mode = $("#compareModeSelect").value;
    const runVerification = $("#compareVerifyCheck").checked;
    const question = $("#compareQuestionInput").value.trim();
    if (!question) return;

    state.isComparing = true;
    $("#compareRunBtn").disabled = true;
    $("#compareSharedBox").classList.add("hidden");
    $("#compareResultsGrid").innerHTML = `
      <div class="compare-placeholder">
        <span class="spinner"></span>
        Đang truy xuất chung 1 Knowledge Context và sinh câu trả lời cho <strong>2 Persona giảng viên</strong> trên local GPU (khoảng 1–2 phút)...
      </div>
    `;

    try {
      const data = await apiFetch("/api/v1/tutor/compare", {
        method: "POST",
        body: JSON.stringify({
          subject_id: subjectId,
          question,
          pipeline_mode: mode,
          temperature: 0.3,
          max_tokens: 450,
          run_verification: runVerification,
        }),
      });

      const sharedBox = $("#compareSharedBox");
      sharedBox.classList.remove("hidden");
      sharedBox.innerHTML = `
        <div style="font-weight:700;margin-bottom:6px;color:var(--blue-primary)">
          Ngữ cảnh kiến thức dùng chung (Shared Knowledge Context — ${data.shared_citations.length} nguồn)
        </div>
        <div style="font-size:12px;color:var(--text-secondary);margin-bottom:8px">
          Intent: <strong>${escapeHtml(data.query_analysis.intent)}</strong> · BM25 English Query: <code>${escapeHtml(data.query_analysis.english_query)}</code>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:8px">
          ${data.shared_citations
            .map(
              (c) =>
                `<span class="mini-badge">[${escapeHtml(c.cite_id)}] ${escapeHtml(c.source_title)} — ${escapeHtml(c.section || c.chapter)} (${c.score})</span>`
            )
            .join("")}
        </div>
      `;

      const grid = $("#compareResultsGrid");
      grid.innerHTML = "";
      for (const res of data.results) {
        const card = document.createElement("article");
        card.className = "compare-card";
        const exList = (res.persona_exemplars_used || [])
          .map((e) => `${e.intent} (${e.section || e.persona_id})`)
          .join(" · ");
        const sec = ((res.latency_ms?.total || 0) / 1000).toFixed(1);
        const grounded = res.verification?.groundedness_score;

        card.innerHTML = `
          <div class="compare-card-head">
            <h3>${escapeHtml(res.persona_display_name)}</h3>
            <div style="font-size:11.5px;color:var(--text-muted)">
              Persona Exemplars: ${escapeHtml(exList || "Không dùng")}
            </div>
          </div>
          <div class="compare-card-body md-body"></div>
          <div class="compare-card-foot">
            <span>Model: <strong>${escapeHtml(res.model)}</strong> · ${sec}s</span>
            <span>${grounded !== null && grounded !== undefined ? `Groundedness: <strong>${Math.round(grounded * 100)}%</strong>` : `Chế độ: ${escapeHtml(res.pipeline_mode)}`}</span>
          </div>
        `;
        renderRichMarkdown(card.querySelector(".md-body"), res.answer);
        grid.appendChild(card);
      }
    } catch (err) {
      if (err.status === 401) openAuthModal("API Key không hợp lệ.");
      $("#compareResultsGrid").innerHTML = `
        <div class="compare-placeholder" style="color:var(--red-err)">
          Lỗi khi so sánh: ${escapeHtml(err.message)}
        </div>
      `;
    } finally {
      state.isComparing = false;
      $("#compareRunBtn").disabled = false;
    }
  }

  // ---------- Event Binding ----------
  function bindEvents() {
    $$(".nav-item[data-tab]").forEach((btn) =>
      btn.addEventListener("click", () => switchTab(btn.dataset.tab))
    );
    $$("[data-goto]").forEach((btn) =>
      btn.addEventListener("click", () => switchTab(btn.dataset.goto))
    );
    $(".brand").addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("overview");
    });

    // Overview subtabs
    $$(".subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$(".subtab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const isSubjects = btn.dataset.overviewSubtab === "subjects";
        $("#overviewSubjectsGrid").classList.toggle("hidden", !isSubjects);
        $("#overviewAblationTable").classList.toggle("hidden", isSubjects);
      });
    });

    // Catalog filter pills
    $$("#catalogModePills .filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#catalogModePills .filter-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.catalogMode = btn.dataset.mode;
        renderCatalogRows();
      });
    });

    $$("#catalogSubjectPills .filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#catalogSubjectPills .filter-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.catalogSubjectFilter = btn.dataset.subject;
        renderCatalogRows();
      });
    });

    // Tutor controls
    $("#tutorSubjectSelect").addEventListener("change", () => onTutorSubjectChange());
    $("#tutorPersonaSelect").addEventListener("change", () => updateActiveTutorHeader());
    $("#chatForm").addEventListener("submit", handleChatSubmit);
    $("#chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("#chatForm").requestSubmit();
      }
    });
    $("#clearChatBtn").addEventListener("click", () => {
      $("#chatMessages").innerHTML = `
        <div class="chat-welcome">
          <div class="welcome-title">Đã làm mới hội thoại</div>
          <p>Chọn câu hỏi gợi ý hoặc nhập câu hỏi mới để tiếp tục.</p>
        </div>
      `;
    });

    // Compare controls
    $("#compareSubjectSelect").addEventListener("change", (e) => renderComparePresets(e.target.value));
    $("#compareForm").addEventListener("submit", handleCompareSubmit);

    // Auth modal
    $("#openAuthModalBtn").addEventListener("click", () => openAuthModal());
    $("#dockAuthBtn").addEventListener("click", () => openAuthModal());
    $("#closeAuthModalBtn").addEventListener("click", closeAuthModal);
    $("#authModal").addEventListener("click", (e) => {
      if (e.target === $("#authModal")) closeAuthModal();
    });
    $("#clearApiKeyBtn").addEventListener("click", () => {
      state.apiKey = "";
      localStorage.removeItem(STORAGE_KEY);
      $("#apiKeyInput").value = "";
      updateAuthButton();
      $("#authModalFeedback").textContent = "Đã xóa API Key khỏi trình duyệt.";
      $("#authModalFeedback").className = "modal-feedback";
      loadSubjects();
    });
    $("#saveApiKeyBtn").addEventListener("click", async () => {
      const val = $("#apiKeyInput").value.trim();
      if (!val) {
        $("#authModalFeedback").textContent = "Vui lòng nhập API Key.";
        $("#authModalFeedback").className = "modal-feedback err";
        return;
      }
      state.apiKey = val;
      localStorage.setItem(STORAGE_KEY, val);
      updateAuthButton();
      const ok = await loadSubjects();
      if (ok) {
        $("#authModalFeedback").textContent = "Xác thực thành công!";
        $("#authModalFeedback").className = "modal-feedback ok";
        setTimeout(closeAuthModal, 350);
      }
    });
  }

  // ---------- Bootstrap ----------
  async function init() {
    bindEvents();
    updateAuthButton();
    await checkHealth();
    await loadSubjects();
  }

  init();
})();
