(() => {
  "use strict";

  const HISTORY_STORAGE_KEY = "edututor_recent_history_v1";

  const STARTER_QUESTIONS = {
    machine_learning: [
      {
        kind: "Bài tập tính tay",
        q: "Trong SVM có siêu phẳng chuẩn hóa w = [3, 4], b = -1. Tính khoảng cách lề hình học γ = 1 / ||w||_2 và độ rộng toàn phần 2 / ||w||_2.",
      },
      {
        kind: "Phân biệt khái niệm",
        q: "Phân biệt functional margin và geometric margin trong Support Vector Machines (SVM).",
      },
      {
        kind: "Gợi ý từng bước",
        q: "Em đang làm bài tối ưu hóa SVM có ràng buộc y_i(w^T x_i + b) >= 1 nhưng chưa biết bước đầu chuyển sang bài toán đối ngẫu. Gợi ý giúp em chứ đừng giải hết nhé.",
      },
      {
        kind: "Kiểm tra bài làm",
        q: "Em cập nhật Gradient Descent để tối thiểu hóa J(θ) bằng công thức θ := θ + α ∇J(θ) nhưng thấy hàm mất mát cứ tăng mãi. Em sai ở đâu?",
      },
    ],
    deep_learning: [
      {
        kind: "Bài tập tính tay",
        q: "Một lớp Conv2D nhận ảnh đầu vào 32x32, kernel F = 5x5, padding P = 2, stride S = 1. Tính kích thước đầu ra và tổng số tham số nếu có 3 kênh vào, 16 bộ lọc ra.",
      },
      {
        kind: "Lan truyền ngược",
        q: "Cho biểu thức f(x, y, z) = (x + y) * z tại x = -2, y = 5, z = -4. Thực hiện forward pass và backward pass để tính f, df/dx, df/dy, df/dz.",
      },
      {
        kind: "Giải thích cơ chế",
        q: "Dropout hoạt động khác nhau thế nào giữa lúc huấn luyện và lúc suy luận? Tại sao cần inverted dropout scaling?",
      },
      {
        kind: "Kiểm tra lỗi",
        q: "Em khởi tạo toàn bộ trọng số W của mạng MLP nhiều lớp bằng 0 rồi train bằng SGD nhưng mạng không học được. Em sai ở đâu?",
      },
    ],
    nlp_llm: [
      {
        kind: "Bài tập tính tay",
        q: "Một mô hình ngôn ngữ gán xác suất cho 3 token của một câu lần lượt là 0.5, 0.25 và 0.125. Tính Perplexity của câu này.",
      },
      {
        kind: "Cơ chế Attention",
        q: "Trong Scaled Dot-Product Attention, tại sao phải chia tích vô hướng Q K^T cho căn bậc hai của d_k (√d_k)?",
      },
      {
        kind: "Gợi ý trực quan",
        q: "Em hơi mơ hồ vai trò khác nhau của Query, Key và Value trong Attention. Gợi ý bằng một ví dụ trực quan chứ đừng giải hết nhé.",
      },
      {
        kind: "So sánh kiến trúc",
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

  const MONOGRAM_MAP = {
    ml_andrew_ng: "AN",
    ml_kilian_weinberger: "KW",
    dl_karpathy_cs231n: "AK",
    dl_d2l_textbook: "DL",
    nlp_cs224n: "CS",
    nlp_d2l_socratic: "SC",
  };

  const NOTATION_LABELS = {
    parameters: "Tham số",
    hypothesis: "Giả thuyết",
    cost_function: "Hàm mất mát",
    training_example: "Mẫu dữ liệu",
    learning_rate: "Tốc độ học",
    binary_labels: "Nhãn nhị phân",
    sigmoid: "Hàm sigmoid",
    classifier: "Bộ phân loại",
    loss_function: "Hàm mất mát",
    margin: "Lề hình học",
    kernel: "Hàm nhân",
    weights: "Trọng số",
    gradients: "Đạo hàm ngược",
    conv_output: "Kích thước đầu ra",
    loss: "Hàm mất mát",
    inputs_outputs: "Đầu vào và đầu ra",
    conv_dimensions: "Chiều tích chập",
    regularization: "Điều chuẩn",
    word_vectors: "Vector từ",
    language_model: "Mô hình ngôn ngữ",
    attention: "Attention",
    hidden_state: "Trạng thái ẩn",
    attention_qkv: "Query, Key, Value",
    multihead: "Multi-Head",
    pretraining: "Tiền huấn luyện",
  };

  const state = {
    subjects: [],
    activeSubjectId: "machine_learning",
    activePersonaId: "ml_andrew_ng",
    studyMode: "standard",
    compareSubjectId: "machine_learning",
    catalogSubjectFilter: "all",
    history: loadSavedHistory(),
    isSending: false,
    isComparing: false,
    pollTimer: null,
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

  function loadSavedHistory() {
    try {
      const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
      const parsed = JSON.parse(raw || "[]");
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((item) => item && typeof item.q === "string" && item.q.trim())
        .slice(0, 12);
    } catch (_err) {
      return [];
    }
  }

  function persistHistory() {
    try {
      window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history.slice(0, 12)));
    } catch (_err) {
      // Ignore storage quota / private mode failures
    }
  }

  function addHistoryEntry(q, subjectId, personaId) {
    const clean = q.trim();
    if (!clean) return;
    state.history = [
      { q: clean, subjectId, personaId },
      ...state.history.filter((item) => item.q !== clean),
    ].slice(0, 12);
    persistHistory();
    renderHistory();
  }

  function shortSubjectTitle(subject) {
    if (!subject) return "";
    return String(subject.display_name_vi || subject.display_name || "")
      .replace(/\s*\([^)]*\)\s*/g, "")
      .trim();
  }

  function formatNotationLabel(key) {
    return NOTATION_LABELS[key] || key.replace(/_/g, " ");
  }

  function renderRichMarkdown(container, markdownText, interactiveCitations = false) {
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
      if (interactiveCitations) {
        html = html.replace(
          /\[S(\d+)\]/g,
          '<button type="button" class="cite-anchor" data-cite-idx="$1" title="Xem nguồn trích dẫn số $1">[$1]</button>'
        );
      } else {
        html = html.replace(/\[S(\d+)\]/g, '<span class="cite-tag">[$1]</span>');
      }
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
        // Keep legible fallback text if KaTeX hits malformed syntax
      }
    }
  }

  async function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(text);
      return;
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }

  async function apiFetch(path, options = {}) {
    const headers = new Headers(options.headers || {});
    if (options.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const resp = await fetch(path, { ...options, headers });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `Máy chủ phản hồi lỗi HTTP ${resp.status}`);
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

  // ---------- Mobile Drawer ----------
  function setDrawerOpen(open) {
    const rail = $("#studyRail");
    const backdrop = $("#railBackdrop");
    const menuBtn = $("#mobileMenuBtn");
    rail.classList.toggle("is-open", open);
    backdrop.classList.toggle("is-open", open);
    if (menuBtn) {
      menuBtn.setAttribute("aria-expanded", String(open));
    }
  }

  // ---------- Navigation ----------
  function switchTab(tabName) {
    $$(".view-panel").forEach((el) => el.classList.toggle("active", el.id === `tab-${tabName}`));
    $$(".rail-nav-item[data-tab]").forEach((btn) => {
      const isActive = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isActive);
      if (isActive) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    });
    setDrawerOpen(false);
  }

  // ---------- Health & Bootstrap Status ----------
  function setSystemBanner(text, { visible = true, isError = false, showRetry = false } = {}) {
    const banner = $("#systemBanner");
    const textEl = $("#systemBannerText");
    const retryBtn = $("#bannerRetryBtn");
    if (!visible) {
      banner.classList.add("hidden");
      banner.classList.remove("is-error");
      retryBtn.classList.add("hidden");
      return;
    }
    textEl.textContent = text;
    banner.classList.remove("hidden");
    banner.classList.toggle("is-error", isError);
    retryBtn.classList.toggle("hidden", !showRetry);
  }

  async function checkHealth() {
    const dot = $("#healthDot");
    const text = $("#healthText");
    try {
      const data = await apiFetch("/health/ready");
      if (data.status === "ready") {
        dot.className = "status-indicator ok";
        text.textContent = "Máy chủ sẵn sàng";
      } else {
        dot.className = "status-indicator";
        text.textContent = "Đang khởi động mô hình...";
      }
    } catch (_err) {
      dot.className = "status-indicator err";
      text.textContent = "Mất kết nối máy chủ";
    }
  }

  async function loadSubjects() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    try {
      const data = await apiFetch("/api/v1/tutor/subjects");
      state.subjects = data.subjects || [];

      if (data.bootstrap_state === "running") {
        setSystemBanner(
          "Hệ thống đang nạp dữ liệu giáo trình lần đầu (khoảng 1 phút). Trang sẽ tự động cập nhật khi sẵn sàng.",
          { visible: true, isError: false, showRetry: false }
        );
        $("#healthDot").className = "status-indicator";
        $("#healthText").textContent = "Đang nạp giáo trình...";
        state.pollTimer = setTimeout(() => loadSubjects(), 6000);
      } else if (data.bootstrap_state === "failed") {
        setSystemBanner(
          "Chưa nạp xong dữ liệu giáo trình trên máy chủ. Bạn vẫn có thể đặt câu hỏi hoặc bấm kiểm tra lại sau khi máy chủ khởi động xong.",
          { visible: true, isError: true, showRetry: true }
        );
        $("#healthDot").className = "status-indicator err";
        $("#healthText").textContent = "Lỗi nạp giáo trình";
      } else {
        setSystemBanner("", { visible: false });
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
        if (!state.subjects.some((s) => s.subject_id === state.compareSubjectId)) {
          state.compareSubjectId = state.activeSubjectId;
        }
      }

      renderSidebar();
      renderActiveHeader();
      renderStarterQuestions();
      renderCompareSubjects();
      renderCatalog();
    } catch (err) {
      $("#sidebarSubjectPills").innerHTML = `<div class="rail-placeholder">${escapeHtml(err.message)}</div>`;
      setSystemBanner(`Không tải được danh sách môn học: ${err.message}.`, {
        visible: true,
        isError: true,
        showRetry: true,
      });
    }
  }

  // ---------- Blackboard Rail Rendering ----------
  function renderSidebar() {
    const subBox = $("#sidebarSubjectPills");
    subBox.innerHTML = state.subjects
      .map(
        (s) => `
        <button
          type="button"
          class="subject-item ${s.subject_id === state.activeSubjectId ? "active" : ""}"
          data-sid="${escapeHtml(s.subject_id)}"
        >
          <span>${escapeHtml(shortSubjectTitle(s))}</span>
        </button>
      `
      )
      .join("");

    $$(".subject-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeSubjectId = btn.dataset.sid;
        const sub = getActiveSubject();
        if (sub?.personas?.length) {
          state.activePersonaId = sub.personas[0].persona_id;
        }
        renderSidebar();
        renderActiveHeader();
        renderStarterQuestions();
        switchTab("chat");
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
            class="lecturer-item ${p.persona_id === state.activePersonaId ? "active" : ""}"
            data-pid="${escapeHtml(p.persona_id)}"
          >
            <div class="lecturer-item-name">${escapeHtml(p.display_name)}</div>
            <div class="lecturer-item-source">${escapeHtml(shortSource)}</div>
          </button>
        `;
      })
      .join("");

    $$(".lecturer-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activePersonaId = btn.dataset.pid;
        renderSidebar();
        renderActiveHeader();
        switchTab("chat");
      });
    });
  }

  function renderActiveHeader() {
    const sub = getActiveSubject();
    const persona = getActivePersona();
    if (!sub || !persona) return;

    $("#activeLecturerAvatar").textContent = MONOGRAM_MAP[persona.persona_id] || "ET";
    $("#activeLecturerName").textContent = persona.display_name;
    $("#activeLecturerSub").textContent = persona.inspired_by_source || shortSubjectTitle(sub);
    $("#composerDisclaimer").textContent =
      persona.simulation_disclaimer || "Câu trả lời có dẫn nguồn giáo trình và kiểm chứng phép tính tự động.";

    const notationBar = $("#notationBar");
    const notationItems = $("#notationItems");
    const entries = Object.entries(persona.notation_preferences || {}).slice(0, 3);
    if (entries.length) {
      notationItems.innerHTML = entries
        .map(([k, v]) => {
          const concise = String(v).split(" cho ")[0].split(" khi ")[0].trim();
          return `<span class="notation-token" title="${escapeHtml(formatNotationLabel(k))}: ${escapeHtml(v)}">${escapeHtml(concise)}</span>`;
        })
        .join("");
      notationBar.classList.remove("hidden");
    } else {
      notationBar.classList.add("hidden");
    }
  }

  function renderStarterQuestions() {
    const grid = $("#starterGrid");
    const label = $("#starterSubjectLabel");
    if (!grid) return;

    const sub = getActiveSubject();
    if (label && sub) {
      label.textContent = `Gợi ý câu hỏi cho môn ${shortSubjectTitle(sub)}`;
    }

    const items = STARTER_QUESTIONS[state.activeSubjectId] || [];
    grid.innerHTML = items
      .map(
        (item, idx) => `
        <button type="button" class="starter-item" data-starter-idx="${idx}">
          <span class="starter-kind">${escapeHtml(item.kind)}</span>
          <span class="starter-question">${escapeHtml(item.q)}</span>
        </button>
      `
      )
      .join("");

    $$(".starter-item").forEach((btn) => {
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
      box.innerHTML = '<div class="rail-placeholder">Câu hỏi bạn gửi sẽ lưu tại đây.</div>';
      return;
    }
    box.innerHTML = state.history
      .map(
        (item, idx) =>
          `<button type="button" class="history-item" data-hidx="${idx}" title="${escapeHtml(item.q)}">${escapeHtml(item.q)}</button>`
      )
      .join("");

    $$(".history-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const entry = state.history[Number(btn.dataset.hidx)];
        if (!entry) return;
        if (entry.subjectId && state.subjects.some((s) => s.subject_id === entry.subjectId)) {
          state.activeSubjectId = entry.subjectId;
          const sub = getActiveSubject();
          if (entry.personaId && sub?.personas?.some((p) => p.persona_id === entry.personaId)) {
            state.activePersonaId = entry.personaId;
          }
          renderSidebar();
          renderActiveHeader();
          renderStarterQuestions();
        }
        switchTab("chat");
        const input = $("#chatInput");
        input.value = entry.q;
        input.style.height = "auto";
        input.style.height = `${Math.min(160, input.scrollHeight)}px`;
        input.focus();
      });
    });
  }

  function resetChatFeed() {
    $("#chatColumn").innerHTML = `
      <section class="welcome-sheet" id="chatWelcome">
        <h1 class="welcome-title" id="welcomeHeading">Hôm nay bạn muốn ôn phần nào?</h1>
        <p class="welcome-lead" id="welcomeDesc">
          Đặt câu hỏi về khái niệm, biến đổi công thức, bài tập tính tay hoặc dán lời giải của bạn để kiểm tra lỗi theo đúng ký hiệu giáo trình.
        </p>
        <div class="starter-section">
          <div class="starter-section-label" id="starterSubjectLabel">Gợi ý câu hỏi cho môn đang chọn</div>
          <div class="starter-grid" id="starterGrid"></div>
        </div>
      </section>
    `;
    renderStarterQuestions();
    $("#chatFeed").scrollTop = 0;
  }

  // ---------- Chat Turns ----------
  function scrollFeedToBottom() {
    const feed = $("#chatFeed");
    feed.scrollTop = feed.scrollHeight;
  }

  function appendUserTurn(text) {
    const welcome = $("#chatWelcome");
    if (welcome) welcome.remove();
    const row = document.createElement("article");
    row.className = "turn turn-user";
    row.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
    $("#chatColumn").appendChild(row);
    scrollFeedToBottom();
  }

  function appendLoadingTurn(persona) {
    const row = document.createElement("article");
    row.className = "turn turn-assistant";
    const initials = MONOGRAM_MAP[persona?.persona_id] || "ET";
    row.innerHTML = `
      <div class="assistant-head">
        <div class="assistant-identity">
          <span class="assistant-badge" aria-hidden="true">${escapeHtml(initials)}</span>
          <span class="assistant-name">${escapeHtml(persona?.display_name || "Trợ giảng")}</span>
        </div>
      </div>
      <div class="thinking-row">
        <span class="spinner" aria-hidden="true"></span>
        <span>Đang tra cứu giáo trình và soạn lời giải...</span>
      </div>
    `;
    $("#chatColumn").appendChild(row);
    scrollFeedToBottom();
    return row;
  }

  function populateAssistantTurn(row, data, originalQuestion) {
    const ver = data.verification;
    const initials = MONOGRAM_MAP[data.persona_id] || "ET";
    const signals = [];

    if (ver?.math_verification_ran && ver?.math_verified) {
      signals.push('<span class="signal-verified">Đã kiểm chứng phép tính</span>');
    }
    if (data.query_analysis?.intent === "hint") {
      signals.push('<span class="signal-socratic">Gợi ý từng bước</span>');
    }

    row.innerHTML = `
      <div class="assistant-head">
        <div class="assistant-identity">
          <span class="assistant-badge" aria-hidden="true">${escapeHtml(initials)}</span>
          <span class="assistant-name">${escapeHtml(data.persona_display_name)}</span>
        </div>
        <div class="assistant-signals">${signals.join("")}</div>
      </div>
      <div class="md-body"></div>
      <div class="assistant-actions">
        <button type="button" class="msg-action-btn btn-copy-reply">Sao chép lời giải</button>
        <button type="button" class="msg-action-btn btn-compare-reply">So sánh với giảng viên kia</button>
      </div>
    `;

    const mdBody = row.querySelector(".md-body");
    renderRichMarkdown(mdBody, data.answer, true);

    const copyBtn = row.querySelector(".btn-copy-reply");
    copyBtn.addEventListener("click", async () => {
      try {
        await copyText(data.answer || "");
        copyBtn.textContent = "Đã sao chép";
        setTimeout(() => {
          copyBtn.textContent = "Sao chép lời giải";
        }, 1800);
      } catch (_err) {
        copyBtn.textContent = "Không sao chép được";
      }
    });

    const compareBtn = row.querySelector(".btn-compare-reply");
    compareBtn.addEventListener("click", () => {
      state.compareSubjectId = data.subject_id || state.activeSubjectId;
      renderCompareSubjects();
      $("#compareQuestionInput").value = originalQuestion;
      switchTab("compare");
      $("#compareForm").requestSubmit();
    });

    const hasRefs = Array.isArray(data.citations) && data.citations.length > 0;
    const hasMath = Boolean(ver?.math_verification_ran && ver?.math_output);

    if (hasRefs || hasMath) {
      const extras = document.createElement("div");
      extras.className = "assistant-extras";

      if (hasRefs) {
        const refItems = data.citations
          .map(
            (c, idx) => `
            <div class="ref-entry" data-ref-idx="${idx + 1}">
              <div class="ref-entry-title">[${idx + 1}] ${escapeHtml(c.source_title)}, ${escapeHtml(c.section || c.chapter)}${c.page_start ? ` (trang ${c.page_start})` : ""}</div>
              <div class="ref-entry-snippet">${escapeHtml(c.snippet)}...</div>
            </div>
          `
          )
          .join("");
        extras.innerHTML += `
          <details class="disclosure ref-disclosure">
            <summary>Tài liệu trích dẫn (${data.citations.length} nguồn)</summary>
            <div class="disclosure-body">${refItems}</div>
          </details>
        `;
      }

      if (hasMath) {
        extras.innerHTML += `
          <details class="disclosure">
            <summary>${ver.math_verified ? "Chi tiết kiểm chứng phép tính bằng Python" : "Kết quả đối chiếu số học"}</summary>
            <div class="disclosure-body">
              <div class="math-result-line">Kết quả: <code>${escapeHtml(ver.math_output)}</code></div>
              ${ver.math_code ? `<pre class="math-code-block">${escapeHtml(ver.math_code)}</pre>` : ""}
            </div>
          </details>
        `;
      }

      row.appendChild(extras);

      // Clicking an inline [1] citation opens and highlights the matching textbook snippet
      mdBody.querySelectorAll(".cite-anchor[data-cite-idx]").forEach((anchor) => {
        anchor.addEventListener("click", () => {
          const idx = anchor.dataset.citeIdx;
          const details = row.querySelector(".ref-disclosure");
          if (!details) return;
          details.open = true;
          const target = details.querySelector(`.ref-entry[data-ref-idx="${idx}"]`);
          if (target) {
            target.scrollIntoView({ behavior: "smooth", block: "nearest" });
            target.classList.add("is-highlighted");
            setTimeout(() => target.classList.remove("is-highlighted"), 2000);
          }
        });
      });
    }

    scrollFeedToBottom();
  }

  function populateErrorTurn(row, errorMessage, rawQuestion) {
    row.innerHTML = `
      <div class="error-card" role="alert">
        <div>
          <strong>Không gửi được câu hỏi:</strong> ${escapeHtml(errorMessage)}. Kiểm tra kết nối máy chủ rồi thử gửi lại.
        </div>
        <button type="button" class="retry-inline-btn">Thử gửi lại</button>
      </div>
    `;
    row.querySelector(".retry-inline-btn").addEventListener("click", () => {
      row.remove();
      sendChatQuestion(rawQuestion, { skipUserEcho: true });
    });
    scrollFeedToBottom();
  }

  async function sendChatQuestion(rawQuestion, { skipUserEcho = false } = {}) {
    if (state.isSending || !rawQuestion.trim()) return;

    const persona = getActivePersona();
    if (!skipUserEcho) {
      appendUserTurn(rawQuestion);
      addHistoryEntry(rawQuestion, state.activeSubjectId, state.activePersonaId);
    }

    state.isSending = true;
    $("#chatSendBtn").disabled = true;

    const questionToSend =
      state.studyMode === "socratic"
        ? `${rawQuestion}\n(Hãy gợi ý từng bước để em tự suy nghĩ, đừng đưa ngay đáp án cuối.)`
        : rawQuestion;

    const loadingRow = appendLoadingTurn(persona);
    try {
      const data = await apiFetch("/api/v1/tutor/chat", {
        method: "POST",
        body: JSON.stringify({
          subject_id: state.activeSubjectId,
          persona_id: state.activePersonaId,
          question: questionToSend,
          pipeline_mode: "M5",
          temperature: 0.25,
          max_tokens: state.studyMode === "fast" ? 1024 : 2048,
          enable_thinking: false,
          run_verification: state.studyMode !== "fast",
        }),
      });
      populateAssistantTurn(loadingRow, data, rawQuestion);
    } catch (err) {
      populateErrorTurn(loadingRow, err.message, rawQuestion);
    } finally {
      state.isSending = false;
      $("#chatSendBtn").disabled = false;
      $("#chatInput").focus();
    }
  }

  async function handleChatSubmit(evt) {
    evt.preventDefault();
    const input = $("#chatInput");
    const rawQuestion = input.value.trim();
    if (!rawQuestion || state.isSending) return;
    input.value = "";
    input.style.height = "auto";
    await sendChatQuestion(rawQuestion);
  }

  // ---------- VIEW 2: Compare Two Lecturers ----------
  function renderCompareSubjects() {
    const box = $("#compareSubjectPills");
    box.innerHTML = state.subjects
      .map(
        (s) => `
        <button
          type="button"
          class="subject-filter ${s.subject_id === state.compareSubjectId ? "active" : ""}"
          data-cmp-sid="${escapeHtml(s.subject_id)}"
        >
          ${escapeHtml(shortSubjectTitle(s))}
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
          `<button type="button" class="preset-btn" data-cp-idx="${idx}">${escapeHtml(q)}</button>`
      )
      .join("");

    $$("[data-cp-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#compareQuestionInput").value = items[Number(btn.dataset.cpIdx)];
        $("#compareQuestionInput").focus();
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
      <div class="empty-prompt">
        <span class="thinking-row">
          <span class="spinner" aria-hidden="true"></span>
          <span>Đang lấy lời giải song song từ hai giảng viên...</span>
        </span>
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
          max_tokens: 1600,
          run_verification: false,
        }),
      });

      const grid = $("#compareResultsGrid");
      grid.innerHTML = "";
      for (const res of data.results) {
        const card = document.createElement("article");
        card.className = "compare-sheet";
        card.innerHTML = `
          <header class="compare-sheet-head">
            <h2>${escapeHtml(res.persona_display_name)}</h2>
            <div class="compare-sheet-disclaimer">${escapeHtml(res.simulation_disclaimer || "")}</div>
          </header>
          <div class="compare-sheet-body md-body"></div>
        `;
        renderRichMarkdown(card.querySelector(".md-body"), res.answer, false);
        grid.appendChild(card);
      }

      if (data.shared_citations?.length) {
        const refBox = $("#compareRefsBox");
        refBox.classList.remove("hidden");
        refBox.innerHTML = `
          <h3 class="shared-refs-title">Nguồn giáo trình chung hai giảng viên cùng sử dụng (${data.shared_citations.length} đoạn trích)</h3>
          <div class="disclosure-body" style="padding:0">
            ${data.shared_citations
              .map(
                (c, i) => `
                <div class="ref-entry">
                  <div class="ref-entry-title">[${i + 1}] ${escapeHtml(c.source_title)}, ${escapeHtml(c.section || c.chapter)}${c.page_start ? ` (trang ${c.page_start})` : ""}</div>
                  <div class="ref-entry-snippet">${escapeHtml(c.snippet)}...</div>
                </div>
              `
              )
              .join("")}
          </div>
        `;
      }
    } catch (err) {
      $("#compareResultsGrid").innerHTML = `
        <div class="error-card" style="grid-column:1/-1" role="alert">
          <div><strong>Không thể so sánh:</strong> ${escapeHtml(err.message)}. Thử gửi lại sau vài giây.</div>
        </div>
      `;
    } finally {
      state.isComparing = false;
      $("#compareRunBtn").disabled = false;
    }
  }

  // ---------- VIEW 3: Syllabus & Lecturers Directory ----------
  function renderCatalog() {
    const list = $("#catalogList");
    const visibleSubjects = state.subjects.filter(
      (s) => state.catalogSubjectFilter === "all" || s.subject_id === state.catalogSubjectFilter
    );

    if (!visibleSubjects.length) {
      list.innerHTML = '<div class="empty-prompt">Chưa có môn học khớp với bộ lọc đang chọn.</div>';
      return;
    }

    list.innerHTML = visibleSubjects
      .map((sub) => {
        const coverage = sub.knowledge_chunks_indexed
          ? `${sub.knowledge_chunks_indexed} đoạn giáo trình đã nạp`
          : "Tài liệu giáo trình đại học mở";

        const cards = sub.personas
          .map((persona) => {
            const initials = MONOGRAM_MAP[persona.persona_id] || "ET";
            const notations = Object.entries(persona.notation_preferences || {})
              .slice(0, 4)
              .map(
                ([k, v]) => `
                <div class="notation-row">
                  <span class="notation-key">${escapeHtml(formatNotationLabel(k))}</span>
                  <span class="notation-val">${escapeHtml(v)}</span>
                </div>
              `
              )
              .join("");

            return `
              <article class="persona-sheet">
                <div>
                  <div class="persona-sheet-top">
                    <span class="lecturer-monogram" aria-hidden="true">${escapeHtml(initials)}</span>
                    <div>
                      <h3 class="persona-sheet-name">${escapeHtml(persona.display_name)}</h3>
                      <div class="persona-sheet-source">${escapeHtml(persona.inspired_by_source || sub.display_name)}</div>
                    </div>
                  </div>
                  ${notations ? `<div class="notation-table">${notations}</div>` : ""}
                </div>
                <div class="persona-sheet-foot">
                  <button
                    type="button"
                    class="primary-btn btn-start-lecturer"
                    data-sid="${escapeHtml(sub.subject_id)}"
                    data-pid="${escapeHtml(persona.persona_id)}"
                  >
                    Học với giảng viên này
                  </button>
                </div>
              </article>
            `;
          })
          .join("");

        return `
          <section class="subject-block">
            <div class="subject-block-head">
              <h2 class="subject-block-title">${escapeHtml(sub.display_name_vi || sub.display_name)}</h2>
              <span class="subject-block-coverage">${escapeHtml(coverage)}</span>
            </div>
            <p class="subject-block-desc">${escapeHtml(sub.description)}</p>
            <div class="persona-pair">${cards}</div>
          </section>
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
        $("#chatInput").focus();
      });
    });
  }

  // ---------- Event Binding ----------
  function bindEvents() {
    $$(".rail-nav-item[data-tab]").forEach((btn) =>
      btn.addEventListener("click", () => switchTab(btn.dataset.tab))
    );

    const goHome = (e) => {
      e.preventDefault();
      switchTab("chat");
    };
    $("#brandHomeLink").addEventListener("click", goHome);
    $("#mobileBrandLink").addEventListener("click", goHome);

    $("#mobileMenuBtn").addEventListener("click", () => setDrawerOpen(true));
    $("#railCloseBtn").addEventListener("click", () => setDrawerOpen(false));
    $("#railBackdrop").addEventListener("click", () => setDrawerOpen(false));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setDrawerOpen(false);
    });

    const startNewChat = () => {
      resetChatFeed();
      switchTab("chat");
      $("#chatInput").focus();
    };
    $("#newChatBtn").addEventListener("click", startNewChat);
    $("#mobileNewChatBtn").addEventListener("click", startNewChat);
    $("#clearChatBtn").addEventListener("click", resetChatFeed);

    $("#clearHistoryBtn").addEventListener("click", () => {
      state.history = [];
      persistHistory();
      renderHistory();
    });

    $("#bannerRetryBtn").addEventListener("click", () => loadSubjects());

    $("#quickCompareBtn").addEventListener("click", () => {
      state.compareSubjectId = state.activeSubjectId;
      renderCompareSubjects();
      switchTab("compare");
    });

    $$("#studyModeSelector .mode-option").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#studyModeSelector .mode-option").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-checked", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-checked", "true");
        state.studyMode = btn.dataset.studyMode;
      });
    });

    $$("#catalogSubjectPills .subject-filter").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#catalogSubjectPills .subject-filter").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.catalogSubjectFilter = btn.dataset.subject;
        renderCatalog();
      });
    });

    $("#chatForm").addEventListener("submit", handleChatSubmit);
    const chatInput = $("#chatInput");
    chatInput.addEventListener("input", () => {
      chatInput.style.height = "auto";
      chatInput.style.height = `${Math.min(160, chatInput.scrollHeight)}px`;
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
    renderHistory();
    await checkHealth();
    await loadSubjects();
  }

  init();
})();
