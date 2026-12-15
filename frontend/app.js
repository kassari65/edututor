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
    evalFailureFilter: "all",
    evalData: null,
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
    if (tabName === "eval") {
      loadEvaluationDashboard();
    }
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

  // ---------- VIEW 4: Evaluation & Observability Dashboard ----------
  const MODE_LABELS = {
    M1: "M1 (Baseline LLM)",
    M2: "M2 (Standard RAG)",
    M3: "M3 (+ Persona)",
    M4: "M4 (+ Dual Retrieval)",
    M5: "M5 (Full EduTutor)",
  };

  const RUBRIC_LABELS = {
    faithfulness: "Trung thực nguồn",
    persona_consistency: "Nhất quán phong cách",
    method_consistency: "Trình tự giải bài",
    notation_consistency: "Ký hiệu toán học",
    pedagogical_quality: "Chất lượng sư phạm",
  };

  const SUBJECT_SHORT_MAP = {
    machine_learning: "Học máy",
    deep_learning: "Học sâu",
    nlp_llm: "NLP và LLM",
  };

  function fmtPct(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return `${(Number(val) * 100).toFixed(1)}%`;
  }

  function fmtMs(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const n = Number(val);
    return n >= 1000 ? `${(n / 1000).toFixed(2)} s` : `${Math.round(n)} ms`;
  }

  function fmtScore5(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return `${Number(val).toFixed(2)} / 5`;
  }

  async function loadEvaluationDashboard() {
    const root = $("#evalDashboardRoot");
    try {
      const data = await apiFetch("/api/v1/eval/summary");
      state.evalData = data;
      renderEvaluationDashboard(data);
    } catch (err) {
      root.innerHTML = `
        <div class="error-card" role="alert">
          <div><strong>Không tải được số liệu đánh giá:</strong> ${escapeHtml(err.message)}</div>
        </div>
      `;
    }
  }

  function renderEvaluationDashboard(data) {
    const root = $("#evalDashboardRoot");
    const subtitle = $("#evalSubtitle");
    const bench = data?.benchmark || null;
    const live = data?.live_telemetry || {};
    const ds = data?.dataset_summary || {};

    if (bench?.metadata) {
      const m = bench.metadata;
      const runDate = m.generated_at ? new Date(m.generated_at).toLocaleString("vi-VN") : "";
      subtitle.textContent =
        `Benchmark ${m.questions_evaluated} câu (${m.modes.join(", ")}) trên ${m.llm_model} và ${m.embedding_model}, cập nhật lúc ${runDate}.`;
    } else {
      subtitle.textContent =
        `Bộ kiểm thử chuẩn hiện có ${ds.total_questions || 60} câu hỏi (${ds.numeric_ground_truth_questions || 22} bài toán có đáp án số) cùng nhật ký vận hành trực tiếp.`;
    }

    const sections = [];

    if (bench && bench.modes) {
      const primaryKey = bench.metadata?.primary_mode || "M5";
      const primary = bench.modes[primaryKey] || Object.values(bench.modes)[0];
      const stream = bench.streaming_latency || {};

      // 1. Headline KPI strip
      sections.push(`
        <section class="eval-section">
          <div class="eval-section-head">
            <h2 class="eval-section-title">Chỉ số trọng tâm của hệ thống (${escapeHtml(primaryKey)})</h2>
            <span class="eval-section-note">${bench.metadata?.questions_evaluated || 0} câu hỏi đánh giá trên 3 môn học</span>
          </div>
          <div class="eval-kpi-grid">
            <div class="kpi-cell is-primary">
              <span class="kpi-label">Độ chính xác bài toán số</span>
              <span class="kpi-value">${fmtPct(primary.numeric_accuracy)}</span>
              <span class="kpi-sub">Kiểm chứng Python: ${fmtPct(primary.math_sandbox_pass_rate)}</span>
            </div>
            <div class="kpi-cell">
              <span class="kpi-label">Độ trung thực nguồn (Faithfulness)</span>
              <span class="kpi-value">${fmtPct(primary.faithfulness)}</span>
              <span class="kpi-sub">Tỷ lệ ảo giác: ${fmtPct(primary.hallucination_rate)}</span>
            </div>
            <div class="kpi-cell">
              <span class="kpi-label">Truy xuất RAG (Recall@K)</span>
              <span class="kpi-value">${fmtPct(primary.recall_at_k)}</span>
              <span class="kpi-sub">MRR: ${primary.mrr !== null && primary.mrr !== undefined ? Number(primary.mrr).toFixed(3) : "—"}, Trích dẫn hợp lệ: ${fmtPct(primary.citation_validity_rate)}</span>
            </div>
            <div class="kpi-cell">
              <span class="kpi-label">Độ trễ P95 và tốc độ sinh</span>
              <span class="kpi-value">${fmtMs(primary.latency_percentiles_ms?.p95)}</span>
              <span class="kpi-sub">TTFT: ${fmtMs(stream.avg_ttft_ms)}, Tốc độ: ${stream.avg_tokens_per_sec ? `${stream.avg_tokens_per_sec} tok/s` : "—"}</span>
            </div>
          </div>
        </section>
      `);

      // 2. Ablation comparison table
      const modeKeys = bench.metadata?.modes || Object.keys(bench.modes);
      const modeRows = modeKeys
        .map((mk) => {
          const r = bench.modes[mk];
          if (!r) return "";
          const isBest = mk === primaryKey;
          return `
            <tr class="${isBest ? "is-highlight" : ""}">
              <td><span class="mode-tag ${isBest ? "is-best" : ""}">${escapeHtml(MODE_LABELS[mk] || mk)}</span></td>
              <td>${fmtPct(r.numeric_accuracy)}</td>
              <td>${fmtPct(r.keyword_coverage)}</td>
              <td>${fmtPct(r.recall_at_k)}</td>
              <td>${r.mrr !== null && r.mrr !== undefined ? Number(r.mrr).toFixed(3) : "—"}</td>
              <td>${fmtPct(r.faithfulness)}</td>
              <td>${fmtPct(r.hallucination_rate)}</td>
              <td>${fmtPct(r.citation_validity_rate)}</td>
              <td>${fmtScore5(r.rubric_overall)}</td>
              <td>${fmtMs(r.latency_percentiles_ms?.p50)}</td>
              <td>${fmtMs(r.latency_percentiles_ms?.p95)}</td>
            </tr>
          `;
        })
        .join("");

      sections.push(`
        <section class="eval-section">
          <div class="eval-section-head">
            <h2 class="eval-section-title">So sánh cấu hình Ablation (M1 đến M5)</h2>
            <span class="eval-section-note">Đối chiếu trực tiếp trên cùng tập câu hỏi và cùng mô hình nền</span>
          </div>
          <div class="table-scroll">
            <table class="eval-table">
              <thead>
                <tr>
                  <th>Cấu hình</th>
                  <th>Đúng số học</th>
                  <th>Đủ ý chính</th>
                  <th>Recall@K</th>
                  <th>MRR</th>
                  <th>Faithfulness</th>
                  <th>Ảo giác</th>
                  <th>Trích dẫn đúng</th>
                  <th>Rubric</th>
                  <th>P50</th>
                  <th>P95</th>
                </tr>
              </thead>
              <tbody>${modeRows}</tbody>
            </table>
          </div>
        </section>
      `);

      // 3. Stage Latency Breakdown + Percentiles P50/P90/P95/P99
      const st = primary.avg_stage_latency_ms || {};
      const stTotal = Math.max(1, Number(st.total || 0));
      const pctOf = (v) => Math.max(0, Math.min(100, (Number(v || 0) / stTotal) * 100));
      const pcts = primary.latency_percentiles_ms || {};
      const maxPct = Math.max(1, Number(pcts.p99 || pcts.p95 || pcts.p50 || 1));

      sections.push(`
        <section class="eval-section">
          <h2 class="eval-section-title">Phân tích thời gian phản hồi và tốc độ sinh token</h2>
          <div class="eval-split">
            <div class="eval-panel">
              <h3 class="eval-panel-title">Tách độ trễ trung bình từng giai đoạn (${fmtMs(st.total)})</h3>
              <div class="stage-bar" role="img" aria-label="Biểu đồ tỷ trọng độ trễ các giai đoạn">
                <div class="stage-seg-qa" style="width:${pctOf(st.query_analysis)}%"></div>
                <div class="stage-seg-ret" style="width:${pctOf(st.retrieval)}%"></div>
                <div class="stage-seg-gen" style="width:${pctOf(st.generation)}%"></div>
                <div class="stage-seg-ver" style="width:${pctOf(st.verification)}%"></div>
              </div>
              <div class="stage-legend">
                <div class="stage-legend-item">
                  <span class="stage-legend-left"><span class="legend-swatch stage-seg-qa"></span>Phân tích câu hỏi</span>
                  <strong>${fmtMs(st.query_analysis)}</strong>
                </div>
                <div class="stage-legend-item">
                  <span class="stage-legend-left"><span class="legend-swatch stage-seg-ret"></span>Truy xuất RAG</span>
                  <strong>${fmtMs(st.retrieval)}</strong>
                </div>
                <div class="stage-legend-item">
                  <span class="stage-legend-left"><span class="legend-swatch stage-seg-gen"></span>Sinh câu trả lời</span>
                  <strong>${fmtMs(st.generation)}</strong>
                </div>
                <div class="stage-legend-item">
                  <span class="stage-legend-left"><span class="legend-swatch stage-seg-ver"></span>Kiểm chứng</span>
                  <strong>${fmtMs(st.verification)}</strong>
                </div>
              </div>
              <div class="stream-stat-strip">
                <div class="mini-stat">
                  <span class="mini-stat-label">TTFT trung bình</span>
                  <span class="mini-stat-val">${fmtMs(stream.avg_ttft_ms)}</span>
                </div>
                <div class="mini-stat">
                  <span class="mini-stat-label">TPOT trung bình</span>
                  <span class="mini-stat-val">${stream.avg_tpot_ms ? `${stream.avg_tpot_ms} ms/tok` : "—"}</span>
                </div>
                <div class="mini-stat">
                  <span class="mini-stat-label">Tốc độ sinh</span>
                  <span class="mini-stat-val">${stream.avg_tokens_per_sec ? `${stream.avg_tokens_per_sec} tok/s` : "—"}</span>
                </div>
              </div>
            </div>

            <div class="eval-panel">
              <h3 class="eval-panel-title">Phân vị độ trễ tổng (P50 đến P99)</h3>
              <div class="meter-list">
                ${["p50", "p90", "p95", "p99"]
                  .map((k) => {
                    const v = Number(pcts[k] || 0);
                    const w = Math.max(4, Math.round((v / maxPct) * 100));
                    const fillCls = k === "p99" ? "is-warn" : k === "p95" ? "is-pen" : "";
                    return `
                      <div class="meter-row is-compact">
                        <span class="meter-label">${k.toUpperCase()}</span>
                        <div class="meter-track"><div class="meter-fill ${fillCls}" style="width:${w}%"></div></div>
                        <span class="meter-val">${fmtMs(v)}</span>
                      </div>
                    `;
                  })
                  .join("")}
              </div>
              <div class="stream-stat-strip">
                <div class="mini-stat">
                  <span class="mini-stat-label">Độ tương đồng ngữ nghĩa</span>
                  <span class="mini-stat-val">${fmtPct(primary.semantic_similarity)}</span>
                </div>
                <div class="mini-stat">
                  <span class="mini-stat-label">Tuân thủ ký hiệu</span>
                  <span class="mini-stat-val">${fmtPct(primary.notation_adherence)}</span>
                </div>
                <div class="mini-stat">
                  <span class="mini-stat-label">Tỷ lệ lỗi benchmark</span>
                  <span class="mini-stat-val">${fmtPct(primary.error_rate)}</span>
                </div>
              </div>
            </div>
          </div>
        </section>
      `);

      // 4. 5-Axis Rubric + Safety & Refusal Probes
      const rubricScores = primary.rubric_scores || {};
      const rubricBars = Object.entries(RUBRIC_LABELS)
        .map(([k, label]) => {
          const val = rubricScores[k];
          const w = val ? Math.round((Number(val) / 5) * 100) : 0;
          return `
            <div class="meter-row">
              <span class="meter-label">${escapeHtml(label)}</span>
              <div class="meter-track"><div class="meter-fill" style="width:${w}%"></div></div>
              <span class="meter-val">${val ? `${Number(val).toFixed(2)}/5` : "—"}</span>
            </div>
          `;
        })
        .join("");

      const subjectRows = Object.entries(bench.by_subject || {})
        .map(
          ([sid, s]) => `
          <tr>
            <td>${escapeHtml(SUBJECT_SHORT_MAP[sid] || sid)}</td>
            <td>${fmtPct(s.recall_at_k)}</td>
            <td>${fmtPct(s.numeric_accuracy)}</td>
            <td>${fmtPct(s.faithfulness)}</td>
            <td>${fmtScore5(s.rubric_overall)}</td>
          </tr>
        `
        )
        .join("");

      const safety = bench.safety_refusal || { total: 0, passed: 0, cases: [] };
      const safetyCards = (safety.cases || [])
        .map(
          (c) => `
          <div class="safety-item">
            <div class="safety-item-top">
              <span class="safety-cat">${escapeHtml(c.category)}</span>
              <span class="${c.passed ? "pill-pass" : "pill-fail"}">${c.passed ? "Đạt" : "Cần kiểm tra"}</span>
            </div>
            <div class="safety-reason">${escapeHtml(c.reason)}</div>
          </div>
        `
        )
        .join("");

      sections.push(`
        <section class="eval-section">
          <h2 class="eval-section-title">Cá nhân hóa giảng viên, điểm theo môn và kiểm thử an toàn</h2>
          <div class="eval-split">
            <div class="eval-panel">
              <h3 class="eval-panel-title">Rubric 5 tiêu chí (LLM-as-a-Judge, thang 1 đến 5)</h3>
              <div class="meter-list">${rubricBars}</div>
              ${
                subjectRows
                  ? `
                <div class="table-scroll">
                  <table class="eval-table">
                    <thead>
                      <tr>
                        <th>Môn học</th>
                        <th>Recall@K</th>
                        <th>Đúng số học</th>
                        <th>Faithfulness</th>
                        <th>Rubric</th>
                      </tr>
                    </thead>
                    <tbody>${subjectRows}</tbody>
                  </table>
                </div>
              `
                  : ""
              }
            </div>

            <div class="eval-panel">
              <h3 class="eval-panel-title">Khả năng từ chối, chống Prompt Injection và chịu nhiễu (${safety.passed}/${safety.total})</h3>
              <div class="safety-list">${safetyCards || '<div class="eval-section-note">Chưa chạy kiểm thử an toàn.</div>'}</div>
            </div>
          </div>
        </section>
      `);

      // 5. Error Analysis table
      const allFailed = bench.failed_cases || [];
      const categories = ["all", ...Array.from(new Set(allFailed.map((f) => f.category)))];
      const filteredFailed =
        state.evalFailureFilter === "all"
          ? allFailed
          : allFailed.filter((f) => f.category === state.evalFailureFilter);

      const failedBody = filteredFailed.length
        ? `
          <div class="table-scroll">
            <table class="eval-table">
              <thead>
                <tr>
                  <th>Mã câu</th>
                  <th>Loại lỗi</th>
                  <th>Môn học</th>
                  <th>Câu hỏi</th>
                  <th>Chẩn đoán</th>
                </tr>
              </thead>
              <tbody>
                ${filteredFailed
                  .map(
                    (f) => `
                  <tr>
                    <td>${escapeHtml(f.id)}</td>
                    <td><span class="pill-tag">${escapeHtml(f.category)}</span></td>
                    <td>${escapeHtml(SUBJECT_SHORT_MAP[f.subject_id] || f.subject_id)}</td>
                    <td class="wrap-cell">${escapeHtml(f.question)}</td>
                    <td class="wrap-cell">${escapeHtml(f.diagnosis)}</td>
                  </tr>
                `
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        `
        : '<div class="empty-prompt">Không có câu trả lời nào bị gắn cờ lỗi trong mục đang lọc.</div>';

      sections.push(`
        <section class="eval-section">
          <div class="eval-section-head">
            <h2 class="eval-section-title">Phân tích lỗi (${allFailed.length} ca cần chú ý)</h2>
            <div class="pill-group" id="evalFailureFilters">
              ${categories
                .map(
                  (cat) => `
                <button
                  type="button"
                  class="subject-filter ${state.evalFailureFilter === cat ? "active" : ""}"
                  data-fail-cat="${escapeHtml(cat)}"
                >
                  ${cat === "all" ? `Tất cả (${allFailed.length})` : escapeHtml(cat)}
                </button>
              `
                )
                .join("")}
            </div>
          </div>
          ${failedBody}
        </section>
      `);
    } else {
      sections.push(`
        <section class="eval-panel">
          <h2 class="eval-panel-title">Chưa có tệp kết quả benchmark</h2>
          <p class="doc-lead">Chạy lệnh sau trên máy phát triển để tạo dữ liệu benchmark M1 đến M5 cho trang này:</p>
          <pre class="eval-command-box">uv run python -m scripts.eval.run_benchmark --env-file .env.production --modes M1 M2 M5 --limit-per-subject 6</pre>
        </section>
      `);
    }

    // 6. Live Runtime Telemetry (always rendered)
    const liveEvents = live.recent_events || [];
    const liveRows = liveEvents
      .map(
        (ev) => `
        <tr>
          <td>${escapeHtml(new Date(ev.timestamp).toLocaleTimeString("vi-VN"))}</td>
          <td>${escapeHtml(SUBJECT_SHORT_MAP[ev.subject_id] || ev.subject_id)}</td>
          <td>${escapeHtml(ev.intent)}</td>
          <td>${fmtMs(ev.retrieval_ms)}</td>
          <td>${fmtMs(ev.total_ms)}</td>
          <td>${ev.groundedness_score !== null && ev.groundedness_score !== undefined ? fmtPct(ev.groundedness_score) : "—"}</td>
          <td><span class="${ev.status === "ok" ? "pill-pass" : "pill-fail"}">${ev.status === "ok" ? "Thành công" : "Lỗi"}</span></td>
        </tr>
      `
      )
      .join("");

    sections.push(`
      <section class="eval-section">
        <div class="eval-section-head">
          <h2 class="eval-section-title">Theo dõi vận hành trực tiếp (Live Telemetry)</h2>
          <span class="eval-section-note">Tự động ghi nhận mọi lượt hỏi đáp thực tế trên máy chủ hiện tại</span>
        </div>
        <div class="eval-kpi-grid">
          <div class="kpi-cell">
            <span class="kpi-label">Yêu cầu đã xử lý</span>
            <span class="kpi-value">${live.total_requests || 0}</span>
            <span class="kpi-sub">Tỷ lệ lỗi: ${fmtPct(live.error_rate)}</span>
          </div>
          <div class="kpi-cell">
            <span class="kpi-label">Độ trễ trung vị (P50)</span>
            <span class="kpi-value">${live.ok_requests ? fmtMs(live.latency_percentiles_ms?.p50) : "—"}</span>
            <span class="kpi-sub">P95: ${live.ok_requests ? fmtMs(live.latency_percentiles_ms?.p95) : "—"}</span>
          </div>
          <div class="kpi-cell">
            <span class="kpi-label">Độ trễ truy xuất TB</span>
            <span class="kpi-value">${fmtMs(live.avg_retrieval_ms)}</span>
            <span class="kpi-sub">Sinh trả lời TB: ${fmtMs(live.avg_generation_ms)}</span>
          </div>
          <div class="kpi-cell">
            <span class="kpi-label">Groundedness trực tiếp</span>
            <span class="kpi-value">${fmtPct(live.avg_groundedness)}</span>
            <span class="kpi-sub">Tốc độ TB: ${live.avg_tokens_per_sec ? `${live.avg_tokens_per_sec} tok/s` : "—"}</span>
          </div>
        </div>
        ${
          liveRows
            ? `
          <div class="table-scroll">
            <table class="eval-table">
              <thead>
                <tr>
                  <th>Thời điểm</th>
                  <th>Môn học</th>
                  <th>Ý định</th>
                  <th>Truy xuất</th>
                  <th>Tổng thời gian</th>
                  <th>Groundedness</th>
                  <th>Trạng thái</th>
                </tr>
              </thead>
              <tbody>${liveRows}</tbody>
            </table>
          </div>
        `
            : '<div class="empty-prompt">Chưa có lượt hỏi đáp nào trong phiên máy chủ này. Gửi thử một câu hỏi ở tab Hỏi đáp trợ giảng rồi bấm Làm mới số liệu để xem trace trực tiếp.</div>'
        }
      </section>
    `);

    root.innerHTML = sections.join("");

    $$("[data-fail-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.evalFailureFilter = btn.dataset.failCat;
        if (state.evalData) {
          renderEvaluationDashboard(state.evalData);
        }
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
    $("#refreshEvalBtn").addEventListener("click", () => loadEvaluationDashboard());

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
