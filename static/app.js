let authToken = localStorage.getItem("nyay_token") || null;
let currentUser = null;
let currentSlide = 0;
let slideTimer = null;
let activeAbortController = null;
let isGenerating = false;

const STORAGE_KEYS = {
  token: "nyay_token",
  theme: "nyay_theme",
  guideCollapsed: "nyay_guide_collapsed",
  chatBg: "nyay_chat_bg",
};

const VALID_CHAT_BGS = new Set([
  "default",
  "soft-sky",
  "warm-cream",
  "sage-mint",
  "lavender-mist",
  "midnight-blue",
  "dark-slate",
]);

/* =========================================================
   UTILITIES (SAFE HTML ESCAPING & SIMPLE BOLD MARKDOWN)
   ========================================================= */
function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatSafeMarkdown(text) {
  return escapeHtml(text).replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
}

/* =========================================================
   THEME (LIGHT / DARK BLUE)
   ========================================================= */
function applyTheme(theme) {
  const normalized = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", normalized);
  localStorage.setItem(STORAGE_KEYS.theme, normalized);

  const moonIcon = document.getElementById("icon-moon");
  const sunIcon = document.getElementById("icon-sun");
  const toggleBtn = document.getElementById("theme-toggle-btn");

  if (moonIcon && sunIcon && toggleBtn) {
    if (normalized === "dark") {
      moonIcon.classList.add("hidden");
      sunIcon.classList.remove("hidden");
      toggleBtn.title = "Switch to Light Mode";
      toggleBtn.setAttribute("aria-label", "Switch to Light Mode");
    } else {
      sunIcon.classList.add("hidden");
      moonIcon.classList.remove("hidden");
      toggleBtn.title = "Switch to Dark Blue Mode";
      toggleBtn.setAttribute("aria-label", "Switch to Dark Blue Mode");
    }
  }
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(current === "dark" ? "light" : "dark");
}

/* =========================================================
   CHAT BACKGROUND COLOR PICKER
   ========================================================= */
function setChatBackground(bgKey) {
  const safeKey = VALID_CHAT_BGS.has(bgKey) ? bgKey : "default";
  const chatPanel = document.getElementById("chat-panel");
  if (chatPanel) {
    chatPanel.setAttribute("data-chat-bg", safeKey);
  }
  localStorage.setItem(STORAGE_KEYS.chatBg, safeKey);

  document.querySelectorAll(".swatch-item").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-bg") === safeKey);
  });

  closePalettePopover();
}

function togglePalettePopover(e) {
  if (e) e.stopPropagation();
  const popover = document.getElementById("palette-popover");
  const btn = document.getElementById("palette-btn");
  if (!popover || !btn) return;

  const isOpen = !popover.classList.contains("hidden");
  if (isOpen) {
    closePalettePopover();
  } else {
    popover.classList.remove("hidden");
    btn.setAttribute("aria-expanded", "true");
  }
}

function closePalettePopover() {
  const popover = document.getElementById("palette-popover");
  const btn = document.getElementById("palette-btn");
  if (popover) popover.classList.add("hidden");
  if (btn) btn.setAttribute("aria-expanded", "false");
}

document.addEventListener("click", (e) => {
  const wrapper = document.querySelector(".palette-wrapper");
  if (wrapper && !wrapper.contains(e.target)) {
    closePalettePopover();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closePalettePopover();
  }
});

/* =========================================================
   EXPAND / MINIMIZE CONSUMER RIGHTS GUIDE
   ========================================================= */
function applyGuideState(collapsed) {
  const split = document.getElementById("split-layout");
  if (!split) return;
  split.classList.toggle("guide-collapsed", Boolean(collapsed));
  localStorage.setItem(STORAGE_KEYS.guideCollapsed, collapsed ? "true" : "false");
}

function toggleGuide(collapse) {
  applyGuideState(Boolean(collapse));
}

/* =========================================================
   AUTHENTICATION
   ========================================================= */
function switchAuthTab(tab) {
  const loginForm = document.getElementById("login-form");
  const signupForm = document.getElementById("signup-form");
  const tabLogin = document.getElementById("tab-login");
  const tabSignup = document.getElementById("tab-signup");
  hideAuthError();

  if (tab === "login") {
    loginForm.classList.remove("hidden");
    signupForm.classList.add("hidden");
    tabLogin.classList.add("active");
    tabSignup.classList.remove("active");
  } else {
    loginForm.classList.add("hidden");
    signupForm.classList.remove("hidden");
    tabLogin.classList.remove("active");
    tabSignup.classList.add("active");
  }
}

function showAuthError(msg) {
  const box = document.getElementById("auth-error");
  box.textContent = msg;
  box.classList.remove("hidden");
}

function hideAuthError() {
  document.getElementById("auth-error").classList.add("hidden");
}

async function handleSignup(e) {
  e.preventDefault();
  hideAuthError();
  const payload = {
    name: document.getElementById("signup-name").value.trim(),
    email: document.getElementById("signup-email").value.trim(),
    phone: document.getElementById("signup-phone").value.trim(),
    city: document.getElementById("signup-city").value.trim(),
    password: document.getElementById("signup-password").value,
  };

  try {
    const res = await fetch("/api/auth/signup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Signup failed");
    enterApp(data.token, data.user);
  } catch (err) {
    showAuthError(err.message);
  }
}

async function handleLogin(e) {
  e.preventDefault();
  hideAuthError();
  const payload = {
    email: document.getElementById("login-email").value.trim(),
    password: document.getElementById("login-password").value,
  };

  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Login failed");
    enterApp(data.token, data.user);
  } catch (err) {
    showAuthError(err.message);
  }
}

function renderPersonalizedGreeting() {
  const box = document.getElementById("chat-messages");
  box.innerHTML = "";
  const safeName = currentUser && currentUser.name ? currentUser.name : "there";
  appendMessage(
    "bot",
    `Hello, **${safeName}**! I'm **NyaySahayak**, your Indian Consumer Rights Assistant. Ask me about defective products, e-commerce refunds, UPI/banking delays, restaurant service charges, or filing on **e-Jagriti**.`
  );
}

const DEFAULT_QUICK_PROMPTS = [
  { label: "Restaurant service charge", prompt: "A restaurant forced me to pay 10% service charge. What can I do?" },
  { label: "Failed UPI penalty", prompt: "₹5,000 was debited via UPI 4 days ago and failed. What is the RBI rule?" },
  { label: "File on e-Jagriti", prompt: "How do I file a complaint on e-Jagriti without a lawyer?" },
  { label: "What is Drip Pricing?", prompt: "What is Drip Pricing under CCPA rules?" },
];

function renderQuickPrompts(items) {
  const wrap = document.getElementById("quick-prompts");
  if (!wrap) return;
  const list = Array.isArray(items) && items.length > 0 ? items : DEFAULT_QUICK_PROMPTS;
  wrap.innerHTML = "";
  list.forEach(item => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = item.label || item.prompt || "";
    btn.title = item.prompt || item.label || "";
    btn.onclick = () => sendQuickPrompt(item.prompt || item.label || "");
    wrap.appendChild(btn);
  });
}

function enterApp(token, user) {
  authToken = token;
  currentUser = user || { name: "User" };
  localStorage.setItem(STORAGE_KEYS.token, token);

  document.getElementById("user-greeting").textContent = `Hi, ${currentUser.name}`;
  document.getElementById("auth-screen").classList.add("hidden");
  document.getElementById("app-screen").classList.remove("hidden");

  renderPersonalizedGreeting();
  renderQuickPrompts(DEFAULT_QUICK_PROMPTS);
  initSlides();

  const savedCollapsed = localStorage.getItem(STORAGE_KEYS.guideCollapsed) === "true";
  applyGuideState(savedCollapsed);

  const savedBg = localStorage.getItem(STORAGE_KEYS.chatBg) || "default";
  setChatBackground(savedBg);
}

async function handleLogout() {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  setGeneratingState(false);

  if (authToken) {
    await fetch("/api/auth/logout", {
      method: "POST",
      headers: { Authorization: `Bearer ${authToken}` },
    }).catch(() => {});
  }

  authToken = null;
  currentUser = null;
  localStorage.removeItem(STORAGE_KEYS.token);
  clearInterval(slideTimer);
  closePalettePopover();

  // Clear chat messages DOM on logout
  const box = document.getElementById("chat-messages");
  if (box) box.innerHTML = "";

  document.getElementById("app-screen").classList.add("hidden");
  document.getElementById("auth-screen").classList.remove("hidden");
}

/* =========================================================
   SLIDESHOW LOGIC
   ========================================================= */
function initSlides() {
  const slides = document.querySelectorAll(".slide");
  const dotsWrap = document.getElementById("slide-dots");
  dotsWrap.innerHTML = "";
  slides.forEach((_, idx) => {
    const dot = document.createElement("span");
    dot.className = "dot" + (idx === currentSlide ? " active" : "");
    dot.onclick = () => goToSlide(idx);
    dotsWrap.appendChild(dot);
  });
  renderSlide();
  clearInterval(slideTimer);
  slideTimer = setInterval(() => changeSlide(1), 9000);
}

function renderSlide() {
  const slides = document.querySelectorAll(".slide");
  const dots = document.querySelectorAll(".dot");
  slides.forEach((s, i) => s.classList.toggle("active", i === currentSlide));
  dots.forEach((d, i) => d.classList.toggle("active", i === currentSlide));
  document.getElementById("slide-counter").textContent = `${currentSlide + 1} / ${slides.length}`;
}

function changeSlide(delta) {
  const total = document.querySelectorAll(".slide").length;
  currentSlide = (currentSlide + delta + total) % total;
  renderSlide();
}

function goToSlide(index) {
  currentSlide = index;
  renderSlide();
}

/* =========================================================
   CHAT UI + SPARKLING LOADER + ABORT CONTROLLER
   ========================================================= */
function appendMessage(role, text, sources = []) {
  const box = document.getElementById("chat-messages");
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = formatSafeMarkdown(text);
  wrapper.appendChild(bubble);

  if (role === "bot" && Array.isArray(sources) && sources.length > 0) {
    const srcEl = document.createElement("div");
    srcEl.className = "sources-chip";
    srcEl.textContent =
      "Sources: " +
      sources.map((s) => `${s.sub_topic} (${s.reference})`).join(" · ");
    wrapper.appendChild(srcEl);
  }

  box.appendChild(wrapper);
  box.scrollTop = box.scrollHeight;
  return wrapper;
}

function appendGeneratingLoader() {
  const box = document.getElementById("chat-messages");
  const wrapper = document.createElement("div");
  wrapper.className = "msg bot";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = `
    <div class="generating-wrap" role="status" aria-label="Generating response">
      <div class="sparkle-loader" aria-hidden="true">
        <div class="loader-ring"></div>
        <div class="loader-core"></div>
        <div class="sparkle-orbit">
          <span class="sparkle-dot s1"></span>
          <span class="sparkle-dot s2"></span>
          <span class="sparkle-dot s3"></span>
        </div>
      </div>
      <span class="generating-text">Generating...</span>
    </div>
  `;

  wrapper.appendChild(bubble);
  box.appendChild(wrapper);
  box.scrollTop = box.scrollHeight;
  return wrapper;
}

function setGeneratingState(generating) {
  isGenerating = generating;
  const btn = document.getElementById("send-btn");
  const input = document.getElementById("chat-input");
  if (!btn || !input) return;

  if (generating) {
    btn.textContent = "Stop";
    btn.classList.add("stop-mode");
    btn.type = "button";
    btn.onclick = stopGeneration;
    input.disabled = true;
  } else {
    btn.textContent = "Send";
    btn.classList.remove("stop-mode");
    btn.type = "submit";
    btn.onclick = null;
    input.disabled = false;
  }
}

function stopGeneration() {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
}

function sendQuickPrompt(text) {
  if (isGenerating) return;
  const input = document.getElementById("chat-input");
  input.value = text;
  handleSendMessage(new Event("submit"));
}

async function handleSendMessage(e) {
  e.preventDefault();
  if (isGenerating) return;

  const input = document.getElementById("chat-input");
  const message = input.value.trim();
  if (!message) return;

  appendMessage("user", message);
  input.value = "";

  const loaderNode = appendGeneratingLoader();
  activeAbortController = new AbortController();
  setGeneratingState(true);

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${authToken}`,
      },
      body: JSON.stringify({ message }),
      signal: activeAbortController.signal,
    });

    const data = await res.json();
    loaderNode.remove();

    if (res.status === 401) {
      handleLogout();
      showAuthError("Session expired. Please log in again.");
      return;
    }
    if (!res.ok) throw new Error(data.detail || "Chat error");

    // Render complete response at once (no token streaming, no timestamps/timings)
    appendMessage("bot", data.reply, data.sources);
    if (Array.isArray(data.follow_ups) && data.follow_ups.length > 0) {
      renderQuickPrompts(data.follow_ups);
    }
  } catch (err) {
    loaderNode.remove();
    if (err.name === "AbortError") {
      appendMessage("bot", "Generation stopped. Feel free to send another question.");
    } else {
      appendMessage("bot", `Error: ${err.message}`);
    }
  } finally {
    activeAbortController = null;
    setGeneratingState(false);
    input.focus();
  }
}

async function clearChat() {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  setGeneratingState(false);

  await fetch("/api/chat/clear", {
    method: "POST",
    headers: { Authorization: `Bearer ${authToken}` },
  }).catch(() => {});

  const box = document.getElementById("chat-messages");
  box.innerHTML = "";
  const safeName = currentUser && currentUser.name ? currentUser.name : "there";
  appendMessage(
    "bot",
    `Chat history cleared, **${safeName}**! Ask me any Indian consumer rights question to start fresh.`
  );
  renderQuickPrompts(DEFAULT_QUICK_PROMPTS);
}

/* =========================================================
   INITIALIZE PREFERENCES & RESTORE SESSION
   ========================================================= */
(async function initApp() {
  const savedTheme = localStorage.getItem(STORAGE_KEYS.theme) || "light";
  applyTheme(savedTheme);

  if (!authToken) return;
  try {
    const res = await fetch("/api/auth/me", {
      headers: { Authorization: `Bearer ${authToken}` },
    });
    if (res.ok) {
      const data = await res.json();
      enterApp(data.token || authToken, data.user);
    } else {
      localStorage.removeItem(STORAGE_KEYS.token);
      authToken = null;
    }
  } catch {
    // Ignore transient network errors on initial restore
  }
})();
