const STEPS = [
  {
    id: "intro",
    file: "README.md",
    title: { en: "Overview & Roadmap", ko: "소개 및 전체 로드맵" },
    time: { en: "5 min", ko: "5분" },
    cost: { en: "$0", ko: "$0" }
  },
  {
    id: "00",
    file: "00-antigravity-control.md",
    title: { en: "00. Pre-Flight & Antigravity Guardrails", ko: "00. 출발선 점검과 Antigravity 안전 제어" },
    time: { en: "10 min", ko: "10분" },
    cost: { en: "$0", ko: "$0" }
  },
  {
    id: "01",
    file: "01-env-and-bucket.md",
    title: { en: "01. Env, Quotas & Private Bucket", ko: "01. 환경 점검·쿼터·비공개 버킷 준비" },
    time: { en: "10 min", ko: "10분" },
    cost: { en: "$0", ko: "$0" }
  },
  {
    id: "02",
    file: "02-tpu-allocation.md",
    title: { en: "02. Provisioning TPUs (Queue · Flex · Race)", ko: "02. TPU 할당받기 (대기열 · Flex-start · 동시 요청)" },
    time: { en: "10 min (excl. wait)", ko: "대기 제외 10분" },
    cost: { en: "Bills once ACTIVE", ko: "켜진 뒤 과금" }
  },
  {
    id: "03",
    file: "03-torchtpu-transformers.md",
    title: { en: "03. First Transformers Load on TorchTPU", ko: "03. TorchTPU로 Transformers 모델 첫 로드" },
    time: { en: "15 min", ko: "15분" },
    cost: { en: "v6e-1 ~$0.5–0.7", ko: "v6e-1 ~$0.5~0.7" }
  },
  {
    id: "04",
    file: "04-torchtpu-diffusers.md",
    title: { en: "04. Diffusers Image Gen & 2× Speedup", ko: "04. TorchTPU로 Diffusers 이미지 생성 및 2배 가속" },
    time: { en: "25–35 min", ko: "25~35분" },
    cost: { en: "v6e-1 ~$1.2–1.8", ko: "v6e-1 ~$1.2~1.8" }
  },
  {
    id: "05",
    file: "05-vllm-torchtpu-serving.md",
    title: { en: "05. vLLM-TorchTPU Serving & Compile Cache", ko: "05. vLLM-TorchTPU 대형 모델 서빙과 컴파일 캐시" },
    time: { en: "30–45 min", ko: "30~45분" },
    cost: { en: "v6e-4 ~$5–8", ko: "v6e-4 ~$5~8" }
  },
  {
    id: "06",
    file: "06-spot-batch-and-economics.md",
    title: { en: "06. Spot Batch Inference & Economics", ko: "06. Spot 대량 처리와 TPU 경제성" },
    time: { en: "Workload-based", ko: "작업량 비례" },
    cost: { en: "Spot savings", ko: "Spot 절감" }
  },
  {
    id: "07",
    file: "07-cleanup-and-zero-billing.md",
    title: { en: "07. Safe Teardown & Zero-Billing Audit", ko: "07. 안전 종료와 과금 자원 0건 검증" },
    time: { en: "5 min", ko: "5분" },
    cost: { en: "Back to $0", ko: "과금 $0 복귀" }
  },
  {
    id: "08",
    file: "08-alternative-runtimes-and-troubleshooting.md",
    title: { en: "Appendix. Kaggle TPU & Troubleshooting", ko: "부록. 대안 런타임(Kaggle TPU) 및 실전 트러블슈팅" },
    time: { en: "10 min", ko: "10분" },
    cost: { en: "$0", ko: "$0" }
  }
];

const UI_TEXT = {
  en: {
    docTitle: "TorchTPU Hands-On Codelab — onboarding-with-gcloud-tpu",
    brandTitle: "TorchTPU Hands-On Codelab",
    sidebarLabel: "Codelab Steps",
    resetBtn: "Reset",
    resetTitle: "Reset reading progress",
    loading: "Loading codelab...",
    prev: "← Previous",
    next: "Next →",
    done: "Done 🎉",
    navHint: "Use ← / → keys to navigate",
    copy: "Copy",
    copied: "Copied!",
    copyFail: "Failed",
    themeTitle: "Toggle dark/light mode",
    langBtn: "KO",
    langTitle: "Switch to Korean (한국어)",
    errHeading: "Unable to load document",
    errMsg: (file) => `Could not load document: ${file} (check that you are running a local server)`,
    errGuide: "Start a local web server from the repository root and open in your browser:",
    errUrlPrefix: "Open: "
  },
  ko: {
    docTitle: "TorchTPU 실전 코드랩 — onboarding-with-gcloud-tpu",
    brandTitle: "TorchTPU 실전 코드랩",
    sidebarLabel: "코드랩 단계",
    resetBtn: "초기화",
    resetTitle: "읽은 기록 초기화",
    loading: "코드랩 문서를 불러오는 중입니다...",
    prev: "← 이전 단계",
    next: "다음 단계 →",
    done: "완료 🎉",
    navHint: "키보드 ← / → 이동 가능",
    copy: "복사",
    copied: "복사됨!",
    copyFail: "실패",
    themeTitle: "다크/라이트 모드 전환",
    langBtn: "EN",
    langTitle: "영어로 전환 (English)",
    errHeading: "문서 로드 안내",
    errMsg: (file) => `문서를 불러올 수 없습니다: ${file} (로컬 서버로 실행 중인지 확인하세요)`,
    errGuide: "저장소 루트에서 아래 명령으로 로컬 웹 서버를 띄운 뒤 브라우저에서 열어 주세요:",
    errUrlPrefix: "접속 주소: "
  }
};

const DONE_KEY = "torchtpu_codelab_done_v1";
const THEME_KEY = "torchtpu_codelab_theme_v1";
const LANG_KEY = "torchtpu_codelab_lang_v1";
const GITHUB_REPO_URL = "https://github.com/tiny-flowlab/onboarding-with-gcloud-tpu";

function readStorage(key, fallback) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch (_) {
    return fallback;
  }
}

function writeStorage(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch (_) {}
}

function removeStorage(key) {
  try {
    localStorage.removeItem(key);
  } catch (_) {}
}

function loadDoneSet() {
  try {
    const raw = readStorage(DONE_KEY, "[]");
    const arr = JSON.parse(raw);
    return new Set(Array.isArray(arr) ? arr : []);
  } catch (_) {
    return new Set();
  }
}

function getInitialLang() {
  try {
    const q = new URLSearchParams(location.search).get("lang");
    if (q === "ko" || q === "en") return q;
  } catch (_) {}
  const saved = readStorage(LANG_KEY, "en");
  return saved === "ko" ? "ko" : "en";
}

let currentLang = getInitialLang();
let currentIdx = 0;
let doneSet = loadDoneSet();
let renderSeq = 0;

const stepListEl = document.getElementById("stepList");
const markdownBodyEl = document.getElementById("markdownBody");
const stepCounterEl = document.getElementById("stepCounter");
const progressBarEl = document.getElementById("progressBar");
const metaTimeEl = document.getElementById("metaTime");
const metaCostEl = document.getElementById("metaCost");
const prevBtn = document.getElementById("prevBtn");
const nextBtn = document.getElementById("nextBtn");
const sidebar = document.getElementById("sidebar");
const backdrop = document.getElementById("sidebarBackdrop");
const langToggleBtn = document.getElementById("langToggle");
const themeToggleBtn = document.getElementById("themeToggle");
const brandTitleEl = document.getElementById("brandTitle");
const sidebarLabelEl = document.getElementById("sidebarLabel");
const resetBtn = document.getElementById("resetProgress");
const navHintEl = document.getElementById("navHint");

if (window.marked) {
  marked.setOptions({
    gfm: true,
    breaks: false
  });
}

function initTheme() {
  const saved = readStorage(THEME_KEY, "light");
  document.documentElement.setAttribute("data-theme", saved);
  themeToggleBtn.textContent = saved === "dark" ? "☀️" : "🌙";
}

function applyLanguageUI() {
  const t = UI_TEXT[currentLang];
  document.documentElement.lang = currentLang;
  document.title = t.docTitle;
  brandTitleEl.textContent = t.brandTitle;
  sidebarLabelEl.textContent = t.sidebarLabel;
  resetBtn.textContent = t.resetBtn;
  resetBtn.title = t.resetTitle;
  prevBtn.textContent = t.prev;
  navHintEl.textContent = t.navHint;
  themeToggleBtn.title = t.themeTitle;
  langToggleBtn.textContent = t.langBtn;
  langToggleBtn.title = t.langTitle;
}

function setLang(lang, reload = true) {
  if (lang !== "en" && lang !== "ko") return;
  currentLang = lang;
  writeStorage(LANG_KEY, lang);
  applyLanguageUI();
  if (reload) {
    goToStep(currentIdx, false);
  }
}

themeToggleBtn.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  writeStorage(THEME_KEY, next);
  themeToggleBtn.textContent = next === "dark" ? "☀️" : "🌙";
});

langToggleBtn.addEventListener("click", () => {
  setLang(currentLang === "en" ? "ko" : "en");
});

function closeMobileSidebar() {
  sidebar.classList.remove("open");
  backdrop.classList.remove("open");
}

document.getElementById("menuToggle").addEventListener("click", () => {
  sidebar.classList.toggle("open");
  backdrop.classList.toggle("open");
});

backdrop.addEventListener("click", closeMobileSidebar);

resetBtn.addEventListener("click", () => {
  doneSet.clear();
  removeStorage(DONE_KEY);
  renderSidebar();
});

function renderSidebar() {
  stepListEl.innerHTML = "";
  STEPS.forEach((step, idx) => {
    const btn = document.createElement("button");
    const isActive = idx === currentIdx;
    const isDone = doneSet.has(step.id);
    btn.className = `step-item${isActive ? " active" : ""}${isDone && !isActive ? " done" : ""}`;
    const badge = isDone && !isActive ? "✓" : (idx === 0 ? "★" : step.id);
    btn.innerHTML = `
      <span class="step-num">${badge}</span>
      <span class="step-info">
        <span class="step-title">${step.title[currentLang]}</span>
        <span class="step-sub">⏱ ${step.time[currentLang]} · 💰 ${step.cost[currentLang]}</span>
      </span>
    `;
    btn.addEventListener("click", () => {
      goToStep(idx);
      closeMobileSidebar();
    });
    stepListEl.appendChild(btn);
  });
}

async function fetchMarkdown(file, lang) {
  const prefix = lang === "ko" ? "codelab/ko" : "codelab";
  const candidates = [`../${prefix}/${file}`, `./${prefix}/${file}`];
  for (const url of candidates) {
    try {
      const res = await fetch(url);
      // GitHub 전용 영역(언어 접기 막대·한국어 블록)은 뷰어에서 제외한다
      if (res.ok) return (await res.text()).replace(/<!-- viewer:hide:start -->[\s\S]*?<!-- viewer:hide:end -->\n?/g, "");
    } catch (_) {}
  }
  throw new Error(UI_TEXT[lang].errMsg(file));
}

function slugifyHeading(text) {
  return text
    .trim()
    .toLowerCase()
    .replace(/\s+/g, "-")
    .replace(/[^\p{L}\p{N}_-]/gu, "");
}

function scrollToAnchor(hash) {
  if (!hash) return false;
  const decoded = decodeURIComponent(hash);
  const el = document.getElementById(decoded) || document.getElementById(slugifyHeading(decoded));
  if (el) {
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    return true;
  }
  return false;
}

function enhanceContent() {
  const t = UI_TEXT[currentLang];
  const usedIds = new Map();
  markdownBodyEl.querySelectorAll("h1, h2, h3, h4").forEach((h) => {
    const base = slugifyHeading(h.textContent || "");
    if (!base) return;
    const count = usedIds.get(base) || 0;
    usedIds.set(base, count + 1);
    h.id = count === 0 ? base : `${base}-${count}`;
  });

  markdownBodyEl.querySelectorAll("pre").forEach((pre) => {
    const code = pre.querySelector("code");
    if (code && window.hljs) {
      hljs.highlightElement(code);
    }
    const wrap = document.createElement("div");
    wrap.className = "code-wrap";
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(pre);

    const copyBtn = document.createElement("button");
    copyBtn.className = "copy-btn";
    copyBtn.textContent = t.copy;
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.innerText);
        copyBtn.textContent = t.copied;
        setTimeout(() => (copyBtn.textContent = UI_TEXT[currentLang].copy), 1400);
      } catch (_) {
        copyBtn.textContent = UI_TEXT[currentLang].copyFail;
      }
    });
    wrap.appendChild(copyBtn);
  });

  const isGhPages = location.hostname.endsWith("github.io");
  markdownBodyEl.querySelectorAll("a[href]").forEach((a) => {
    const href = a.getAttribute("href") || "";
    const hashPos = href.indexOf("#");
    const cleanHref = hashPos === -1 ? href : href.slice(0, hashPos);
    const hash = hashPos === -1 ? "" : href.slice(hashPos + 1);

    if (cleanHref === "" && hash) {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        scrollToAnchor(hash);
      });
      return;
    }

    const koSwitchIdx = cleanHref.startsWith("ko/")
      ? STEPS.findIndex((s) => cleanHref === `ko/${s.file}`)
      : -1;
    if (koSwitchIdx !== -1) {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        setLang("ko", false);
        goToStep(koSwitchIdx, true, hash);
      });
      return;
    }

    const enSwitchIdx = currentLang === "ko" && cleanHref.startsWith("../") && !cleanHref.startsWith("../../")
      ? STEPS.findIndex((s) => cleanHref === `../${s.file}`)
      : -1;
    if (enSwitchIdx !== -1) {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        setLang("en", false);
        goToStep(enSwitchIdx, true, hash);
      });
      return;
    }

    const isRelativeCodelab = !cleanHref.startsWith("../") || cleanHref.startsWith("../codelab/");
    const targetIdx = isRelativeCodelab
      ? STEPS.findIndex((s) => cleanHref === s.file || cleanHref === `./${s.file}` || cleanHref === `../codelab/${s.file}`)
      : -1;

    if (targetIdx !== -1) {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        goToStep(targetIdx, true, hash);
      });
    } else if (/^https?:\/\//.test(href)) {
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener noreferrer");
    } else if (href.startsWith("../")) {
      const repoPath = href.startsWith("../../") ? href.slice(6) : href.slice(3);
      if (isGhPages) {
        const mode = repoPath.endsWith("/") ? "tree" : "blob";
        a.setAttribute("href", `${GITHUB_REPO_URL}/${mode}/main/${repoPath}`);
      } else if (href.startsWith("../../")) {
        a.setAttribute("href", `../${repoPath}`);
      }
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener noreferrer");
    }
  });
}

async function goToStep(idx, pushHistory = true, anchorHash = "") {
  if (idx < 0 || idx >= STEPS.length) return;
  const seq = ++renderSeq;
  currentIdx = idx;
  const step = STEPS[idx];
  const t = UI_TEXT[currentLang];
  doneSet.add(step.id);
  writeStorage(DONE_KEY, JSON.stringify([...doneSet]));

  if (pushHistory && location.hash !== `#${step.id}`) {
    history.pushState({ idx }, "", `#${step.id}`);
  }

  stepCounterEl.textContent = `${idx + 1} / ${STEPS.length}`;
  progressBarEl.style.width = `${((idx + 1) / STEPS.length) * 100}%`;
  metaTimeEl.textContent = `⏱ ${step.time[currentLang]}`;
  metaCostEl.textContent = `💰 ${step.cost[currentLang]}`;
  prevBtn.disabled = idx === 0;
  nextBtn.disabled = idx === STEPS.length - 1;
  prevBtn.textContent = t.prev;
  nextBtn.textContent = idx === STEPS.length - 1 ? t.done : t.next;

  renderSidebar();
  markdownBodyEl.innerHTML = `<p class="loading">${t.loading}</p>`;

  try {
    const md = await fetchMarkdown(step.file, currentLang);
    if (seq !== renderSeq) return;
    if (window.marked) {
      markdownBodyEl.innerHTML = marked.parse(md);
    } else {
      const pre = document.createElement("pre");
      pre.textContent = md;
      markdownBodyEl.innerHTML = "";
      markdownBodyEl.appendChild(pre);
    }
    enhanceContent();
    if (anchorHash && scrollToAnchor(anchorHash)) {
      return;
    }
  } catch (err) {
    if (seq !== renderSeq) return;
    markdownBodyEl.innerHTML = "";
    const h1 = document.createElement("h1");
    h1.textContent = t.errHeading;
    const bq = document.createElement("blockquote");
    const pErr = document.createElement("p");
    pErr.textContent = err && err.message ? err.message : "Unknown error";
    bq.appendChild(pErr);
    const pGuide = document.createElement("p");
    pGuide.textContent = t.errGuide;
    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = "python3 -m http.server 8080";
    pre.appendChild(code);
    const pUrl = document.createElement("p");
    pUrl.innerHTML = `${t.errUrlPrefix}<code>http://localhost:8080/site/</code>`;
    markdownBodyEl.append(h1, bq, pGuide, pre, pUrl);
  }
  if (seq !== renderSeq) return;
  window.scrollTo({ top: 0, behavior: "smooth" });
}

prevBtn.addEventListener("click", () => goToStep(currentIdx - 1));
nextBtn.addEventListener("click", () => goToStep(currentIdx + 1));

window.addEventListener("keydown", (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.key === "ArrowLeft" && currentIdx > 0) goToStep(currentIdx - 1);
  if (e.key === "ArrowRight" && currentIdx < STEPS.length - 1) goToStep(currentIdx + 1);
});

window.addEventListener("popstate", () => {
  const id = location.hash.replace(/^#/, "");
  const idx = STEPS.findIndex((s) => s.id === id);
  const target = idx !== -1 ? idx : 0;
  if (target !== currentIdx) goToStep(target, false);
});

initTheme();
applyLanguageUI();
const initialId = location.hash.replace(/^#/, "");
const initialIdx = STEPS.findIndex((s) => s.id === initialId);
const startIdx = initialIdx !== -1 ? initialIdx : 0;
history.replaceState({ idx: startIdx }, "", `#${STEPS[startIdx].id}`);
goToStep(startIdx, false);
