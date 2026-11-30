const STEPS = [
  { id: "intro", file: "README.md", title: "소개 및 전체 로드맵", time: "5분", cost: "$0" },
  { id: "00", file: "00-antigravity-control.md", title: "00. 출발선 점검과 Antigravity 안전 제어", time: "10분", cost: "$0" },
  { id: "01", file: "01-env-and-bucket.md", title: "01. 환경 점검·쿼터·비공개 버킷 준비", time: "10분", cost: "$0" },
  { id: "02", file: "02-tpu-allocation.md", title: "02. TPU 할당받기 (대기열 · Flex-start · 동시 요청)", time: "대기 제외 10분", cost: "켜진 뒤 과금" },
  { id: "03", file: "03-torchtpu-transformers.md", title: "03. TorchTPU로 Transformers 모델 첫 로드", time: "15분", cost: "v6e-1 ~$0.5~0.7" },
  { id: "04", file: "04-torchtpu-diffusers.md", title: "04. TorchTPU로 Diffusers 이미지 생성 및 2배 가속", time: "25~35분", cost: "v6e-1 ~$1.2~1.8" },
  { id: "05", file: "05-vllm-torchtpu-serving.md", title: "05. vLLM-TorchTPU 대형 모델 서빙과 컴파일 캐시", time: "30~45분", cost: "v6e-4 ~$5~8" },
  { id: "06", file: "06-spot-batch-and-economics.md", title: "06. Spot 대량 처리와 TPU 경제성", time: "작업량 비례", cost: "Spot 절감" },
  { id: "07", file: "07-cleanup-and-zero-billing.md", title: "07. 안전 종료와 과금 자원 0건 검증", time: "5분", cost: "과금 $0 복귀" },
  { id: "08", file: "08-alternative-runtimes-and-troubleshooting.md", title: "부록. 대안 런타임(Kaggle TPU) 및 실전 트러블슈팅", time: "10분", cost: "$0" }
];

const DONE_KEY = "torchtpu_codelab_done_v1";
const THEME_KEY = "torchtpu_codelab_theme_v1";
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

let currentIdx = 0;
let doneSet = loadDoneSet();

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

if (window.marked) {
  marked.setOptions({
    gfm: true,
    breaks: false
  });
}

function initTheme() {
  const saved = readStorage(THEME_KEY, "light");
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("themeToggle").textContent = saved === "dark" ? "☀️" : "🌙";
}

document.getElementById("themeToggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  writeStorage(THEME_KEY, next);
  document.getElementById("themeToggle").textContent = next === "dark" ? "☀️" : "🌙";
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

document.getElementById("resetProgress").addEventListener("click", () => {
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
        <span class="step-title">${step.title}</span>
        <span class="step-sub">⏱ ${step.time} · 💰 ${step.cost}</span>
      </span>
    `;
    btn.addEventListener("click", () => {
      goToStep(idx);
      closeMobileSidebar();
    });
    stepListEl.appendChild(btn);
  });
}

async function fetchMarkdown(file) {
  const candidates = [`../codelab/${file}`, `./codelab/${file}`];
  for (const url of candidates) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.text();
    } catch (_) {}
  }
  throw new Error(`문서를 불러올 수 없습니다: ${file} (로컬 서버로 실행 중인지 확인하세요)`);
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
    copyBtn.textContent = "복사";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.innerText);
        copyBtn.textContent = "복사됨!";
        setTimeout(() => (copyBtn.textContent = "복사"), 1400);
      } catch (_) {
        copyBtn.textContent = "실패";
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
      if (isGhPages) {
        const repoPath = href.slice(3);
        const mode = repoPath.endsWith("/") ? "tree" : "blob";
        a.setAttribute("href", `${GITHUB_REPO_URL}/${mode}/main/${repoPath}`);
      }
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener noreferrer");
    }
  });
}

let renderSeq = 0;

async function goToStep(idx, pushHistory = true, anchorHash = "") {
  if (idx < 0 || idx >= STEPS.length) return;
  const seq = ++renderSeq;
  currentIdx = idx;
  const step = STEPS[idx];
  doneSet.add(step.id);
  writeStorage(DONE_KEY, JSON.stringify([...doneSet]));

  if (pushHistory && location.hash !== `#${step.id}`) {
    history.pushState({ idx }, "", `#${step.id}`);
  }

  stepCounterEl.textContent = `${idx + 1} / ${STEPS.length}`;
  progressBarEl.style.width = `${((idx + 1) / STEPS.length) * 100}%`;
  metaTimeEl.textContent = `⏱ ${step.time}`;
  metaCostEl.textContent = `💰 ${step.cost}`;
  prevBtn.disabled = idx === 0;
  nextBtn.disabled = idx === STEPS.length - 1;
  nextBtn.textContent = idx === STEPS.length - 1 ? "완료 🎉" : "다음 단계 →";

  renderSidebar();
  markdownBodyEl.innerHTML = '<p class="loading">코드랩 문서를 불러오는 중입니다...</p>';

  try {
    const md = await fetchMarkdown(step.file);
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
    h1.textContent = "문서 로드 안내";
    const bq = document.createElement("blockquote");
    const pErr = document.createElement("p");
    pErr.textContent = err && err.message ? err.message : "알 수 없는 오류";
    bq.appendChild(pErr);
    const pGuide = document.createElement("p");
    pGuide.textContent = "저장소 루트에서 아래 명령으로 로컬 웹 서버를 띄운 뒤 브라우저에서 열어 주세요:";
    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = "python3 -m http.server 8080";
    pre.appendChild(code);
    const pUrl = document.createElement("p");
    pUrl.innerHTML = "접속 주소: <code>http://localhost:8080/site/</code>";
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
const initialId = location.hash.replace(/^#/, "");
const initialIdx = STEPS.findIndex((s) => s.id === initialId);
const startIdx = initialIdx !== -1 ? initialIdx : 0;
history.replaceState({ idx: startIdx }, "", `#${STEPS[startIdx].id}`);
goToStep(startIdx, false);
