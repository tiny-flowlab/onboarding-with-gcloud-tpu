const STEPS = [
  { id: "intro", file: "README.md", title: "소개 및 전체 로드맵", time: "5분", cost: "$0" },
  { id: "00", file: "00-antigravity-control.md", title: "00. 출발선 점검과 Antigravity 안전 제어", time: "10분", cost: "$0" },
  { id: "01", file: "01-env-and-bucket.md", title: "01. 환경 점검·쿼터·비공개 버킷 준비", time: "10분", cost: "$0" },
  { id: "02", file: "02-tpu-allocation.md", title: "02. TPU 할당받기 (대기열·Flex-start·경쟁)", time: "10분+", cost: "켜진 뒤 과금" },
  { id: "03", file: "03-torchtpu-transformers.md", title: "03. TorchTPU로 Transformers 첫 로드", time: "15분", cost: "v6e-1 ~$0.5" },
  { id: "04", file: "04-torchtpu-diffusers.md", title: "04. Diffusers 이미지 생성 및 2배 가속", time: "30분", cost: "v6e-1 ~$1.3" },
  { id: "05", file: "05-vllm-torchtpu-serving.md", title: "05. vLLM-TorchTPU 대형 모델 서빙·캐시", time: "35분", cost: "v6e-4 ~$5~8" },
  { id: "06", file: "06-spot-batch-and-economics.md", title: "06. 대량 배치 처리와 TPU 경제성", time: "작업량 비례", cost: "할인/가변" },
  { id: "07", file: "07-cleanup-and-zero-billing.md", title: "07. 안전 종료와 과금 자원 0건 검증", time: "5분", cost: "과금 $0 복귀" },
  { id: "08", file: "08-alternative-runtimes-and-troubleshooting.md", title: "부록. 대안 런타임(Kaggle) & 트러블슈팅", time: "10분", cost: "$0" }
];

const DONE_KEY = "onboard_tpu_codelab_done_v1";
const THEME_KEY = "onboard_tpu_codelab_theme_v1";

let currentIdx = 0;
let doneSet = new Set(JSON.parse(localStorage.getItem(DONE_KEY) || "[]"));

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

marked.setOptions({
  gfm: true,
  breaks: false
});

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY) || "light";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("themeToggle").textContent = saved === "dark" ? "☀️" : "🌙";
}

document.getElementById("themeToggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem(THEME_KEY, next);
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
  localStorage.removeItem(DONE_KEY);
  renderSidebar();
});

function renderSidebar() {
  stepListEl.innerHTML = "";
  STEPS.forEach((step, idx) => {
    const btn = document.createElement("button");
    const isActive = idx === currentIdx;
    const isDone = doneSet.has(step.id);
    btn.className = `step-item${isActive ? " active" : ""}${isDone && !isActive ? " done" : ""}`;
    btn.innerHTML = `
      <span class="step-num">${isDone && !isActive ? "✓" : idx + 1}</span>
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

function enhanceContent() {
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

  markdownBodyEl.querySelectorAll("a[href]").forEach((a) => {
    const href = a.getAttribute("href");
    const targetIdx = STEPS.findIndex((s) => href === s.file || href.endsWith(`/${s.file}`));
    if (targetIdx !== -1) {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        goToStep(targetIdx);
      });
    } else if (/^https?:\/\//.test(href)) {
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener noreferrer");
    } else if (href.startsWith("../")) {
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener noreferrer");
    }
  });
}

async function goToStep(idx, pushHash = true) {
  if (idx < 0 || idx >= STEPS.length) return;
  currentIdx = idx;
  const step = STEPS[idx];
  doneSet.add(step.id);
  localStorage.setItem(DONE_KEY, JSON.stringify([...doneSet]));

  if (pushHash) {
    history.replaceState(null, "", `#${step.id}`);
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
    markdownBodyEl.innerHTML = marked.parse(md);
    enhanceContent();
  } catch (err) {
    markdownBodyEl.innerHTML = `
      <h1>문서 로드 안내</h1>
      <blockquote><p>${err.message}</p></blockquote>
      <p>저장소 루트에서 아래 명령으로 로컬 웹 서버를 띄운 뒤 브라우저에서 열어 주세요:</p>
      <pre><code>python3 -m http.server 8080</code></pre>
      <p>접속 주소: <code>http://localhost:8080/site/</code></p>
    `;
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

prevBtn.addEventListener("click", () => goToStep(currentIdx - 1));
nextBtn.addEventListener("click", () => goToStep(currentIdx + 1));

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.key === "ArrowLeft" && currentIdx > 0) goToStep(currentIdx - 1);
  if (e.key === "ArrowRight" && currentIdx < STEPS.length - 1) goToStep(currentIdx + 1);
});

window.addEventListener("hashchange", () => {
  const id = location.hash.replace(/^#/, "");
  const idx = STEPS.findIndex((s) => s.id === id);
  if (idx !== -1 && idx !== currentIdx) goToStep(idx, false);
});

initTheme();
const initialId = location.hash.replace(/^#/, "");
const initialIdx = STEPS.findIndex((s) => s.id === initialId);
goToStep(initialIdx !== -1 ? initialIdx : 0, false);
