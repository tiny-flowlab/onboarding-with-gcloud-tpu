"""Qwen-Image 2.1(diffusers 0.42.1)을 TorchTPU(torch_tpu, device "tpu")에서 돌린다. JAX/torchax 경로는 bench/qwen-image-torchax.py.

모드(--mode)
  offload : 공식 가이드 방식. 파이프라인 전체를 읽고 enable_model_cpu_offload()로 구성요소를 번갈아 올린다.
            칩(32GB)에 전부 안 들어가므로 이미지마다 가중치를 옮겨 느리다. 가장 쉬운 기준선.
  staged  : 처리량 경로. 단계마다 새 프로세스로 돌고, 각 단계는 자기 구성요소만 칩에 올린다.
            encode : 문장 인코더(Qwen3-VL 17.5GB)로 모든 프롬프트를 임베딩 → <출력>/embeds.pt
            latent : 이미지 모델(14.2GB)로 잠재값 생성. 라운드를 반복하며 시간 예산 안에서 돈다.
                     1라운드 잠재값만 <이름>_r1.latent.pt로 저장하고 나머지 라운드는 시간만 잰다.
            decode : VAE(기본 float32)만 칩에 올려 PNG와 미리보기(JPEG 512px)를 만든다.

사용(TPU VM, ~/venv):
  python qwen-image-torchtpu.py <모델 폴더> <프롬프트 파일> <출력 폴더> --mode offload [--limit 3]
  python qwen-image-torchtpu.py <모델 폴더> <프롬프트 파일> <출력 폴더> --mode staged --phase encode
  python qwen-image-torchtpu.py <모델 폴더> <프롬프트 파일> <출력 폴더> --mode staged --phase latent --budget-sec 900 --rounds 3
  python qwen-image-torchtpu.py <모델 폴더> <프롬프트 파일> <출력 폴더> --mode staged --phase decode
  로컬 연기 시험: --device cpu --tiny <설정만 있는 폴더>(무작위 축소 모델, 가중치 없이 설정·프로세서만 필요)
프롬프트 파일: image-prompts.txt 형식(줄 = 종류<TAB>p1 || p2 || ...).
결과: <출력>/<종류>_<번호>.png, preview/*.jpg, timing.jsonl. 끝 줄: __QWEN_TORCHTPU_DONE__ <모드>[/<단계>]
"""
import argparse, glob, importlib.metadata as md, json, os, time

import torch

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("prompts"); p.add_argument("out")
p.add_argument("--mode", choices=["offload", "staged"], required=True)
p.add_argument("--phase", choices=["encode", "latent", "decode"], help="staged 모드에서 필요(encode|latent|decode)")
p.add_argument("--device", default="tpu", help="tpu(기본) 또는 cpu(로컬 연기 시험)")
p.add_argument("--steps", type=int, default=40); p.add_argument("--res", type=int, default=1024)
p.add_argument("--width", type=int, default=0, help="가로(0이면 --res). 16의 배수")
p.add_argument("--height", type=int, default=0, help="세로(0이면 --res). 16의 배수")
p.add_argument("--seeds", type=int, default=1, help="프롬프트마다 seed를 --seed0부터 이 개수만큼 바꿔 생성(이름 <이름>_s<seed>)")
p.add_argument("--seed0", type=int, default=0, help="첫 seed(기본 0)")
p.add_argument("--limit", type=int, default=0, help="처리할 프롬프트 수(0이면 전부)")
p.add_argument("--rounds", type=int, default=3, help="latent: 같은 프롬프트 목록을 반복할 최대 라운드 수")
p.add_argument("--budget-sec", type=float, default=900, help="latent: 생성 시작 후 이 시간이 지나면 다음 그림부터 멈춘다")
p.add_argument("--compile", action="store_true", help="transformer를 torch.compile(backend='tpu')로 감싼다(기본 끔)")
p.add_argument("--vae-dtype", default="float32", choices=["float32", "bfloat16"], help="VAE 자료형(기본 float32)")
p.add_argument("--tiny", action="store_true", help="로컬 연기 시험: 설정을 줄인 무작위 모델을 만든다(model 폴더는 설정만 있으면 됨)")
a = p.parse_args()
W = a.width or a.res; H = a.height or a.res
SEEDS = list(range(a.seed0, a.seed0 + max(a.seeds, 1)))
if a.mode == "staged" and not a.phase:
    p.error("--mode staged에는 --phase encode|latent|decode가 필요하다")

os.makedirs(a.out, exist_ok=True)
device = torch.device(a.device)
VAE_DT = torch.float32 if a.vae_dtype == "float32" else torch.bfloat16
log = open(os.path.join(a.out, "timing.jsonl"), "a")
CTX = {"mode": a.mode, "phase": a.phase, "device": a.device, "tiny": a.tiny,
       "defer_and_fuse": os.environ.get("TORCH_TPU_DEFER_AND_FUSE")}


def note(**kw):
    """jsonl과 화면에 한 줄씩 남긴다(torchax 스크립트와 같은 방식). 모드·단계·장치 정보를 모든 줄에 붙인다."""
    kw = {**CTX, **kw, "t": round(time.time(), 2)}
    line = json.dumps(kw, ensure_ascii=False)
    print(line, flush=True); log.write(line + "\n"); log.flush()


def versions():
    v = {"torch": torch.__version__}
    for pkg in ("torch_tpu", "diffusers", "transformers", "accelerate"):
        try:
            v[pkg] = md.version(pkg)
        except Exception:
            v[pkg] = None
    return v


def sync():
    """칩 작업이 끝날 때까지 기다린다(시간 측정용). 장치 동기화 함수를 찾지 못하면 아무것도 하지 않는다."""
    for f in (lambda: torch.accelerator.synchronize(), lambda: torch.tpu.synchronize()):
        try:
            f(); return
        except Exception:
            pass


# 최고 메모리 조회 API. 어느 것이 되는지 기록하려고 전부 시도하고 실패는 오류 이름으로 남긴다(TPU에서 확인할 항목).
MEM_APIS = {
    "torch.tpu.max_memory_allocated": lambda: torch.tpu.max_memory_allocated(),
    "torch.accelerator.max_memory_allocated": lambda: torch.accelerator.max_memory_allocated(),
    "torch.tpu.memory_allocated": lambda: torch.tpu.memory_allocated(),
}


def peak_mem(tag):
    res = {}
    for name, f in MEM_APIS.items():
        try:
            res[name] = round(f() / 1e9, 2)
        except Exception as e:
            res[name] = "err:" + type(e).__name__
    note(event="memory", tag=tag, gb=res)


class StepTimer:
    """transformer 한 번 호출(디노이징 한 단계)의 칩 시간을 잰다. 호출 전후로 동기화하므로 단계당 약간 느려진다."""

    def __init__(self, module):
        self.sec, self.calls, self._t = 0.0, 0, 0.0
        if a.compile:
            # module.compile()은 forward 훅까지 함께 추적한다. 훅 안의 time.time()·동기화가 fullgraph 컴파일을 막아
            # `Unsupported: Call to a time function`으로 실패했다(2026-11-06). 컴파일 모드에서는 단계 시간을 재지 않는다.
            return
        module.register_forward_pre_hook(self._pre, with_kwargs=True)
        module.register_forward_hook(self._post, with_kwargs=True)

    def _pre(self, m, args, kwargs):
        sync(); self._t = time.time()

    def _post(self, m, args, kwargs, out):
        sync(); self.sec += time.time() - self._t; self.calls += 1

    def reset(self):
        self.sec, self.calls = 0.0, 0


# ---- 구성요소 읽기 ----
TINY = {}


def tiny_parts(repo):
    """로컬 시험용: 설정 파일(실제 값)에서 구조는 같고 크기만 줄인 무작위 구성요소를 만든다(qwen-image-torchax.py와 같은 방식)."""
    from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel
    from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration
    torch.manual_seed(0)
    te = json.load(open(f"{repo}/text_encoder/config.json"))
    te["text_config"].update(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=64)
    te["text_config"]["rope_scaling"]["mrope_section"] = [12, 10, 10]
    te["vision_config"].update(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=256,
                               deepstack_visual_indexes=[0, 1])
    cfg = lambda f: {k: v for k, v in json.load(open(f)).items() if not k.startswith("_")}
    tr = cfg(f"{repo}/transformer/config.json"); tr.update(num_layers=2, num_attention_heads=2, context_in_dim=256)
    va = cfg(f"{repo}/vae/config.json"); va.update(base_dim=16, decoder_base_dim=24)
    return dict(
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(repo, subfolder="scheduler"),
        vae=AutoencoderKLQwenImage21(**va).eval(),
        text_encoder=Qwen3VLForConditionalGeneration(Qwen3VLConfig(**te)).to(torch.bfloat16).eval(),
        processor=AutoProcessor.from_pretrained(f"{repo}/processor"),
        transformer=QwenImage21Transformer2DModel(**tr).to(torch.bfloat16).eval())


def part(name):
    """구성요소 하나만 CPU에 읽는다. 실제 모델은 from_pretrained, 시험 모드는 tiny_parts 결과에서 꺼낸다.
    text_encoder·transformer는 bfloat16, VAE는 --vae-dtype(기본 float32)."""
    if a.tiny:
        if not TINY:
            TINY.update(tiny_parts(a.model))
        obj = TINY[name]
    else:
        from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        if name == "text_encoder":
            obj = Qwen3VLForConditionalGeneration.from_pretrained(a.model, subfolder="text_encoder", dtype=torch.bfloat16)
        elif name == "processor":
            obj = AutoProcessor.from_pretrained(a.model, subfolder="processor")
        elif name == "transformer":
            obj = QwenImage21Transformer2DModel.from_pretrained(a.model, subfolder="transformer", dtype=torch.bfloat16)
        elif name == "scheduler":
            obj = FlowMatchEulerDiscreteScheduler.from_pretrained(a.model, subfolder="scheduler")
        elif name == "vae":
            obj = AutoencoderKLQwenImage21.from_pretrained(a.model, subfolder="vae")
        else:
            raise KeyError(name)
    if name == "vae":
        obj = obj.to(VAE_DT)
    return obj


def make_pipe(**parts):
    """빠진 구성요소는 None으로 둔다. 단, 생성자가 프로세서(토크나이저 설정 파일)로 시스템 토큰을 만들므로 프로세서는 항상 읽는다.
    text_encoder·vae가 None이어도 생성자는 통과한다(로컬 시험으로 확인)."""
    from diffusers import QwenImage21Pipeline
    full = dict(scheduler=None, vae=None, text_encoder=None, processor=None, transformer=None)
    full.update(parts)
    if full["processor"] is None:
        full["processor"] = part("processor")
    return QwenImage21Pipeline(**full)


def jobs_from_file():
    jobs = []
    for line in open(a.prompts, encoding="utf-8"):
        if "\t" not in line:
            continue
        kind, text = line.rstrip("\n").split("\t", 1)
        jobs += [(f"{kind}_{i}", t.strip()) for i, t in enumerate(text.split("||")) if t.strip()]
    return jobs[: a.limit] if a.limit else jobs


def maybe_compile(pipe, label):
    """torch.compile(backend='tpu'). 오프로드 모드는 훅이 있어 반복 블록만 컴파일한다(공식 문서)."""
    if not a.compile:
        return
    # 로컬 시험: COMPILE_BACKEND=eager 를 주면 CPU에서도 같은 fullgraph 추적을 해 본다(그래프 끊김을 TPU 전에 찾는다).
    backend = os.environ.get("COMPILE_BACKEND") or ("tpu" if a.device == "tpu" else "")
    if not backend:
        note(event="compile_skipped", label=label, reason="device가 tpu가 아님")
        return
    t0 = time.time()
    # 두 모드 모두 반복 블록만 컴파일한다. Qwen-Image 2.1 transformer는 forward 안의 위치 임베딩(pos_embed)이
    # 마스크에 tolist()를 불러 모델 전체 fullgraph 컴파일이 `Tensor.tolist() with non-integer tensor`로 막힌다(2026-11-06 CPU 확인).
    pipe.transformer.compile_repeated_blocks(backend=backend, fullgraph=True, dynamic=False)
    note(event="compile_set", label=label, sec=round(time.time() - t0, 2))


def save_image(img, name):
    img.save(os.path.join(a.out, f"{name}.png"))
    os.makedirs(os.path.join(a.out, "preview"), exist_ok=True)
    prev = img.convert("RGB"); prev.thumbnail((512, 512))
    prev.save(os.path.join(a.out, "preview", f"{name}.jpg"), quality=85)


# ---- 모드: 공식 가이드(offload) ----
def run_offload():
    from diffusers import QwenImage21Pipeline
    jobs = jobs_from_file()
    note(event="start", versions=versions(), steps=a.steps, width=W, height=H, seeds=SEEDS, jobs=len(jobs))
    peak_mem("start")
    t0 = time.time()
    if a.tiny:
        pipe = make_pipe(**{k: part(k) for k in ("scheduler", "vae", "text_encoder", "processor", "transformer")})
    else:
        pipe = QwenImage21Pipeline.from_pretrained(a.model, dtype=torch.bfloat16)
        pipe.vae.to(VAE_DT)
    note(event="load", sec=round(time.time() - t0, 1))

    if a.device == "cpu":
        # CPU에서는 오프로드 훅을 시험할 이유가 없다(장치 감지는 TPU에서만 의미가 있다). 그대로 CPU에 둔다.
        note(event="offload_skipped", reason="device=cpu, 파이프라인을 CPU에 둔다")
        pipe.to("cpu")
    else:
        t0 = time.time()
        pipe.enable_model_cpu_offload()
        note(event="offload_enabled", sec=round(time.time() - t0, 2),
             execution_device=str(pipe._execution_device))   # 공식 문서대로 "tpu"를 자동 감지하는지 확인
    maybe_compile(pipe, "transformer")
    timer = StepTimer(pipe.transformer)

    for base, prompt, seed in [(n, p_, s) for n, p_ in jobs for s in SEEDS]:
        name = base if len(SEEDS) == 1 else f"{base}_s{seed}"
        g = torch.Generator("cpu").manual_seed(seed)
        timer.reset()
        sync(); t0 = time.time()
        img = pipe(prompt=prompt, height=H, width=W, num_inference_steps=a.steps, generator=g).images[0]
        sync(); total = time.time() - t0
        save_image(img, name)
        note(event="image", name=name, total_sec=round(total, 2), transformer_sec=round(timer.sec, 2),
             steps_timed=timer.calls, prompt=prompt[:80])
    peak_mem("end")
    note(event="done")
    print("__QWEN_TORCHTPU_DONE__ offload", flush=True)


# ---- 모드: 단계별(staged) ----
def run_encode():
    jobs = jobs_from_file()
    note(event="start", versions=versions(), jobs=len(jobs))
    te = part("text_encoder").to(device)
    pipe = make_pipe(text_encoder=te, processor=part("processor"))
    embeds = {}
    for name, prompt in jobs:
        sync(); t0 = time.time()
        pe, pm, _ = pipe.encode_prompt(prompt=prompt, device=device)
        sync(); sec = time.time() - t0
        # 패딩이 없으면 마스크가 None으로 온다(diffusers 0.42.1은 전부 1인 마스크를 None으로 바꾼다). None도 그대로 저장한다.
        embeds[name] = {"pe": pe.detach().cpu(), "pm": None if pm is None else pm.detach().cpu(),
                        "prompt": prompt, "tokens": int(pe.shape[1])}
        note(event="encode", name=name, sec=round(sec, 2), tokens=int(pe.shape[1]), prompt=prompt[:80])
    torch.save(embeds, os.path.join(a.out, "embeds.pt"))
    peak_mem("encode_end")
    note(event="done")
    print("__QWEN_TORCHTPU_DONE__ staged/encode", flush=True)


def run_latent():
    emb = torch.load(os.path.join(a.out, "embeds.pt"))
    # (출력 이름, 임베딩 이름, seed). seed가 하나면 이름은 그대로(이전 실행과 같은 파일 이름).
    names = [(n if len(SEEDS) == 1 else f"{n}_s{s}", n, s) for n in emb for s in SEEDS]
    note(event="start", versions=versions(), steps=a.steps, width=W, height=H, seeds=SEEDS, jobs=len(names), rounds=a.rounds,
         budget_sec=a.budget_sec)
    tr = part("transformer").to(device)
    pipe = make_pipe(transformer=tr, scheduler=part("scheduler"))
    maybe_compile(pipe, "transformer")
    timer = StepTimer(tr)
    peak_mem("loaded")

    gen_start = time.time()                  # 예산은 모델을 올린 뒤부터 잰다
    budget_end = gen_start + a.budget_sec
    rounds = []
    for r in range(1, a.rounds + 1):
        done = []
        for name, ename, seed in names:
            if time.time() >= budget_end and (r > 1 or done):
                break
            e = emb[ename]
            pe = e["pe"].to(device)
            pm = None if e["pm"] is None else e["pm"].to(device)
            g = torch.Generator("cpu").manual_seed(seed)
            timer.reset()
            sync(); t0 = time.time()
            out = pipe(prompt_embeds=pe, prompt_embeds_mask=pm, height=H, width=W,
                       num_inference_steps=a.steps, generator=g, output_resolution=a.res,
                       use_kv_cache=False, output_type="latent").images[0]
            sync(); total = time.time() - t0
            if r == 1:   # 1라운드 잠재값만 저장한다(디코드 단계 입력)
                torch.save(out.unsqueeze(0).cpu(), os.path.join(a.out, f"{name}_r1.latent.pt"))
            done.append(total)
            note(event="latent", round=r, name=name, seed=seed, total_sec=round(total, 2),
                 transformer_sec=round(timer.sec, 2), steps_timed=timer.calls, tokens=e["tokens"],
                 prompt=e["prompt"][:80])
        if not done:
            break
        mean = sum(done) / len(done)
        rounds.append({"round": r, "images": len(done), "mean_sec": round(mean, 4)})
        note(event="round", round=r, images=len(done), mean_sec=round(mean, 2),
             includes_compile=(r == 1))
        if time.time() >= budget_end:
            break

    # 컴파일이 끝난 뒤(2라운드 이상)의 속도를 대표값으로 쓴다. 2라운드가 없으면 1라운드 값을 쓰고 표시한다.
    steady = [x for x in rounds if x["round"] > 1]
    ref = steady[-1] if steady else (rounds[-1] if rounds else None)
    if ref:
        note(event="summary", steady=bool(steady), sec_per_image=ref["mean_sec"],
             images_per_hour=round(3600 / max(ref["mean_sec"], 1e-6), 1), rounds=rounds)
    peak_mem("latent_end")
    note(event="done")
    print("__QWEN_TORCHTPU_DONE__ staged/latent", flush=True)


def run_decode():
    from diffusers import QwenImage21Pipeline  # noqa: F401 (pipe._unpack_latents와 image_processor를 쓴다)
    files = sorted(glob.glob(os.path.join(a.out, "*_r1.latent.pt")))
    note(event="start", versions=versions(), latents=len(files), width=W, height=H, vae_dtype=a.vae_dtype)
    vae = part("vae").to(device)
    pipe = make_pipe(vae=vae)
    cfg = vae.config
    mean = torch.tensor(cfg.latents_mean).view(1, cfg.z_dim, 1, 1, 1).to(device, VAE_DT)
    std = torch.tensor(cfg.latents_std).view(1, cfg.z_dim, 1, 1, 1).to(device, VAE_DT)
    peak_mem("vae_loaded")
    for f in files:
        name = os.path.basename(f)[: -len("_r1.latent.pt")]
        sync(); t0 = time.time()
        lat = torch.load(f).to(device)
        z = pipe._unpack_latents(lat, H, W, pipe.vae_scale_factor).to(VAE_DT)
        img = vae.decode(z * std + mean, return_dict=False)[0][:, :, 0]
        sync(); sec = time.time() - t0
        pil = pipe.image_processor.postprocess(img.float().cpu(), output_type="pil")[0]
        save_image(pil, name)
        note(event="decode", name=name, vae_sec=round(sec, 2))
    peak_mem("decode_end")
    note(event="done")
    print("__QWEN_TORCHTPU_DONE__ staged/decode", flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)   # 추론만 하므로 전 구간 기울기 추적을 끈다(VAE 복원 단계에 필요)
    if a.mode == "offload":
        run_offload()
    elif a.phase == "encode":
        run_encode()
    elif a.phase == "latent":
        run_latent()
    else:
        run_decode()
