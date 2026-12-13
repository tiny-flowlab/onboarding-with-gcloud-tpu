"""MOSS-Image(OpenMOSS-Team/MOSS-Image-SFT)를 TorchTPU(torch_tpu, device "tpu")에서 돌린다.

모드(--mode)
  offload : 파이프라인 전체를 읽고 enable_model_cpu_offload()로 구성요소를 번갈아 올린다.
  staged  : 처리량 경로. 단계마다 새 프로세스로 돌고, 각 단계는 자기 구성요소만 칩에 올린다.
            encode : 문장 인코더(Qwen3_5Model)로 프롬프트 + 네거티브 임베딩 생성 → <출력>/embeds.pt
            latent : MOSSImageTransformer로 잠재값 생성. 1라운드 잠재값만 <이름>_r1.latent.pt로 저장.
            decode : VAE(AutoencoderKLFlux2, 기본 float32)만 칩에 올려 PNG와 미리보기(JPEG 512px) 생성.

사용(TPU VM, ~/venv):
  python moss-image-torchtpu.py <모델 폴더> <프롬프트 파일> <출력 폴더> --mode staged --phase encode
  python moss-image-torchtpu.py <모델 폴더> <프롬프트 파일> <출력 폴더> --mode staged --phase latent --rounds 1 --seeds 3
  python moss-image-torchtpu.py <모델 폴더> <프롬프트 파일> <출력 폴더> --mode staged --phase decode
  로컬 연기 시험: --device cpu --tiny <설정만 있는 폴더>
"""
import argparse, glob, importlib.metadata as md, importlib.util, json, os, sys, time

import torch

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("prompts")
p.add_argument("out")
p.add_argument("--mode", choices=["offload", "staged"], required=True)
p.add_argument("--phase", choices=["encode", "latent", "decode"], help="staged 모드에서 필요(encode|latent|decode)")
p.add_argument("--device", default="tpu", help="tpu(기본) 또는 cpu(로컬 연기 시험)")
p.add_argument("--encode-device", default="auto", choices=["auto", "tpu", "cpu"], help="encode 단계 실행 장치(기본 auto=--device)")
p.add_argument("--steps", type=int, default=50)
p.add_argument("--res", type=int, default=1024)
p.add_argument("--width", type=int, default=0, help="가로(0이면 --res). 16의 배수")
p.add_argument("--height", type=int, default=0, help="세로(0이면 --res). 16의 배수")
p.add_argument("--guidance-scale", type=float, default=3.0)
p.add_argument("--seeds", type=int, default=1, help="프롬프트마다 seed를 --seed0부터 이 개수만큼 바꿔 생성")
p.add_argument("--seed0", type=int, default=0, help="첫 seed(기본 0)")
p.add_argument("--limit", type=int, default=0, help="처리할 프롬프트 수(0이면 전부)")
p.add_argument("--rounds", type=int, default=1, help="latent: 같은 프롬프트 목록을 반복할 최대 라운드 수")
p.add_argument("--budget-sec", type=float, default=900, help="latent: 생성 시작 후 이 시간이 지나면 다음 그림부터 멈춘다")
p.add_argument("--compile", action="store_true", help="transformer 반복 블록(layers)을 torch.compile(backend='tpu')로 감싼다")
p.add_argument("--vae-dtype", default="float32", choices=["float32", "bfloat16"], help="VAE 자료형(기본 float32)")
p.add_argument("--tiny", action="store_true", help="로컬 연기 시험: 설정을 줄인 무작위 모델을 만든다")
a = p.parse_args()

W = a.width or a.res
H = a.height or a.res
SEEDS = list(range(a.seed0, a.seed0 + max(a.seeds, 1)))
if a.mode == "staged" and not a.phase:
    p.error("--mode staged에는 --phase encode|latent|decode가 필요하다")

os.makedirs(a.out, exist_ok=True)
device = torch.device(a.device)
enc_device = device if a.encode_device == "auto" else torch.device(a.encode_device)
VAE_DT = torch.float32 if a.vae_dtype == "float32" else torch.bfloat16
log = open(os.path.join(a.out, "timing.jsonl"), "a", encoding="utf-8")
CTX = {
    "model": "moss-image",
    "mode": a.mode,
    "phase": a.phase,
    "device": a.device,
    "encode_device": str(enc_device),
    "tiny": a.tiny,
    "defer_and_fuse": os.environ.get("TORCH_TPU_DEFER_AND_FUSE"),
}


def note(**kw):
    """jsonl과 화면에 한 줄씩 남긴다."""
    kw = {**CTX, **kw, "t": round(time.time(), 2)}
    line = json.dumps(kw, ensure_ascii=False)
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()


def versions():
    v = {"torch": torch.__version__}
    for pkg in ("torch_tpu", "libtpu", "diffusers", "transformers", "accelerate"):
        try:
            v[pkg] = md.version(pkg)
        except Exception:
            v[pkg] = None
    return v


def sync():
    """칩 작업이 끝날 때까지 기다린다(시간 측정용)."""
    for f in (lambda: torch.accelerator.synchronize(), lambda: torch.tpu.synchronize()):
        try:
            f()
            return
        except Exception:
            pass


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
    """transformer 한 번 호출의 칩 시간을 잰다. 컴파일 모드에서는 그래프 끊김 방지를 위해 끈다."""

    def __init__(self, module):
        self.sec, self.calls, self._t = 0.0, 0, 0.0
        if a.compile:
            return
        module.register_forward_pre_hook(self._pre, with_kwargs=True)
        module.register_forward_hook(self._post, with_kwargs=True)

    def _pre(self, m, args, kwargs):
        sync()
        self._t = time.time()

    def _post(self, m, args, kwargs, out):
        sync()
        self.sec += time.time() - self._t
        self.calls += 1

    def reset(self):
        self.sec, self.calls = 0.0, 0


def load_moss_module(repo):
    """모델 디렉터리 내 pipeline_moss_image.py를 동적 로드한다."""
    path = os.path.join(repo, "pipeline_moss_image.py")
    spec = importlib.util.spec_from_file_location("pipeline_moss_image", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"pipeline_moss_image.py를 찾을 수 없습니다: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pipeline_moss_image"] = mod
    spec.loader.exec_module(mod)
    return mod


TINY = {}


def tiny_parts(repo):
    """로컬 시험용: 설정 파일에서 구조는 같고 크기만 줄인 무작위 구성요소를 만든다."""
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoModel, AutoTokenizer, Qwen3_5Config

    mod = load_moss_module(repo)
    torch.manual_seed(0)

    te_cfg = json.load(open(f"{repo}/text_encoder/config.json", encoding="utf-8"))
    tc = te_cfg["text_config"]
    tc.update(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    tc["rope_parameters"]["mrope_section"] = [3, 3, 2]
    vc = te_cfg["vision_config"]
    vc.update(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128)
    text_encoder = AutoModel.from_config(Qwen3_5Config(**te_cfg)).to(torch.bfloat16).eval()

    cfg = lambda f: {k: v for k, v in json.load(open(f, encoding="utf-8")).items() if not k.startswith("_")}
    tr = cfg(f"{repo}/transformer/config.json")
    tr.update(dim=128, ffn_dim=256, num_heads=4, num_layers=2, text_dim=128, freq_dim=32)
    transformer = mod.MOSSImageTransformer(**tr).to(torch.bfloat16).eval()

    va = cfg(f"{repo}/vae/config.json")
    va.update(
        block_out_channels=[16, 16, 32, 32],
        decoder_block_out_channels=[16, 16, 32, 32],
        layers_per_block=1,
        norm_num_groups=8,
        sample_size=64,
    )
    vae = AutoencoderKLFlux2.from_config(va).eval()

    sc = cfg(f"{repo}/scheduler/scheduler_config.json")
    scheduler = mod.MOSSImageScheduler(
        num_train_timesteps=sc.get("num_train_timesteps", 1000),
        shift=sc.get("shift", 5.0),
        training_shift=sc.get("training_shift", 1.0),
    )
    tokenizer = AutoTokenizer.from_pretrained(f"{repo}/tokenizer")

    return dict(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
    )


def part(name):
    """구성요소 하나만 CPU에 읽는다."""
    if a.tiny:
        if not TINY:
            TINY.update(tiny_parts(a.model))
        obj = TINY[name]
    else:
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoModel, AutoTokenizer

        mod = load_moss_module(a.model)
        if name == "text_encoder":
            obj = AutoModel.from_pretrained(a.model, subfolder="text_encoder", dtype=torch.bfloat16).eval()
        elif name == "tokenizer":
            obj = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
        elif name == "transformer":
            obj = mod.MOSSImageTransformer.from_pretrained(a.model, subfolder="transformer", torch_dtype=torch.bfloat16).eval()
        elif name == "scheduler":
            obj = mod.MOSSImageScheduler.from_pretrained(a.model, subfolder="scheduler")
        elif name == "vae":
            obj = AutoencoderKLFlux2.from_pretrained(a.model, subfolder="vae")
        else:
            raise KeyError(name)
    if name == "vae":
        obj = obj.to(VAE_DT)
    return obj


def make_pipe(**parts):
    mod = load_moss_module(a.model)
    full = dict(transformer=None, scheduler=None, text_encoder=None, tokenizer=None, vae=None)
    full.update(parts)
    return mod.MOSSImagePipeline(**full)


def jobs_from_file():
    jobs = []
    for line in open(a.prompts, encoding="utf-8"):
        if "\t" not in line:
            continue
        kind, text = line.rstrip("\n").split("\t", 1)
        jobs += [(f"{kind}_{i}", t.strip()) for i, t in enumerate(text.split("||")) if t.strip()]
    return jobs[: a.limit] if a.limit else jobs


def maybe_compile(pipe, label):
    """MOSSImageTransformer의 반복 블록(layers) 각각에 torch.compile 적용."""
    if not a.compile:
        return
    backend = os.environ.get("COMPILE_BACKEND") or ("tpu" if a.device == "tpu" else "")
    if not backend:
        note(event="compile_skipped", label=label, reason="device가 tpu가 아님")
        return
    t0 = time.time()
    for layer in pipe.transformer.layers:
        layer.compile(backend=backend, fullgraph=True, dynamic=False)
    note(event="compile_set", label=label, layers=len(pipe.transformer.layers), backend=backend, sec=round(time.time() - t0, 2))


def save_image(img, name):
    img.save(os.path.join(a.out, f"{name}.png"))
    os.makedirs(os.path.join(a.out, "preview"), exist_ok=True)
    prev = img.convert("RGB")
    prev.thumbnail((512, 512))
    prev.save(os.path.join(a.out, "preview", f"{name}.jpg"), quality=85)


def skip_layers_for(pipe):
    """42층 풀 모델은 기본 uncond_skip_layers=(22,) 사용, 축소(--tiny) 모델은 빈 튜플 사용."""
    return (22,) if len(pipe.transformer.layers) > 22 else ()


def run_offload():
    jobs = jobs_from_file()
    note(event="start", versions=versions(), steps=a.steps, width=W, height=H, seeds=SEEDS, jobs=len(jobs))
    peak_mem("start")
    t0 = time.time()
    pipe = make_pipe(**{k: part(k) for k in ("scheduler", "vae", "text_encoder", "tokenizer", "transformer")})
    note(event="load", sec=round(time.time() - t0, 1))
    if a.device == "cpu":
        note(event="offload_skipped", reason="device=cpu, 파이프라인을 CPU에 둔다")
        pipe.to("cpu")
    else:
        t0 = time.time()
        pipe.enable_model_cpu_offload()
        note(event="offload_enabled", sec=round(time.time() - t0, 2), execution_device=str(pipe._execution_device))
    maybe_compile(pipe, "transformer.layers")
    timer = StepTimer(pipe.transformer)
    skip_layers = skip_layers_for(pipe)
    for base, prompt, seed in [(n, p_, s) for n, p_ in jobs for s in SEEDS]:
        name = base if len(SEEDS) == 1 else f"{base}_s{seed}"
        g = torch.Generator("cpu").manual_seed(seed)
        timer.reset()
        sync()
        t0 = time.time()
        img = pipe(
            prompt=prompt,
            height=H,
            width=W,
            num_inference_steps=a.steps,
            guidance_scale=a.guidance_scale,
            uncond_skip_layers=skip_layers,
            generator=g,
        ).images[0]
        sync()
        total = time.time() - t0
        save_image(img, name)
        note(event="image", name=name, total_sec=round(total, 2), transformer_sec=round(timer.sec, 2), steps_timed=timer.calls, prompt=prompt[:80])
    peak_mem("end")
    note(event="done")
    print("__MOSS_TORCHTPU_DONE__ offload", flush=True)


def run_encode():
    jobs = jobs_from_file()
    note(event="start", versions=versions(), jobs=len(jobs))
    te = part("text_encoder").to(enc_device)
    tok = part("tokenizer")
    pipe = make_pipe(text_encoder=te, tokenizer=tok)

    prompts_out = {}
    for name, prompt in jobs:
        if enc_device.type == "tpu":
            sync()
        t0 = time.time()
        pe, pm = pipe.encode_prompt(prompt=prompt, max_sequence_length=4096)
        if enc_device.type == "tpu":
            sync()
        sec = time.time() - t0
        prompts_out[name] = {
            "pe": pe.detach().cpu(),
            "pm": pm.detach().cpu(),
            "prompt": prompt,
            "tokens": int(pe.shape[1]),
        }
        note(event="encode", name=name, sec=round(sec, 2), tokens=int(pe.shape[1]), prompt=prompt[:80])

    if enc_device.type == "tpu":
        sync()
    t0 = time.time()
    npe, npm = pipe.encode_prompt(prompt="", max_sequence_length=4096)
    if enc_device.type == "tpu":
        sync()
    neg_sec = time.time() - t0
    note(event="encode_neg", sec=round(neg_sec, 2), tokens=int(npe.shape[1]))

    payload = {
        "prompts": prompts_out,
        "neg": {"pe": npe.detach().cpu(), "pm": npm.detach().cpu(), "tokens": int(npe.shape[1])},
    }
    torch.save(payload, os.path.join(a.out, "embeds.pt"))
    if enc_device.type == "tpu":
        peak_mem("encode_end")
    note(event="done")
    print("__MOSS_TORCHTPU_DONE__ staged/encode", flush=True)


def run_latent():
    payload = torch.load(os.path.join(a.out, "embeds.pt"))
    emb = payload["prompts"]
    neg = payload["neg"]
    names = [(n if len(SEEDS) == 1 else f"{n}_s{s}", n, s) for n in emb for s in SEEDS]
    note(event="start", versions=versions(), steps=a.steps, width=W, height=H, seeds=SEEDS, jobs=len(names), rounds=a.rounds, budget_sec=a.budget_sec)

    tr = part("transformer").to(device)
    sc = part("scheduler")
    pipe = make_pipe(transformer=tr, scheduler=sc)
    maybe_compile(pipe, "transformer.layers")
    timer = StepTimer(tr)
    skip_layers = skip_layers_for(pipe)
    peak_mem("loaded")

    neg_pe = neg["pe"].to(device)
    neg_pm = neg["pm"].to(device)

    gen_start = time.time()
    budget_end = gen_start + a.budget_sec
    rounds = []
    for r in range(1, a.rounds + 1):
        done = []
        for name, ename, seed in names:
            if time.time() >= budget_end and (r > 1 or done):
                break
            e = emb[ename]
            pe = e["pe"].to(device)
            pm = e["pm"].to(device)
            g = torch.Generator("cpu").manual_seed(seed)
            timer.reset()
            sync()
            t0 = time.time()
            out = pipe(
                prompt_embeds=pe,
                prompt_attention_mask=pm,
                negative_prompt_embeds=neg_pe,
                negative_prompt_attention_mask=neg_pm,
                height=H,
                width=W,
                num_inference_steps=a.steps,
                guidance_scale=a.guidance_scale,
                uncond_skip_layers=skip_layers,
                generator=g,
                output_type="latent",
            ).images[0]
            sync()
            total = time.time() - t0
            if r == 1:
                torch.save(out.unsqueeze(0).cpu(), os.path.join(a.out, f"{name}_r1.latent.pt"))
            done.append(total)
            note(
                event="latent",
                round=r,
                name=name,
                seed=seed,
                total_sec=round(total, 2),
                transformer_sec=round(timer.sec, 2),
                steps_timed=timer.calls,
                tokens=e["tokens"],
                prompt=e["prompt"][:80],
            )
        if not done:
            break
        mean = sum(done) / len(done)
        rounds.append({"round": r, "images": len(done), "mean_sec": round(mean, 4)})
        note(event="round", round=r, images=len(done), mean_sec=round(mean, 2), includes_compile=(r == 1))
        if time.time() >= budget_end:
            break

    steady = [x for x in rounds if x["round"] > 1]
    ref = steady[-1] if steady else (rounds[-1] if rounds else None)
    if ref:
        note(
            event="summary",
            steady=bool(steady),
            sec_per_image=ref["mean_sec"],
            images_per_hour=round(3600 / max(ref["mean_sec"], 1e-6), 1),
            rounds=rounds,
        )
    peak_mem("latent_end")
    note(event="done")
    print("__MOSS_TORCHTPU_DONE__ staged/latent", flush=True)


def run_decode():
    from diffusers.image_processor import VaeImageProcessor

    files = sorted(glob.glob(os.path.join(a.out, "*_r1.latent.pt")))
    note(event="start", versions=versions(), latents=len(files), width=W, height=H, vae_dtype=a.vae_dtype)
    vae = part("vae").to(device)
    image_processor = VaeImageProcessor(vae_scale_factor=16)
    peak_mem("vae_loaded")
    bn = vae.bn
    eps = vae.config.batch_norm_eps

    for f in files:
        name = os.path.basename(f)[: -len("_r1.latent.pt")]
        sync()
        t0 = time.time()
        lat = torch.load(f).to(device)
        z = lat.to(dtype=vae.dtype)
        z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        images = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
        sync()
        sec = time.time() - t0
        pil = image_processor.postprocess(images.float().cpu(), output_type="pil")[0]
        save_image(pil, name)
        note(event="decode", name=name, vae_sec=round(sec, 2))
    peak_mem("decode_end")
    note(event="done")
    print("__MOSS_TORCHTPU_DONE__ staged/decode", flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    try:
        if a.mode == "offload":
            run_offload()
        elif a.phase == "encode":
            run_encode()
        elif a.phase == "latent":
            run_latent()
        else:
            run_decode()
    except Exception as e:
        note(event="error", error_type=type(e).__name__, error=str(e))
        raise
