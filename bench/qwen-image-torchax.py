"""Qwen-Image 2.1(diffusers)을 torchax로 TPU에서 돌린다. MaxDiffusion이 지원하지 않는 모델용(실험).

칩이 3개 이상이면 문장 인코더·이미지 모델·VAE를 각각 다른 칩에, 1~2개면 문장 인코더로 전부 인코딩한 뒤 내리고
이미지 모델·VAE를 올리는 순서로 한 칩에서 돌린다. 각 모듈 호출은 jax.jit으로 컴파일해 실행한다.
파이프라인의 나머지(스케줄러, 마스크 처리 등)는 호스트 CPU에서 일반 PyTorch로 돈다(작은 텐서만 칩과 오간다).
KV 캐시(파이썬 객체에 상태를 저장)는 jit과 맞지 않아 끈다(use_kv_cache=False).

사용(TPU VM, ~/venv-tx):
  python qwen-image-torchax.py <모델 폴더> <프롬프트 파일> <출력 폴더> [--steps 40] [--res 1024] [--limit N]
  python qwen-image-torchax.py <설정만 있는 폴더> <프롬프트 파일> <출력 폴더> --tiny   # CPU 연기 시험(무작위 축소 모델)
프롬프트 파일: image-prompts.txt 형식(줄 = 종류<TAB>p1 || p2 || ...). 결과: <출력>/<종류>_<번호>.png, timing.jsonl
"""
import argparse, json, os, time

import jax
import numpy as np
import torch
import torchax
from torchax import interop
from transformers.utils import ModelOutput
from torchax.ops.mappings import j2t, t2j

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("prompts"); p.add_argument("out")
p.add_argument("--steps", type=int, default=40); p.add_argument("--res", type=int, default=1024)
p.add_argument("--limit", type=int, default=0); p.add_argument("--tiny", action="store_true")
p.add_argument("--torch-only", action="store_true", help="비교용: torchax 없이 CPU PyTorch로만 실행")
p.add_argument("--decode-only", action="store_true", help="<출력>/*.latent.pt만 VAE로 복원(새 프로세스, 칩에 VAE만)")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/jax-cache"))
env = torchax.default_env()
# torchax 슬라이스 뷰(View)에는 tolist가 없다. 상수 마스크에서 만든 값만 tolist를 부르므로 jax 배열로 바꿔 처리한다.
import torchax.view as _tv
if not hasattr(_tv.View, "_qi_tolist"):
    _tv.View.tolist = lambda self: np.asarray(self.jax()).tolist()
    _tv.View._qi_tolist = True
log = open(os.path.join(a.out, "timing.jsonl"), "a")


def note(**kw):
    kw["t"] = round(time.time(), 2)
    print(json.dumps(kw, ensure_ascii=False), flush=True)
    log.write(json.dumps(kw, ensure_ascii=False) + "\n"); log.flush()


def note_memory():
    """칩별 메모리 최고 사용량(GB). v6e-1(순차)과 v6e-4(분산)의 자원 차이를 비교하는 데 쓴다."""
    mem = {}
    for d in jax.devices():
        try:
            st = d.memory_stats() or {}
            mem[str(d.id)] = {k: round(st[k] / 1e9, 2) for k in ("peak_bytes_in_use", "bytes_in_use", "bytes_limit") if k in st}
        except Exception as e:
            mem[str(d.id)] = str(e)[:80]
    note(event="memory", chips=mem)


class OnDevice:
    """모듈 하나를 TPU 칩 하나에 올리고 forward(또는 decode 등)를 jax.jit으로 실행한다.
    입력은 CPU torch 텐서, 출력도 CPU torch 텐서로 돌려준다. 텐서가 아닌 인자는 컴파일 키가 된다."""

    def __init__(self, name, module, device, static=()):
        # static: 값에 따라 연산 구조(토큰 배치)가 바뀌는 텐서 인자. jit 인자가 아니라 상수로 넣고 값을 컴파일 키에 넣는다.
        self.name, self.m, self.dev, self._jits, self.static = name, module, device, {}, set(static)
        t0 = time.time()
        state = {**dict(module.named_parameters()), **dict(module.named_buffers())}
        self.params = {k: jax.device_put(t2j(v.detach()), device) for k, v in state.items()}
        gb = sum(x.nbytes for x in self.params.values()) / 1e9
        note(event="place", module=name, device=str(device), gb=round(gb, 2), sec=round(time.time() - t0, 1))

    def _run(self, method, args, kwargs):
        is_t = lambda x: isinstance(x, torch.Tensor)
        consts = {k: v for k, v in kwargs.items() if k in self.static and is_t(v)}
        tens = {k: v for k, v in kwargs.items() if is_t(v) and k not in consts}
        other = {k: v for k, v in kwargs.items() if not is_t(v)}
        key = (method, repr(sorted(other.items())), tuple(tuple(x.shape) for x in args if is_t(x)),
               tuple((k, tuple(v.shape)) for k, v in sorted(tens.items())),
               tuple((k, tuple(v.shape), v.cpu().numpy().tobytes()) for k, v in sorted(consts.items())))
        if key not in self._jits:
            m, holder = self.m, {}
            const_j = {k: t2j(v.detach().cpu()) for k, v in consts.items()}

            def jf(params, jargs, jtens):
                tp, ta, tt = interop.torch_view((params, jargs, jtens))
                # ensure_compile_time_eval: 상수만으로 된 연산(마스크로 토큰 배치 계산)은 컴파일 중에 바로 계산하고,
                # 가중치·잠재값이 들어간 연산만 그래프로 남긴다.
                with env, torch.nn.utils.stateless._reparametrize_module(m, tp), jax.ensure_compile_time_eval():
                    tc = {k: interop.torch_view(v) for k, v in const_j.items()}   # 추적값이 아닌 구체값
                    out = getattr(m, method)(*ta, **tt, **tc, **other)
                # transformers/diffusers 결과 객체(ModelOutput)는 JAX가 모르는 타입이라 텐서 항목만 dict로 돌려주고
                # 바깥에서 같은 클래스로 다시 만든다. KV 캐시 같은 비텐서 항목은 버린다.
                if isinstance(out, ModelOutput):
                    holder["cls"] = type(out)
                    ok = lambda v: isinstance(v, torch.Tensor) or (
                        isinstance(v, tuple) and all(isinstance(x, torch.Tensor) for x in v))
                    out = {k: v for k, v in out.items() if ok(v)}
                return interop.jax_view(out)
            self._jits[key] = (jax.jit(jf), holder)
            first = True
        else:
            first = False
        to_dev = lambda x: jax.device_put(t2j(x.detach().cpu()), self.dev) if is_t(x) else x
        jargs = tuple(to_dev(x) for x in args)
        jtens = {k: to_dev(v) for k, v in tens.items()}
        t0 = time.time()
        fn, holder = self._jits[key]
        out = jax.block_until_ready(fn(self.params, jargs, jtens))
        sec = time.time() - t0
        if first:
            note(event="compile+run", module=self.name, method=method, sec=round(sec, 2))
        self.last_sec = sec
        out = jax.tree_util.tree_map(lambda x: j2t(x) if isinstance(x, jax.Array) else x, out)
        return holder["cls"](**out) if "cls" in holder else out

    def __call__(self, *args, **kwargs):
        return self._run("forward", args, kwargs)

    def decode(self, *args, **kwargs):
        return self._run("decode", args, kwargs)

    def encode(self, *args, **kwargs):
        return self._run("encode", args, kwargs)

    def __getattr__(self, k):
        return getattr(self.m, k)


def tiny_pipeline(repo):
    from diffusers import (AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler,
                           QwenImage21Pipeline, QwenImage21Transformer2DModel)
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
    return QwenImage21Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(repo, subfolder="scheduler"),
        vae=AutoencoderKLQwenImage21(**va).to(torch.bfloat16).eval(),
        text_encoder=Qwen3VLForConditionalGeneration(Qwen3VLConfig(**te)).to(torch.bfloat16).eval(),
        processor=AutoProcessor.from_pretrained(f"{repo}/processor"),
        transformer=QwenImage21Transformer2DModel(**tr).to(torch.bfloat16).eval())


te = tr = vae = None


def main():
    from diffusers import QwenImage21Pipeline
    devs = jax.devices()
    note(event="start", devices=[str(d) for d in devs], steps=a.steps, res=a.res, tiny=a.tiny,
         jax=jax.__version__, torch=torch.__version__)
    t0 = time.time()
    pipe = tiny_pipeline(a.model) if a.tiny else QwenImage21Pipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    note(event="load_cpu", sec=round(time.time() - t0, 1))

    # VAE의 업샘플이 float32로 계산한 뒤 type_as로 되돌리는데 torchax에서는 되돌려지지 않아 conv 입력·편향 dtype이 어긋난다.
    # VAE는 작으므로(1.3GB → float32 2.6GB) 통째로 float32로 돌린다.
    pipe.vae.to(torch.float32)
    if a.decode_only:
        # 같은 프로세스에서 이미지 모델을 지운 뒤에도 칩 메모리 약 11GB가 돌아오지 않아 VAE 복원(19.1GB)이 실패했다
        # (2026-11-02 두 번째 시도). 저장해 둔 잠재값을 새 프로세스에서 VAE만 올려 복원한다.
        import glob
        files = sorted(glob.glob(os.path.join(a.out, "*.latent.pt")))
        _decode_all(pipe, {os.path.basename(f)[: -len(".latent.pt")]: torch.load(f) for f in files})
    elif a.torch_only:
        _generate(pipe, _jobs())
    elif len(jax.devices()) >= 3:
        _place(pipe)
        _generate(pipe, _jobs())
    else:
        _sequential(pipe)


def _jobs():
    jobs = []
    for line in open(a.prompts, encoding="utf-8"):
        if "\t" not in line:
            continue
        kind, text = line.rstrip("\n").split("\t", 1)
        jobs += [(kind, i, t.strip()) for i, t in enumerate(text.split("||")) if t.strip()]
    return jobs[: a.limit] if a.limit else jobs


def _sequential(pipe):
    """칩이 1~2개일 때(v6e-1: HBM 32GB < 전체 33GB). 문장 인코더(17.5GB)로 모든 프롬프트를 먼저 인코딩하고
    칩에서 내린 뒤, 이미지 모델(14.2GB)과 VAE를 올려 생성한다. 두 덩어리가 칩에 동시에 있지 않다."""
    global te, tr, vae
    dev = jax.devices()[0]
    type(pipe)._execution_device = property(lambda self: torch.device("cpu"))
    te = OnDevice("text_encoder", pipe.text_encoder, dev)
    pipe.text_encoder = te
    jobs, embeds = _jobs(), {}
    for kind, i, prompt in jobs:
        pe, pm, _ = pipe.encode_prompt(prompt=prompt, device=torch.device("cpu"))
        embeds[(kind, i)] = (pe, pm)
        note(event="encode", name=f"{kind}_{i}", te_sec=round(te.last_sec, 2), tokens=int(pe.shape[1]))
    note_memory()
    for x in te.params.values():
        x.delete()
    te.params = {}
    note(event="unload", module="text_encoder")
    # 이미지 모델이 칩에 있는 채로 VAE 복원을 하면 1024px에서 VAE 작업 메모리(19.1GB)가 모자란다(2026-11-02 첫 시도).
    # 그래서 모든 그림의 잠재값을 먼저 만들고(파일로도 저장), 이미지 모델을 내린 뒤 VAE를 올려 한꺼번에 복원한다.
    tr = OnDevice("transformer", pipe.transformer, dev, static=("img_mask", "encoder_hidden_states_mask"))
    pipe.transformer = tr
    latents = _generate(pipe, jobs, embeds, latent_only=True)
    note_memory()
    for x in tr.params.values():
        x.delete()
    tr.params = {}
    note(event="unload", module="transformer")
    _decode_all(pipe, latents)


def _decode_all(pipe, latents):
    """잠재값 {이름: 텐서}를 VAE로 복원해 <이름>.png로 저장한다. VAE만 칩에 올린다."""
    global vae
    vae = OnDevice("vae", pipe.vae, jax.devices()[0])
    pipe.vae = vae
    for name, lat in latents.items():
        t0 = time.time()
        z = pipe._unpack_latents(lat, a.res, a.res, pipe.vae_scale_factor).to(pipe.vae.dtype)
        cfg = pipe.vae.config
        mean = torch.tensor(cfg.latents_mean).view(1, cfg.z_dim, 1, 1, 1).to(z.dtype)
        std = torch.tensor(cfg.latents_std).view(1, cfg.z_dim, 1, 1, 1).to(z.dtype)
        img = vae.decode(z * std + mean, return_dict=False)[0][:, :, 0]
        img = pipe.image_processor.postprocess(img, output_type="pil")[0]
        img.save(os.path.join(a.out, f"{name}.png"))
        note(event="decode", name=name, vae_sec=round(vae.last_sec, 2), total_sec=round(time.time() - t0, 2))
    note_memory()
    note(event="done")
    print("__QWEN_TORCHAX_DONE__", flush=True)


def _place(pipe):
    global te, tr, vae
    devs = jax.devices()
    # 칩 3개 이상(v6e-4): 문장 인코더·이미지 모델·VAE를 각각 다른 칩에.
    pick = lambda i: devs[i % len(devs)]
    te, tr, vae = (OnDevice("text_encoder", pipe.text_encoder, pick(0)),
                   OnDevice("transformer", pipe.transformer, pick(1), static=("img_mask", "encoder_hidden_states_mask")),
                   OnDevice("vae", pipe.vae, pick(2)))
    pipe.text_encoder, pipe.transformer, pipe.vae = te, tr, vae
    # 파이프라인이 CPU에서 텐서를 만들도록 실행 장치를 CPU로 고정한다.
    type(pipe)._execution_device = property(lambda self: torch.device("cpu"))


def _generate(pipe, jobs, embeds=None, latent_only=False):
    """latent_only=True면 VAE 복원 없이 잠재값만 만들어 {이름: 잠재값}으로 돌려주고 <이름>.latent.pt로도 저장한다."""
    latents = {}
    for kind, i, prompt in jobs:
        g = torch.Generator("cpu").manual_seed(0)
        t0 = time.time()
        steps = {"tr": 0.0}
        if tr is not None:
            orig = tr._run

            def timed(method, args, kwargs, _o=orig):
                r = _o(method, args, kwargs); steps["tr"] += tr.last_sec; return r
            tr._run = timed
        try:
            if embeds:   # 미리 인코딩한 문장(순차 모드)
                pe, pm = embeds[(kind, i)]
                kw = dict(prompt=None, prompt_embeds=pe, prompt_embeds_mask=pm)
            else:
                kw = dict(prompt=prompt)
            img = pipe(**kw, height=a.res, width=a.res, num_inference_steps=a.steps, generator=g,
                       output_resolution=a.res, use_kv_cache=False,
                       output_type="latent" if latent_only else "pil").images[0]
        finally:
            if tr is not None:
                tr._run = orig
        total = time.time() - t0
        name = f"{kind}_{i}"
        if latent_only:
            latents[name] = img.unsqueeze(0).cpu()
            torch.save(latents[name], os.path.join(a.out, f"{name}.latent.pt"))
        else:
            img.save(os.path.join(a.out, f"{name}.png"))
        note(event="latent" if latent_only else "image", name=name, total_sec=round(total, 2), transformer_sec=round(steps["tr"], 2),
             te_sec=round(te.last_sec, 2) if te and not embeds else None, vae_sec=round(vae.last_sec, 2) if vae else None,
             prompt=prompt[:80])
    if latent_only:
        return latents
    note_memory()
    note(event="done")
    print("__QWEN_TORCHAX_DONE__", flush=True)


if __name__ == "__main__":
    main()
