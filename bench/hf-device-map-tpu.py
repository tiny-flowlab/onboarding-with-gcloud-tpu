"""Hugging Face Transformers 모델을 TorchTPU(device "tpu")에 올려 본다. 작은 모델(Qwen3-0.6B)로 먼저 확인한다.

1) from_pretrained(..., device_map="tpu")를 먼저 시험한다. 예외가 나면 그 내용을 기록하고
2) from_pretrained()로 CPU에 올린 뒤 .to("tpu")로 옮기는 방식으로 떨어진다.
두 경우 모두 20토큰 생성을 두 번 재서 첫 실행(컴파일 포함)과 둘째 실행을 비교한다.
공식 문서에 device_map="tpu"가 없어(2026-11-06 기준) 어느 방식이 되는지 이 시험으로 확인한다.

사용(TPU VM, ~/venv):
  python hf-device-map-tpu.py <모델 폴더> <출력 폴더> [--device tpu|cpu] [--new-tokens 20]
  python hf-device-map-tpu.py - <출력 폴더> --tiny --device cpu     # 로컬 연기 시험(무작위 축소 모델, 토크나이저 없이 토큰 ID로 생성)
결과: <출력>/hf-device-map.json (방식, 오류 내용, 시간, 파라미터 장치, 생성 결과), <출력>/timing.jsonl
끝 줄: __HF_DEVICE_MAP_DONE__
"""
import argparse, json, os, time, traceback

import torch
from transformers import AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("model", help="모델 폴더(--tiny면 무시)")
p.add_argument("out")
p.add_argument("--device", default="tpu")
p.add_argument("--new-tokens", type=int, default=20)
p.add_argument("--tiny", action="store_true", help="로컬 연기 시험용: 설정만 줄인 무작위 Qwen3를 만들어 쓴다")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, "timing.jsonl"), "a")


def note(**kw):
    kw["t"] = round(time.time(), 2)
    print(json.dumps(kw, ensure_ascii=False), flush=True)
    log.write(json.dumps(kw, ensure_ascii=False) + "\n"); log.flush()


def versions():
    import importlib.metadata as md
    v = {"torch": torch.__version__}
    for pkg in ("torch_tpu", "transformers", "accelerate"):
        try:
            v[pkg] = md.version(pkg)
        except Exception:
            v[pkg] = None
    return v


def sync():
    """비동기 실행 장치의 작업이 끝날 때까지 기다린다(시간 측정용). 함수가 없으면 넘어간다."""
    try:
        torch.accelerator.synchronize()
    except Exception:
        try:
            torch.tpu.synchronize()
        except Exception:
            pass


def load_tiny():
    """로컬 시험용: Qwen3 구조를 줄여 무작위 가중치로 만들고 폴더에 저장해 두 방식 모두 같은 파일로 읽는다."""
    from transformers import Qwen3Config
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=1000, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=512)
    path = os.path.join(a.out, "tiny-qwen3")
    AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).save_pretrained(path)
    return path


def load(path):
    """반환: (모델, 방식 이름, 오류 기록 또는 None). device_map 방식이 실패하면 .to 방식으로 다시 올린다."""
    try:
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map=a.device)
        return m, "device_map", None
    except Exception as e:
        err = {"type": type(e).__name__, "msg": str(e)[:500], "tail": traceback.format_exc().splitlines()[-4:]}
        note(event="device_map_failed", **err)
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(a.device)
        return m, "to", err


def main():
    result = {"versions": versions(), "requested_device": a.device, "tiny": a.tiny,
              "defer_and_fuse": os.environ.get("TORCH_TPU_DEFER_AND_FUSE")}
    note(event="start", **result["versions"], device=a.device, tiny=a.tiny)

    t0 = time.time()
    path = load_tiny() if a.tiny else a.model
    model, how, err = load(path)
    sync()
    result.update(method=how, device_map_error=err, load_sec=round(time.time() - t0, 1))
    param_dev = str(next(model.parameters()).device)
    result["param_device"] = param_dev
    note(event="loaded", method=how, load_sec=result["load_sec"], param_device=param_dev,
         dtype=str(next(model.parameters()).dtype))

    if a.tiny:
        ids = torch.randint(0, 1000, (1, 12), generator=torch.Generator().manual_seed(0)).to(a.device)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        decode = lambda out: out[0].tolist()[-a.new_tokens:]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        inputs = {k: v.to(a.device) for k, v in tok("서울의 가을을 세 문장으로 묘사해 줘.", return_tensors="pt").items()}
        decode = lambda out: tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    runs = []
    for i in range(2):
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=a.new_tokens, do_sample=False, min_new_tokens=a.new_tokens)
        sync()
        sec = round(time.time() - t0, 2)
        text = decode(out.cpu())
        runs.append({"run": i + 1, "sec": sec, "new_tokens": a.new_tokens, "text": text if isinstance(text, str) else str(text)})
        note(event="generate", run=i + 1, sec=sec, new_tokens=a.new_tokens, text=str(text)[:200])
    result["generate"] = runs

    with open(os.path.join(a.out, "hf-device-map.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("__HF_DEVICE_MAP_DONE__", flush=True)


if __name__ == "__main__":
    main()
