#!/usr/bin/env python3
"""vLLM(OpenAI 호환) 서버에 입력 JSONL을 동시에 보내 결과를 JSONL로 쌓는다. 표준 라이브러리만 쓴다.

중간에 끊겨도(Spot 회수 등) 다시 실행하면 --done 폴더의 *.jsonl에 이미 있는 id는 건너뛴다.
결과는 한 줄씩 바로 --out 파일에 쓰고 flush한다(버킷 업로드는 vllm-batch.sh가 주기적으로 한다).

입력 한 줄: {"id": "...", "messages": [...]} 또는 {"id": "...", "prompt": "..."}
           선택: "max_tokens", "temperature", "chat_template_kwargs" 등은 그대로 요청에 넣는다.
결과 한 줄: {"id", "output", "finish_reason", "usage", "latency_s"}
실패는 --out 대신 같은 이름의 .errors.jsonl에 남기고 완료로 치지 않는다(다음 실행에서 다시 시도).
"""
import argparse, glob, json, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PASS_KEYS = {"max_tokens", "temperature", "top_p", "top_k", "stop", "seed",
             "chat_template_kwargs", "response_format", "presence_penalty", "repetition_penalty"}


def done_ids(done_dir):
    ids = set()
    for f in glob.glob(os.path.join(done_dir, "*.jsonl")):
        if f.endswith(".errors.jsonl"):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    ids.add(json.loads(line)["id"])
                except (ValueError, KeyError):
                    pass  # 끊기며 잘린 마지막 줄
    return ids


def call(url, model, item, timeout, retries):
    messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    body = {"model": model, "messages": messages}
    body.update({k: v for k, v in item.items() if k in PASS_KEYS})
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            req = urllib.request.Request(url + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                res = json.load(r)
            ch = res["choices"][0]
            msg = ch.get("message", {})
            out = {"id": item["id"], "output": msg.get("content"), "finish_reason": ch.get("finish_reason"),
                   "usage": res.get("usage"), "latency_s": round(time.time() - t0, 3)}
            if msg.get("reasoning_content"):
                out["reasoning"] = msg["reasoning_content"]
            return out, None
        except Exception as e:  # 네트워크·서버 오류는 몇 번 다시 시도
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 10))
    return None, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--done", required=True, help="이미 끝난 결과 *.jsonl이 있는 폴더(버킷에서 받은 것)")
    ap.add_argument("--out", required=True, help="이번 실행 결과 파일(--done 폴더 안에 두면 다음 실행이 바로 인식)")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()

    with open(a.input, encoding="utf-8") as fh:
        items = [json.loads(l) for l in fh if l.strip()]
    seen = done_ids(a.done)
    todo = [it for it in items if it["id"] not in seen]
    print(f"전체 {len(items)}, 이미 완료 {len(items) - len(todo)}, 이번 처리 {len(todo)}", flush=True)

    lock = threading.Lock()
    err_path = a.out[:-6] + ".errors.jsonl" if a.out.endswith(".jsonl") else a.out + ".errors"
    ok = fail = 0
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as out, ThreadPoolExecutor(a.concurrency) as ex:
        futs = {ex.submit(call, a.url, a.model, it, a.timeout, a.retries): it for it in todo}
        for i, f in enumerate(as_completed(futs), 1):
            res, err = f.result()
            with lock:
                if res:
                    out.write(json.dumps(res, ensure_ascii=False) + "\n"); out.flush(); ok += 1
                else:
                    with open(err_path, "a", encoding="utf-8") as ef:
                        ef.write(json.dumps({"id": futs[f]["id"], "error": err}, ensure_ascii=False) + "\n")
                    fail += 1
            if i % 50 == 0 or i == len(todo):
                print(f"진행 {i}/{len(todo)} 성공 {ok} 실패 {fail} ({time.time() - t0:.0f}초)", flush=True)
    print(f"끝: 성공 {ok}, 실패 {fail}, {time.time() - t0:.0f}초", flush=True)
    sys.exit(0 if fail == 0 else 2)


if __name__ == "__main__":
    main()
