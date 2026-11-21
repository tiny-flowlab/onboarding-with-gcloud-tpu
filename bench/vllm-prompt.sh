#!/usr/bin/env bash
# TPU VM 안에서 실행한다. 모델마다 vLLM을 띄워 프롬프트 하나를 추론 끔/켬 두 가지로 생성하고
# 시간·속도·토큰 수를 잰다. 결과는 ~/out/prompt-<태그>/{off,on}.{txt,json} 과 ~/out/prompt-summary.txt
# 사용: bash vllm-prompt.sh <프롬프트 파일> <HF모델ID>...   (TP=4, 최대 길이 32K, temperature 0.7)
set -uo pipefail
source ~/venv/bin/activate
prompt=${1:?프롬프트 파일}; shift
port=8001; url=http://127.0.0.1:$port

for model in "$@"; do
  tag=$(basename "$model"); out=~/out/prompt-$tag; mkdir -p "$out"
  case $tag in Qwen*) parser=qwen3 ;; gemma*) parser=gemma4 ;; *) parser="" ;; esac
  t0=$(date +%s)
  vllm serve ~/models/$model --served-model-name "$tag" --tensor-parallel-size 4 --max-model-len 32768 \
    --port $port --language-model-only ${parser:+--reasoning-parser $parser} > "$out/serve.log" 2>&1 &
  pid=$!
  until curl -sf $url/health >/dev/null; do
    kill -0 $pid 2>/dev/null || { echo "$tag serve 종료됨"; tail -30 "$out/serve.log"; continue 2; }
    sleep 5
  done
  echo "$tag serve 준비: $(( $(date +%s) - t0 ))초" | tee -a ~/out/prompt-summary.txt
  python - "$prompt" "$tag" "$url" "$out" <<'EOF' | tee -a ~/out/prompt-summary.txt
import json, sys, time, urllib.request
prompt, tag, url, out = sys.argv[1:]
text = open(prompt, encoding="utf-8").read()

def post(path, body, stream=False):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=3600)

def ntok(s):
    if not s: return 0
    return json.load(post("/tokenize", {"model": tag, "prompt": s, "add_special_tokens": False}))["count"]

# 추론 설정: Qwen3.8은 reasoning_effort(low/medium/xhigh, high 없음), Gemma 4는 enable_thinking만 있다.
modes = {"off": {"enable_thinking": False},
         "on": {"enable_thinking": True, **({"reasoning_effort": "xhigh"} if tag.startswith("Qwen") else {})}}
for mode, kw in modes.items():
    body = {"model": tag, "max_tokens": 24000 if mode == "on" else 8000, "temperature": 0.7,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": kw, "messages": [{"role": "user", "content": text}]}
    s = time.time(); first = first_content = None; reasoning, content, usage, finish = [], [], {}, None
    for line in post("/v1/chat/completions", body):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:])
        if d.get("usage"): usage = d["usage"]
        for c in d.get("choices", []):
            delta = c.get("delta", {}); finish = c.get("finish_reason") or finish
            r = delta.get("reasoning") or delta.get("reasoning_content")
            if r: reasoning.append(r); first = first or time.time()
            if delta.get("content"):
                content.append(delta["content"]); first = first or time.time(); first_content = first_content or time.time()
    e = time.time() - s
    R, C = "".join(reasoning), "".join(content); n = usage.get("completion_tokens", 0)
    rt, ct = ntok(R), ntok(C)
    open(f"{out}/{mode}.txt", "w", encoding="utf-8").write(C)
    if R: open(f"{out}/{mode}-reasoning.txt", "w", encoding="utf-8").write(R)
    stat = {"model": tag, "mode": mode, "chat_template_kwargs": kw, "total_s": round(e, 1),
            "ttft_s": round(first - s, 2) if first else None,
            "first_content_s": round(first_content - s, 1) if first_content else None,
            "completion_tokens": n, "reasoning_tokens": rt, "content_tokens": ct,
            "tok_per_s": round(n / (e - (first - s)), 1) if first and n else None,
            "content_chars": len(C), "content_words": len(C.split()), "finish": finish}
    json.dump(stat, open(f"{out}/{mode}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stat, ensure_ascii=False))
EOF
  kill $pid; wait $pid 2>/dev/null
done
echo "완료: prompt"
