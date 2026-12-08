#!/bin/bash
# To-do item 1 checks (7 Dec): eval_command.py in Halo's vLLM image, the way the judges run it.
# 1. Repeatability on our server (prefix caching off): same greedy request 5x sequential and 5x parallel.
# 2. SMPO v2 tool check (the earlier server had tool calling off).
# 3. Stop our server; eval_command.py starts vLLM itself:
#    a. base model, full test+fresh set (193 items), greedy: timing of the judges' base run;
#    b. base + v8 adapter (adapter mode), dev set (115 items), greedy: timing, and agreement with our dev numbers.
# 4. Restart our server as before (v7mmerged + smpo1/smpo2), prefix caching off, tools on.
# refine4 (local simulations) is paused during 3 so the timing is not distorted, then resumed.
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops; J=$S/judge_checkout
IMG=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
cd $H
cp $B/eval_command.py $B/judge_eval.py $B/task.py $J/competition/buildops/  # the latest versions
echo "== $(date) start"

python3 - <<'EOF'
import json, urllib.request, concurrent.futures as cf
J = '/media/skr/storage/kaggle/halo/scratch/judge_checkout'
p = json.load(open(J + '/prompts_vllm-0.32.0-1.3.0.json'))['prompts']
def ask(model, msgs):
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 400, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8011/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=120)
    return json.loads(r.read())["choices"][0]["message"]["content"]
for model in ['v7mmerged', 'smpo2']:
    for i in range(3):
        seq = [ask(model, p[i]) for _ in range(5)]
        with cf.ThreadPoolExecutor(5) as ex:
            par = list(ex.map(lambda _: ask(model, p[i]), range(5)))
        print(f'repeat {model:10s} item {i}: sequential distinct={len(set(seq))}, parallel distinct={len(set(par))}, '
              f'all 10 identical={len(set(seq + par)) == 1}', flush=True)
EOF
python3 -I buildops/tool_check.py --models smpo2 2>&1 | tail -n 3

echo "== $(date) stopping our server for the self-served runs"
docker inspect buildops-vllm --format '{{join .Args " "}}' | sed -E 's/^serve //' > $S/judge_checkout/server_args.txt
docker rm -f buildops-vllm >/dev/null
R4=$(pgrep -f 'local_score_jobs.py --jobs .*refine4_jobs' | tr '\n' ' ')
[ -n "$R4" ] && kill -STOP $R4 && echo "refine4 paused: $R4"

run() {  # run <tag> <eval_command args...>
  local tag=$1; shift
  docker run --rm --gpus all --ipc=host --network host -v $J:/work -v $S/hf:/hf -w /work -e HOME=/tmp -e HF_HOME=/hf \
    -e HF_HUB_OFFLINE=1 --entrypoint bash $IMG -c "python3 competition/buildops/eval_command.py $* --out /work/out_$tag" \
    > $J/out_$tag.log 2>&1
  python3 -c "
import json; s=json.load(open('$J/out_$tag/summary.json'))
print('$tag', json.dumps({k: s.get(k) for k in ['n','mean_savings','unsafe_rate','server_startup_s','regen_s','generation_s','simulation_s','sim_workers','setup']}))" \
    || { echo "$tag FAILED"; tail -n 20 $J/out_$tag.log; }
}
rm -rf $J/out_base_full $J/out_v8_dev
t0=$(date +%s); run base_full --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --seed 0 --temperature 0
echo "base_full wall seconds: $(( $(date +%s) - t0 ))"
cp -r $S/modal_ckpt/buildops-sft-v8/checkpoint-764 $J/v8_adapter 2>/dev/null
t0=$(date +%s); run v8_dev --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --adapter /work/v8_adapter --seed 0 --temperature 0 --data /work/eval_data_dev
echo "v8_dev wall seconds: $(( $(date +%s) - t0 ))"

[ -n "$R4" ] && kill -CONT $R4 && echo "refine4 resumed"
echo "== $(date) restarting our server"
docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 \
  $IMG $(cat $J/server_args.txt) >/dev/null
until curl -sf localhost:8011/v1/models >/dev/null; do
  docker ps --format '{{.Names}}' | grep -q buildops-vllm || { echo "server failed"; break; }; sleep 5; done
echo "== $(date) all done; serving: $(curl -s localhost:8011/v1/models | python3 -c 'import sys,json; print([m["id"] for m in json.load(sys.stdin)["data"]])' 2>/dev/null)"
