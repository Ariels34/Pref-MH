"""
run_pool.py
===========

Run a list of experiment commands across the GPUs of ONE allocation, optionally starting
and supervising the judge server on a dedicated GPU first.

Built for the case you have: a single `srun` holding N GPUs on a node separate from the
rest of the cluster. One GPU serves the judge; the others each run one shard at a time and
immediately pick up the next job when they finish -- so a 7-value beta sweep across 3
worker GPUs keeps all three busy until the queue drains, instead of you babysitting them.

Everything runs on the one node, so the shards reach the judge over `localhost`.

Job file: one shell command per line. Blank lines and lines starting with `#` are ignored.
Continuations with a trailing `\\` are joined, so multi-line commands are fine.

Resumability: a job whose `--save_path DIR` already exists and is non-empty is SKIPPED,
so re-running the same job file after a timeout or a crash only does the missing work.
Use --no_skip to force everything.

Usage
-----
    # 1. write the jobs
    python run_pool.py --make_jobs quest_sweep --out jobs.txt        # helper generators
    # or write jobs.txt yourself, one command per line

    # 2. run: judge server on GPU 0, workers on GPUs 1-3
    python run_pool.py --jobs jobs.txt --gpus 1,2,3 \
        --server_gpu 0 --server_wait_url http://localhost:8003/v1/models \
        --server_cmd "python -m vllm.entrypoints.openai.api_server \
            --model Qwen/Qwen2.5-32B-Instruct-AWQ --max-model-len 8192 \
            --gpu-memory-utilization 0.90 --port 8003"

    # no server needed (e.g. the QUEST baseline sweep, which has no judge)
    python run_pool.py --jobs jobs_quest.txt --gpus 0,1,2,3
"""

import argparse
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import List, Optional


def load_jobs(path: str) -> List[str]:
    raw = Path(path).read_text(encoding="utf-8")
    raw = raw.replace("\\\n", " ")            # join backslash continuations
    jobs = []
    for line in raw.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            jobs.append(line)
    return jobs


def save_path_of(cmd: str) -> Optional[str]:
    m = re.search(r"--save_path[= ]+(\S+)", cmd)
    return m.group(1) if m else None


def already_done(cmd: str) -> bool:
    sp = save_path_of(cmd)
    if not sp:
        return False
    p = Path(sp)
    return p.is_dir() and any(p.iterdir())


def wait_for_url(url: str, timeout: float, proc: Optional[subprocess.Popen]) -> None:
    print(f"[pool] waiting for {url} (up to {timeout:.0f}s) ...", flush=True)
    start = time.time()
    while time.time() - start < timeout:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"[pool] server exited early with code {proc.returncode}; "
                             f"check its log")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    print(f"[pool] server ready after {time.time() - start:.0f}s",
                          flush=True)
                    return
        except Exception:
            pass
        time.sleep(5)
    raise SystemExit(f"[pool] server did not become ready within {timeout:.0f}s")


MAKERS = {
    # beta sweep for the QUEST baseline, paper-faithful values (Faria et al. 2024, p7)
    "quest_sweep": lambda a: [
        f"python wmt_quest_baseline.py "
        f"--llm custom --generator_model_path {a.generator} --prompt_style chat "
        f"--language_pair {a.language_pair} --steps {a.steps} --seed {a.seed} "
        f"--temperature 0.8 --max_new_tokens 256 --max_model_len {a.max_model_len} "
        f"--num_batches {a.num_batches} --batch_idx {b} "
        f"--device_count 1 --gpu_memory_utilization {a.gpu_mem} "
        f"--comet_model {a.comet_model} --comet_gpus 1 --comet_devices 0 "
        f"--comet_batch_size {a.comet_batch_size} "
        f"--beta {beta} "
        f"--save_path {a.out_root}/{a.save_prefix}_beta{beta}_b{b}"
        for beta in ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1.0"]
        for b in range(a.num_batches)
    ],
    # QUEST-Pref shards, one per data shard, all sharing the judge server
    "pref_shards": lambda a: [
        f"python wmt_quest_pref_mh.py "
        f"--llm custom --generator_model_path {a.generator} --prompt_style chat "
        f"--judge_backend vllm_server --judge_server_chat "
        f"--judge_base_url {a.judge_base_url} --judge_server_model {a.judge_model} "
        f"--judge_server_concurrency {a.judge_concurrency} --judge_vote_mode nsample "
        f"{'' if a.no_task_brief else '--judge_task_brief '}"
        f"{'--judge_hide_comet ' if a.hide_comet else ''}"
        f"--judge_reasoning --judge_reasoning_max_new_tokens {a.reasoning_tokens} "
        f"--n_votes {a.n_votes} "
        f"--language_pair {a.language_pair} --steps {a.steps} --seed {a.seed} "
        f"--temperature 0.8 --max_new_tokens 256 --max_model_len {a.max_model_len} "
        f"--num_batches {a.num_batches} --batch_idx {b} "
        f"--device_count 1 --gpu_memory_utilization {a.gpu_mem} "
        f"--comet_model {a.comet_model} --comet_gpus 1 --comet_devices 0 "
        f"--comet_batch_size {a.comet_batch_size} "
        f"--judge_save_traces --judge_trace_every 1 --judge_trace_max_examples -1 "
        f"--save_path {a.out_root}/{a.save_prefix}_b{b}"
        for b in range(a.num_batches)
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU worker pool for one SLURM allocation.")
    ap.add_argument("--jobs", help="File with one command per line.")
    ap.add_argument("--gpus", default="0",
                    help="Comma-separated GPU ids for WORKERS, e.g. 1,2,3.")
    ap.add_argument("--log_dir", default="pool_logs")
    ap.add_argument("--no_skip", action="store_true",
                    help="Re-run jobs whose --save_path already exists.")
    ap.add_argument("--dry_run", action="store_true")

    ap.add_argument("--server_cmd", default=None,
                    help="Judge server command, with a {port} placeholder. One replica is "
                         "started per --server_gpu, all killed at exit.")
    ap.add_argument("--server_gpu", default=None,
                    help="Comma-separated GPU ids for judge REPLICAS, e.g. 0,1,2. The "
                         "judge is ~20x the generator's compute, so it usually wants more "
                         "GPUs than the workers.")
    ap.add_argument("--server_port_base", type=int, default=8003,
                    help="Replica k listens on server_port_base + k.")
    ap.add_argument("--server_timeout", type=float, default=1800.0)

    # --make_jobs helpers
    ap.add_argument("--make_jobs", choices=sorted(MAKERS), default=None)
    ap.add_argument("--out", default="jobs.txt")
    ap.add_argument("--generator", default="Unbabel/TowerInstruct-7B-v0.2")
    ap.add_argument("--comet_model", default="Unbabel/wmt23-cometkiwi-da-xl")
    ap.add_argument("--judge_base_url", default="http://localhost:8003/v1")
    ap.add_argument("--judge_model", default="Qwen/Qwen2.5-32B-Instruct-AWQ")
    ap.add_argument("--language_pair", default="de-en")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_batches", type=int, default=6)
    ap.add_argument("--n_votes", type=int, default=5)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_mem", default="0.55")
    ap.add_argument("--comet_batch_size", type=int, default=64)
    # --- Pref-QUEST-only knobs (no QUEST counterpart; hold these FIXED across runs) ---
    ap.add_argument("--reasoning_tokens", type=int, default=256,
                    help="--judge_reasoning_max_new_tokens. Raise to ~320 with MQM.")
    ap.add_argument("--judge_concurrency", type=int, default=96,
                    help="Concurrent HTTP requests to the judge. Throughput only -- does "
                         "NOT affect results. ~32 per replica is a good rule of thumb.")
    ap.add_argument("--hide_comet", action="store_true",
                    help="Ablation: do NOT show the judge the COMET-QE score.")
    ap.add_argument("--no_task_brief", action="store_true",
                    help="Ablation: drop the task brief + calibrated COMET framing.")
    ap.add_argument("--save_prefix", default="PREF",
                    help="Output dirs are {out_root}/{save_prefix}_b{shard} (or "
                        "_beta{b}_b{shard} for quest_sweep).")
    ap.add_argument("--out_root", default="outputs")
    args = ap.parse_args()

    if args.make_jobs:
        cmds = MAKERS[args.make_jobs](args)
        Path(args.out).write_text("\n".join(cmds) + "\n", encoding="utf-8")
        print(f"wrote {len(cmds)} jobs -> {args.out}")
        return

    if not args.jobs:
        raise SystemExit("--jobs is required (or use --make_jobs to generate one)")

    jobs = load_jobs(args.jobs)
    if not args.no_skip:
        keep = [j for j in jobs if not already_done(j)]
        if len(keep) != len(jobs):
            print(f"[pool] skipping {len(jobs) - len(keep)} already-complete job(s)")
        jobs = keep
    if not jobs:
        print("[pool] nothing to do")
        return

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    print(f"[pool] {len(jobs)} job(s) across {len(gpus)} worker GPU(s): {gpus}")
    if args.dry_run:
        for i, j in enumerate(jobs):
            print(f"  [{i}] {j}")
        return

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    servers: List[subprocess.Popen] = []
    if args.server_cmd:
        if args.server_gpu is None:
            raise SystemExit("--server_cmd requires --server_gpu")
        sgpus = [g.strip() for g in str(args.server_gpu).split(",") if g.strip()]
        for k, sg in enumerate(sgpus):
            port = args.server_port_base + k
            cmd = args.server_cmd.format(port=port, gpu=sg)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=sg,
                       TOKENIZERS_PARALLELISM="false")
            slog = (log_dir / f"server_gpu{sg}_p{port}.log").open("w")
            print(f"[pool] judge replica {k} on GPU {sg}, port {port} "
                  f"(log: {slog.name})", flush=True)
            # own session so we can kill vLLM's whole process tree at the end
            servers.append(subprocess.Popen(shlex.split(cmd), env=env, stdout=slog,
                                            stderr=subprocess.STDOUT,
                                            start_new_session=True))
        urls = [f"http://localhost:{args.server_port_base + k}/v1"
                for k in range(len(sgpus))]
        for p, u in zip(servers, urls):
            wait_for_url(f"{u}/models", args.server_timeout, p)
        joined = ",".join(urls)
        print(f"[pool] all {len(urls)} replica(s) ready.\n"
              f"[pool] pass this to your shards:  --judge_base_url {joined}",
              flush=True)

    q: "queue.Queue[Optional[int]]" = queue.Queue()
    for i in range(len(jobs)):
        q.put(i)
    results: List[Optional[int]] = [None] * len(jobs)
    lock = threading.Lock()
    started = datetime.now()

    def worker(gpu: str) -> None:
        while True:
            try:
                idx = q.get_nowait()
            except queue.Empty:
                return
            cmd = jobs[idx]
            log = log_dir / f"job{idx:03d}_gpu{gpu}.log"
            with lock:
                print(f"[gpu {gpu}] START job {idx}  -> {log}", flush=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu,
                       TOKENIZERS_PARALLELISM="false")
            t0 = time.time()
            with log.open("w") as f:
                f.write(f"# GPU {gpu}\n# {cmd}\n\n")
                f.flush()
                rc = subprocess.call(cmd, shell=True, env=env, stdout=f,
                                     stderr=subprocess.STDOUT)
            results[idx] = rc
            with lock:
                tag = "ok" if rc == 0 else f"FAILED rc={rc}"
                print(f"[gpu {gpu}] {tag}  job {idx}  ({time.time() - t0:.0f}s)  "
                      f"{q.qsize()} left", flush=True)

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for server in servers:
            print(f"[pool] stopping judge replica pid {server.pid}", flush=True)
            try:
                os.killpg(os.getpgid(server.pid), signal.SIGTERM)
                server.wait(timeout=60)
            except Exception:
                try:
                    os.killpg(os.getpgid(server.pid), signal.SIGKILL)
                except Exception:
                    pass

    failed = [i for i, rc in enumerate(results) if rc not in (0, None)]
    print(f"\n[pool] done in {datetime.now() - started}. "
          f"{len(results) - len(failed)}/{len(results)} succeeded.")
    if failed:
        print(f"[pool] failed jobs: {failed}  (see {log_dir}/job*.log)")
        for i in failed:
            print(f"   [{i}] {jobs[i][:120]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
