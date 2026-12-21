"""Clean alternating A/B benchmark for resident component pre-placement on Ascend A3.

Measures complete startup cgroup memory time-series (anonymous total_rss,
reclaimable total_cache, total memory.usage_in_bytes, and memory.limit_in_bytes),
cold-start readiness time, server `Model loading took ...` log lines, dual-die
HBM usage, and unmodified raw server-returned 1024x1024 PNG outputs for exact
byte-for-byte parity verification under identical vllm serve --omni arguments.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

MODEL_DIR = "/workspace/models/MiniMax-H3-Image"
HOST = "127.0.0.1"
PORT = 18091
OUT_ROOT = pathlib.Path("/workspace/work/pr_cand_a/bench_out_v2")
IMAGE_SIZE = "1024x1024"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

PROMPTS = [
    (
        "p1_riverside",
        "A cinematic wide-angle photograph of a quiet rain-washed old riverside street at twilight, "
        "warm lanterns reflecting on wet cobblestones, crisp architectural details, ultra-detailed photography",
        42,
    ),
    (
        "p2_coral",
        "Vibrant underwater coral reef teeming with tropical fish and sunbeams piercing clear turquoise "
        "ocean water, sharp natural lighting, photorealistic marine documentary photography",
        108,
    ),
]


def read_cgroup_mem_mib() -> dict[str, float]:
    res = {
        "total_rss_mib": 0.0,
        "total_cache_mib": 0.0,
        "usage_mib": 0.0,
        "limit_mib": 0.0,
    }
    stat_path = pathlib.Path("/sys/fs/cgroup/memory/memory.stat")
    if stat_path.exists():
        for line in stat_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in ("total_rss", "total_cache"):
                res[f"{parts[0]}_mib"] = int(parts[1]) / (1024.0 * 1024.0)
    usage_path = pathlib.Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if usage_path.exists():
        res["usage_mib"] = int(usage_path.read_text().strip()) / (1024.0 * 1024.0)
    limit_path = pathlib.Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if limit_path.exists():
        res["limit_mib"] = int(limit_path.read_text().strip()) / (1024.0 * 1024.0)
    return res


def read_npu_hbm_mib() -> list[int]:
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
    except Exception:
        return []
    hbms: list[int] = []
    for ln in out.splitlines():
        if "65536" in ln:
            nums = re.findall(r"(\d+)\s*/\s*65536", ln)
            for n in nums:
                hbms.append(int(n))
    return hbms


def wait_for_ready_and_sample(
    proc: subprocess.Popen[str],
    t0: float,
    timeout_sec: float = 1200.0,
) -> dict[str, object]:
    peak_rss = 0.0
    peak_usage = 0.0
    peak_cache = 0.0
    limit_mib = 0.0
    peak_hbm: list[int] = []
    samples: list[dict[str, object]] = []
    ready = False
    exit_code: int | None = None
    last_sample_t = 0.0

    url = f"http://{HOST}:{PORT}/v1/models"
    while time.perf_counter() - t0 < timeout_sec:
        rc = proc.poll()
        mem = read_cgroup_mem_mib()
        peak_rss = max(peak_rss, mem["total_rss_mib"])
        peak_usage = max(peak_usage, mem["usage_mib"])
        peak_cache = max(peak_cache, mem["total_cache_mib"])
        if mem["limit_mib"] > 0:
            limit_mib = mem["limit_mib"]
        now = time.perf_counter()
        if now - last_sample_t >= 2.0 or not samples:
            hbms = read_npu_hbm_mib()
            if hbms:
                if not peak_hbm:
                    peak_hbm = list(hbms)
                else:
                    peak_hbm = [max(a, b) for a, b in zip(peak_hbm, hbms)]
            last_sample_t = now
            samples.append(
                {
                    "t_sec": round(now - t0, 1),
                    "rss_mib": round(mem["total_rss_mib"], 1),
                    "cache_mib": round(mem["total_cache_mib"], 1),
                    "usage_mib": round(mem["usage_mib"], 1),
                    "hbm_mib": hbms,
                }
            )

        if rc is not None:
            exit_code = rc
            break

        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except (urllib.error.URLError, TimeoutError, OSError):
            pass

        time.sleep(0.5)

    ready_sec = round(time.perf_counter() - t0, 2)
    final_mem = read_cgroup_mem_mib()
    final_hbm = read_npu_hbm_mib()
    samples.append(
        {
            "t_sec": ready_sec,
            "rss_mib": round(final_mem["total_rss_mib"], 1),
            "cache_mib": round(final_mem["total_cache_mib"], 1),
            "usage_mib": round(final_mem["usage_mib"], 1),
            "hbm_mib": final_hbm,
        }
    )
    return {
        "ready": ready,
        "exit_code": exit_code,
        "ready_sec": ready_sec,
        "cgroup_limit_gib": round(limit_mib / 1024.0, 2),
        "startup_peak_total_rss_mib": round(peak_rss, 1),
        "startup_peak_total_rss_gib": round(peak_rss / 1024.0, 2),
        "startup_min_anon_headroom_gib": round((limit_mib - peak_rss) / 1024.0, 2) if limit_mib > 0 else None,
        "startup_peak_usage_mib": round(peak_usage, 1),
        "startup_peak_cache_mib": round(peak_cache, 1),
        "post_ready_total_rss_mib": round(final_mem["total_rss_mib"], 1),
        "post_ready_total_rss_gib": round(final_mem["total_rss_mib"] / 1024.0, 2),
        "startup_peak_hbm_mib": peak_hbm,
        "post_ready_hbm_mib": final_hbm,
        "samples_count": len(samples),
        "samples": samples,
    }


def generate_images(out_dir: pathlib.Path, label: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    url = f"http://{HOST}:{PORT}/v1/images/generations"
    for pid, prompt, seed in PROMPTS:
        payload = {
            "model": "MiniMax-H3-Image",
            "prompt": prompt,
            "size": IMAGE_SIZE,
            "n": 1,
            "num_inference_steps": 6,
            "guidance_scale": 1.0,
            "seed": seed,
            "generator_device": "cpu",
            "response_format": "b64_json",
            "output_format": "png",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed = round(time.perf_counter() - t0, 3)

        b64_str = body["data"][0]["b64_json"]
        png_bytes = base64.b64decode(b64_str)
        sha256 = hashlib.sha256(png_bytes).hexdigest()
        raw_path = out_dir / f"{label}_{pid}_raw_1024.png"
        raw_path.write_bytes(png_bytes)

        with Image.open(io.BytesIO(png_bytes)) as img:
            w, h = img.size

        mem = read_cgroup_mem_mib()
        hbm = read_npu_hbm_mib()
        records.append(
            {
                "id": pid,
                "prompt": prompt,
                "seed": seed,
                "size": f"{w}x{h}",
                "elapsed_sec": elapsed,
                "png_bytes": len(png_bytes),
                "sha256": sha256,
                "raw_png": raw_path.name,
                "post_gen_total_rss_gib": round(mem["total_rss_mib"] / 1024.0, 2),
                "post_gen_usage_gib": round(mem["usage_mib"] / 1024.0, 2),
                "post_gen_cache_gib": round(mem["total_cache_mib"] / 1024.0, 2),
                "post_gen_hbm_mib": hbm,
            }
        )
        print(
            f"[{label}] {pid}: {w}x{h} {elapsed}s bytes={len(png_bytes)} "
            f"sha256={sha256[:16]} rss={records[-1]['post_gen_total_rss_gib']}GiB",
            flush=True,
        )
    return records


def run_one(label: str) -> dict[str, object]:
    out_dir = OUT_ROOT / label
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "server.log"

    env = os.environ.copy()
    if "PYTHONPATH" in env:
        clean_pp = [p for p in env["PYTHONPATH"].split(":") if p and "02_submission" not in p]
        if clean_pp:
            env["PYTHONPATH"] = ":".join(clean_pp)
        else:
            env.pop("PYTHONPATH", None)
    env["PATH"] = f"/usr/local/python3.12.16/bin:/usr/local/bin:{env.get('PATH', '')}"
    env["HF_HOME"] = "/workspace/cache/hf"
    env["VLLM_CACHE_ROOT"] = "/workspace/cache/vllm"
    env["TRITON_CACHE_DIR"] = "/workspace/cache/triton"
    env["ASCEND_CACHE_PATH"] = "/workspace/cache/ascend"
    env["TORCH_EXTENSIONS_DIR"] = "/workspace/cache/torch_ext"
    env["TMPDIR"] = "/workspace/cache/tmp"
    env["MINDIE_SD_FA_TYPE"] = "ascend_laser_attention"
    for p in (
        env["HF_HOME"],
        env["VLLM_CACHE_ROOT"],
        env["TRITON_CACHE_DIR"],
        env["ASCEND_CACHE_PATH"],
        env["TORCH_EXTENSIONS_DIR"],
        env["TMPDIR"],
    ):
        pathlib.Path(p).mkdir(parents=True, exist_ok=True)

    cmd = [
        "/usr/local/python3.12.16/bin/vllm",
        "serve",
        MODEL_DIR,
        "--omni",
        "--served-model-name",
        "MiniMax-H3-Image",
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--trust-remote-code",
        "--init-timeout",
        "1800",
        "--stage-init-timeout",
        "1800",
        "--num-gpus",
        "2",
        "--tensor-parallel-size",
        "2",
        "--usp",
        "1",
        "--ring",
        "1",
        "--text-encoder-tp-size",
        "2",
        "--vae-use-tiling",
        "--diffusion-offload-config",
        '{"mode":"layer","components":["text_encoder"],"layer_options":{"text_encoder":{"weight_transfer":"rank-local"}}}',
        "--diffusion-attention-backend",
        "FLASH_ATTN",
    ]

    print(f"[{label}] Launching clean vllm serve...", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        try:
            startup = wait_for_ready_and_sample(proc, t0)
            images: list[dict[str, object]] = []
            if startup["ready"]:
                images = generate_images(out_dir, label)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=10)
            time.sleep(5.0)

    log_txt = ANSI_RE.sub("", log_path.read_text(encoding="utf-8", errors="ignore"))
    model_load_lines = [ln.strip() for ln in log_txt.splitlines() if "Model loading took" in ln]
    preplace_lines = [ln.strip() for ln in log_txt.splitlines() if "Pre-placed resident component" in ln]

    summary = {
        "label": label,
        "startup": startup,
        "model_load_lines": model_load_lines,
        "preplace_lines": preplace_lines,
        "images": images,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = dict(summary)
    compact["startup"] = {k: v for k, v in startup.items() if k != "samples"}
    print(json.dumps(compact, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run_one(sys.argv[1])
