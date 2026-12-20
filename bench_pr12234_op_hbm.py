import math
import os
import time
import torch
import torch_npu  # noqa: F401
from mindiesd import attention_forward
from vllm_omni.diffusion.attention.backends import flash_attn as fa_mod


def old_path(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, inp_scale: float) -> torch.Tensor:
    preserve = inp_scale > 1.0
    qq, kk, vv = (q / inp_scale, k / inp_scale, v / inp_scale) if preserve else (q, k, v)
    sc = sm_scale * (inp_scale**2 if preserve else 1.0)
    out = attention_forward(
        qq, kk, vv, attn_mask=None, opt_mode="manual", op_type="fused_attn_score", layout="BNSD", scale=sc
    )
    return out * inp_scale if preserve else out


def bench(fn, warmup: int = 3, iters: int = 15):
    for _ in range(warmup):
        _ = fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return out, times[len(times) // 2], times[-1]


def main() -> None:
    os.environ["MINDIE_SD_FA_TYPE"] = "ascend_laser_attention"
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(42)

    sm_scale = 1.0 / math.sqrt(128)
    scale_256 = sm_scale * (256.0**2)
    impls = []
    for _ in range(50):
        inst = fa_mod.FlashAttentionImpl.__new__(fa_mod.FlashAttentionImpl)
        inst.softmax_scale = sm_scale
        impls.append(inst)

    q = torch.randn(1, 16384, 21, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 16384, 21, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 16384, 21, 128, device=device, dtype=torch.bfloat16)

    _ = old_path(q, k, v, sm_scale, 256.0)
    torch.npu.empty_cache()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(device)
    base_alloc = torch.npu.memory_allocated(device)
    for _ in impls:
        _ = old_path(q, k, v, sm_scale, 256.0)
    torch.npu.synchronize()
    old_peak_mb = (torch.npu.max_memory_allocated(device) - base_alloc) / (1024**2)
    old_end_mb = (torch.npu.memory_allocated(device) - base_alloc) / (1024**2)

    fa_mod._ASCEND_LASER_SCRATCH_POOL.clear()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(device)
    base_alloc2 = torch.npu.memory_allocated(device)
    for inst in impls:
        _ = inst._try_direct_laser_attention_npu(q, k, v, scale=scale_256, input_scale=256.0)
    torch.npu.synchronize()
    new_peak_mb = (torch.npu.max_memory_allocated(device) - base_alloc2) / (1024**2)
    new_end_mb = (torch.npu.memory_allocated(device) - base_alloc2) / (1024**2)
    print(
        f"50-LAYER HBM (16384, H=21, scale=256): old_peak=+{old_peak_mb:.1f} MiB (retained={old_end_mb:.1f} MiB) | "
        f"new_peak=+{new_peak_mb:.1f} MiB (retained={new_end_mb:.1f} MiB) | "
        f"pool_entries={len(fa_mod._ASCEND_LASER_SCRATCH_POOL)}"
    )

    cases = [
        (4096, 4096, 21, 128, 1.0, 1.0),
        (4096, 4096, 21, 128, 16.0, 1.0),
        (4096, 4096, 21, 128, 256.0, 1.0),
        (16384, 16384, 21, 128, 1.0, 1.0),
        (16384, 16384, 21, 128, 256.0, 1.0),
        (16384, 16384, 21, 128, 256.0, 4.0),
        (16448, 16448, 21, 128, 256.0, 1.0),
    ]
    inst0 = impls[0]
    for sq, sk, h, d, inp_scale, std in cases:
        q = (torch.randn(1, sq, h, d, device=device, dtype=torch.float32) * std).to(torch.bfloat16)
        k = (torch.randn(1, sk, h, d, device=device, dtype=torch.float32) * std).to(torch.bfloat16)
        v = (torch.randn(1, sk, h, d, device=device, dtype=torch.float32) * std).to(torch.bfloat16)
        sc = sm_scale * (inp_scale**2 if inp_scale > 1.0 else 1.0)
        out_old, old_p50, old_max = bench(lambda: old_path(q, k, v, sm_scale, inp_scale))
        fast = inst0._try_direct_laser_attention_npu(q, k, v, scale=sc, input_scale=inp_scale)
        if fast is None:
            print(f"({sq},{sk},{h}) scale={inp_scale} std={std}: old={old_p50:.3f}/{old_max:.3f}ms new=bypass")
        else:
            out_new, new_p50, new_max = bench(
                lambda: inst0._try_direct_laser_attention_npu(q, k, v, scale=sc, input_scale=inp_scale)
            )
            diff = (out_old.float() - out_new.float()).abs()
            eq = (out_old == out_new).float().mean().item() * 100.0
            print(
                f"({sq},{sk},{h}) scale={inp_scale} std={std}: old={old_p50:.3f}/{old_max:.3f}ms "
                f"new={new_p50:.3f}/{new_max:.3f}ms max_abs={diff.max().item():.6f} eq={eq:.2f}%"
            )


if __name__ == "__main__":
    main()
