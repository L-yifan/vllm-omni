import os
import time
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def main() -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    dist.init_process_group(backend="hccl")
    cpu_group = dist.new_group(backend="gloo")

    a = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
    b = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)

    def run_mode(use_gloo: bool, layers: int = 300) -> tuple[float, int]:
        torch.npu.synchronize()
        dist.barrier(group=cpu_group)
        t0 = time.perf_counter()
        hit_count = 0
        for i in range(layers):
            _ = torch.matmul(a, b)
            local_hit = 1 if (i % 6 != 0) else 0
            if use_gloo:
                vote = torch.tensor([local_hit], device="cpu", dtype=torch.int32)
                dist.all_reduce(vote, group=cpu_group)
                agreed = int(vote.item()) == world_size
            else:
                vote = torch.tensor([local_hit], device=device, dtype=torch.int32)
                dist.all_reduce(vote)
                agreed = int(vote.item()) == world_size
            if agreed:
                hit_count += 1
        torch.npu.synchronize()
        return (time.perf_counter() - t0) * 1000.0, hit_count

    for _ in range(2):
        run_mode(False, 50)
        run_mode(True, 50)

    dev_times, gloo_times = [], []
    for _ in range(5):
        dt_d, hc_d = run_mode(False, 300)
        dt_g, hc_g = run_mode(True, 300)
        assert hc_d == hc_g == 250
        dev_times.append(dt_d)
        gloo_times.append(dt_g)

    if rank == 0:
        dev_s, gloo_s = sorted(dev_times), sorted(gloo_times)
        print(
            f"PR12233_TP2_300LAYERS: device_p50={dev_s[2]:.2f}ms (max={dev_s[-1]:.2f}ms) | "
            f"gloo_p50={gloo_s[2]:.2f}ms (max={gloo_s[-1]:.2f}ms) | "
            f"saved_p50={dev_s[2] - gloo_s[2]:.2f}ms ({(1 - gloo_s[2] / dev_s[2]) * 100:.1f}%)"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
