#!/usr/bin/env python3
"""Exercise verl's exact three-node RayWorkerGroup and CPU Gloo setup."""
import inspect
import json
import os
import socket
from pathlib import Path

import ray
import torch.distributed as dist
import torch

from verl.single_controller.base.worker import Worker
from verl.single_controller.ray import base
from verl.single_controller.ray.base import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup


@ray.remote
class DiagnosticActor(Worker):
    def distributed_smoke(self):
        rank = int(os.environ["RANK"])
        master = os.environ["MASTER_ADDR"]
        result = {
            "hostname": socket.gethostname(),
            "rank": rank,
            "world_size": int(os.environ["WORLD_SIZE"]),
            "master_addr": master,
            "master_port": os.environ["MASTER_PORT"],
            "gloo_ifname": os.environ.get("GLOO_SOCKET_IFNAME"),
            "nccl_ifname": os.environ.get("NCCL_SOCKET_IFNAME"),
            "base_file": inspect.getfile(base),
            "nodeid_patch_loaded": "Resolve the actual node manager address" in Path(inspect.getfile(base)).read_text(),
        }
        assert master not in {"127.0.0.1", "localhost", "::1"}, result
        assert result["gloo_ifname"] not in {None, "lo"}, result
        assert result["nccl_ifname"] == result["gloo_ifname"], result
        dist.init_process_group(backend="gloo", init_method="env://")
        value = torch.tensor(rank + 1)
        dist.all_reduce(value)
        assert value.item() == 6, value.item()
        dist.barrier()
        dist.destroy_process_group()
        result["all_reduce"] = value.item()
        return result


def main():
    ray.init(address="auto")
    driver = {
        "base_file": inspect.getfile(base),
        "nodeid_patch_loaded": "Resolve the actual node manager address" in Path(inspect.getfile(base)).read_text(),
    }
    print("DRIVER", json.dumps(driver), flush=True)
    pool = RayResourcePool(process_on_nodes=[1, 1, 1], use_gpu=False, max_colocate_count=1)
    group = RayWorkerGroup(
        resource_pool=pool,
        ray_cls_with_init=RayClassWithInitArgs(cls=DiagnosticActor),
        name_prefix="three_node_gloo_diagnostic",
        device_name="cpu",
    )
    results = group.execute_all_sync("distributed_smoke")
    print("WORKER_RESULTS", json.dumps(results, indent=2), flush=True)
    assert len(results) == 3
    assert len({r["hostname"] for r in results}) == 3
    ray.shutdown()


if __name__ == "__main__":
    main()
