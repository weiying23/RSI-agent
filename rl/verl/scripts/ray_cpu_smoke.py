#!/usr/bin/env python3
"""Run one CPU task on every alive Ray node and print cluster identity."""
import json
import socket

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


def main():
    ray.init(address='auto')
    nodes = [node for node in ray.nodes() if node['Alive']]
    remote = ray.remote(num_cpus=0.01)(lambda: socket.gethostname())
    refs = [
        remote.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node['NodeID'], soft=False)).remote()
        for node in nodes
    ]
    result = {'alive_nodes': len(nodes), 'hostnames': ray.get(refs)}
    print(json.dumps(result, sort_keys=True))
    assert len(nodes) == 3, result
    ray.shutdown()


if __name__ == '__main__':
    main()
