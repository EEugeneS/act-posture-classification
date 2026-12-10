"""Opt-in scale-down for dedicated, fixed-size ACT Ray Train v2 sweeps."""
import logging
import threading
import time

import ray

LOG = logging.getLogger(__name__)
NAME = "AutoscalingCoordinator"


def validate_scaling(config):
    search = config["search"]
    if "autoscaling" not in search:
        return
    options = search["autoscaling"]
    if not isinstance(options, dict) or set(options) - {"idle_timeout_seconds", "warn_after_seconds"}:
        raise ValueError("Invalid search.autoscaling settings")
    idle, warn = options.get("idle_timeout_seconds", 120), options.get("warn_after_seconds", 600)
    if type(idle) is not int or type(warn) is not int or not 1 <= idle < warn:
        raise ValueError("Require 0 < idle_timeout_seconds < warn_after_seconds")
    r = config["resources"]
    if (not search.get("driver_resource") or not r["use_gpu"] or r["workers"] != 1
            or r.get("trials_per_gpu", 1) != 1 or search["max_concurrent_trials"] < 2
            or search.get("initial_worker_groups", 1) != 1
            or config["data"].get("factory") != "nautilus_training.act_data:act_seven_minute_sequences"):
        raise ValueError("search.autoscaling requires dedicated ACT single-GPU trials, one initial group and a head driver_resource")


def configure_cluster(cluster, search):
    """Apply the same scheduling policy to newly rendered and archived ACT templates."""
    if "autoscaling" not in search:
        return
    worker, = cluster["workerGroupSpecs"]
    head = cluster["headGroupSpec"]
    label = search["driver_resource"]
    import json
    def update(group, count):
        params = group["rayStartParams"]
        resources = params.get("resources", {})
        while isinstance(resources, str):
            resources = json.loads(resources)
        resources.pop(label, None)
        if count:
            resources[label] = count
        if resources:
            params["resources"] = json.dumps(json.dumps(resources))
        else:
            params.pop("resources", None)
    cap = search["max_concurrent_trials"]
    if (not cluster.get("enableInTreeAutoscaling") or cluster["autoscalerOptions"]["version"] != "v2"
            or worker["maxReplicas"] != cap or worker["minReplicas"] != 1):
        raise ValueError("Expected a dedicated, autoscaled single-worker group")
    update(head, cap)
    update(worker, 0)
    cluster["autoscalerOptions"]["idleTimeoutSeconds"] = search["autoscaling"].get("idle_timeout_seconds", 120)
    env = head["template"]["spec"]["containers"][0].setdefault("env", [])
    env[:] = [e for e in env if e["name"] != "ACT_DEDICATED_SWEEP"]
    env.append({"name": "ACT_DEDICATED_SWEEP", "value": "1"})


def _fixed_demand(bundles, label_selectors=None):
    # Fixed Train always creates a real placement group. Duplicate GPU capacity
    # hints can protect an idle node instead of the node hosting that group.
    # Keep nonstandard requests intact. This cluster is exclusive to one sweep.
    if label_selectors or any(b.get("GPU") != 1 or set(b) - {"CPU", "GPU"} for b in bundles):
        from ray.data._internal.cluster_autoscaler.default_autoscaling_coordinator import _default_send_resources_request
        _default_send_resources_request(bundles, label_selectors)


def start_coordinator(search):
    import os
    if os.environ.get("ACT_DEDICATED_SWEEP") != "1" or ray.__version__ != "2.60.0":
        raise RuntimeError("Dedicated ACT scaling requires its KubeRay template and Ray 2.60.0")
    from ray.data._internal.cluster_autoscaler.default_autoscaling_coordinator import _AutoscalingCoordinatorActor
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    node_id = ray.get_runtime_context().get_node_id()
    head = next(n for n in ray.nodes() if n["NodeID"] == node_id)["Resources"]
    if not head.get("node:__internal_head__") or head.get(search["driver_resource"]) != search["max_concurrent_trials"]:
        raise RuntimeError("ACT driver must be on the labeled Ray head")
    # Same name, namespace and lifetime as the pinned Ray version's factory.
    # Train will find this instance via get_if_exists before creating its own.
    coord = ray.remote(num_cpus=0, max_restarts=-1, max_task_retries=-1)(
        _AutoscalingCoordinatorActor
    ).options(name=NAME, namespace=NAME, lifetime="detached",
              scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False)
              ).remote(send_resources_request=_fixed_demand)
    ray.get(coord.__ray_ready__.remote(), timeout=60)
    print("Dedicated ACT autoscaler coordinator ready on head", node_id, flush=True)


def unused_gpu_nodes(status):
    for node in status.active_nodes + status.idle_nodes:
        if node.total_resources().get("GPU", 0) > 0 and node.used_resources().get("GPU", 0) == 0:
            yield node


def watch(search):
    """Diagnose retained GPU pods. Only the native autoscaler may remove them."""
    from ray.autoscaler.v2.sdk import get_cluster_status
    address = ray.get_runtime_context().gcs_address
    stop = threading.Event()
    def run():
        since, warned = {}, set()
        while not stop.wait(60):
            try:
                now = time.monotonic()
                idle = {n.instance_id: n for n in unused_gpu_nodes(get_cluster_status(address, timeout=5))}
                since = {k: since.get(k, now) for k in idle}
                warned.intersection_update(idle)
                for key, node in idle.items():
                    if key not in warned and now - since[key] >= search["autoscaling"].get("warn_after_seconds", 600):
                        LOG.warning("No logical GPU allocation on %s for %.0fs. Ray activity: %s",
                                    key, now - since[key], node.node_activity)
                        warned.add(key)
            except Exception:
                since.clear()
                LOG.warning("ACT idle GPU lookup failed", exc_info=True)
    threading.Thread(target=run, name="act-idle-audit", daemon=True).start()
    return stop
