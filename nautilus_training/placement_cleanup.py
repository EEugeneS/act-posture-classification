import logging
import math
import time
from collections import Counter, defaultdict

import ray
from ray._private.state import state
from ray.core.generated.gcs_pb2 import ActorTableData, PlacementGroupTableData
from ray.train.v2._internal.exceptions import WorkerGroupStartupFailedError
from ray.train.v2._internal.execution.callback import WorkerGroupCallback
from ray.util.placement_group import PlacementGroup, remove_placement_group

log = logging.getLogger(__name__)

# Ray 2.60 uses 1000 units of synthetic "bundle" resource per reserved bundle.
_BUNDLE_CAPACITY = 1000
_NIL_NODE = ray.NodeID.nil().binary()


class RetryPlacementCleanup(WorkerGroupCallback):
    """Remove stranded worker reservations before the same controller tries again."""

    def __init__(self):
        self._started = False

    def before_worker_group_start(self, worker_group_context):
        if not self._started:
            self._started = True
            return

        # This callback runs after the old worker group has been torn down and
        # before Ray creates the new placement group, even after startup errors.
        try:
            self._wait_for_previous_groups()
        except WorkerGroupStartupFailedError:
            raise
        except Exception as error:
            raise WorkerGroupStartupFailedError(
                f"Could not verify previous placement groups before retry: {error}"
            ) from error

    def _wait_for_previous_groups(self):
        context = ray.get_runtime_context()
        owner = ray.ActorID.from_hex(context.get_actor_id()).binary()
        job = ray.JobID.from_hex(context.get_job_id()).binary()
        # The public placement-group table omits the creator IDs. Use the
        # controller's GCS record so we can also find groups from failed startup.
        accessor = state._connect_and_get_accessor()
        deadline = time.monotonic() + 10
        requested = set()
        while True:
            remaining = self._owned_groups(accessor, owner, job)
            if not remaining:
                return
            if time.monotonic() >= deadline:
                ids = ", ".join(group.placement_group_id.hex() for group in remaining)
                raise WorkerGroupStartupFailedError(
                    f"Previous placement groups still present after 10s: {ids}. "
                    "Could not confirm they were idle and removed."
                )
            candidates = [group for group in remaining
                          if group.placement_group_id not in requested]
            if candidates:
                available = state.available_resources_per_node()
                occupied = set()
                for record in accessor.get_actor_table(None, None):
                    actor = ActorTableData.FromString(record)
                    if actor.state != ActorTableData.DEAD:
                        if actor.placement_group_id:
                            occupied.add(actor.placement_group_id.hex())
                        for resource in actor.required_resources:
                            _, separator, group_id = resource.rpartition("_group_")
                            if separator:
                                occupied.add(group_id.rsplit("_", 1)[-1])
                for group in candidates:
                    group_id = ray.PlacementGroupID(group.placement_group_id)
                    if (group_id.hex() not in occupied
                            and self._bundles_are_idle(group, available)):
                        remove_placement_group(PlacementGroup(group_id))
                        requested.add(group.placement_group_id)
                        log.warning("Requested removal of idle placement group %s before retry",
                                    group_id.hex())
            time.sleep(0.25)

    @staticmethod
    def _owned_groups(accessor, owner, job):
        groups = []
        for record in accessor.get_placement_group_table():
            group = PlacementGroupTableData.FromString(record)
            if (group.creator_actor_id == owner and group.creator_job_id == job
                    and not group.name and not group.is_detached
                    and group.state != PlacementGroupTableData.REMOVED):
                groups.append(group)
        return groups

    @staticmethod
    def _bundles_are_idle(group, available):
        if group.state not in (PlacementGroupTableData.PENDING,
                               PlacementGroupTableData.CREATED,
                               PlacementGroupTableData.RESCHEDULING):
            return False
        required_by_node = defaultdict(Counter)
        for bundle in group.bundles:
            if not bundle.node_id or bundle.node_id == _NIL_NODE:
                if group.state == PlacementGroupTableData.CREATED:
                    return False
                continue
            required = required_by_node[bundle.node_id.hex()]
            required.update(bundle.unit_resources)
            required["bundle"] += _BUNDLE_CAPACITY
        if not required_by_node and group.state != PlacementGroupTableData.PENDING:
            return False
        suffix = f"_group_{group.placement_group_id.hex()}"
        return all(
            math.isclose(available.get(node, {}).get(resource + suffix, 0), quantity,
                         rel_tol=0, abs_tol=1e-6)
            for node, required in required_by_node.items()
            for resource, quantity in required.items()
            if quantity > 0
        )
