"""Ascend/MoonEP rank planner adapter. Diagnostic materialization is explicit."""
from functools import cached_property
import hashlib
import pickle

import torch
import torch.distributed as dist

from deep_ep._store import StoreGroup
from .balancing_plan import _proportional_source_quota, _source_quota, plan_from_quota
from .validation import collective_check


def rank_agreement(group, stage, error, signature=None):
    if isinstance(group, StoreGroup) or dist.get_backend(group) != "gloo":
        return collective_check(group, stage, error, signature)
    # Every stage uses the same wire shape. On mismatch all peers take the
    # diagnostic path, including peers that had no local failure.
    digest = hashlib.sha256(pickle.dumps((stage, signature), protocol=4)).digest()
    row = torch.tensor([int(error is not None), *digest], dtype=torch.uint8)
    rows = [torch.empty_like(row) for _ in range(dist.get_world_size(group))]
    dist.all_gather(rows, row, group=group)
    if any(r[0].item() or not torch.equal(r, row) for r in rows):
        collective_check(group, stage, error, (stage, signature))


class DeviceRankPlan:
    def __init__(self, physical_ids, mapping, work, home, capacity, proportional=False):
        self.physical_ids = physical_ids
        self.mapping = mapping
        self._work = work
        self._quota_fn = _proportional_source_quota if proportional else _source_quota
        self._home = home
        self._capacity = capacity
        status = work[-8:].cpu().tolist()
        if min(status) < 0:
            raise ValueError("MoonEP allocation requires more replica slots than available")
        self.is_identity = not any(status)

    @cached_property
    def snapshot(self):
        """Materialize host diagnostics only for an explicit reader."""
        e = 8 * self._home
        # RankWorkspace contains sources[8,E], prefix[E], balance[8], transfers[8,8], alloc[8,E].
        sources = self._work[:8 * e].reshape(8, e).cpu().numpy()
        begin = 9 * e + 72
        alloc = self._work[begin:begin + 8 * e].reshape(8, e).cpu().numpy()
        copies = self.mapping[:, self._home:].contiguous().cpu().numpy()
        return plan_from_quota(sources, copies, self._quota_fn(sources, alloc.T),
                               home_experts=self._home, max_recv_tokens=self._capacity)
