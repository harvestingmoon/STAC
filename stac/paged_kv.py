# Copyright (c) 2026 STAC Authors. All rights reserved.
"""
PagedKVStore: page-granular streaming KV store with a pinned host backing tier
and a bounded HBM page pool.

Each managed layer owns a contiguous pinned host tensor [H, capacity_tokens, D]
for K and V. HBM holds at most `hbm_pages` pages (shared across layers) in
slots [hbm_pages, H, page_size, D]; the page table maps (layer, page) -> slot
and LRU order drives eviction. Reads assemble the requested token range with
async H2D page fetches on a side CUDA stream, and expose a `prefetch` hook so
the next layer's pages can be fetched while the current layer's attention runs.
"""
from collections import OrderedDict
import logging
import time

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class PagedKVStore:
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 capacity_tokens: int, dtype: torch.dtype = torch.bfloat16,
                 device=None, page_size: int = 256, hbm_pages=None,
                 gpu_only: bool = False):
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.capacity_tokens = int(capacity_tokens)
        self.dtype = dtype
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.page_size = int(page_size)
        assert self.page_size > 0
        self.elem_bytes = torch.finfo(dtype).bits // 8
        self._is_cuda = self.device.type == "cuda"
        self.gpu_only = bool(gpu_only)

        self.pages_per_layer = (self.capacity_tokens + self.page_size - 1) // self.page_size
        if hbm_pages is None:
            hbm_pages = self.num_layers * self.pages_per_layer
        self.hbm_pages = int(hbm_pages)
        assert self.hbm_pages >= 1

        # HBM page pool: one slot per resident page.
        self.k_pool = torch.empty(self.hbm_pages, self.num_heads, self.page_size,
                                  self.head_dim, dtype=dtype, device=self.device)
        self.v_pool = torch.empty_like(self.k_pool)
        self._free_slots = list(range(self.hbm_pages - 1, -1, -1))

        # Per-layer state.
        self._len = [0] * self.num_layers
        self.page_table = {}          # layer -> {page_id: hbm_slot}
        self._lru = OrderedDict()     # (layer, page) -> slot, oldest first
        self._inflight = {}           # (layer, page) -> Event (or None on CPU)
        self._prefetched = set()      # (layer, page) issued by prefetch()
        self._k_host = {}
        self._v_host = {}
        self._write_event = {}

        if self._is_cuda:
            self.stream = torch.cuda.Stream(device=self.device)
        else:
            self.stream = None

        # Telemetry.
        self.page_faults = 0
        self.prefetch_hits = 0
        self.prefetch_requests = 0
        self.bytes_copied = 0
        self._stall_ms = 0.0

    # ---- telemetry ----
    def stats(self):
        return dict(
            pages_resident=len(self._lru),
            page_faults=self.page_faults,
            prefetch_hits=self.prefetch_hits,
            prefetch_requests=self.prefetch_requests,
            bytes_copied=self.bytes_copied,
            stall_ms=self._stall_ms,
            hbm_pages=self.hbm_pages,
            page_size=self.page_size,
        )

    def _page_bytes(self, n_tokens):
        return 2 * self.num_heads * n_tokens * self.head_dim * self.elem_bytes

    def _wait(self, event):
        if event is None:
            return
        if self._is_cuda:
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            cur = torch.cuda.current_stream(self.device)
            t0.record(cur)
            cur.wait_event(event)
            t1.record(cur)
            t1.synchronize()
            self._stall_ms += float(t0.elapsed_time(t1))
        else:
            event.synchronize()

    # ---- host backing ----
    def _ensure_host(self, layer):
        if layer not in self._k_host:
            shape = (self.num_heads, self.capacity_tokens, self.head_dim)
            try:
                k = torch.empty(shape, dtype=self.dtype, device="cpu",
                                pin_memory=self._is_cuda)
                v = torch.empty(shape, dtype=self.dtype, device="cpu",
                                pin_memory=self._is_cuda)
            except RuntimeError:
                k = torch.empty(shape, dtype=self.dtype, device="cpu")
                v = torch.empty(shape, dtype=self.dtype, device="cpu")
                if self._is_cuda:
                    k = k.pin_memory()
                    v = v.pin_memory()
            self._k_host[layer] = k
            self._v_host[layer] = v
            self.page_table.setdefault(layer, {})

    # ---- slot allocation / eviction ----
    def _alloc_slot(self, layer, page, protect):
        if self._free_slots:
            return self._free_slots.pop()
        victim = None
        for key in list(self._lru.keys()):
            if key in protect or key in self._inflight:
                continue
            victim = key
            break
        if victim is None:
            # All non-protected pages are in flight: wait one out.
            for key in list(self._lru.keys()):
                if key in protect:
                    continue
                ev = self._inflight.pop(key, None)
                if ev is not None:
                    self._wait(ev)
                self._prefetched.discard(key)
                victim = key
                break
        if victim is None:
            return None
        slot = self._lru.pop(victim)
        vl, vp = victim
        self.page_table.get(vl, {}).pop(vp, None)
        self._prefetched.discard(victim)
        return slot

    def _issue_h2d(self, items, wait_main=True):
        """items: list of (layer, page, slot). Copies host pages into HBM slots.

        Returns an Event (cuda) or None (cpu). Non-blocking wrt host on CUDA.
        """
        ps = self.page_size
        total_tokens = 0
        if self._is_cuda:
            main_ev = None
            if wait_main:
                main_ev = torch.cuda.Event()
                main_ev.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                if main_ev is not None:
                    self.stream.wait_event(main_ev)
                for layer, page, slot in items:
                    we = self._write_event.get(layer)
                    if we is not None:
                        self.stream.wait_event(we)
                    start = page * ps
                    end = min(start + ps, self._len[layer])
                    n = end - start
                    if n <= 0:
                        continue
                    # wait_event above only needs to happen once per layer, but
                    # re-waiting is a no-op and keeps this loop simple.
                    self.k_pool[slot, :, :n, :].copy_(
                        self._k_host[layer][:, start:end, :], non_blocking=True)
                    self.v_pool[slot, :, :n, :].copy_(
                        self._v_host[layer][:, start:end, :], non_blocking=True)
                    total_tokens += n
                ev = torch.cuda.Event()
                ev.record(self.stream)
            self.bytes_copied += self._page_bytes(total_tokens)
            return ev
        else:
            for layer, page, slot in items:
                start = page * ps
                end = min(start + ps, self._len[layer])
                n = end - start
                if n <= 0:
                    continue
                self.k_pool[slot, :, :n, :].copy_(self._k_host[layer][:, start:end, :])
                self.v_pool[slot, :, :n, :].copy_(self._v_host[layer][:, start:end, :])
                total_tokens += n
            self.bytes_copied += self._page_bytes(total_tokens)
            return None

    # ---- write path ----
    @torch.no_grad()
    def append_kv(self, key_states, value_states, layer_idx: int):
        """KVManager.append_kv-compatible write: key/value [B,H,T_new,D]."""
        if key_states.dim() == 4:
            assert key_states.shape[0] == 1
            k = key_states[0]
            v = value_states[0]
        else:
            k, v = key_states, value_states
        H, T_new, D = k.shape
        assert H == self.num_heads and D == self.head_dim
        start = self._len[layer_idx]
        end = start + T_new
        if end > self.capacity_tokens:
            raise RuntimeError(
                f"PagedKVStore overflow layer={layer_idx}: {end} > {self.capacity_tokens}")

        if not self.gpu_only:
            self._ensure_host(layer_idx)
            kh = self._k_host[layer_idx]
            vh = self._v_host[layer_idx]
            kh[:, start:end, :].copy_(k, non_blocking=self._is_cuda)
            vh[:, start:end, :].copy_(v, non_blocking=self._is_cuda)
            self.bytes_copied += self._page_bytes(T_new)
            if self._is_cuda:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(self.device))
                self._write_event[layer_idx] = ev
        else:
            kh = vh = None

        ps = self.page_size
        p0, p1 = start // ps, (end - 1) // ps
        table = self.page_table.setdefault(layer_idx, {})
        for p in range(p0, p1 + 1):
            tok_s = max(start, p * ps)
            tok_e = min(end, (p + 1) * ps)
            key = (layer_idx, p)
            if p in table:
                slot = table[p]
                off = tok_s - p * ps
                n = tok_e - tok_s
                if self.gpu_only:
                    self.k_pool[slot, :, off:off + n, :].copy_(
                        k[:, tok_s - start:tok_e - start, :], non_blocking=self._is_cuda)
                    self.v_pool[slot, :, off:off + n, :].copy_(
                        v[:, tok_s - start:tok_e - start, :], non_blocking=self._is_cuda)
                else:
                    self.k_pool[slot, :, off:off + n, :].copy_(
                        kh[:, tok_s:tok_e, :], non_blocking=self._is_cuda)
                    self.v_pool[slot, :, off:off + n, :].copy_(
                        vh[:, tok_s:tok_e, :], non_blocking=self._is_cuda)
                self._lru.move_to_end(key)
            elif self._free_slots:
                # "if room": only place into a free slot on the write path.
                slot = self._free_slots.pop()
                table[p] = slot
                self._lru[key] = slot
                # Copy the full existing prefix of the page from host (new pages
                # start at token 0, but a reopened last page after eviction may
                # already hold older tokens in host).
                page_start = p * ps
                n = tok_e - page_start
                if self.gpu_only:
                    # new page: its content is the new tokens [page_start, tok_e)
                    self.k_pool[slot, :, :n, :].copy_(
                        k[:, page_start - start:tok_e - start, :], non_blocking=self._is_cuda)
                    self.v_pool[slot, :, :n, :].copy_(
                        v[:, page_start - start:tok_e - start, :], non_blocking=self._is_cuda)
                else:
                    self.k_pool[slot, :, :n, :].copy_(
                        kh[:, page_start:tok_e, :], non_blocking=self._is_cuda)
                    self.v_pool[slot, :, :n, :].copy_(
                        vh[:, page_start:tok_e, :], non_blocking=self._is_cuda)
        self._len[layer_idx] = end

    # ---- prefetch hook ----
    def prefetch(self, page_ids, layer=None):
        """Schedule async H2D for pages. page_ids: iterable of (layer, page)
        tuples, or ints when `layer` is given. Returns #pages scheduled."""
        if layer is not None:
            reqs = [(int(layer), int(p)) for p in page_ids]
        else:
            reqs = [(int(l), int(p)) for l, p in page_ids]
        self.prefetch_requests += len(reqs)
        ps = self.page_size
        items = []
        protect = set()
        for l, p in reqs:
            if l < 0 or l >= self.num_layers:
                continue
            if p * ps >= self._len[l]:
                continue
            key = (l, p)
            table = self.page_table.setdefault(l, {})
            if p in table:
                protect.add(key)
                self._lru.move_to_end(key)
                continue
            slot = self._alloc_slot(l, p, protect)
            if slot is None:
                continue
            table[p] = slot
            self._lru[key] = slot
            protect.add(key)
            items.append((l, p, slot))
        if not items:
            return 0
        ev = self._issue_h2d(items)
        for l, p, slot in items:
            key = (l, p)
            self._inflight[key] = ev
            self._prefetched.add(key)
        return len(items)

    # ---- read path ----
    def _ensure_and_copy_page(self, layer, p, Kbuf, Vbuf):
        key = (layer, p)
        table = self.page_table.setdefault(layer, {})
        if p in table:
            slot = table[p]
            self._lru.move_to_end(key)
            if key in self._inflight:
                ev = self._inflight.pop(key)
                self._wait(ev)
                if key in self._prefetched:
                    self._prefetched.discard(key)
                    self.prefetch_hits += 1
            elif key in self._prefetched:
                self._prefetched.discard(key)
                self.prefetch_hits += 1
        else:
            self._prefetched.discard(key)
            slot = self._alloc_slot(layer, p, set())
            if slot is None:
                raise RuntimeError("PagedKVStore: no evictable HBM slot")
            table[p] = slot
            self._lru[key] = slot
            self.page_faults += 1
            ev = self._issue_h2d([(layer, p, slot)])
            if ev is not None:
                self._wait(ev)
        ps = self.page_size
        n = min(ps, self._len[layer] - p * ps)
        Kbuf[:, p * ps:p * ps + n, :].copy_(self.k_pool[slot, :, :n, :])
        Vbuf[:, p * ps:p * ps + n, :].copy_(self.v_pool[slot, :, :n, :])

    @torch.no_grad()
    def read_kv(self, layer_idx: int, T=None, stride_tokens=None):
        """Assemble K, V [H, T, D] for tokens [0, T) of a layer."""
        if T is None:
            T = self._len[layer_idx]
        if T <= 0:
            shape = (self.num_heads, 0, self.head_dim)
            return (torch.empty(shape, dtype=self.dtype, device=self.device),
                    torch.empty(shape, dtype=self.dtype, device=self.device))
        self._ensure_host(layer_idx)
        ps = self.page_size
        npages = (T + ps - 1) // ps
        if stride_tokens is not None:
            K = torch.empty_strided((self.num_heads, T, self.head_dim),
                                    (stride_tokens * self.head_dim, self.head_dim, 1),
                                    dtype=self.dtype, device=self.device)
            V = torch.empty_strided((self.num_heads, T, self.head_dim),
                                    (stride_tokens * self.head_dim, self.head_dim, 1),
                                    dtype=self.dtype, device=self.device)
        else:
            K = torch.empty((self.num_heads, T, self.head_dim),
                            dtype=self.dtype, device=self.device)
            V = torch.empty_like(K)

        table = self.page_table.setdefault(layer_idx, {})
        if self.hbm_pages < npages:
            # Budget cannot hold one layer's full working set: stream page by page.
            for p in range(npages):
                self._ensure_and_copy_page(layer_idx, p, K, V)
            return K, V

        # Batch path: fault all missing pages in one async burst, then copy.
        protect = {(layer_idx, p) for p in range(npages) if p in table}
        items = []
        for p in range(npages):
            key = (layer_idx, p)
            if p in table:
                continue
            slot = self._alloc_slot(layer_idx, p, protect)
            if slot is None:
                break
            table[p] = slot
            self._lru[key] = slot
            protect.add(key)
            items.append((layer_idx, p, slot))
            self._prefetched.discard(key)
        if items:
            self.page_faults += len(items)
            ev = self._issue_h2d(items)
            if ev is not None:
                self._wait(ev)
            for l, p, slot in items:
                self._inflight.pop((l, p), None)

        for p in range(npages):
            key = (layer_idx, p)
            if p not in table:
                # Fallback if a slot could not be allocated above.
                self._ensure_and_copy_page(layer_idx, p, K, V)
                continue
            slot = table[p]
            self._lru.move_to_end(key)
            if key in self._inflight:
                ev = self._inflight.pop(key)
                self._wait(ev)
                if key in self._prefetched:
                    self._prefetched.discard(key)
                    self.prefetch_hits += 1
            elif key in self._prefetched:
                self._prefetched.discard(key)
                self.prefetch_hits += 1
            n = min(ps, T - p * ps)
            K[:, p * ps:p * ps + n, :].copy_(self.k_pool[slot, :, :n, :])
            V[:, p * ps:p * ps + n, :].copy_(self.v_pool[slot, :, :n, :])
        return K, V

    @torch.no_grad()
    def decode_sparse_attn(self, query_states: torch.Tensor, layer_idx: int,
                           T=None, prefetch_layer=None, stride_tokens=None):
        """KVManager.decode_sparse_attn-compatible read + SDPA."""
        B, Tq, H, D = query_states.shape
        assert H == self.num_heads and D == self.head_dim
        assert B == 1
        K, V = self.read_kv(layer_idx, T=T, stride_tokens=stride_tokens)
        # Overlap next layer's page fetch with this layer's attention compute.
        if prefetch_layer is not None and 0 <= prefetch_layer < self.num_layers:
            n = self._len[prefetch_layer]
            if n > 0:
                ps = self.page_size
                npages = (n + ps - 1) // ps
                self.prefetch([(prefetch_layer, p) for p in range(npages)])
        q = query_states.transpose(1, 2)  # [B, H, Tq, D]
        k = K.unsqueeze(0)                # [B, H, Tkv, D]
        v = V.unsqueeze(0)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        return out

    # ---- compaction (prune gather) ----
    def _release_layer(self, layer_idx):
        for key in [k for k in list(self._lru.keys()) if k[0] == layer_idx]:
            slot = self._lru.pop(key)
            ev = self._inflight.pop(key, None)
            if ev is not None:
                self._wait(ev)
            self._prefetched.discard(key)
            self._free_slots.append(slot)
        self.page_table[layer_idx] = {}
        self._len[layer_idx] = 0

    @torch.no_grad()
    def compact(self, layer_idx: int, keep_idx_h: torch.Tensor):
        """Keep tokens keep_idx_h [H, T'] per head and compact them to the front."""
        T = self._len[layer_idx]
        if T == 0:
            return
        K, V = self.read_kv(layer_idx, T=T)
        keep = keep_idx_h.to(device=K.device, dtype=torch.long)
        idx = keep.unsqueeze(-1).expand(-1, -1, self.head_dim)
        K_sel = torch.gather(K, 1, idx).contiguous()
        V_sel = torch.gather(V, 1, idx).contiguous()
        self._release_layer(layer_idx)
        self.append_kv(K_sel.unsqueeze(0), V_sel.unsqueeze(0), layer_idx)
