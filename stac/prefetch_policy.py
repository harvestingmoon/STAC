"""CPU prefetch policies for the VoCache paged KV store.

Integrator interface (all policies share it, pure functions, no GPU)::

    select(page_centroids, K, pose_prev, pose_cur, chunk_pages, top_k) -> LongTensor[k]

    page_centroids: FloatTensor[N,3]   page 3D point / voxel centroid, world frame
    K:              FloatTensor[3,3]   camera intrinsics (fx,fy,cx,cy)
    pose_prev/cur:  FloatTensor[4,4]   camera-to-world for the last two chunks
    chunk_pages:    int                pages consumed per chunk (recency window)
    top_k:          int                geometric candidates to prefetch

Runtime sources (stream_session.py): pose_enc from camera_head.inference is
decoded by causalvggt.utils.pose_enc.pose_encoding_to_extri_intri to world-to-
camera extrinsics, i.e. pose_cur = inv(extrinsic); K = intrinsic. Depth head
output pred['depth'] + K lifts tokens to world points for page_centroids.

`page_ids` output defaults to the page index = centroid row index; callers
own the mapping. GeometricPolicy always appends recency pages for safety.
"""
import torch

__all__ = ["NoPrefetch", "RecencyPolicy", "GeometricPolicy", "OraclePolicy", "FrustumPrefetcher"]

def predict_next_pose(pose_prev, pose_cur):
    """Constant-velocity ego-motion: T_next = T_cur @ inv(T_prev) @ T_cur."""
    if pose_prev is None:
        return pose_cur
    delta = pose_cur @ torch.linalg.inv(pose_prev)
    return delta @ pose_cur


def frustum_candidates(page_centroids, K, pose_prev, pose_cur, near=0.05, max_depth=None):
    """Return (idx, scores) for centroids visible in the predicted next camera.

    Projects centroids into the predicted camera frame, keeps points with
    positive depth inside the normalized image plane [-1, 1]^2, and scores
    them by (normalized visible area / distance) ~ 1/z^3.
    """
    pose_next = predict_next_pose(pose_prev, pose_cur)
    w2c = torch.linalg.inv(pose_next)
    R, t = w2c[:3, :3], w2c[:3, 3]
    cam = page_centroids.float() @ R.T + t                 # [N,3]
    z = cam[:, 2]
    ok = z > near
    if max_depth is not None:
        ok &= z < max_depth
    proj = cam @ K.float().T                               # [N,3]
    zp = proj[:, 2].clamp(min=1e-6)
    half_w = K[0, 2] if K[0, 2] > 0 else 1.0
    half_h = K[1, 2] if K[1, 2] > 0 else 1.0
    u = proj[:, 0] / zp / half_w
    v = proj[:, 1] / zp / half_h
    ok &= (u.abs() <= 1.0) & (v.abs() <= 1.0)
    idx = torch.nonzero(ok, as_tuple=False).squeeze(1)
    # visible pixel area ~ (f/z)^2, distance ~ z  =>  score ~ 1/z^3
    scores = torch.where(ok, 1.0 / z.clamp(min=near).pow(3), torch.zeros_like(z))
    return idx, scores


class NoPrefetch:
    """Ablation: never prefetch."""
    def select(self, page_centroids, K, pose_prev, pose_cur, chunk_pages, top_k):
        return torch.empty(0, dtype=torch.long)


class RecencyPolicy:
    """Baseline: next chunk's pages are the sequential pages after the current one."""
    def select(self, page_centroids, K, pose_prev, pose_cur, chunk_pages, top_k,
               current_last_page=-1):
        start = current_last_page + 1
        return torch.arange(start, start + chunk_pages, dtype=torch.long)


class GeometricPolicy:
    """Prefetch top-k visible pages in the predicted next view, plus recency pages."""
    def __init__(self, near=0.05, max_depth=None):
        self.near, self.max_depth = near, max_depth

    def select(self, page_centroids, K, pose_prev, pose_cur, chunk_pages, top_k,
               current_last_page=-1):
        idx, scores = frustum_candidates(
            page_centroids, K, pose_prev, pose_cur, self.near, self.max_depth)
        k = min(top_k, idx.numel())
        if k:
            order = torch.argsort(scores[idx], descending=True)[:k]
            geom = idx[order]
        else:
            geom = torch.empty(0, dtype=torch.long)
        start = current_last_page + 1
        rec = torch.arange(start, start + chunk_pages, dtype=torch.long)
        return torch.unique(torch.cat([geom, rec]))


class OraclePolicy:
    """Ablation upper bound: pages actually read by the next chunk."""
    def select(self, page_centroids, K, pose_prev, pose_cur, chunk_pages, top_k,
               pages_actually_read=None):
        if pages_actually_read is None:
            return torch.empty(0, dtype=torch.long)
        return torch.as_tensor(pages_actually_read, dtype=torch.long)


class FrustumPrefetcher:
    """Thin stateless wrapper around the geometric helpers for integrators."""
    predict_next_pose = staticmethod(predict_next_pose)
    candidates = staticmethod(frustum_candidates)
