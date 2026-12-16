"""N=20 Waymo check: paged_kv on/off bitwise compare + host-residency smoke (base KVManager, window_kv)."""
import sys, os, time, gc, json, argparse
from pathlib import Path
import torch

STAC = Path('/home/ubuntu/STAC')
for p in [STAC, STAC / 'merger-cuda', STAC / 'attn-cuda']:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from model_wrapper import load_model, run_model
from eval.utils.image import load_images_for_eval

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=20)
ap.add_argument('--hbm_pages', type=int, default=128)
ap.add_argument('--mode', default='window_kv')
a = ap.parse_args()

DEV = 'cuda'; H, W = 350, 518
KW = dict(window_size=4, chunk_size=4, hh_size=2, retrieval_size=2, return_buf=True,
          voxel_backend='cuda', allocator='segment', pinned_frame_indices=[0],
          voxel_size=0.05, voxel_buf_cap=32, voxel_max=0, moga_admit=False,
          moga_score_gate=False, cac_recompute_every=4, cac_blend_weight=0.3,
          enable_ctrv_retrieval=True, use_compact_kv=True, voxel_num=2048, slab_growth=16)

while True:
    free, _ = torch.cuda.mem_get_info()
    if free / 1024**2 >= 16000:
        break
    print(f'GPU busy free={free/1024**2:.0f}MiB, waiting', flush=True)
    time.sleep(30)

fils = sorted(Path('/home/ubuntu/datasets/waymo_perception/frames').glob('seg*.jpg'))[:a.n]
assert len(fils) == a.n
ld = load_images_for_eval([str(f) for f in fils], size=518, verbose=False)
native = torch.cat([x['img'] for x in ld], dim=0).to('cpu')
imgs = torch.nn.functional.interpolate(native, size=(H, W), mode='bicubic', align_corners=False)

m = load_model('causalvggt', base_model='streamvggt', device=DEV); m.eval()
torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache()


def run(tag, extra):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        pred = run_model(m, imgs, 'causalvggt', mode=a.mode, streaming=True,
                         dtype=torch.bfloat16, device=DEV, **KW, **extra)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    ms = wall / a.n * 1000.0
    print(f'[{tag}] wall={wall:.2f}s ms/frame={ms:.2f}', flush=True)
    return pred, wall, ms

# warmup (non-paged)
run('warmup', {})

p_np, wall_np, ms_np = run('nonpaged', {})
p_all, wall_all, ms_all = run('paged_all_resident', dict(paged_kv=True, paged_page_size=256))
p_small, wall_sm, ms_sm = run('paged_small_hbm', dict(paged_kv=True, paged_page_size=256,
                                                     paged_hbm_pages=a.hbm_pages))

def cmp(pred_a, pred_b, label):
    keys = [k for k in pred_a if isinstance(pred_a[k], torch.Tensor) and k in pred_b]
    res = {}
    for k in keys:
        res[k] = torch.equal(pred_a[k], pred_b[k])
    print(f'[compare {label}]', res, flush=True)
    return res

cmp_np_all = cmp(p_np, p_all, 'nonpaged vs paged_all_resident')
cmp_np_small = cmp(p_np, p_small, 'nonpaged vs paged_small_hbm')
assert all(cmp_np_all.values()) and len(cmp_np_all) > 0, cmp_np_all

def paged_stats(pred, tag):
    mem = pred.get('merger', {}).get('Memory(MB)', {})
    st = mem.get('paged')
    print(f'[stats {tag}]', json.dumps(st), flush=True)
    return st

st_all = paged_stats(p_all, 'all_resident')
st_small = paged_stats(p_small, 'small_hbm')
assert st_all is not None and st_all['page_faults'] == 0
assert st_small is not None and st_small['page_faults'] > 0
assert st_small['pages_resident'] <= a.hbm_pages
print('[timing] ms/frame nonpaged=%.2f paged_all=%.2f paged_small=%.2f' % (ms_np, ms_all, ms_sm), flush=True)
print('SMOKE_OK', flush=True)
