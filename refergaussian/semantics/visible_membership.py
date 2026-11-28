"""Lift mask evidence with the visible contribution of each full-scene splat."""
import numpy as np
import torch


def _cached_view(sample, cache, device):
    from .standard_renderer import make_rasterizer

    args = dict(image_id=sample.frame["image_id"], time_value=sample.frame["time_value"],
                require_exact_image_id=True)
    camera = cache.resolve_projection_camera(**args)
    state = cache.resolve(**args)

    def tensor(a):
        return torch.tensor(a, device=device, dtype=torch.float32)

    renderer = make_rasterizer(camera.world_view_transform, camera.full_proj_transform,
                               camera.image_size, device)
    xyz = tensor(state.centers)
    state = dict(means3D=xyz, means2D=torch.zeros_like(xyz),
                 opacities=tensor(state.opacity_logit).sigmoid().reshape(-1, 1),
                 cov3D_precomp=tensor(state.covariance_packed))
    return renderer, state


def visible_membership_ids(samples, cache, limit, device):
    totals = torch.zeros((len(cache.gaussian_ids), 2), device=device)
    for sample in samples:
        renderer, state = _cached_view(sample, cache, device)
        xyz = state["means3D"]
        mask = torch.as_tensor(sample.mask, dtype=torch.float32, device=device)
        # Rendering is linear in color for fixed geometry. Its derivative gives
        # each splat's visible alpha mass inside and outside the tracked mask.
        with torch.enable_grad():
            colors = torch.zeros_like(xyz, requires_grad=True)
            image = renderer(**state, colors_precomp=colors)[0]
            evidence = (image[0] * mask + image[1] * (1 - mask)).sum()
            grad, = torch.autograd.grad(evidence, colors)
        totals += grad[:, :2].clamp_min(0)
    inside, outside = totals.unbind(1)
    gain = inside - outside
    eligible = torch.where(gain > 0)[0]
    order = gain[eligible].argsort(descending=True)[:limit]
    return np.sort(eligible[order].cpu().numpy())


def score_visible_candidates(candidates, support, cache, device, relative, absolute):
    from .semantic_renderer import alignment_metrics, binarize_alpha_map

    rows = {name: [] for name, _ in candidates}
    with torch.no_grad():
        for sample in support.samples:
            renderer, state = _cached_view(sample, cache, device)
            for start in range(0, len(candidates), 3):
                group = candidates[start:start + 3]
                colors = torch.zeros_like(state["means3D"])
                for channel, (_, ids) in enumerate(group):
                    colors[torch.as_tensor(ids, device=device), channel] = 1.
                image = renderer(**state, colors_precomp=colors)[0]
                for channel, (name, _) in enumerate(group):
                    pred = binarize_alpha_map(image[channel], relative, absolute).cpu().numpy()
                    metrics = alignment_metrics(pred_mask=pred, full_mask=sample.mask, outer_mask=sample.outer_mask)
                    rows[name].append((metrics, int(pred.sum())))
    scored = []
    for name, ids in candidates:
        values, areas = zip(*rows[name])
        mean = {k: float(np.mean([row[k] for row in values])) for k in values[0]}
        active = np.array([a for a in areas if a > 0])
        scored.append(dict(name=name, ids=ids, gaussian_count=len(ids), score=mean["rendered_iou_stage1"],
                           precision=mean["rendered_precision_stage1"], recall=mean["rendered_recall_stage1"],
                           area_cv=float(active.std()/active.mean()) if len(active) else 1.,
                           mean_pred_area=float(np.mean(areas)), active_frame_coverage=len(active)/len(areas),
                           **{k: mean[k] for k in ("area_ratio", "outer_leakage", "rendered_iou_stage1")}))
    return scored
