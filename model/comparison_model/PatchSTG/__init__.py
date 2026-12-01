import numpy as np
import torch
import torch.nn as nn

from model.comparison_model.family_utils import SourceNativeV4Mixin, build_patchstg_cfg
from .patchstg import PatchSTG as PatchSTGBackbone


def _augment_align(dist_matrix, auglen):
    sorted_idx = np.argsort(dist_matrix.reshape(-1) * -1)
    sorted_idx = sorted_idx % dist_matrix.shape[-1]
    augidx = []
    for idx in sorted_idx:
        if idx not in augidx:
            augidx.append(int(idx))
        if len(augidx) == auglen:
            break
    return np.asarray(augidx, dtype=int)


def _reorder_data(parts_idx, adj, patch_size):
    ori_parts_idx = np.array([], dtype=int)
    reo_parts_idx = np.array([], dtype=int)
    reo_all_idx = np.array([], dtype=int)
    for i, part_idx in enumerate(parts_idx):
        part_dist = adj[part_idx, :].copy()
        part_dist[:, part_idx] = 0
        if patch_size - part_idx.shape[0] > 0:
            local_part_idx = _augment_align(part_dist, patch_size - part_idx.shape[0])
            auged_part_idx = np.concatenate([part_idx, local_part_idx], 0)
        else:
            auged_part_idx = part_idx

        reo_parts_idx = np.concatenate([reo_parts_idx, np.arange(part_idx.shape[0]) + patch_size * i])
        ori_parts_idx = np.concatenate([ori_parts_idx, part_idx])
        reo_all_idx = np.concatenate([reo_all_idx, auged_part_idx])

    return ori_parts_idx, reo_parts_idx, reo_all_idx


def _kd_tree(locations, times, axis):
    sorted_idx = np.argsort(locations[axis])
    part1 = np.sort(sorted_idx[: locations.shape[1] // 2])
    part2 = np.sort(sorted_idx[locations.shape[1] // 2 :])
    if times == 1:
        return [part1, part2]
    parts = []
    left_parts = _kd_tree(locations[:, part1], times - 1, axis ^ 1)
    right_parts = _kd_tree(locations[:, part2], times - 1, axis ^ 1)
    for part in left_parts:
        parts.append(part1[part])
    for part in right_parts:
        parts.append(part2[part])
    return parts


def _build_kdtree_layout(positions, adj, recur_times, spa_patchsize):
    parts_idx = _kd_tree(positions.T, recur_times, 0)
    ori_parts_idx, reo_parts_idx, reo_all_idx = _reorder_data(parts_idx, adj, spa_patchsize)
    return ori_parts_idx.tolist(), reo_parts_idx.tolist(), reo_all_idx.tolist(), len(parts_idx)


class Model(SourceNativeV4Mixin, nn.Module):

    def __init__(self, configs, runtime_context=None):
        super().__init__()
        self.cfg = build_patchstg_cfg(configs, runtime_context)
        model_cfg = self.cfg["model"]
        self.full_num_nodes = int(self.cfg["node_num"])
        self.known_nodes = list(self.cfg["known_nodes"])
        self.raw_enc_in = int(getattr(configs, "raw_enc_in", configs.enc_in))
        self.output_dim = configs.c_out

        full_adj = runtime_context.adjacency.detach().cpu().numpy()
        positions = (None if runtime_context.positions is None else
                     runtime_context.positions.detach().cpu().numpy())
        ori_parts_idx, reo_parts_idx, reo_all_idx = _reorder_data(
            [np.asarray(part, dtype=int) for part in runtime_context.layout_parts],
            full_adj, int(model_cfg["spa_patchsize"]))
        spa_patchnum = len(runtime_context.layout_parts)
        ori_parts_idx = ori_parts_idx.tolist()
        reo_parts_idx = reo_parts_idx.tolist()
        reo_all_idx = reo_all_idx.tolist()

        tem_patchsize = int(model_cfg["tem_patchsize"])
        tem_patchnum = int(model_cfg["tem_patchnum"])
        if tem_patchsize * tem_patchnum != configs.input_len:
            raise ValueError("temporal patches must cover the input history")

        self.backbone = PatchSTGBackbone(
            tem_patchsize=tem_patchsize,
            tem_patchnum=tem_patchnum,
            pred_len=configs.pred_len,
            node_num=self.full_num_nodes,
            spa_patchsize=int(model_cfg["spa_patchsize"]),
            spa_patchnum=spa_patchnum,
            tod=int(model_cfg["tod"]),
            dow=int(model_cfg["dow"]),
            layers=int(model_cfg["layers"]),
            factors=int(model_cfg["factors"]),
            input_dims=int(model_cfg["input_dims"]),
            node_dims=int(model_cfg["node_dims"]),
            tod_dims=int(model_cfg["tod_dims"]),
            dow_dims=int(model_cfg["dow_dims"]),
            ori_parts_idx=ori_parts_idx,
            reo_parts_idx=reo_parts_idx,
            reo_all_idx=reo_all_idx,
            adjacency=torch.as_tensor(full_adj, dtype=torch.float32),
            positions=positions,
        )

    def _resolve_current_node_ids(self, current_num_nodes):
        if current_num_nodes == len(self.known_nodes):
            return self.known_nodes
        if current_num_nodes == self.full_num_nodes:
            return list(range(self.full_num_nodes))
        return list(range(current_num_nodes))

    def _build_temporal_features(self, x_enc, x_t_mark):
        if x_t_mark is None or x_t_mark.shape[-1] < 3:
            raise ValueError("PatchSTG requires x_t_mark with minute/hour/day-of-week features")
        minute = x_t_mark[..., 0].to(x_enc.device, dtype=x_enc.dtype)
        hour = x_t_mark[..., 1].to(x_enc.device, dtype=x_enc.dtype)
        dow = x_t_mark[..., 2].to(x_enc.device, dtype=x_enc.dtype)
        tod = hour * 12.0 + torch.floor(minute / 5.0)
        return torch.stack([tod, dow], dim=-1).unsqueeze(2).expand(-1, -1, self.full_num_nodes, -1)

    def _scatter_to_full_nodes(self, x_enc, current_node_ids):
        if x_enc.shape[2] == self.full_num_nodes:
            return x_enc[..., : self.output_dim]
        full_x = torch.zeros(
            x_enc.shape[0],
            x_enc.shape[1],
            self.full_num_nodes,
            self.output_dim,
            device=x_enc.device,
            dtype=x_enc.dtype,
        )
        full_x[..., current_node_ids, :] = x_enc[..., : self.output_dim]
        return full_x

    def forward(self, adj, x_enc, x_t_mark=None, pos_mark=None, x_dec=None, dec_t_mark=None, epoch=0):
        current_node_ids = self._resolve_current_node_ids(x_enc.shape[2])
        full_x = self._scatter_to_full_nodes(x_enc, current_node_ids)
        full_te = self._build_temporal_features(full_x, x_t_mark)
        pred = self.backbone(full_x, full_te).contiguous()
        if x_enc.shape[2] != self.full_num_nodes:
            pred = pred[..., current_node_ids, :]
        return {"pred": pred, "source_raw_mae": True}
