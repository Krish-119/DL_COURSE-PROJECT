"""Model factory for scratch-trained AASIST variants (B0, BL, M1, ML)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from detector.upstream.AASIST import Model as UpstreamAASIST

UPSTREAM_DIR = Path(__file__).resolve().parent / "upstream"
_CONFIG_BY_VARIANT = {
    "B0": UPSTREAM_DIR / "AASIST.conf",
    "M1": UPSTREAM_DIR / "AASIST.conf",
    "BL": UPSTREAM_DIR / "AASIST-L.conf",
    "ML": UPSTREAM_DIR / "AASIST-L.conf",
}


def _branch_readout(
    out_T: torch.Tensor, out_S: torch.Tensor, master: torch.Tensor
) -> torch.Tensor:
    """Compute B x 160 readout for one heterogeneous branch output."""
    t_max, _ = torch.max(torch.abs(out_T), dim=1)
    t_avg = torch.mean(out_T, dim=1)
    s_max, _ = torch.max(torch.abs(out_S), dim=1)
    s_avg = torch.mean(out_S, dim=1)
    return torch.cat([t_max, t_avg, s_max, s_avg, master.squeeze(1)], dim=1)


class BranchReadoutFusionAASIST(UpstreamAASIST):
    """AASIST variant (M1/ML) averaging branch readouts instead of node-wise max."""

    def forward(self, x: torch.Tensor, Freq_aug: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.unsqueeze(1)
        x = self.conv_time(x, mask=Freq_aug)
        x = x.unsqueeze(dim=1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        e = self.encoder(x)

        e_S, _ = torch.max(torch.abs(e), dim=3)
        e_S = e_S.transpose(1, 2) + self.pos_S
        out_S = self.pool_S(self.GAT_layer_S(e_S))

        e_T, _ = torch.max(torch.abs(e), dim=2)
        e_T = e_T.transpose(1, 2)
        out_T = self.pool_T(self.GAT_layer_T(e_T))

        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(
            out_T, out_S, master=self.master1
        )
        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)
        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(
            out_T1, out_S1, master=master1
        )
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(
            out_T, out_S, master=self.master2
        )
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)
        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(
            out_T2, out_S2, master=master2
        )
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        last_hidden = 0.5 * (
            _branch_readout(out_T1, out_S1, master1)
            + _branch_readout(out_T2, out_S2, master2)
        )
        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)
        return last_hidden, output


def load_model_config(variant: str) -> dict[str, Any]:
    """Load the pinned upstream model_config dictionary for B0, M1, BL, or ML."""
    if variant not in _CONFIG_BY_VARIANT:
        raise KeyError(f"No upstream config for variant '{variant}'.")
    cfg = json.loads(_CONFIG_BY_VARIANT[variant].read_text(encoding="utf-8"))
    return dict(cfg["model_config"])


def build_model(variant: str) -> UpstreamAASIST:
    """Instantiate a scratch-initialized detector model for the given variant.

    Forward returns (embedding, logits) with logits in [spoof, bona_fide] order.
    """
    if variant in ("B0", "BL"):
        return UpstreamAASIST(load_model_config(variant))
    if variant in ("M1", "ML"):
        return BranchReadoutFusionAASIST(load_model_config(variant))
    raise ValueError(f"Unknown model variant '{variant}'. Expected one of B0, BL, M1, ML.")
