# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Reuse V5 strict gates. Report fixed-denominator transitions separately."""
import torch

from experiments import motion_v5_score as v5
from experiments.motion_v2_data import SEEDS, require

RULES = dict(v5.RULES, diagnostic_hit_m=.25)


def comparison(by_seed):
    require(set(by_seed) == set(SEEDS) and all(set(v) == {"D", "F"} for v in by_seed.values()),
            "expected five paired seeds")
    # The frozen V5 scorer names its candidate E. Relabel only its outputs.
    result = v5.comparison({s: {"D": arms["D"], "E": arms["F"]} for s, arms in by_seed.items()})
    for p in result["pairs"]:
        failure = p["first_failure"]
        failure["F"] = failure.pop("E")
        if p["fifth_comparable"]:
            p["fifth_F_m"] = p.pop("fifth_E_m")
    verdict = result["verdict"]
    verdict["stable"]["F"] = verdict["stable"].pop("E")
    verdict["fifth_comparable_count"] = sum(p["fifth_comparable"] for p in result["pairs"])
    if "fifth_mean_E_m" in verdict:
        verdict["fifth_mean_F_m"] = verdict.pop("fifth_mean_E_m")
    return result


def paired_counts(paths, d, f):
    """Per speed and horizon. Preserve misses even when a whole seed is unscorable."""
    points = torch.tensor(paths, dtype=torch.double)/2
    speed = (points[:, 1]-points[:, 0]).norm(dim=1)
    truth = points[:, 2:]
    require(d.shape == f.shape == truth.shape == (len(paths), 5, 2), "wrong prediction shape")
    valid_d, valid_f = (p.isfinite().all(-1) for p in (d, f))
    hit_d, hit_f = ((p-truth).norm(dim=-1) <= RULES["diagnostic_hit_m"] for p in (d, f))
    flags = dict(valid_D=valid_d, valid_F=valid_f, hits_D=hit_d, hits_F=hit_f,
                 gained_hit=hit_f & ~hit_d, lost_hit=hit_d & ~hit_f,
                 new_answer=valid_f & ~valid_d, lost_answer=valid_d & ~valid_f,
                 recovered_hit=hit_f & ~valid_d)
    return {str(s): dict(n=int((speed == s).sum()),
                         **{k: mask[speed == s].sum(0).tolist() for k, mask in flags.items()})
            for s in (.5, 1.)}
