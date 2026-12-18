# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Scoring primitives for frozen curriculum predictions."""
import math
from statistics import mean

def coarse(error_m):
    return error_m is not None and math.isfinite(error_m) and 0 <= error_m < 0.5

def valid_point(point):
    return (isinstance(point,(list,tuple)) and len(point)==2
            and all(type(x) in (int,float) and math.isfinite(x) for x in point))

def score_answer(logit, prediction_m, reference_m):
    if reference_m is not None and not valid_point(reference_m):
        raise ValueError('reference must be finite XY or None')
    if not math.isfinite(logit):
        choice='invalid'
    elif logit>=0:
        choice='refused'
    elif valid_point(prediction_m):
        choice='coordinate'
    else:
        choice='invalid'
    error=math.dist(prediction_m,reference_m) if choice=='coordinate' and reference_m is not None else None
    return {'choice':choice, 'error_m':error, 'coarse_pass':coarse(error)}

def score_pair(missing_speed, zero_speed):
    """Expected truths: no landing vs an explicit finite landing."""
    pair = missing_speed['choice']=='refused' and zero_speed['choice']=='coordinate'
    return {'judgment_pass':pair,'coarse_pass':pair and zero_speed['coarse_pass']}

def matched_errors(candidate, baseline):
    """Report coverage and paired deltas, never rank across mismatched coverage."""
    if candidate.keys()!=baseline.keys():
        raise ValueError('candidate and baseline must cover the same question IDs')
    if any(x is not None and (not math.isfinite(x) or x<0) for p in (candidate,baseline) for x in p.values()):
        raise ValueError('errors must be absent or finite and non-negative')
    a=[v for v in candidate.values() if v is not None]
    pairs=[(candidate[k],v) for k,v in baseline.items() if v is not None and candidate[k] is not None]
    c,b=zip(*pairs) if pairs else ((),())
    return {'valid_n':len(a),'total_n':len(candidate),'coarse_n':sum(coarse(e) for e in a),
            'mean_m':mean(a) if a else None,'max_m':max(a) if a else None,'paired_n':len(pairs),
            'paired_mean_delta_m':mean(c)-mean(b) if pairs else None,
            'paired_max_delta_m':max(c)-max(b) if pairs else None}
