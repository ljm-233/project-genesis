"""Exact 2-D elastic wall contact for a 64 m box and a 1 m disk.

No acceleration or input actions are applied here. This intentionally narrow
reference does not replace the discrete Exp00 simulator or visual data paths.
"""
from dataclasses import dataclass
from fractions import Fraction as F

@dataclass(frozen=True)
class State:
    x: F
    y: F
    vx: F
    vy: F

@dataclass(frozen=True)
class Impact:
    t: F
    walls: tuple[str, ...]
    before: tuple[F, F]
    after: tuple[F, F]

@dataclass(frozen=True)
class Step:
    state: State
    events: tuple[Impact, ...]

def _exact(v: int | F) -> F:
    if type(v) not in (int, F):
        raise ValueError("only int/Fraction accepted")
    return F(v)

def advance(state: State, dt: int | F = 1) -> Step:
    """Velocity is post-command. Include exact t=0 and t=dt wall events."""
    if type(state) is not State:
        raise ValueError("State required")
    x,y,vx,vy=map(_exact,(state.x,state.y,state.vx,state.vy))
    dt = _exact(dt)
    if not (1 <= x <= 63 and 1 <= y <= 63 and abs(vx) <= 6 and abs(vy) <= 6 and 0 <= dt <= 1):
        raise ValueError("outside bounded exact solver domain")
    events={}
    for i,(p,v,wlo,whi) in enumerate(((x,vx,"left","right"),(y,vy,"bottom","top"))):
        if v:
            t=(F(63 if v>0 else 1)-p)/v
            if 0 <= t <= dt:
                events.setdefault(t,[]).append((i,whi if v>0 else wlo))
    pos=[x,y]
    vel=[vx,vy]
    last=F(0)
    result=[]
    # At most one wall per axis: width of centre domain is 62, travel <=6.
    for t,crossings in sorted(events.items()):
        pos=[p+(t-last)*v for p,v in zip(pos,vel,strict=True)]
        before=tuple(vel)
        for i,_ in crossings:
            vel[i]=-vel[i]
        result.append(Impact(t,tuple(w for _,w in crossings),before,tuple(vel)))
        last=t
    pos=[p+(dt-last)*v for p,v in zip(pos,vel,strict=True)]
    return Step(State(*pos,*vel),tuple(result))
