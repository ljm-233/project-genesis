# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Fresh small/large FP32 curriculum variants. Never reads labels."""
import torch
from torch import nn
from torch.nn import functional as F

class CurriculumModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        if size not in ('small','large'):
            raise ValueError('size must be small or large')
        self.size=size
        if size=='small':
            self.image=nn.Conv2d(4,12,3,padding=1)
            n=16
            self.gate=nn.Linear(n+2,1)
            self.delta=nn.Sequential(nn.Linear(n+5,16),nn.Tanh(),nn.Linear(16,2))
        else:
            self.image=nn.Sequential(nn.Conv2d(4,24,3,padding=1),nn.SiLU(),
                nn.Conv2d(24,48,3,stride=2,padding=1),nn.SiLU(),
                nn.Conv2d(48,96,3,stride=2,padding=1),nn.SiLU(),
                nn.Conv2d(96,96,3,padding=1),nn.SiLU())
            n=384
            self.gate=nn.Sequential(nn.Linear(n+2,32),nn.SiLU(),nn.Linear(32,1))
            self.delta=nn.Sequential(nn.Linear(n+5,128),nn.SiLU(),nn.Linear(128,2))
        self.register_buffer('axis',torch.arange(64,dtype=torch.float32)+.5,persistent=False)

    def forward(self, x, c):
        # c: speed_present, time_present, vx / 3, vy / 3, actual time in seconds.
        if x.ndim != 4 or x.shape[0] == 0 or x.shape[1:] != (1, 64, 64):
            raise ValueError("frame must have shape (batch, 1, 64, 64)")
        if c.shape != (x.shape[0], 5) or x.dtype != torch.float32 or c.dtype != torch.float32:
            raise ValueError("conditions must have shape (batch, 5); inputs must be float32")
        if c.device != x.device or x.device != self.axis.device:
            raise ValueError("model and inputs must be on the same device")
        r=F.pixel_unshuffle(x,2)
        f=self.image(r)
        if self.size=='small':
            z=torch.cat((r,F.silu(f)),1).mean((2,3))
        else:
            # 64 -> 32 -> 16 -> 8. Four disjoint bins avoid adaptive CUDA backward.
            z=F.avg_pool2d(f,kernel_size=4,stride=4).flatten(1)
        mass=x.sum((1,2,3)).clamp_min(1e-12)
        anchor=torch.stack(((x.sum((1,2))*self.axis).sum(-1),
              (x.sum((1,3))*(64-self.axis)).sum(-1)),1)/mass[:,None]
        return self.gate(torch.cat((z,c[:,:2]),1)).flatten(),anchor+3*self.delta(torch.cat((z,c),1))

def render(x,y):
    if type(x) is not int or type(y) is not int or not (1 <= x <= 63 and 1 <= y <= 63):
        raise ValueError('expected an integer center in [1, 63] on both axes')
    a=torch.arange(256,dtype=torch.int32)*2+1
    hit=(a[None,:]-8*x).square()+((512-a[:,None])-8*y).square()<=64
    raw=((255*hit.reshape(64,4,64,4).sum((1,3))+8)//16).to(torch.uint8)
    return raw.reshape(1,64,64).float()/255

def self_test():
    torch.set_num_threads(1)
    x=torch.stack([render(32,32),render(16,32)])
    c=torch.tensor([[1,1,-1,0,.5],[1,1,-1,0,2.]])
    assert torch.isfinite(x).all() and float(x.min())==0 and 0 < float(x.max()) <= 1
    for size, count in [('small',849),('large',198507)]:
        torch.manual_seed(1)
        m=CurriculumModel(size)
        assert sum(p.numel() for p in m.parameters())==count
        with torch.inference_mode():
            g,y=m(x,c)
            reordered=m(x.flip(0),c.flip(0))
            assert g.shape==(2,) and y.shape==(2,2)
            assert torch.isfinite(g).all() and torch.isfinite(y).all()
            torch.testing.assert_close(y,reordered[1].flip(0),rtol=0,atol=1e-5)
        print(size,count,'verified, no update')

if __name__=='__main__':self_test()
