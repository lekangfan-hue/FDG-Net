"""Numerically replay the original V statistic and expose diagonal-free U terms."""
import numpy as np
import torch


@torch.no_grad()
def energy_squared_v_pairs(clouds, pair_i, pair_j, device):
    """Return unclipped V squared, off-diagonal within means, and numerical diagonal terms."""
    psi=torch.as_tensor(clouds,dtype=torch.float32,device=device)
    n,r,_=psi.shape
    if not 2<=r<=128:
        raise ValueError("The fixed V2.3 grid uses 2–128 trajectories")
    # Identical dtype, cdist batch sizes, and reduction to the frozen implementation.
    pair_batch, anchor_batch=(2048,128) if r<=64 else (512,64)
    within=torch.empty(n,device=device,dtype=torch.float64)
    diagonal=torch.empty_like(within)
    for i in range(0,n,anchor_batch):
        sub=psi[i:i+anchor_batch]
        dist=torch.cdist(sub,sub,p=2).to(torch.float64)
        within[i:i+len(sub)]=dist.mean(dim=(1,2))
        diagonal[i:i+len(sub)]=dist.diagonal(dim1=1,dim2=2).sum(dim=1)/(r*r)
    a,b=(torch.as_tensor(x,dtype=torch.long,device=device) for x in (pair_i,pair_j))
    squared=np.empty(len(a))
    for i in range(0,len(a),pair_batch):
        ii,jj=a[i:i+pair_batch],b[i:i+pair_batch]
        between=torch.cdist(psi[ii],psi[jj],p=2).to(torch.float64).mean(dim=(1,2))
        squared[i:i+len(ii)]=(2*between-within[ii]-within[jj]).cpu().numpy()
    offdiag=(within-diagonal)*r/(r-1)
    return squared,offdiag.cpu().numpy(),diagonal.cpu().numpy()


def diameter_components(replay_v, offdiag, diagonal, pair_i, pair_j, r):
    zero_diagonal_v=replay_v+diagonal[...,pair_i]+diagonal[...,pair_j]
    correction=(offdiag[...,pair_i]+offdiag[...,pair_j])/r
    return zero_diagonal_v, zero_diagonal_v-correction, correction
