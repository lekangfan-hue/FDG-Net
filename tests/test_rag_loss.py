import numpy as np
import torch
from torch.nn import functional as F
from fdgnet.rag_net.losses import ranking_loss, rag_ranking_loss
from fdgnet.rag_net.training import update
from fdgnet.rag_net.model import predicted_gaps


def test_loss_is_weighted_and_detached():
    g = torch.tensor([.2,-.1,.4],requires_grad=True)
    y = torch.tensor([1.,1.,-1.],requires_grad=True)
    w = torch.tensor([.8,0.,.3],requires_grad=True)
    val = rag_ranking_loss(g,y,y,w,1-w,.2)
    torch.testing.assert_close(val,F.softplus(-y*g/.2).mean())
    val.backward()
    assert w.grad is None and y.grad is None
    assert torch.isfinite(g.grad).all() and g.grad.abs().sum()>0


def test_zero_batch_skips_even_adamw_momentum_and_decay():
    param = torch.nn.Parameter(torch.tensor([1.,2.]))
    opt = torch.optim.AdamW([param],lr=.1,weight_decay=.1)
    assert update(opt,param.sum())
    old = param.detach().clone()
    for y,w in [(torch.ones(1,2),torch.zeros(1,2)),(torch.zeros(1,2),torch.ones(1,2))]:
        loss = ranking_loss(param,y,w,.5)
        assert loss is None and not update(opt,loss)
        assert torch.equal(param,old) and opt.state[param]["step"]==1 and param.grad is None


def test_model_gap_orientation_and_hard_case():
    z = torch.tensor([[[0.,0.],[0.,1.],[3.,4.]]])
    gaps = predicted_gaps(z,torch.tensor([[0],[1],[2]]))
    assert gaps.item()==4.
    y = torch.ones((1,1,1))
    np.testing.assert_allclose(ranking_loss(gaps,y,y,2.).item(),np.logaddexp(0.,-2.),rtol=1e-6)
