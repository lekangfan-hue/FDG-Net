"""Fixed-budget training with no evaluation input or condition-based selection."""
import hashlib
import numpy as np
import torch
from .losses import ranking_loss
from .model import RAGNet, predicted_gaps


def update(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    if loss is None:
        return False
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all()
           for group in optimizer.param_groups for p in group["params"]):
        raise FloatingPointError("Nonfinite gradient")
    optimizer.step()
    return True


def state_digest(net):
    h = hashlib.sha256()
    for name, value in net.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def embeddings(net, x, c):
    z = net(x.flatten(0,1), c.flatten(0,1))
    return z.reshape(*x.shape[:2],-1)


def fit(x, c, triples, y, w, seed, cfg):
    """The only model inputs are standardized histories and observed conditions."""
    torch.manual_seed(seed)
    net = RAGNet(x.shape[-1], x.shape[-2], c.shape[-1], cfg["embedding_dim"],
                 cfg["encoder"]).to(x.device)
    init = state_digest(net)
    optimizer = torch.optim.AdamW(net.parameters(), **cfg["optimizer"])
    rng = np.random.default_rng(seed)
    schedule = np.stack([rng.permutation(len(x)) for _ in range(cfg["epochs"])])
    bs = cfg["panels_per_batch"]
    net.train()
    history = []
    for epoch, order in enumerate(schedule):
        for start in range(0, len(order), bs):
            ix = torch.as_tensor(order[start:start+bs], device=x.device)
            gaps = predicted_gaps(embeddings(net, x[ix], c[ix]), triples)
            loss = ranking_loss(gaps, y[ix], w[ix], cfg["temperature"])
            changed = update(optimizer, loss)
            history.append(dict(epoch=epoch+1,batch=start//bs,updated=changed,
                                loss=loss.item() if changed else None))
    losses = [row["loss"] for row in history if row["updated"]]
    if not losses:
        raise RuntimeError("No usable training batches")
    meta = dict(initialization=init,final_state=state_digest(net),
                schedule=hashlib.sha256(schedule.tobytes()).hexdigest(),
                parameters=sum(p.numel() for p in net.parameters()),
                updates=len(losses),skipped=len(history)-len(losses),
                first_loss=losses[0],last_loss=losses[-1],mean_loss=float(np.mean(losses)))
    return net.eval(), meta, history
