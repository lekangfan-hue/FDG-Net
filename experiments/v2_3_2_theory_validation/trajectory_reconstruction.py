"""Replay saved conditional future streams one fixed panel at a time."""
import json
from time import perf_counter
import traceback

import numpy as np
from scipy.stats import kurtosis
import torch

from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories
from experiments.v2_3_finite_sample_geometry.oracle import panel, role_seed
from .common import ALLOC, KEY, NAMES, OLD, OUT, PLAN, done, old_panel, replay_file, require, utc, write_json
from .energy_estimators import energy_squared_v_pairs


def capture(name, device):
    target=replay_file(name)
    receipt=target.with_suffix(".json")
    if target.is_file() and receipt.is_file():
        return json.loads(receipt.read_text())
    clock=perf_counter()
    ident=NAMES[name]
    bank=panel(*(ident[k] for k in KEY),OLD)
    n,b,c=(PLAN[k] for k in ("contexts","history_repeats","future_clouds"))
    max_r=max(PLAN["R"])
    with np.load(old_panel(name)) as a:
        w=a["fitted_weights"]
        archive_distance=a["distance"]
        expected_roots=a["future_stream_roots"]
        for key,value in (("histories",bank.histories),("conditions",bank.conditions),
                          ("scales",bank.scales),("oracle_weights",bank.true_weights)):
            if not np.array_equal(a[key],value):
                raise RuntimeError(f"{name}: archived {key} differs from the original seed replay")
    roots=np.asarray([[str(role_seed(bank.key,"finite_future",h,i)) for i in range(n)] for h in range(b)])
    if not np.array_equal(roots,expected_roots):
        raise RuntimeError(f"{name}: finite-future seed matrix changed")
    env=PLAN["reconstruction"]
    offsets=n*np.arange(b*c)[:,None]
    i,j=((offsets+x).ravel() for x in bank.pairs)
    squared,within,diags,tail=[],[],[],[]
    max_abs,max_relative=0.,0.
    for m_idx,m in enumerate(PLAN["M"]):
        samples=np.empty((b,c,n,max_r,bank.oracle.T,bank.oracle.D),dtype=np.float32)
        for h in range(b):
            for anchor in range(n):
                samples[h,:,anchor]=bank.draw(anchor,c*max_r,"finite_future",h,
                                   weights=w[m_idx,anchor,h]).reshape(c,max_r,bank.oracle.T,bank.oracle.D)
        z=transform_trajectories(samples,bank.scales,TRAJECTORY)
        del samples
        norms=np.linalg.norm(z,axis=-1).ravel()
        median,q95,q99,q999=np.quantile(norms,[.5,.95,.99,.999])
        tail.append([m,median,q95,q99,q999,float(norms.max()),float(np.mean(norms**2)),float(kurtosis(norms))])
        for r in PLAN["R"]:
            v,off,diag=energy_squared_v_pairs(z[...,:r,:].reshape(b*c*n,r,z.shape[-1]),i,j,device)
            raw=v.reshape(b,c,-1)
            reference=archive_distance[len(squared)].astype(np.float64)
            abs_error=np.abs(np.sqrt(np.maximum(raw,0))-reference)
            rel_error=np.divide(abs_error,reference,out=np.zeros_like(abs_error),where=reference>0)
            max_abs=max(max_abs,float(abs_error.max()))
            max_relative=max(max_relative,float(rel_error.max()))
            if (max_abs>env["abs_tolerance"] or max_relative>env["relative_tolerance"]
                    or np.any(abs_error[reference==0]>env["abs_tolerance"])):
                raise RuntimeError(f"{name} M={m} R={r}: absolute={max_abs:.3g} relative={max_relative:.3g}")
            squared.append(raw)
            within.append(off.reshape(b,c,n))
            diags.append(diag.reshape(b,c,n))
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix(".pending.npz")
    np.savez_compressed(temp,V_raw=np.stack(squared),within_offdiag=np.stack(within),diagonal=np.stack(diags),
                        tail=np.asarray(tail),allocation=np.asarray(ALLOC))
    temp.replace(target)
    meta=dict(**ident,elapsed_seconds=perf_counter()-clock,device=str(device),
              device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
              max_abs_error=max_abs,max_relative_error=max_relative)
    write_json(receipt,meta)
    return meta


def smoke(device):
    require("reproduce")
    name=PLAN["reconstruction"]["smoke_panel"]
    result=capture(name,device)
    done("smoke",panel=name,**result)
    print(f"Smoke {name}: {result}",flush=True)


def finalize():
    require("smoke")
    captured=[]
    for name in NAMES:
        path=replay_file(name)
        if not path.is_file() or not path.with_suffix(".json").is_file():
            raise RuntimeError(f"Reconstruction is incomplete at {name}")
        captured.append(json.loads(path.with_suffix(".json").read_text()))
    done("reconstruct",panels=len(captured),max_abs_error=max(x["max_abs_error"] for x in captured),
         max_relative_error=max(x["max_relative_error"] for x in captured))


def reconstruct(device,worker,workers):
    require("smoke")
    names=list(NAMES)[worker::workers]
    for idx,name in enumerate(names,1):
        try:
            capture(name,device)
        except Exception:
            write_json(OUT/"failures"/f"{name}_{utc().replace(':','')}.json",
                       dict(name=name,device=str(device),traceback=traceback.format_exc()))
            raise
        print(f"{worker} {idx}/{len(names)} {name}",flush=True)
    if workers==1:
        finalize()
