"""Matched STGCN heads over the frozen relation experiment's tabular inputs.

Two ST blocks, fixed graph (no global adaptive relation), no path head.
Exact two-layer receptive-field packing avoids computing unrelated nodes.
Numeric transforms and category vocabularies are fitted on training rows only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from aim2 import artifacts as A, data as D, stgcn as S
from aim2.relation_branch import relation_diagnostic as E

CATEGORIES = ('route', 'hband', 'dow', 'rel_direction', 'rel_shape', 'rel_pattern')
ARMS = ('strict_nograph', 'strict_graph', 'expanded_nograph', 'expanded_graph')


def fit_transform(x, names):
    numeric = [i for i,n in enumerate(names) if n not in CATEGORIES]
    cats = [i for i,n in enumerate(names) if n in CATEGORIES]
    a = x[:,numeric].astype(np.float64)
    finite = np.isfinite(a)
    # Signed log is monotone and avoids huge near-zero-duration trend ratios
    # dominating neural normalisation. Missingness remains an explicit channel.
    a = np.where(finite, np.sign(a)*np.log1p(np.abs(a)), 0)
    count = np.maximum(finite.sum(0),1)
    mu = a.sum(0)/count
    sd = np.sqrt((np.where(finite,a-mu,0)**2).sum(0)/count)
    sd[sd<1e-6]=1
    vocab = [np.unique(x[np.isfinite(x[:,i]),i]).tolist() for i in cats]
    return dict(names=names,numeric=numeric,categorical=cats,mean=mu.tolist(),std=sd.tolist(),vocab=vocab,
                numeric_policy='signed log1p then training-only mean/std; missing zero plus indicator')


def transform(x, norm):
    a=x[:,norm['numeric']].astype(np.float64); finite=np.isfinite(a)
    a=(np.sign(a)*np.log1p(np.abs(a))-np.asarray(norm['mean']))/np.asarray(norm['std'])
    numeric=np.column_stack([np.where(finite,a,0),finite]).astype(np.float32)
    cat=[]
    for index,values in zip(norm['categorical'],norm['vocab']):
        mapping={v:i+1 for i,v in enumerate(values)}
        cat.append(np.asarray([mapping.get(float(v),0) for v in x[:,index]],np.int64))
    return numeric,np.column_stack(cat) if cat else np.empty((len(x),0),np.int64)


class RelationSTGCN(nn.Module):
    def __init__(self,c_in,config,norm,adjs,n_nodes):
        super().__init__()
        self.embeddings=nn.ModuleList([nn.Embedding(len(v)+1,8,padding_idx=0) for v in norm['vocab']])
        n_features=2*len(norm['numeric'])+8*len(self.embeddings)
        self.network=S.STGCN(c_in,config['channels'],adjs,n_features,1,
                            masked=[False]+[True]*(len(adjs)-1),adaptive=False,n_nodes=n_nodes,
                            bottleneck=config['bottleneck'],path=False)
        # The original route embedding is replaced by the common train-only
        # categorical encoder. Its dummy embedding is fixed to zero.
        self.network.route_emb.weight.data.zero_()
        self.network.route_emb.weight.requires_grad_(False)

    def forward(self,x,node,numeric,categorical,adjs):
        self.network.b1.g.adjs=adjs; self.network.b2.g.adjs=adjs
        f=torch.cat([numeric]+[e(categorical[:,i]) for i,e in enumerate(self.embeddings)],dim=1)
        zero=torch.zeros(len(node),dtype=torch.long)
        return self.network(x,zero,node,f,zero)


def scipy_relations(tensors):
    out=[]
    for tensor in tensors:
        t=tensor.to_sparse_coo().coalesce()
        idx=t.indices().numpy()
        out.append(sp.csr_matrix((t.values().numpy(),(idx[0],idx[1])),shape=t.shape))
    return out


def torch_csr(a):
    a=a.tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(a.indptr.astype(np.int64)),
                                   torch.from_numpy(a.indices.astype(np.int64)),
                                   torch.from_numpy(a.data.astype(np.float32)),size=a.shape)


def pack_windows(windows,targets,relations):
    """Exact for two fixed masked graph layers; no adaptive/global operations.

    Each window is [P,N,C]. Non-self donor nodes inactive for the entire input
    window contribute exactly zero in both blocks. Retain targets and two
    rounds of active incoming neighbours, with original adjacency weights.
    Separate windows form disjoint graph components, not cross-window edges.
    """
    pieces,indices,blocks=[],[],[[] for _ in relations]
    offset=0
    for x,target in zip(windows,targets):
        active=np.any(x[:,:,S.MASK_CH]>0,axis=0)
        needed=np.unique(target)
        for _ in range(2):
            sources=[r[needed].indices for r in relations[1:]]
            if sources:
                source=np.unique(np.concatenate(sources))
                needed=np.union1d(needed,source[active[source]])
        pieces.append(x[:,needed,:])
        indices.append(np.searchsorted(needed,target)+offset)
        for dest,r in zip(blocks,relations):
            dest.append(r[needed][:,needed])
        offset+=len(needed)
    grid=torch.from_numpy(np.concatenate(pieces,axis=1).astype(np.float32)).permute(2,0,1).unsqueeze(0)
    return grid,torch.from_numpy(np.concatenate(indices).astype(np.int64)),[torch_csr(sp.block_diag(b,format='csr')) for b in blocks]


def load_design(root,split):
    if split in ('train','val'):
        with np.load(root/'design.npz',allow_pickle=False) as z:
            mask=z['train'] if split=='train' else ~z['train']
            return {k:z[k][mask] for k in z.files if k!='train'}
    with np.load(root/f'{split}_design.npz',allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


class Inputs:
    def __init__(self,root,split,columns,norm,P):
        protocol=json.loads((root/'comparison_protocol.json').read_text())
        if split in ('train','val'):
            expected=protocol['source_design_sha256'];path=root/'design.npz'
            grid_hashes=json.loads((root/'context.json').read_text())['grid_files']
        else:
            manifest=json.loads((root/f'{split}_design.json').read_text())
            expected=manifest['design_sha256'];path=root/f'{split}_design.npz';grid_hashes=manifest['grid_files']
        if A.file_digest(path)!=expected:raise ValueError('Input design changed after freezing')
        self.data=load_design(root,split)
        self.numeric,self.cat=transform(self.data.pop('X')[:,columns],norm)
        self.P=P
        self.day_names=sum((protocol['days'][s] for s in D.SPLIT),[])
        for i in np.unique(self.data['day']):
            day=self.day_names[int(i)]
            if A.file_digest(root/'grids'/f'{day}.npy')!=grid_hashes[day]:raise ValueError('Frozen history grid changed')
        self.grids={int(i):np.load(root/'grids'/f'{self.day_names[int(i)]}.npy',mmap_mode='r')
                    for i in np.unique(self.data['day'])}
        T=next(iter(self.grids.values())).shape[0]
        if np.any(self.data['bin']<P) or np.any(self.data['bin']>=T):
            raise ValueError('Prediction bin is outside the available causal history; no clipping fallback')
        self.order,self.wins=S.windows(self.data,T,P)
        eligible=np.concatenate([self.order[a:b] for _,_,a,b in self.wins])
        if len(eligible)!=len(self.data['y']) or len(np.unique(eligible))!=len(eligible):
            raise ValueError('Every model must predict every frozen row; no window fallback or exclusions')

    def batch(self,which,relations):
        grids,rows=[],[]
        for i in which:
            day,t,a,b=self.wins[i]
            grids.append(self.grids[day][t-self.P:t])
            rows.append(self.order[a:b])
        ids=np.concatenate(rows)
        x,node,adjs=pack_windows(grids,[self.data['node'][r] for r in rows],relations)
        return x,node,torch.from_numpy(self.numeric[ids]),torch.from_numpy(self.cat[ids]),adjs,ids


def predict(model,inputs,relations,batch):
    model.eval()
    pred=np.full((len(inputs.data['y']),3),np.nan,np.float32)
    with torch.no_grad():
        for i in range(0,len(inputs.wins),batch):
            x,n,f,c,aa,ids=inputs.batch(range(i,min(i+batch,len(inputs.wins))),relations)
            pred[ids]=model(x,n,f,c,aa).numpy()*S.Y_SCALE
    if not np.isfinite(pred).all():
        raise ValueError('Missing or non-finite predictions')
    return pred


def setup(root,arm):
    p=json.loads((root/'protocol.json').read_text())
    cp=json.loads((root/'comparison_protocol.json').read_text())
    config=cp['neural_config']
    torch.set_num_threads(config['threads'])
    columns=E.variant_columns('relations' if arm.startswith('strict') else 'overlap_skip',
                              p['feature_names'],p['baseline_names'])
    with np.load(root/'context.npz',allow_pickle=False) as z:
        n=len(z['strata']); adj={k[6:]:z[k] for k in z.files if k.startswith('graph_')}
    names,tensors=S.build_adjacencies(n,adj,arm.endswith('nograph'),config['k_hops'])
    return p,cp,config,columns,n,names,tensors,scipy_relations(tensors)


def fit(root,arm,seed):
    p,cp,config,columns,n,relation_names,tensors,relations=setup(root,arm)
    output=root/'neural'; output.mkdir(exist_ok=True)
    tag=f'{arm}_seed{seed}'
    if (output/f'{tag}.json').exists():
        print(f'{tag}: completed checkpoint retained',flush=True); return
    torch.manual_seed(seed)
    training=load_design(root,'train')
    norm=fit_transform(training['X'][:,columns],[p['feature_names'][i] for i in columns])
    del training
    tr=Inputs(root,'train',columns,norm,config['P']); va=Inputs(root,'val',columns,norm,config['P'])
    model=RelationSTGCN(next(iter(tr.grids.values())).shape[-1],config,norm,tensors,n)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'])
    rng=np.random.default_rng(seed)
    best,bad,best_epoch=float('inf'),0,0
    started=time.time();history=[]
    # Fixed learning rate plus validation early stopping. No test/cal data in this process.
    for epoch in range(1,config['epochs']+1):
        model.train();order=rng.permutation(len(tr.wins));total=count=0
        for start in range(0,len(order),config['batch']):
            x,nd,f,c,aa,ids=tr.batch(order[start:start+config['batch']],relations)
            yy=torch.from_numpy(tr.data['y'][ids]/S.Y_SCALE)
            loss=S.pinball(model(x,nd,f,c,aa),yy)
            if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=loss.item()*len(ids)*S.Y_SCALE;count+=len(ids)
        raw=predict(model,va,relations,config['batch'])
        value=float(np.mean([S.M.pinball(va.data['y'],raw[:,k],a) for k,a in enumerate(S.M.ALPHAS)]))
        history.append(dict(epoch=epoch,train_pinball_s=total/count,val_pinball_s=value,elapsed_s=time.time()-started))
        print(f'{tag}: epoch {epoch} train={total/count:.3f}s val={value:.3f}s ({time.time()-started:.0f}s)',flush=True)
        if value<best-1e-4:
            best,bad,best_epoch=value,0,epoch
            torch.save(model.state_dict(),output/f'{tag}.pt')
            np.save(output/f'{tag}_val_raw.npy',raw)
        else:
            bad+=1
        (output/f'{tag}_progress.json').write_text(json.dumps(history,indent=2))
        if bad>=config['patience']:break
    if best_epoch==0:raise ValueError('No validation-selected checkpoint')
    info=dict(status='complete',arm=arm,seed=seed,config=config,normalisation=norm,columns=columns,
              graph_relations=relation_names,adaptive=False,path_head=False,epochs=history,best_epoch=best_epoch,
              best_epoch_at_budget_limit=best_epoch==config['epochs'],validation_pinball_s=best,
              parameters=sum(t.numel() for t in model.parameters()),
              trainable_parameters=sum(t.numel() for t in model.parameters() if t.requires_grad),
              checkpoint_sha256=A.file_digest(output/f'{tag}.pt'),design_sha256=p['design_sha256'],
              comparison_protocol_sha256=A.file_digest(root/'comparison_protocol.json'),
              implementation_sha256=A.file_digest(Path(__file__)))
    (output/f'{tag}.json').write_text(json.dumps(info,indent=2))


def infer(root,arm,seed,split):
    if split in ('cal','test') and not (root/'frozen_models.json').exists():
        raise ValueError('Freeze all models before held-out inference')
    if split=='test' and not (root/'calibration.json').exists():
        raise ValueError('Fix calibration before test inference')
    p,cp,config,columns,n,_,tensors,relations=setup(root,arm)
    tag=f'{arm}_seed{seed}';output=root/'neural'
    info=json.loads((output/f'{tag}.json').read_text())
    if A.file_digest(output/f'{tag}.pt')!=info['checkpoint_sha256']:
        raise ValueError('Checkpoint changed after freezing')
    inputs=Inputs(root,split,columns,info['normalisation'],config['P'])
    model=RelationSTGCN(next(iter(inputs.grids.values())).shape[-1],config,info['normalisation'],tensors,n)
    model.load_state_dict(torch.load(output/f'{tag}.pt',weights_only=True,map_location='cpu'))
    raw=predict(model,inputs,relations,config['batch'])
    np.save(output/f'{tag}_{split}_raw.npy',raw)
    print(f'{tag}: {split} {len(raw):,} predictions',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--arm',choices=ARMS,required=True)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--infer',choices=('val','cal','test'))
    args=ap.parse_args()
    if args.infer:infer(args.run,args.arm,args.seed,args.infer)
    else:fit(args.run,args.arm,args.seed)


if __name__=='__main__':main()
