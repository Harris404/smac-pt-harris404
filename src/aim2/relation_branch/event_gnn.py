"""STGCN temporal backbone + actual directed interval-event message passing.

This is a small one-hop bipartite event GNN, NOT a reproduction of TGN/TGAT.
Source event -> target interval-at-query-time; no target-to-past updates.
The flat neural control and LightGBM receive the exact same selected records.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from aim2 import stgcn as S
from aim2.relation_branch import event_features as E

CATEGORIES=('route','hband','dow','ev_direction')


def numeric_fit(x):
    a=np.asarray(x,float);valid=np.isfinite(a)
    transformed=np.where(valid,np.sign(a)*np.log1p(np.abs(a)),0)
    count=np.maximum(valid.sum(0),1);mean=transformed.sum(0)/count
    sd=np.sqrt(np.where(valid,(transformed-mean)**2,0).sum(0)/count);sd[sd<1e-6]=1
    return dict(mean=mean.tolist(),std=sd.tolist())


def numeric_transform(x,norm):
    a=np.asarray(x,float);valid=np.isfinite(a)
    a=(np.sign(a)*np.log1p(np.abs(a))-norm['mean'])/norm['std']
    return np.concatenate([np.where(valid,a,0),valid],axis=-1).astype(np.float32)


def fit_norm(core,names,tokens,mask):
    ni=[i for i,n in enumerate(names) if n not in CATEGORIES]
    ci=[i for i,n in enumerate(names) if n in CATEGORIES]
    values=tokens[mask]
    if not len(values):values=np.full((1,len(E.TOKEN_FIELDS)),np.nan)
    return dict(names=names,numeric=ni,categorical=ci,core=numeric_fit(core[:,ni]),
                vocab=[np.unique(core[np.isfinite(core[:,i]),i]).tolist() for i in ci],events=numeric_fit(values))


def transform(core,tokens,mask,norm):
    num=numeric_transform(core[:,norm['numeric']],norm['core'])
    cats=[]
    for i,values in zip(norm['categorical'],norm['vocab']):
        mapping={v:j+1 for j,v in enumerate(values)}
        cats.append(np.asarray([mapping.get(float(v),0) for v in core[:,i]],np.int64))
    cat=np.column_stack(cats) if cats else np.empty((len(core),0),np.int64)
    events=numeric_transform(tokens,norm['events']);events=np.where(mask[...,None],events,0)
    if not np.isfinite(num).all() or not np.isfinite(events).all():raise ValueError('Non-finite transformed input')
    return num,cat,events


def edges(mask):
    """Node order: B*K source-event copies, then B target interval-query nodes.

Disjoint query graphs intentionally duplicate a shared physical source event:
its payload is the same, but age and geometric edge attributes are query-specific.
"""
    b,k=mask.shape;rows,slots=torch.where(mask)
    return torch.stack([rows*k+slots,b*k+rows]),slots


class EventMessagePassing(nn.Module):
    def __init__(self,query_dim,hidden=32):
        super().__init__();self.hidden=hidden
        self.source=nn.Sequential(nn.Linear(2*len(E.PAYLOAD),hidden),nn.ReLU())
        self.edge=nn.Sequential(nn.Linear(2*len(E.EDGES)+3,hidden),nn.ReLU())
        self.query=nn.Linear(query_dim,hidden)
        self.message=nn.Sequential(nn.Linear(hidden*2,hidden),nn.ReLU())
        # A single linear score on [source, edge, query] would add the same
        # query term to every neighbour; softmax would cancel it completely.
        # Nonlinearity makes the target context affect relative edge weights.
        self.score=nn.Sequential(nn.Linear(hidden*3,hidden),nn.Tanh(),nn.Linear(hidden,1))

    def forward(self,query,tokens,mask):
        b,k,f=tokens.shape;n=len(E.TOKEN_FIELDS);p=len(E.PAYLOAD)
        if (k,f)!=(3,2*n) or mask.shape!=(b,k):raise ValueError('Bad event tensor')
        topology,types=edges(mask);context=query.new_zeros((b,self.hidden))
        if not topology.shape[1]:return context,topology,query.new_zeros(0)
        flat=tokens.reshape(-1,f)[topology[0]];targets=topology[1]-b*k
        payload=torch.cat([flat[:,:p],flat[:,n:n+p]],dim=1)
        quality=torch.cat([flat[:,p:n],flat[:,n+p:],torch.nn.functional.one_hot(types,3).to(flat.dtype)],dim=1)
        source=self.source(payload);edge=self.edge(quality);q=self.query(query)[targets]
        message=self.message(torch.cat([source,edge],dim=1))
        logits=self.score(torch.cat([source,edge,q],dim=1)).squeeze(-1)
        # At most one source per relation; dense softmax is just the bounded
        # neighbourhood implementation of this explicit directed edge list.
        dense=logits.new_full((b,k),-torch.inf);dense[targets,types]=logits
        active=mask.any(1);dense[~active]=0
        weights=torch.softmax(dense,dim=1)[targets,types]
        context.index_add_(0,targets,message*weights[:,None])
        return context,topology,weights


class EventSTGCN(nn.Module):
    def __init__(self,c_in,norm,mode='event',channels=16,hidden=32):
        super().__init__()
        if mode not in ('flat','event'):raise ValueError('Use matched flat or event control')
        self.mode=mode
        self.embeddings=nn.ModuleList([nn.Embedding(len(v)+1,4,padding_idx=0) for v in norm['vocab']])
        core_dim=2*len(norm['numeric'])+4*len(self.embeddings)
        # Self-only temporal backbone: no expensive or semantically unrelated
        # old spatial/transfer graph. New cross-vehicle edges live below.
        identity=torch.eye(1).to_sparse_csr()
        self.backbone=S.STGCN(c_in,channels,[identity],0,1,bottleneck=channels,path=False)
        # Build only the two temporal/ST blocks with a self relation.
        # The inherited point head/route embedding are not used or trained.
        self.backbone.head=nn.Identity();self.backbone.route_emb.weight.requires_grad_(False)
        query_dim=channels+core_dim
        # Different branch sizes must not shift the random stream used for
        # the common prediction head. Same seed => identical common weights.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+17)
            if mode=='event':self.events=EventMessagePassing(query_dim,hidden)
            else:self.events=nn.Sequential(nn.Linear(3*(2*len(E.TOKEN_FIELDS)+1),hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(query_dim+hidden,64),nn.ReLU(),nn.Linear(64,3))

    def forward(self,grid,node,numeric,categorical,tokens,mask,known_ts,issue_ts,return_graph=False):
        if torch.any(mask & (~torch.isfinite(known_ts) | (known_ts>issue_ts[:,None]))):
            raise ValueError('Future event message')
        n=grid.shape[-1]
        eye=torch.sparse_csr_tensor(torch.arange(n+1,device=grid.device),torch.arange(n,device=grid.device),
                                    torch.ones(n,device=grid.device,dtype=grid.dtype),size=(n,n))
        self.backbone.b1.g.adjs=[eye];self.backbone.b2.g.adjs=[eye]
        emb=self.backbone.embed(grid)[0,node]
        core=torch.cat([numeric]+[e(categorical[:,i]) for i,e in enumerate(self.embeddings)],dim=1)
        query=torch.cat([emb,core],dim=1)
        if self.mode=='event':context,topology,weights=self.events(query,tokens,mask)
        else:
            values=torch.cat([tokens*mask[...,None],mask[...,None].to(tokens.dtype)],dim=-1)
            context=self.events(values.flatten(1))*mask.any(1,keepdim=True)
            topology,weights=None,None
        raw=self.head(torch.cat([query,context],dim=1))
        median=raw[:,0];gaps=torch.nn.functional.softplus(raw[:,1:])
        q=torch.stack([median-gaps[:,0],median,median+gaps[:,1]],dim=1)
        return (q,topology,weights) if return_graph else q
