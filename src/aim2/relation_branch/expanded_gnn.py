"""Bounded six-event neural controls with aligned temporal/path edge inputs.

One directed event -> section-at-query edge, then query aggregation. Relative
section order and distance enter edge scoring. This is NOT a recurrent route
simulator or a multi-hop model of propagation along all remaining sections.
"""
import numpy as np
import torch
from torch import nn

from aim2.relation_branch import event_gnn as G, event_expanded as X, graph_reject as N


def fit_norm(core,names,tokens,mask):
    norm=G.fit_norm(core,names,tokens,mask)
    if not mask.any():norm['events']=G.numeric_fit(np.full((1,len(X.TOKEN_FIELDS)),np.nan))
    return norm


class Messages(nn.Module):
    def __init__(self,query_dim,hidden=32):
        super().__init__();self.hidden=hidden
        self.source=nn.Sequential(nn.Linear(6,hidden),nn.ReLU())
        self.edge=nn.Sequential(nn.Linear(2*(len(X.TOKEN_FIELDS)-3)+3,hidden),nn.ReLU())
        self.query=nn.Linear(query_dim,hidden)
        self.message=nn.Sequential(nn.Linear(hidden*2,hidden),nn.ReLU())
        self.score=nn.Sequential(nn.Linear(hidden*3,hidden),nn.Tanh(),nn.Linear(hidden,1))

    def forward(self,query,tokens,mask):
        b,k,f=tokens.shape;n=len(X.TOKEN_FIELDS)
        if (k,f)!=(6,2*n) or mask.shape!=(b,k):raise ValueError('Bad expanded event schema')
        topology,slots=G.edges(mask)
        if not topology.shape[1]:return query.new_zeros((b,self.hidden)),topology,query.new_zeros(0)
        flat=tokens.reshape(-1,f)[topology[0]];targets=topology[1]-b*k
        payload=torch.cat([flat[:,:3],flat[:,n:n+3]],dim=1)
        quality=torch.cat([flat[:,3:n],flat[:,n+3:],nn.functional.one_hot(slots//2,3).to(flat.dtype)],dim=1)
        source=self.source(payload);edge=self.edge(quality);q=self.query(query)[targets]
        value=self.message(torch.cat([source,edge],dim=1))
        logits=self.score(torch.cat([source,edge,q],dim=1)).squeeze(-1)
        scores=query.new_zeros((b,k));scores[targets,slots]=logits
        messages=query.new_zeros((b,k,self.hidden));messages[targets,slots]=value
        context,weights=N.aggregate(scores,messages,mask,True)
        return context,topology,weights[targets,slots]


def zero_output(module,inputs,output):
    return output[0]*0,output[1],output[2]*0


class Network(G.EventSTGCN):
    def __init__(self,c_in,norm,mode,channels=16,hidden=32):
        if mode not in ('flat','event','zero'):raise ValueError('Unknown neural control')
        super().__init__(c_in,norm,'event',channels,hidden)
        query_dim=self.events.query.in_features
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+17)
            reference=Messages(query_dim,hidden)
            if mode=='flat':
                count=sum(v.numel() for v in reference.parameters());width=6*(2*len(X.TOKEN_FIELDS)+1)
                middle=max(1,round((count-hidden)/(width+1+hidden)))
                torch.manual_seed(torch.initial_seed())
                self.events=nn.Sequential(nn.Linear(width,middle),nn.ReLU(),nn.Linear(middle,hidden),nn.ReLU())
                self.mode='flat'
            else:
                self.events=reference
                if mode=='zero':self.events.register_forward_hook(zero_output)
