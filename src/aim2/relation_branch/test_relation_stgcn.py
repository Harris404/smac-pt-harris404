import unittest
import sqlite3
from types import SimpleNamespace
import numpy as np
import torch
from aim2 import stgcn as S
from aim2.relation_branch import relation_stgcn as R
from aim2.relation_branch import comparison_data as D


class RelationNeuralTests(unittest.TestCase):
    def test_graph_edges_only_use_supplied_archive_and_ordered_stops(self):
        with sqlite3.connect(':memory:') as cx:
            cx.execute('CREATE TABLE times(trip TEXT,seq INT,stop TEXT)')
            cx.executemany('INSERT INTO times VALUES(?,?,?)',[('t',10,'A'),('t',20,'B'),('t',30,'C')])
            snapshot=SimpleNamespace(cx=cx,coords={'A':(-27.5,153),'B':(-27.5,153.01),'C':(-27.5,153.02)})
            graph,info=D.graph_from_snapshot(snapshot,['A','B','C','future-only'])
            self.assertEqual(graph['route_directed'].tolist(),[[0,1],[1,2]])
            self.assertEqual(info['nodes_with_historical_coordinates'],3)
            for kind in ('route','route_directed','spatial','transfer'):
                self.assertFalse(np.any(graph[kind]==3))

    def test_normalisation_and_unknown_categories_use_train_only(self):
        names=['value','route'];x=np.array([[1,2],[np.nan,3],[10,2]],np.float32)
        norm=R.fit_transform(x,names)
        a,c=R.transform(np.array([[np.nan,99],[1,2]],np.float32),norm)
        self.assertEqual(c.tolist(),[[0],[1]])
        self.assertEqual(a[0].tolist(),[0,0])
        self.assertEqual(a[1,1],1)
        self.assertEqual(norm['vocab'],[[2.,3.]])
        self.assertTrue(np.isfinite(a).all())

    def test_packed_two_layer_graph_outputs_and_gradients_equal_full_graph(self):
        torch.set_num_threads(1);torch.manual_seed(7)
        n=30
        adj={'route_directed':np.array([[i,i+1] for i in range(n-1)],np.int32),
             'spatial':np.array([[2,9],[4,11],[12,19]],np.int32),'transfer':np.empty((0,2),np.int32)}
        for no_graph in (False,True):
            names,aa=S.build_adjacencies(n,adj,no_graph,2)
            scipy=R.scipy_relations(aa)
            norm=R.fit_transform(np.array([[1],[2],[3]],np.float32),['x'])
            model=R.RelationSTGCN(5,dict(channels=8,bottleneck=4),norm,aa,n)
            x=torch.randn(2,5,12,n);x[:,3]=(torch.rand(2,12,n)>.92).float()
            targets=[np.array([3,3,7]),np.array([15,22])]
            node=torch.tensor(np.concatenate(targets));wo=torch.tensor([0,0,0,1,1])
            f=torch.randn(5,2);c=torch.empty(5,0,dtype=torch.long)
            full=model.network(x,wo,node,f,torch.zeros(5,dtype=torch.long))
            full.sum().backward()
            gradients={k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
            model.zero_grad()
            packed,pn,pa=R.pack_windows([a.permute(1,2,0).numpy() for a in x],targets,scipy)
            actual=model(packed,pn,f,c,pa)
            torch.testing.assert_close(actual,full,atol=2e-6,rtol=2e-6)
            actual.sum().backward()
            for k,p in model.named_parameters():
                if p.grad is not None:
                    torch.testing.assert_close(p.grad,gradients[k],atol=3e-5,rtol=3e-5)
            self.assertLess(packed.shape[-1],2*n)


if __name__=='__main__':unittest.main()
