import unittest
import numpy as np
import torch
from aim2.relation_branch import event_gnn as G, graph_reject as N, graph_zero as Z


class ZeroTests(unittest.TestCase):
    def test_same_state_and_zero_context(self):
        norm = G.fit_norm(np.ones((2,1)), ['x'], np.ones((2,3,15)), np.ones((2,3),bool))
        torch.manual_seed(0); a = N.RejectEventSTGCN(2,norm,True)
        torch.manual_seed(0); b = Z.ZeroMessageSTGCN(2,norm)
        self.assertEqual(a.state_dict().keys(), b.state_dict().keys())
        for k,v in a.state_dict().items(): self.assertTrue(torch.equal(v,b.state_dict()[k]))
        query = torch.ones(2, b.events.query.in_features)
        tok = torch.ones(2,3,30); mask = torch.ones(2,3,dtype=torch.bool)
        context, _, weights = b.events(query,tok,mask)
        self.assertEqual(torch.count_nonzero(context),0); self.assertEqual(torch.count_nonzero(weights),0)
        context.sum().backward()
        for v in b.events.parameters():
            self.assertTrue(v.grad is None or torch.count_nonzero(v.grad)==0)

    def test_predictions_ignore_event_values_but_check_time(self):
        torch.set_num_threads(2)
        norm = G.fit_norm(np.ones((2,1)), ['x'], np.ones((2,3,15)), np.ones((2,3),bool))
        b = Z.ZeroMessageSTGCN(4,norm).eval()
        args = [torch.ones(1,4,12,2), torch.tensor([0,1]), torch.ones(2,2),torch.empty((2,0),dtype=torch.long),
                torch.ones(2,3,30),torch.ones(2,3,dtype=torch.bool),torch.ones(2,3),torch.ones(2)*2]
        q = b(*args); args[4] *= 100
        self.assertTrue(torch.equal(q,b(*args)))
        args[6] *= 3
        with self.assertRaisesRegex(ValueError,'Future'): b(*args)


if __name__ == '__main__': unittest.main()
