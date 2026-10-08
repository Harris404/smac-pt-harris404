import unittest
import numpy as np
import torch
from aim2.relation_branch import event_expanded as X, event_gnn as G, expanded_gnn as M, expanded_study as S


class ExpandedNeuralTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(0)

    def test_joint_flat_record_and_mask(self):
        tokens=np.arange(6*19,dtype=np.float32).reshape(1,6,19);mask=np.ones((1,6),bool);mask[0,1]=False
        flat,names=S.flat_inputs(np.array([[1,2]],np.float32),tokens,mask,['h','route'])
        self.assertEqual(flat.shape,(1,122))
        self.assertEqual(flat[0,names.index('msg_strict_1_source_excess_s')],tokens[0,0,0])
        self.assertTrue(np.isnan(flat[0,names.index('msg_strict_2_source_excess_s')]))
        self.assertEqual(flat[0,names.index('msg_skip_2_sections_before_target')],tokens[0,5,16])

    def test_message_permutation_invariance_within_relation_and_missing(self):
        layer=M.Messages(4,8);q=torch.randn(2,4);tokens=torch.randn(2,6,38);mask=torch.ones(2,6,dtype=torch.bool)
        mask[1]=False;h,edges,w=layer(q,tokens,mask)
        changed=tokens.clone();changed[:,[0,1]]=tokens[:,[1,0]]
        torch.testing.assert_close(h,layer(q,changed,mask)[0])
        self.assertEqual(h[1].abs().sum(),0)
        self.assertTrue(torch.all(w>=0));self.assertLess(float(w.sum()),1)
        changed[1]=float('nan');torch.testing.assert_close(h,layer(q,changed,mask)[0])

    def test_path_edge_attributes_affect_messages(self):
        layer=M.Messages(4,8);q=torch.randn(1,4);tokens=torch.randn(1,6,38,requires_grad=True)
        mask=torch.ones(1,6,dtype=torch.bool);h,_,_=layer(q,tokens,mask)
        h.sum().backward();self.assertGreater(float(tokens.grad[:,:,15:19].abs().sum()),0)

    def test_common_initial_state_and_parameter_budget(self):
        core=np.ones((2,67));norm=M.fit_norm(core,['h']+[f'x{i}' for i in range(66)],np.ones((2,6,19)),np.ones((2,6),bool))
        torch.manual_seed(0);flat=M.Network(5,norm,'flat')
        torch.manual_seed(0);event=M.Network(5,norm,'event')
        torch.manual_seed(0);zero=M.Network(5,norm,'zero')
        for name,value in event.state_dict().items():
            torch.testing.assert_close(value,zero.state_dict()[name])
            if not name.startswith('events.'):torch.testing.assert_close(value,flat.state_dict()[name])
        n=lambda m:sum(p.numel() for p in m.parameters() if p.requires_grad)
        self.assertLess(abs(n(event)-n(flat))/n(event),.01)

    def test_forward_backward_order_reload_and_future(self):
        core=np.array([[1,0],[2,1]],np.float32);tokens=np.ones((2,6,19),np.float32);mask=np.ones((2,6),bool);mask[1]=False
        norm=M.fit_norm(core,['h','route'],tokens,mask);num,cat,tok=G.transform(core,tokens,mask,norm)
        for mode in ('event','flat','zero'):
            model=M.Network(5,norm,mode)
            args=[torch.randn(1,5,12,2),torch.tensor([0,1]),torch.from_numpy(num),torch.from_numpy(cat),
                  torch.from_numpy(tok),torch.from_numpy(mask),torch.ones(2,6),torch.ones(2)*2]
            q=model(*args);self.assertTrue(torch.all(q[:,0]<=q[:,1]));self.assertTrue(torch.all(q[:,1]<=q[:,2]))
            q.sum().backward();copy=M.Network(5,norm,mode);copy.load_state_dict(model.state_dict())
            torch.testing.assert_close(q,copy(*args));args[-2][0,1]=3
            with self.assertRaisesRegex(ValueError,'Future'):model(*args)

    def test_empty_training_evidence_normalisation_has_full_schema(self):
        norm=M.fit_norm(np.ones((2,1)),['h'],np.full((2,6,19),np.nan),np.zeros((2,6),bool))
        self.assertEqual(len(norm['events']['mean']),19)


if __name__=='__main__':unittest.main()
