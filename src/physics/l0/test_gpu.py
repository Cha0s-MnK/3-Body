"""Local CUDA regression. Run with local/torchlib on PYTHONPATH."""
import unittest
import numpy as np
import torch

from cuda_train import ensemble
from train_handoff import model,arrays,initial
from early import LOCAL


class TestGPU(unittest.TestCase):
    def test_optimizer(self):
        torch.set_num_threads(1)
        with np.load(LOCAL/'handoff_100p_4tiers/train.npz') as d:
            x,y,k=arrays(dict(d),False)
        seeds=[42,73,104]
        for ck in ensemble(x,y,k,False,seeds,model,steps=5):
            mx,sx,my,sy=ck['stats']
            torch.manual_seed(ck['seed'])
            net=model(x.shape[1])
            opt=torch.optim.AdamW(net.parameters(),lr=.003)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,5)
            for _ in range(5):
                p=net((torch.Tensor(x)-mx)/sx)
                loss=torch.nn.functional.smooth_l1_loss(p[:,:13],(torch.Tensor(y)-my)/sy)
                loss=loss+.25*torch.nn.functional.cross_entropy(p[:,13:],torch.LongTensor(k))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            for name,v in net.state_dict().items():
                torch.testing.assert_close(ck['weights'][name],v,atol=2e-5,rtol=1e-4)

    def test_trajectory(self):
        from preview import state,compile_kernel,integrate,match
        from engine import matrix
        with np.load(LOCAL/'handoff_100p_4tiers/train.npz') as d:
            x=d['x']
            np.testing.assert_allclose(state(x),[matrix(initial(a))[:,1:] for a in x],atol=1e-14)
            kernel=compile_kernel()
            a,b=[integrate(kernel,x,eta) for eta in (.025,.0125)]
            ref=b.copy()
            ref[:,:18]=d['state'].reshape(-1,18)
            ref[:,21]=d['dt']
            ref[:,24]=d['k']
            mask=match(a,b)
            self.assertGreater(mask.sum(),180)
            self.assertTrue(match(b,ref)[mask].all())


if __name__=='__main__':
    unittest.main()
