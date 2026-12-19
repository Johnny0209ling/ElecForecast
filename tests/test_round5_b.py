import unittest
import torch

from round5.model import CalendarTiDE, weighted_loss
from round5.run import B_PLAN


class Round5BTests(unittest.TestCase):
    def test_weighted_objectives(self):
        err = torch.tensor([0.5, -2., 500.], requires_grad=True)
        weights = torch.tensor([2., 1., 0.])
        for key, expected in [('B4-1', 1.4), ('B4-3', 1.75 / 3), ('B1', 1.5)]:
            loss = weighted_loss(err, weights, B_PLAN[key])
            self.assertAlmostEqual(loss.item(), expected, places=6)
            self.assertEqual(torch.autograd.grad(loss, err)[0][-1].item(), 0.)

    def test_adapters(self):
        arch = dict(width=16, projection_dim=2, decoder_dim=2, dropout=.1, linear_residual_rank=8,
                    encoder_layers=1, decoder_layers=1, event_hidden=16, temporal_hidden=8)
        data = [torch.randn(2, 1344), torch.randn(2, 1344, 23),
                torch.randn(2, 960, 23), torch.zeros(2, 960, 3)]
        data[2][:, :, -3] = 0.
        data[2][:, :96, -3] = 1.
        torch.manual_seed(42)
        control = CalendarTiDE(arch, 14, []).eval()(*data).detach()
        for key in B_PLAN:
            torch.manual_seed(42)
            net = CalendarTiDE(arch, 14, [], B_PLAN[key].get('adapter')).eval()
            pred = net(*data)
            torch.testing.assert_close(pred, control, rtol=0, atol=0)
            loss = weighted_loss(pred, torch.ones_like(pred), B_PLAN[key])
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
            with torch.no_grad():
                if key == 'B6':
                    net.holiday[-1].bias.fill_(1.)
                    torch.testing.assert_close(net(*data), control + data[2][:, :, -3])
                if key == 'B1':
                    net.gate.net[-1].bias.fill_(1.)
                    self.assertFalse(torch.equal(net(*data), control))
                    torch.testing.assert_close(net.gate(data[1])[..., 19], data[1][..., 19])
