import unittest

import torch

from src.mozi.aggregation import aggregate


def ideal(grads, state, bound=5, **kwargs):
    """Deterministic zero-mask control, not the production default."""
    return aggregate(grads, 'aion', state=state, initial_bound=bound,
                     initial_gradient=torch.ones_like(grads[0]) if not state else None,
                     decimal_places=None, raw_masks=torch.zeros_like(grads), **kwargs)


class AionTests(unittest.TestCase):
    def test_filter_boundary_nonfinite_and_sum(self):
        grads = torch.tensor([[3., 4.], [0., 2.], [6., 0.],
                              [float('nan'), 0.], [float('inf'), 0.]])
        state = {}
        result = ideal(grads, state)
        torch.testing.assert_close(result, torch.tensor([3., 6.]))
        self.assertEqual(state['keep'].tolist(), [True, True, False, False, False])
        self.assertTrue(torch.isnan(grads[3, 0]))

    def test_masks_change_detection_in_both_directions(self):
        grads = torch.tensor([[3.9], [-4.1], [1.]], dtype=torch.float64)
        original = grads.clone()
        state = {}
        result = aggregate(grads, 'aion', state=state, initial_bound=4,
                           initial_gradient=torch.ones(1), hmax=1,
                           raw_masks=torch.ones_like(grads), decimal_places=None)
        # Plaintext would retain +3.9 and reject -4.1; masking reverses both.
        self.assertEqual(state['keep'].tolist(), [False, True, True])
        torch.testing.assert_close(state['norms'], torch.tensor([4.1, 3.9, 1.2], dtype=torch.float64))
        torch.testing.assert_close(result, torch.tensor([-3.1], dtype=torch.float64))
        self.assertAlmostEqual(state['mask_linf'], 2)  # Excluded mask must not be removed.
        torch.testing.assert_close(grads, original)

    def test_evolution_includes_mask_infinity_norm_and_previous_alpha(self):
        state = {}
        for i, (values, masks) in enumerate((([[3., 4.]], [[1., 0.]]),
                                             ([[0., 2.]], [[0., 2.]]),
                                             ([[4., 0.]], [[2., 0.]]))):
            aggregate(torch.tensor(values, dtype=torch.float64), 'aion',
                      state=state, initial_bound=10, hmax=2, decimal_places=None,
                      initial_gradient=torch.tensor([10., 0.]) if i == 0 else None,
                      raw_masks=torch.tensor(masks))
            if i == 0:
                self.assertAlmostEqual(state['score_history'][0], 6)  # 5 + 1*1
            if i == 1:
                self.assertAlmostEqual(state['score_history'][1], 2.8)  # 2 + .4*2
        self.assertAlmostEqual(state['bound'], 10 * 2.8 / 6)
        self.assertAlmostEqual(state['alpha'], .2)  # beta*||x2||inf/hmax

    def test_mean_uses_mean_mask_and_preserves_shape_dtype(self):
        grads = torch.tensor([[[2.]], [[4.]]], dtype=torch.float64)
        state = {}
        result = aggregate(grads, 'aion', state=state, initial_bound=10,
                           initial_gradient=torch.tensor([[10.]]), reduction='mean',
                           hmax=2, raw_masks=torch.tensor([[[1]], [[2]]]), decimal_places=None)
        torch.testing.assert_close(result, grads.mean(0))
        self.assertAlmostEqual(state['mask_linf'], 1.5)
        self.assertAlmostEqual(state['score_history'][0], 4.5)

    def test_dmc_dmr_quantization_and_extreme_errors(self):
        grads = torch.tensor([[.12345, -.23456], [.34567, .45678], [.56789, .67891]], dtype=torch.float64)
        state = {}
        result = aggregate(grads, 'aion', state=state, initial_bound=100,
                           initial_gradient=torch.ones(2), decimal_places=3,
                           reconstruction_error=torch.tensor([2, -2]),
                           generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(result, torch.round(grads, decimals=3).sum(0))
        self.assertEqual(state['extra_digits'], 1)
        self.assertEqual(state['accepted_count'], 3)

    def test_small_hmax_can_leave_numeric_error_after_rounding(self):
        state = {}
        result = aggregate(torch.tensor([[.1], [.2]], dtype=torch.float64), 'aion',
                           state=state, initial_bound=1, initial_gradient=torch.ones(1),
                           hmax=10, decimal_places=2, raw_masks=torch.tensor([[1], [2]]),
                           reconstruction_error=torch.tensor([1]))
        # alpha=20, scale=1000; residual=alpha*e/scale=.02 survives DMR.
        self.assertAlmostEqual(result.item(), .32)
        self.assertAlmostEqual(state['score_history'][0], .36)

    def test_random_simulation_reproducible_across_rounds(self):
        def run():
            state = {}
            generator = torch.Generator().manual_seed(23)
            observations = []
            for i in range(3):
                result = aggregate(torch.ones(3, 4, dtype=torch.float64), 'aion',
                                   state=state, initial_bound=100, generator=generator,
                                   initial_gradient=torch.ones(4) if i == 0 else None)
                observations.append((result, state['norms'].clone(), state['bound']))
            return observations
        a, b = run(), run()
        for first, second in zip(a, b):
            torch.testing.assert_close(first[0], second[0])
            torch.testing.assert_close(first[1], second[1])
            self.assertEqual(first[2], second[2])
            self.assertTrue((first[1] > 2).all())  # Nonzero masks, not plaintext norms.
        self.assertFalse(torch.equal(a[0][1], a[1][1]))

    def test_empty_acceptance_does_not_advance(self):
        state = {}
        ideal(torch.tensor([[1.]]), state, 2)
        before = state.copy()
        with self.assertRaisesRegex(ValueError, 'rejected all'):
            ideal(torch.tensor([[3.]]), state, 2)
        self.assertEqual(state['round'], before['round'])
        self.assertEqual(state['score_history'], before['score_history'])
        self.assertEqual(state['bound'], before['bound'])

    def test_zero_history_and_reconsideration(self):
        state = {}
        for value in (0., 1., 2.):
            ideal(torch.tensor([[value]]), state, 3)
        self.assertEqual(state['bound'], 3)
        state = {}
        for values in ([[6.], [20.]], [[3.], [20.]], [[2.], [4.]]):
            result = ideal(torch.tensor(values), state, 10)
        self.assertEqual(state['bound'], 5)
        self.assertEqual(result.item(), 6)
        self.assertEqual(state['keep'].tolist(), [True, True])
        ideal(torch.tensor([[8.]]), state, 10)
        self.assertEqual(state['bound'], 10)

    def test_invalid_configuration_and_masks(self):
        base = dict(state={}, initial_bound=3, initial_gradient=torch.ones(1))
        for options in ({'beta': 0}, {'beta': 1}, {'hmax': 0}, {'hmax': 1.5},
                        {'decimal_places': -1}, {'decimal_places': 1.5},
                        {'raw_masks': torch.tensor([[-1]])},
                        {'raw_masks': torch.tensor([[.5]])},
                        {'raw_masks': torch.tensor([[float('nan')]])},
                        {'reconstruction_error': torch.tensor([1])},
                        {'initial_gradient': None}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                aggregate(torch.ones(1, 1), 'aion', **(base | options))
        state = {}
        ideal(torch.ones(1, 1), state)
        with self.assertRaises(ValueError):
            ideal(torch.ones(1, 1), state, reduction='mean')
        for grads in (torch.empty(0, 2), torch.empty(2, 0), torch.ones(2), torch.ones(2, 2).long()):
            with self.assertRaises(ValueError):
                aggregate(grads, 'aion', state={}, initial_bound=3)
        for bound in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                aggregate(torch.ones(1, 1), 'aion', **(base | {'initial_bound': bound}))


if __name__ == '__main__':
    unittest.main()
