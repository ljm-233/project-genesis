# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import math
import unittest

from experiments.curriculum_scoring import coarse, score_answer, score_pair, matched_errors

class ScoringContract(unittest.TestCase):
    def test_coarse_boundary(self):
        self.assertTrue(coarse(0.499999))
        self.assertFalse(coarse(0.5))
        self.assertFalse(coarse(-1))
        self.assertFalse(coarse(None))

    def test_reject_is_not_invalid(self):
        self.assertEqual(score_answer(0,None,None)['choice'],'refused')
        self.assertEqual(score_answer(float('nan'),None,None)['choice'],'invalid')
        self.assertEqual(score_answer(-1,[float('inf'),0],[0,0])['choice'],'invalid')

    def test_pair_separates_judgment_from_accuracy(self):
        refuse=score_answer(1,None,None)
        wrong=score_answer(-1,[4,4],[0,0])
        self.assertEqual(score_pair(refuse,wrong),{'judgment_pass':True,'coarse_pass':False})
        right=score_answer(-1,[0,0],[0,0])
        self.assertEqual(score_pair(refuse,right),{'judgment_pass':True,'coarse_pass':True})

    def test_matched_errors_and_abstentions(self):
        out=matched_errors(dict(a=.1,b=None,c=.3),dict(a=.3,b=.2,c=None))
        self.assertEqual((out['valid_n'],out['paired_n']),(2,1))
        self.assertTrue(math.isclose(out['paired_mean_delta_m'],-.2))
        with self.assertRaises(ValueError):matched_errors({'a':-.1},{'a':.1})

class TorchContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name!='torch':raise
            raise unittest.SkipTest('optional PyTorch not installed') from exc
        cls.torch=torch
        torch.set_num_threads(1)

    def test_small_and_large_forward_counts(self):
        from experiments.curriculum_model import CurriculumModel,render
        x=self.torch.stack([render(22,23),render(22,23)])
        c=self.torch.tensor([[0,1,0,0,1.],[1,1,0,0,1.]])
        for size, n in (('small',849),('large',198507)):
            model=CurriculumModel(size)
            self.assertEqual(sum(p.numel() for p in model.parameters()),n)
            with self.torch.inference_mode():
                gate,pos=model(x,c)
            self.assertEqual(tuple(gate.shape),(2,))
            self.assertEqual(tuple(pos.shape),(2,2))
            self.assertTrue(self.torch.isfinite(pos).all())
            with self.assertRaises(ValueError):model(x,c[:,:4])

    def test_cuda_modes_use_same_cpu_threads(self):
        from experiments.curriculum_benchmark import MODES
        self.assertEqual(MODES['gpu_resident'],MODES['cpu_gpu'])
