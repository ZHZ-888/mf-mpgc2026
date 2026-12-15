import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from functions.ramp_platoon_generator import RampPlatoonGenerator, GenerationInfeasibleError
from functions.vehicle_generation3 import VehGen


class TestRampPlatoonGenerator(unittest.TestCase):
    def test_parameter_grid(self):
        for avp in (0.1, 0.2, 0.3):
            for spr in (0.3, 0.5, 0.7):
                for seed in range(5):
                    with self.subTest(avp=avp, spr=spr, seed=seed):
                        generator = RampPlatoonGenerator(1500, avp, 1200, spr, seed,
                                                         sparse_gap_boundary=(5, 8))
                        result = generator.generate()
                        rows, manifest, summary = result.values()
                        self.assertEqual(len(rows), 500)
                        self.assertEqual(sum(r['vehicle_type'] == 'av' for r in rows), int(500*avp))
                        self.assertEqual(sum(p['size'] for p in manifest), 500)
                        self.assertEqual(sum(r['is_leader'] for r in rows), summary['K'])
                        self.assertEqual(summary['K_std'], int(spr*summary['K']+0.5))
                        self.assertEqual(sum(p['platoon_category'] == 'Standard' for p in manifest), summary['K_std'])
                        self.assertLessEqual(summary['K'], int(500*avp))
                        self.assertEqual(len(set(r['vehicle_id'] for r in rows)), 500)
                        for p in manifest:
                            members = [r for r in rows if r['platoon_id'] == p['platoon_id']]
                            self.assertEqual(p['dpt_ts'], members[0]['dpt_ts'])
                            self.assertEqual(p['platoon_type'], ''.join(
                                'A' if row['vehicle_type'] == 'av' else 'H' for row in members
                            ))
                            gaps = p['follower_gap']
                            if p['platoon_category'] == 'Sparse':
                                self.assertTrue(2 <= p['size'] <= 12)
                                self.assertTrue(any(5 <= gap <= 8 for gap in gaps))
                                self.assertTrue(all(type(gap) is int and (gap == 1 or 5 <= gap <= 8)
                                                    for gap in gaps))
                            elif p['platoon_category'] == 'Oversized':
                                self.assertGreater(p['size'], 12)
                                self.assertTrue(all(g == 1 for g in gaps))
                        self.assertEqual(result, generator.generate())

    def test_counts_do_not_depend_on_spr(self):
        for spr in (0, 0.3, 0.5, 0.7, 1):
            g = RampPlatoonGenerator(1800, 0.2, 1000, spr, 3, sparse_gap_boundary=(5, 8))
            g.generate()
            self.assertEqual(g.summary['actual_tp'], 1000)
            self.assertEqual(g.summary['actual_avp'], 0.2)

    def test_oversized_sizes_share_a_prefix_across_spr(self):
        for seed in (2, 3):
            sequences = []
            for spr in (0.3, 0.5, 0.7):
                result = RampPlatoonGenerator(1500, 0.1, 1300, spr, seed).generate()
                oversized = sorted(
                    (p for p in result['manifest'] if p['platoon_category'] == 'Oversized'),
                    key=lambda p: int(p['platoon_id'][2:]),
                )
                sequences.append([p['size'] for p in oversized])
                self.assertEqual(len(result['schedule']), 541)
            longest = max(sequences, key=len)
            self.assertTrue(all(sequences))
            for sequence in sequences:
                self.assertEqual(sequence, longest[:len(sequence)])

    def test_bias_lengthens_only_extra_oversized_platoons(self):
        def oversized_sizes(result):
            platoons = sorted(result['manifest'], key=lambda p: int(p['platoon_id'][2:]))
            return [p['size'] for p in platoons if p['platoon_category'] == 'Oversized']

        for seed in range(2, 8):
            reference = RampPlatoonGenerator(1500, 0.1, 1300, 0.7, seed).generate()
            baseline = RampPlatoonGenerator(1500, 0.1, 1300, 0.3, seed).generate()
            shared = oversized_sizes(reference)
            biased = RampPlatoonGenerator(
                1500, 0.1, 1300, 0.3, seed, oversized_shared_count=len(shared)
            ).generate()
            before, after = oversized_sizes(baseline), oversized_sizes(biased)
            self.assertEqual(after[:len(shared)], shared)
            self.assertEqual(len(after), len(before))
            self.assertGreater(sum(after), sum(before))
            for old, new in zip(before, after):
                self.assertTrue(new == old or (new > old and 17 <= new <= 20))
            self.assertEqual(len(biased['schedule']), 541)

    def test_single_platoon_and_empty_input(self):
        for spr in (0, 1):
            g = RampPlatoonGenerator(360, 0.1, 100, spr, 1)
            g.generate()
            self.assertEqual(g.k, 1)
            self.assertEqual(g.manifest[0]['platoon_category'], 'Sparse' if spr == 0 else 'Standard')
        self.assertEqual(RampPlatoonGenerator(1500, 0, 0, 0.7).generate()['schedule'], [])

    def test_infeasible_inputs(self):
        for kwargs in [dict(st=1500, av_p=0, fr=100, ramp_spr=0.7),
                       dict(st=1500, av_p=0.01, fr=1200, ramp_spr=1, mean_size=7.75),
                       dict(st=3600, av_p=1, fr=1, ramp_spr=0, mean_size=1)]:
            with self.assertRaises(GenerationInfeasibleError):
                RampPlatoonGenerator(**kwargs)
        with self.assertRaisesRegex(ValueError, 'Uncalibrated'):
            RampPlatoonGenerator(1500, 0.15, 1200, 0.7)
        for boundary in ((1, 8), (8, 5), (5, 8.5)):
            with self.assertRaises(ValueError):
                RampPlatoonGenerator(1500, 0.1, 1200, 0.7, sparse_gap_boundary=boundary)
        with self.assertRaisesRegex(GenerationInfeasibleError, 'window too short'):
            RampPlatoonGenerator(100, 0.2, 7200, 0).generate()

    def test_sampling_exhaustion_is_bounded(self):
        g = RampPlatoonGenerator(3600, 0.2, 10, 0, seed=1, max_attempts=2)
        rng = Mock()
        rng.binomial.return_value = 2
        with self.assertRaisesRegex(GenerationInfeasibleError, 'sampling exhausted'):
            g._generate_composition(rng)
        self.assertEqual(rng.binomial.call_count, 2)

    def test_custom_gap_export_and_insert(self):
        g = RampPlatoonGenerator(1500, 0.3, 1200, 0.5, 7, sparse_gap_boundary=(4, 4),
                                 free_follower_probability=1)
        result = g.generate()
        sparse = [p for p in g.manifest if p['platoon_category'] == 'Sparse']
        self.assertTrue(sparse)
        for p in sparse:
            self.assertEqual(p['follower_gap'], [4] * (p['size'] - 1))
        with tempfile.TemporaryDirectory() as directory:
            g.export(directory)
            self.assertEqual(json.loads((Path(directory)/'summary.json').read_text())['sparse_gap_boundary'], [4, 4])
        generator = VehGen(Mock(), seed=7)
        departures = {round(r['dpt_ts']*10): r for r in result['schedule']}
        with patch.object(generator, '_add_vehicle') as add:
            for step in range(15000):
                generator.ramp_schedule_gen(step, departures)
        self.assertEqual(add.call_count, 500)
        for call, row in zip(add.call_args_list, g.schedule):
            self.assertEqual(call.args, (row['vehicle_id'], 'route_r', 10, row['vehicle_type']))

    def test_local_rng_does_not_modify_global_rng(self):
        random.seed(31)
        state = random.getstate()
        RampPlatoonGenerator(1500, 0.2, 1200, 0.7, 5).generate()
        self.assertEqual(state, random.getstate())


if __name__ == '__main__':
    unittest.main()
