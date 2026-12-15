import unittest
from types import SimpleNamespace
from unittest.mock import patch

from functions.cvmc_controller import (CVMCConfig, CVMCController, fifo_order,
                                       target_time, solve_trajectory, trajectory_state)


def av(vid, stream, distance, speed=20, now=0):
    return dict(id=vid, stream=stream, distance=distance, speed=speed,
                time=now, max_speed=27.78, lane='inflow_highway_0' if stream == 'M' else 'inflow_merge_0')


def schedule(states):
    config = CVMCConfig()
    previous, targets = None, []
    for state in fifo_order(states):
        target = target_time(state, previous, config)
        previous = dict(stream=state['stream'], target=target)
        targets.append(target)
    return targets


class FakeVehicle:
    def __init__(self, states):
        self.states = {a['id']: a for a in states}
        self.commands = []

    def getIDList(self):
        return list(self.states) + ['mhv_hidden']

    def getLaneID(self, vid):
        return self.states[vid]['lane']  # Reading HV state raises KeyError.

    def getLanePosition(self, vid):
        return 1000 - self.states[vid]['distance']

    def getSpeed(self, vid):
        return self.states[vid]['speed']

    def getMaxSpeed(self, vid):
        return self.states[vid]['max_speed']

    def setSpeed(self, vid, value):
        self.commands.append((vid, 'speed', value))

    def setAcceleration(self, vid, value, duration):
        self.commands.append((vid, 'acc', value))


def controller(states):
    vehicle = FakeVehicle(states)
    traci = SimpleNamespace(vehicle=vehicle, simulation=SimpleNamespace(getTime=lambda: 0),
                            lane=SimpleNamespace(getLength=lambda lane: 1000, getMaxSpeed=lambda lane: 30))
    return CVMCController(traci), vehicle


class TestCVMC(unittest.TestCase):
    def test_cross_stream_buffer(self):
        self.assertEqual(schedule([av('mav1', 'M', 100), av('rav1', 'R', 110)]), [5, 6.5])

    def test_no_unnecessary_delay(self):
        self.assertEqual(schedule([av('mav1', 'M', 100), av('rav1', 'R', 160)]), [5, 8])

    def test_physical_order_and_zero_same_stream_gap(self):
        states = [av('mav1', 'M', 100, 10), av('mav2', 'M', 120, 30)]
        self.assertEqual([a['id'] for a in fifo_order(states)], ['mav1', 'mav2'])
        self.assertEqual(schedule(states), [10, 10])

    def test_recursive_schedule(self):
        states = [av('mav1', 'M', 100), av('rav1', 'R', 110),
                  av('mav2', 'M', 120), av('rav2', 'R', 130)]
        self.assertEqual(schedule(states), [5, 6.5, 8, 9.5])

    def test_lock_and_new_arrival(self):
        states = [av('mav1', 'M', 100), av('rav1', 'R', 90), av('mav2', 'M', 130)]
        order = fifo_order(states, ['mav1', 'rav1'])
        self.assertLess([a['id'] for a in order].index('mav1'), [a['id'] for a in order].index('rav1'))
        self.assertIsNone(fifo_order(states, ['mav2', 'mav1']))

    def test_no_av_and_information_boundary(self):
        ctrl, vehicle = controller([])
        ctrl.step(0)
        self.assertEqual(vehicle.commands, [])
        ctrl, _ = controller([av('mav1', 'M', 100)])
        states, _ = ctrl.read_states()
        self.assertEqual([a['id'] for a in states], ['mav1'])

    def test_failed_target_does_not_commit_suffix(self):
        states = [av('mav1', 'M', 100), av('rav1', 'R', 110), av('mav2', 'M', 120)]
        ctrl, _ = controller(states)
        with patch('functions.cvmc_controller.solve_trajectory', return_value=None):
            ctrl.step(0)
        self.assertEqual(ctrl.locked, ['mav1'])
        self.assertEqual(ctrl.plans, {})
        self.assertEqual(ctrl.stats['solver_failures'], 1)

    def test_feasible_solver_and_infeasible_target(self):
        state = av('rav1', 'R', 200)
        plan = solve_trajectory(state, 12, CVMCConfig())
        self.assertIsNotNone(plan)
        distance, speed = trajectory_state(plan, 12)
        self.assertAlmostEqual(distance, 0, places=3)
        self.assertGreaterEqual(speed, 5)
        self.assertIsNone(solve_trajectory(state, 0.1, CVMCConfig()))

    def test_single_stream_not_delayed(self):
        ctrl, vehicle = controller([av('mav1', 'M', 100, 10), av('mav2', 'M', 120, 30)])
        ctrl.step(0)
        self.assertEqual(ctrl.plans, {})
        self.assertEqual(vehicle.commands, [])

    def test_release_on_ms_entry_and_keep_buffer(self):
        state = av('rav1', 'R', 200)
        ctrl, vehicle = controller([state])
        ctrl.previous_ids = {'rav1'}
        ctrl.locked = ['rav1']
        ctrl.plans['rav1'] = solve_trajectory(state, 12, CVMCConfig())
        vehicle.states['rav1']['lane'] = 'ws_0'
        ctrl.step(1)
        self.assertEqual(ctrl.plans, {})
        self.assertEqual(vehicle.commands, [('rav1', 'speed', -1)])
        self.assertEqual(ctrl.recent_entries, [dict(stream='R', target=0)])

    def test_new_av_triggers_between_periods(self):
        ctrl, vehicle = controller([av('mav1', 'M', 100)])
        ctrl.step(0)
        vehicle.states['rav1'] = av('rav1', 'R', 110)
        ctrl.step(1)
        self.assertEqual(ctrl.stats['updates'], 2)
        self.assertEqual(ctrl.locked, ['mav1', 'rav1'])
        self.assertIn('rav1', ctrl.plans)

    def test_invalid_curve_releases_dependent_suffix(self):
        state = av('rav1', 'R', 200)
        ctrl, vehicle = controller([state])
        ctrl.previous_ids = {'rav1'}
        ctrl.locked = ['rav1']
        ctrl.plans['rav1'] = solve_trajectory(state, 12, CVMCConfig())
        vehicle.states['rav1']['distance'] = 100
        ctrl.step(1)
        self.assertEqual(ctrl.stats['replans'], 1)
        self.assertEqual(ctrl.plans, {})
        self.assertIn(('rav1', 'speed', -1), vehicle.commands)

    def test_ms_history_applies_to_opposite_stream(self):
        ctrl, _ = controller([av('mav1', 'M', 20)])
        ctrl.recent_entries = [dict(stream='R', target=0)]
        with patch('functions.cvmc_controller.solve_trajectory', return_value=None) as solve:
            ctrl.step(0)
        self.assertEqual(solve.call_args.args[1], 1.5)


if __name__ == '__main__':
    unittest.main()
