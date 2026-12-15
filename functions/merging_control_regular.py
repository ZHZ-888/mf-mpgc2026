"""
merging_control_regular.py
-*- coding: utf-8 -*-
Created on Sun Feb 18 23:58:36 2024

@author: zzha
"""

import math
import numpy as np
import joblib # model prediction
import os
import warnings
from collections import deque # fixed length list
from contextlib import nullcontext

from functions import print_control as prc  # the shared fuction of print control
from functions.optimisation_algo import GetBVCurve2  # Optimiser

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

warnings.filterwarnings("ignore", category=FutureWarning,
                        message="is_sparse is deprecated and will be removed in a future version")

fomula1 = '2*v0*t+2*a*t*t1-a*t1**2-2*D'  # self.D
fomula2 = 'v0*t + 0.5*a*(t-t1)**2 - D'  # constant speed followed by deceleration

class MergingControlRegular:
    def __init__(self, traci, instance_dr, optimizer=True, comp_logger=None, *, t_buffer=1.5):
        self.traci = traci
        self.data_recorder = instance_dr
        self.sim_step = self.data_recorder.sim_step
        self.dic_id_speed = self.data_recorder.dic_speed
        self.length_mcz = self.data_recorder.length_mcz # length of merging control length

        self.amax = 2.6
        self.t_buffer = t_buffer
        self.max_speed = self.data_recorder.max_speed  # ??? 23
        self.ls_v0 = []
        self.ls_teR = []
        self.optimizer = optimizer
        self.comp_logger = comp_logger
        self.current_step = None

        self.dic_platoon_info = {} # {vid:[type, tail_id, length1, length2...]}
        self.dic_rm_leader_map = {} # the cor mavh of ravh
        self.dic_leader_action = {} # {leader: ls_action, ..., }
        self.dic_rm_leader_actor = {} # actor: selected r_leader or m_leader to take action, {(r_leader: m_leader): r_leader, ...}
        self.dic_m_leader_followup_action = {} # spacing creation action of mavh
        # r_leader has a corresponding m_leader; the next m_leader of this m_leader is m_leader_next
        self.dic_ramp_followup = {}  # self.dic_ramp_followup: {r_leader: m_leader_next}

        self.ls_action_leader = [] # leaders need to take action
        self.ls_m_leaders_followup = [] # m_leader need to take Spacing control action

        self.dic_rplatoon_et = {}  # ramp platoon estimate time// {leader_id : [platoon_type, ts_head, ts_tail, update_time]}
        self.dic_mplatoon_et = {}  # mainline platoon estimate time//

        self.dic_leader_action_emerged = {} # record the emerged leader and its action
        self.dic_leader_action_updated = {} # update action start time

        self.speed_control_released = set()
        self.new_leader_flag = False
        self.first_pfz_leader = None
        self.first_pfz_leader_changed = False
        self.first_pfz_leader_arrival_ts = None

        self.speed_level3 = 25
        self.rf_at_model = joblib.load(
            os.path.join(project_root, 'rf_models', 'mr_arrival_prediction_model260831_ndarray.pkl')
        )

    def update_platoon_et(self, step, ls_leader_up, m=True,
                          interval=60, first_pfz_leader=None, pfz_target=None):
        '''
        Params:
            m: mainline; else: ramp
        calls self._get_features()
              self.rf_at_model
        update the estimate arrival time of platoon leader and tail
        ls_leader_up: list of pre_merging (upstream) ramp av leader or mainlane av leader
        :return:
            dic_mplatoon_et ={m_vid, [platoon_type, ts_head, ts_tail, c_ts]}
        '''
        if m:
            self.first_pfz_leader_changed = first_pfz_leader != self.first_pfz_leader
            self.first_pfz_leader = first_pfz_leader
            self.first_pfz_leader_arrival_ts = pfz_target
            if first_pfz_leader and pfz_target is None:
                state = self.data_recorder.get_vid_states(first_pfz_leader)
                if (state["lane"] == "inflow_highway_0" and state["v"] is not None
                        and state["dis"] is not None and state["dis"] > 0):
                    current_time = round(step / 10 + 0.1, 1)
                    travel_time = self.estimate_travel_time(state["v"], state["dis"])
                    self.first_pfz_leader_arrival_ts = current_time + travel_time
        key = '_prev_ls_m_leader_up' if m else '_prev_ls_r_leader_up'
        prev_set = getattr(self, key, set())
        curr_set = set(ls_leader_up)
        new_leaders = curr_set - prev_set
        new_leader_flag = len(new_leaders) > 0
        self.new_leader_flag = new_leader_flag

        if step % interval == 0 or new_leader_flag:
            c_ts = round(step / 10 + 0.1, 1)
            for leader in ls_leader_up:
                if leader == 'ravh6020':
                    pass
                platoon_type = self.data_recorder.dic_leader_ptype.get(leader, "A")
                if platoon_type is None:
                    continue  # pass
                leader_info = self.data_recorder.get_vid_states(leader)
                remain_dis_leader = leader_info['dis'] # remaining dis of this leader
                speed_leader = leader_info['v'] # speed of this leader
                # ts_head, the reaching timestamp of leader
                ts_head = self.estimate_travel_time(speed_leader, remain_dis_leader) + c_ts
                if platoon_type == 'A':
                    # updated 241207, consider in platoon_type = 'A'
                    ts_tail = ts_head
                else:
                    # ts_tail, obtain through prediction model
                    features = self._get_features2(leader)  # 5 features
                    ls_features = list(features)
                    # [platoon_type, leader_to_pv_dis, speed_leader, remain_dis_leader, m]
                    indices = [3, 2, 4, 0, 7]  # the indices of selected features
                    sel_features = [ls_features[i] for i in indices] # selected features
                    sel_features_c = sel_features.copy()
                    self.data_recorder.record_rf_at_features(leader, sel_features, c_ts)
                    sel_features_c[0] = len(sel_features[0])  # organise type 'AH' to length 2
                    travel_time = self.rf_at_model.predict([sel_features_c])[0]
                    ts_tail = travel_time + c_ts
                if m:
                    self.dic_mplatoon_et[leader] = [platoon_type, ts_head, ts_tail, c_ts]
                    self.dic_mplatoon_et = self._fix_platoon_schedule(step, self.dic_mplatoon_et)
                else:
                    self.dic_rplatoon_et[leader] = [platoon_type, ts_head, ts_tail, c_ts]
                    self.dic_rplatoon_et = self._fix_platoon_schedule(step, self.dic_rplatoon_et)
        setattr(self, key, curr_set)
        return (self.dic_mplatoon_et, new_leader_flag) if m else (self.dic_rplatoon_et, new_leader_flag)

    def _fix_platoon_schedule(self, step, dic_et):
        '''
        Enforce temporal consistency of platoon arrivals under congested conditions by
        correcting unrealistic free-flow predictions

        Parameters
        ----------
        dic_et: {leader_id: [platoon_type, ts_head, ts_tail, update_time]}
        et: estimate arrival time of platoon leader and tail
        '''
        # Sort by predicted leader arrival time
        # items = sorted(dic_et.items(), key=lambda x: x[1][1])
        c_ts = round(step / 10 + 0.1, 1)
        veh_on_network = set(self.data_recorder.dic_vid_groups['ls_vehid'])
        prev_tail = None  # Tail arrival time of the previous valid platoon
        for leader, val in dic_et.items():
            if leader in ['mb_av4913', 'm_av5482']:
                pass
            if leader not in veh_on_network:
                continue
            ts_head = val[1]
            ts_tail = val[2]
            # Skip past or ongoing platoons (do not modify)
            if ts_tail <= c_ts:
                # prev_tail = ts_tail  # still need to update reference
                continue
            # Only apply correction to future platoons
            if prev_tail is not None and ts_head <= prev_tail:
                delta = prev_tail - ts_head + self.t_buffer
                val[1] = ts_head + delta  # shift ts_head
                val[2] = ts_tail + delta/2  # shift ts_tail
                val[2] = max(val[2], val[1] + self.t_buffer)
            prev_tail = val[2]
        return dic_et.copy()

    def find_r_leader(self, ls_r_veh_net_asc, ls_r_veh_net_last_asc):
        '''
        240614:find_r_leader (find_ravh) instead of find rav
        Get new emerge ramp leader
        Parameters
        ----------
        tup_bmrv : TYPE
            vehs on the ramp road (inflow_merge) at current moment.
        Returns
        -------
        r_havid : new emerge rav id
        '''
        if len(ls_r_veh_net_asc) > 0 and 'avh' in ls_r_veh_net_asc[-1] and ls_r_veh_net_asc[-1] \
                not in ls_r_veh_net_last_asc:
            r_leader = ls_r_veh_net_asc[-1]
        else:
            r_leader = None
        return r_leader

    def get_platoon_info2(self):
        """
        Record platoon_type, tail_id
        IMPORTANT: recording platoon information
        240929update: fixed length of platoon info
        240622update: add tail_id

        :param
                ls_mr_leader_up: ~ = ls_ms_leader_up_asc + ls_r_leader_up_asc
                m_dpt_type: scripts lane veh departure schedule; {4: 'AHHHHHHHHH', 31: 'AHHHHHHHHHHH'}
                r_dpt_type: ramp lane veh departure schedule; {4: 'AHHHHHHHHH', 58: 'AHHHHHHHHHHH'}
        :return: dic_platoon_info:
                {'mavh70': [['AHH', 'mhv90'], deque([platoon_length1, platoon_length2], maxlen=10)]}
        """
        # get info at this moment
        dic_vid_groups = self.data_recorder.dic_vid_groups
        ls_m_leader_net_asc = dic_vid_groups['ls_m_leader_net_asc']
        ls_r_leader_net_asc = dic_vid_groups['ls_r_leader_net_asc']
        ls_mr_leader_net_asc = ls_m_leader_net_asc + ls_r_leader_net_asc

        for leader in ls_mr_leader_net_asc:
            platoon_type = self.data_recorder.dic_leader_ptype.get(leader)
            if platoon_type is None:
                continue
            if leader not in self.dic_platoon_info:
                self.dic_platoon_info[leader] = [[platoon_type, None], deque(maxlen=10)]
            # SPECIAL CASE: type 'A' (vehicle number is 1), no tail vehicle, no platoon length
            if len(platoon_type) == 1:
                self.dic_platoon_info[leader][0] = [platoon_type, None]
                continue
            tail_id = self._get_tail_id(dic_vid_groups, platoon_type, leader)
            ori_tail_id = self.dic_platoon_info[leader][0][1]
            if tail_id != ori_tail_id: # if different, then update
                self.dic_platoon_info[leader][0] = [platoon_type, tail_id]
            # self.data_recorder.ls_tail_ids.append(tail_id)
        self.data_recorder.dic_platoon_info = self.dic_platoon_info
        return self.dic_platoon_info

    def find_rm_leader_map(self, step):
        """
        Decide the action_leader (r_leader or m_leader) to take action
        Params:
            self.dic_mplatoon_et: {m_vid, [platoon_type, ts_head, ts_tail, c_ts]}
            self.dic_rplatoon_et:
            dic_mplatoon_et_valid: {id, [platoon_type, ts_head, ts_tail]}
            dic_rplatoon_et_valid:
            dic_mplatoon_tail_et: {m_vid: ts_tail}
        Return:
            self.dic_rm_leader_map
        """
        c_ts = round(step / 10 + 0.1, 1)

        dic_vid_groups = self.data_recorder.dic_vid_groups
        ls_r_leader_up = dic_vid_groups['ls_r_leader_up']

        # rav/mav information Before merging # mavhb => m_leader_up
        dic_mplatoon_et_valid = {m_leader: ls_ts for m_leader, ls_ts in self.dic_mplatoon_et.items() if ls_ts[2] > c_ts}
        dic_rplatoon_et_valid = {r_leader: self.dic_rplatoon_et[r_leader] for r_leader in ls_r_leader_up if r_leader in self.dic_rplatoon_et}
        dic_mplatoon_tail_et = {m_leader: ls_ts[2] for m_leader, ls_ts in dic_mplatoon_et_valid.items()}

        for r_leader in dic_rplatoon_et_valid.keys():
            if r_leader in ('ravh6020'):
                pass
            r_ts_head = dic_rplatoon_et_valid[r_leader][1] # ramp platoon head timestamp
            match_ts = r_ts_head - self.t_buffer
            dic_mplatoon_tail_et_asc = sorted(dic_mplatoon_tail_et.items(),
                                              key=lambda x: x[1])  # min => max by tail time
            for index in range(len(dic_mplatoon_tail_et_asc)):
                m_leader, m_ts_tail = dic_mplatoon_tail_et_asc[index]
                if m_leader == 'm_av4654':
                    pass
                if index == 0 and match_ts < m_ts_tail:
                    self.dic_rm_leader_map[r_leader] = m_leader
                    # prc.print_message(f'r_leader:{r_leader}, m_leader:{m_leader}')
                    break
                elif index > 0 and dic_mplatoon_tail_et_asc[index - 1][1] <= match_ts < m_ts_tail:
                    # match_ts is between the two mainline tail ETAs
                    self.dic_rm_leader_map[r_leader] = m_leader
                    # prc.print_message(f'r_leader:{r_leader}, m_leader:{m_leader}')
                    break
                else:
                    m_leader = None
                    self.dic_rm_leader_map[r_leader] = m_leader
                    # prc.print_message(f'r_leader:{r_leader}, m_leader:{m_leader}')

        # sorted dic_rm_leader_map, r_leader in increase sequence
        self.dic_rm_leader_map = {k: v for k, v in sorted(self.dic_rm_leader_map.items(),
                                                          key=lambda item: int(item[0][4:]))}
        # once Mfleet or Rfleet completed pass through the intersection, delete r_leader:m_leader pair
        self._update_dic_rm_leader_map()
        # compare delay_loss of R_leader or M_leader, to decided which one taking action
        self.dic_rm_leader_actor = self._compare_delay_loss()
        return self.dic_rm_leader_map, self.dic_rm_leader_actor

    def get_leader_action(self, step):
        """
        calls 'self._get_action_params_upper_level'
        both R_LEADER and M_LEADER may take action.
        Note: there may have special situation, one value with multiple keys
        :param
               gap: T_buffer
               self.dic_rm_leader_actor: # actor: selected r_leader or m_leader to take action,
                                         # {(r_leader: m_leader): actor, ...}
               ls_acc_profile: [t1, a1, t3, a3, v_arrival]
               dic_rm_leader_actor_filtered
               self.dic_rm_leader_map

        :return: self.dic_leader_action = {leader: [ls_r, c_ts]}
        """
        c_ts = round(step / 10 + 0.1, 1)
        # m_leader and r_leader before merging
        dic_vid_groups = self.data_recorder.dic_vid_groups
        ls_m_leader_up_asc = dic_vid_groups['ls_m_leader_up_asc']
        ls_r_leader_up_asc = dic_vid_groups['ls_r_leader_up_asc']
        ls_action_leader = self.dic_rm_leader_actor.values()
        # only keep action leaders in control area
        ls_action_leader_filtered = [
            v for v in ls_action_leader
            if ('r' in v and v in ls_r_leader_up_asc) or ('m' in v and v in ls_m_leader_up_asc)]
        dic_rm_leader_actor_filtered = {k: v for k, v in self.dic_rm_leader_actor.items()
                                        if v in ls_action_leader_filtered}

        original_eta = {}
        for (r_leader, m_leader), action_leader in dic_rm_leader_actor_filtered.items():
            if action_leader == 'ravh5660':
                pass
            if action_leader == r_leader and self.dic_ramp_followup.get(r_leader) == m_leader:
                continue  # This mainline leader is already yielding to this ramp platoon.
            if 'm' in action_leader:
                ls_acc_profile = self._get_action_params_upper_level(
                    c_ts, r_leader, m_leader, action_leader, self.t_buffer, original_eta)
                if (ls_acc_profile and ls_acc_profile[0] is None
                        and (r_leader in ls_r_leader_up_asc)
                        and self.dic_ramp_followup.get(r_leader) != m_leader):
                    prc.print_message(f"m_leader {m_leader} action failed, "
                                      f"try R_leader {r_leader} instead")
                    if r_leader == 'ravh5660':
                        pass
                    self._get_action_params_upper_level(
                        c_ts, r_leader, m_leader, r_leader, self.t_buffer, original_eta)
            else: # 'r' in action_leader
                self._get_action_params_upper_level(
                    c_ts, r_leader, m_leader, action_leader, self.t_buffer, original_eta)

        self.ls_action_leader = sorted(
            self.ls_action_leader, key=lambda x: int(''.join(filter(str.isdigit, x))), reverse=True)
        # drop duplicate
        self.ls_action_leader = list(dict.fromkeys(self.ls_action_leader))
        return (self.dic_leader_action, self.ls_action_leader)

    def get_action_params(self, t, dis, v0, require_feasible=False):
        '''

        Parameters
        ----------
        t : TYPE
            time require.
        dis : TYPE
            the remaining distance to weaving section of this leader.
        v0 : TYPE
            current speed.

        Returns
        -------
        ls_acc_profile : list
            the acc/dec strategy.
            (t1, a1, t3, a3, v_arrival) or (T, a) v_arrival => arrival speed
        '''

        t_v0_vmax = (self.max_speed - v0) / self.amax  # duration to accelerate to peak velocity
        dis_v0_vmax = v0 * t_v0_vmax + 0.5 * self.amax * t_v0_vmax ** 2  # distance for speed increase to max_v

        t_left = t - t_v0_vmax
        dis_left = t_left * self.max_speed
        dis_sum = dis_v0_vmax + dis_left  # farthest driving distance in period t

        if dis_sum >= dis:  # TODO: this part needs improvement
            prc.print_message(
                f"CASE 1: this leader will arrive MS within {t:.2f} s "
                f"(e.g., r_platoon will encounter with m_platoon),\n"
                f"        max_travel_dis_in_t {dis_sum:.2f} m >= current_dis_to_WS {dis:.2f} m")
            if self.optimizer:
                # new add min speed
                optm = GetBVCurve2(v0, t, dis=dis, min_speed=5, max_speed=27.78) # self.max_speed

                timer = (
                    self.comp_logger.measure(
                        module="SLSQP",
                        phase="solve",
                        step=self.current_step,
                        sim_time_s=self.current_step * self.sim_step,)
                    if self.comp_logger is not None and self.current_step is not None
                    else nullcontext())

                with timer:
                    # v_arrival: velocity of reaching moment
                    res, v_arrival = optm.optimize()  # res.x = (t1, a1, t3, a3)
                if require_feasible:
                    if not res.success:
                        return None
                    finite_profile = np.isfinite([*res.x, v_arrival]).all()
                    if not finite_profile:
                        return None
                # res.x[3] < 0.01 updated 110824, to avoid stop at the end of ramp caused by conflict
                if v_arrival < 1 or res.x[3] < 0.01:  # to avoid sudden stop; 241003update, avoid stop can start
                    prc.print_message("**Huge difference, NO WAY to avoid the conflict**")
                    return [None, self.amax]
                ls_acc_profile = list(np.append(res.x, v_arrival))  # ls_acc_profile = (t1, a1, t3, a3, v_arrival)
                return ls_acc_profile
            else:
                equation = '2*v0*t+2*a*t*t_v0_vmax-a*t_v0_vmax**2-2*self.dis'
                self.ls_v0.append(v0)
                self.ls_teR.append(t)
                optimal_a, optimal_vt, optimal_t1 = self.calculate_optimal_acceleration(v0, t, equation)
                a = optimal_a
                vt = optimal_vt
                T = optimal_t1
                ls_acc_profile = [T, a]
                return ls_acc_profile
        else:
            prc.print_message(
                f"CASE 2: this leader can't arrive MS in {t:.2f} s (eg: no conflict), \n"
                f"        max_travel_dis_in_t {dis_sum:.2f} m < current_dis_to_WS {dis:.2f} m")
            ls_acc_profile = [None, self.amax]
            prc.print_message(f'action: apply_acc {self.amax}')
            return ls_acc_profile

    def _get_action_params_upper_level(self, c_ts, r_leader,
                                       m_leader, action_leader,
                                       gap, original_eta):
        """
        Calls self.get_action_params()
        Params:
            ls_acc_profile: (t1, a1, t3, a3, v_arrival)
        """
        if action_leader == 'ravh5660':
            pass
        # just a temp skip test
        # if action_leader == 'ravh6310' and c_ts >= 648.1:
        #     previous_action = self.dic_leader_action.get(action_leader)
        #     if previous_action:
        #         return previous_action

        action_leader_info = self.data_recorder.get_vid_states(action_leader)
        dis_action_leader = action_leader_info['dis']
        v_action_leader = action_leader_info['v']
        # get adjusted time
        if 'r' in action_leader:
            ts_tail = self.dic_mplatoon_et[m_leader][2]
        else:
            ts_tail = self.dic_rplatoon_et[r_leader][2]
        ts_head_adj = ts_tail + gap # ts_head_desired
        ls_acc_profile = self.get_action_params(
            ts_head_adj - c_ts, dis_action_leader, v_action_leader,
            require_feasible=True)
        if ls_acc_profile is None:
            previous_action = self.dic_leader_action.get(action_leader)
            return previous_action

        eta_table = self.dic_mplatoon_et
        if 'r' in action_leader:
            eta_table = self.dic_rplatoon_et
        if ls_acc_profile and len(ls_acc_profile) > 2: # only take action then update info
            # update head/tail reaching time information
            if action_leader == 'm_av4654':
                pass
            original_eta.setdefault(action_leader, eta_table[action_leader])
            self._update_info(action_leader, ts_head_adj)
        elif ls_acc_profile and ls_acc_profile[0] is None and action_leader in original_eta:
            eta_table[action_leader] = original_eta.pop(action_leader)
        ls_acc_profile.append(c_ts)  # ls_acc_profile  = [t1, a1, t3, a3, c_ts]
        self.dic_leader_action[action_leader] = ls_acc_profile
        self.ls_action_leader.append(action_leader)  # list of vid need to action
        return ls_acc_profile

    def get_m_leader_followup_action(self, step):
        """
        calls 'self.get_action_params()'
        when r_leader takes action, m_leader after cor m_leader may need to take action to create space
        for this act ramp platoon
        :param
               m_leader_next: the next m_leader of this m_leader
               self.ls_m_leaders_followup: m_leader needs to take followup action for ramp action
               self.dic_ramp_followup: {r_leader: m_leader_next}
                r_leader has a corresponding m_leader; the next m_leader of this m_leader
        :return:
        """
        c_ts = round(step / 10 + 0.1, 1)
        dic_vid_groups = self.data_recorder.dic_vid_groups
        ls_m_leader_up_asc = dic_vid_groups['ls_m_leader_up_asc']
        ls_r_leader_up = dic_vid_groups['ls_r_leader_up']
        for r_leader in ls_r_leader_up:
            m_leader = self.dic_rm_leader_map.get(r_leader)
            action = self.dic_leader_action.get(r_leader)
            if r_leader in self.dic_ramp_followup or not m_leader or not action or action[-1] != c_ts:
                continue
            if m_leader in ls_m_leader_up_asc:
                following = ls_m_leader_up_asc[ls_m_leader_up_asc.index(m_leader) + 1:]
                m_next = following[0] if following else None
            else:
                m_next = next((vid for vid in ls_m_leader_up_asc
                               if self._extract_number(vid) > self._extract_number(m_leader)), None)
            if m_next is not None:
                self.dic_ramp_followup[r_leader] = m_next

        targets = {}
        for r_leader, m_leader in list(self.dic_ramp_followup.items()):
            tail_id = self.data_recorder.dic_ramp_tail_id.get(r_leader)
            if tail_id is None:
                platoon_type, tail_id = self.dic_platoon_info.get(r_leader, [['', None]])[0]
                if platoon_type == 'A':
                    tail_id = r_leader
            tail = self.data_recorder.get_vid_states(tail_id)
            lane = tail['lane'] or ''
            arrival = self.data_recorder.dic_tail_arrived_ws.get(r_leader)
            # The ramp head can leave the control area while its tail still needs space.
            if (m_leader not in ls_m_leader_up_asc or lane.startswith(('ws_', 'center_'))
                    or (arrival and (tail_id is None or arrival[0] == tail_id))):
                del self.dic_ramp_followup[r_leader]
                continue
            tail_eta = self.dic_rplatoon_et[r_leader][2]
            if r_leader not in ls_r_leader_up and tail_id in dic_vid_groups['ls_r_veh_up']:
                tail_eta = max(tail_eta, c_ts + tail['dis'] / max(tail['v'], 5.0))
            targets[m_leader] = max(targets.get(m_leader, 0), tail_eta + self.t_buffer)

        actions = {}
        for m_leader, target in targets.items():
            primary = self.dic_leader_action.get(m_leader)
            if primary and primary[0] is not None and primary[-1] == c_ts:
                target = max(target, self.dic_mplatoon_et[m_leader][1])
            state = self.data_recorder.get_vid_states(m_leader)
            profile = self.get_action_params(target - c_ts, state['dis'], state['v'])
            if profile and profile[0] is not None:
                actions[m_leader] = profile + [c_ts]
            else:
                previous = self.dic_m_leader_followup_action.get(m_leader)
                if previous and c_ts < previous[-1] + previous[0] + previous[2]:
                    actions[m_leader] = previous
        self.dic_m_leader_followup_action = actions
        self.ls_m_leaders_followup = sorted(actions, key=self._extract_number, reverse=True)
        return self.dic_m_leader_followup_action, self.ls_m_leaders_followup

    def apply_leader_action(self, step, dic_leader_action, extra_mainline_leader=None):
        '''

        Parameters
        ----------
        step
        ls_mr_leader_up:
        dic_leader_action: {leader: [t1, a1 (dec), t3, a3 (acc), c_ts], ...}
        '''
        c_ts = round(step / 10 + 0.1, 1)
        dic_vid_groups = self.data_recorder.dic_vid_groups
        ls_r_leader_wsA_asc = dic_vid_groups['ls_r_leader_wsA_asc']
        ls_wsB_av_asc = dic_vid_groups['ls_wsB_av_asc']
        for leader in set(ls_r_leader_wsA_asc + ls_wsB_av_asc):
            if leader not in self.speed_control_released:
                self.traci.vehicle.setSpeed(leader, -1)
                self.dic_leader_action_emerged.pop(leader, None)
                self.dic_leader_action_updated.pop(leader, None)
                self.speed_control_released.add(leader)

        ls_mr_leader_up = dic_vid_groups['ls_mr_leader_up'] # all AVid that before merging
        # action_before Merging
        dic_leader_up_action = {
            leader: v for leader, v in dic_leader_action.items()
            if leader in ls_mr_leader_up or
            (extra_mainline_leader is not None and leader == extra_mainline_leader)
        }

        for leader, ls_action in dic_leader_up_action.items():
            if leader == 'm_av5112':
                pass
            if self.dic_leader_action_emerged.get(leader) == ls_action:
                # this leader and its action params already emerged
                ls_action = self.dic_leader_action_updated.get(leader)
            else: # first time to emerge, align the action start time (ls_action[-1]) to c_ts
                self.dic_leader_action_emerged[leader] = ls_action  # record this emerged

                if not ls_action:
                    pass
                elif ls_action[-1] != c_ts:
                    ls_action[-1] = c_ts # update action start time to current time
                self.dic_leader_action_updated[leader] = ls_action # record updated version

            if len(ls_action) > 3:
                t1 = ls_action[0]
                a1 = ls_action[1]
                t3 = ls_action[2]
                a3 = ls_action[3]
                action_start = ls_action[-1]
                elapsed = c_ts - action_start
                if elapsed < t1: # ls_action[-1] => the action start time
                    dec_st = ls_action[-1] # dec start time
                    dec_time = min(self.sim_step, t1 - elapsed)
                    acc_time = min(self.sim_step - dec_time, t3)
                    step_acc = (a1 * dec_time + a3 * acc_time) / self.sim_step
                    self._apply_acceleration(leader, step_acc)
                    if c_ts % 1 == 0:
                        prc.print_message(f"{leader} in dec_phase!\n a1:{a1}, "
                                          f"start_time:{dec_st}, current_time:{c_ts}")
                elif elapsed < t1 + t3:
                    acc_st = action_start + t1
                    self._apply_acceleration(leader, a3)
                    if c_ts % 1 == 0:
                        prc.print_message(f"{leader} in acc_phase!\n a3:{a3}, "
                                          f"start_time:{acc_st}, current_time:{c_ts}") #\n => line break
                else:
                    if c_ts % 1 == 0:
                        prc.print_message(f"{leader} action finished!\n a3:{a3}, "
                                          f"start_time:{action_start}, current_time:{c_ts}")
                    self.traci.vehicle.setSpeed(leader, -1)
                    self.dic_leader_action_emerged.pop(leader, None)
                    self.dic_leader_action_updated.pop(leader, None)
                    self.speed_control_released.add(leader)

            else:
                acc2 = 2.6
                if c_ts % 1 == 0:
                    prc.print_message(f"{leader} full speed up!\n acc:{acc2}, current_time:{c_ts}")
                self._apply_acceleration(leader, acc2)

    def flashing_lane_changing(self, step, dic_insertedAV, ls_vid):
        '''
        call self._flashing_base()
        lane changing action flashing (jump from inflow_highway_1//B to inflow_highway_0//A)
        flashing only on inflow_highway_1
        '''
        flashing_lane_id = 'inflow_highway_1'
        if not dic_insertedAV or not ls_vid:
            return
        ls_insertedAV_his = dic_insertedAV.keys()
        ls_insertedAV = [k for k in ls_insertedAV_his if k in ls_vid] # current lane change av
        for vid in ls_insertedAV:
            self._flashing_base(step, flashing_lane_id, vid)

    def flashing_merging(self, step, ls_id): # ls_id: veh under control
        '''
        call self._flashing_base()
        merging control action;
        flashing only on inflow_highway_0 and ramp (inflow_merge_0)
        '''
        mainlane = 'inflow_highway_0'
        ramp = 'inflow_merge_0'
        for vid in ls_id:
            # the order of list is important, if vid already not on-spot blow sentence will throw error
            if vid.startswith('r'):
                self._flashing_base(step, ramp, vid)
            else:
                self._flashing_base(step, mainlane, vid)

    def estimate_travel_time(self, v0, D): # get_ts_a
        """
        estimate travel time according to remaining distance and current speed
        :param v0: current speed
        :param D: distance
        :return: travel time
        """
        max_speed = self.speed_level3
        t_acc = (max_speed - v0)/self.amax # reach max_speed's spending time
        d_acc = v0*t_acc + 0.5*self.amax*t_acc**2 # reach max_speed's needing dis
        if D == d_acc:
            travel_time = t_acc
        elif D < d_acc:
            # a bug here already fixed: self.amax*d_acc => self.amax*D
            travel_time = (-v0 + math.sqrt(v0**2 + 2 * self.amax * D)) / self.amax
        else: # D > d_acc
            t_uni = (D-d_acc)/max_speed
            travel_time = t_uni+t_acc
        return travel_time

    def _get_tail_id(self, dic_vid_groups, platoon_type, leader_id):
        '''
        get platoon tail id
        Params:
            ls_m_veh_up_asc: ascedning order, old to new
            ls_r_veh_up_asc: desc

            ls_r_veh_net: should be desc
        '''
        if leader_id.startswith('m'):
            ls_vid = dic_vid_groups['ls_m_veh_net_asc']
        else:
            ls_vid = dic_vid_groups['ls_r_veh_net_asc']
        idx_leader = ls_vid.index(leader_id)
        dev_idx = len(platoon_type) - 1
        idx_tail = idx_leader + dev_idx
        tail_id = ls_vid[idx_tail] if 0 <= idx_tail < len(ls_vid) else None
        return tail_id

    def _apply_acceleration(self, vid, acc):
        '''
        You may ask me why I double acc?
        Reason is:
        SUMO 1.19.0 applies only half of the requested acceleration when
        duration equals one simulation step due to its speed-timeline interpolation. (If you don't believe, try yourself)
        Multiply by 2 to compensate. Remove this compensation for SUMO >= 1.23.1

        This is a bug hide deeply inside, find this really caused me a lot of time!!!
        '''
        if acc is None:
            return
        self.traci.vehicle.setAcceleration(vid, acc*2, self.sim_step)

    def _flashing_base(self, step, lane_id, vid):  # ls_id: veh under control
        '''
        the foundation of flashing function
        :param step:
        :param lane_id: flashing only on this lane
        :param vid:
        :return:
        '''
        if self.traci.vehicle.getLaneID(vid) == lane_id:
            if step % 2 == 0:  # every 2 steps change color once
                self.traci.vehicle.setColor(vid, (255, 255, 0, 255))  # set yellow
            else:
                self.traci.vehicle.setColor(vid, (255, 0, 0, 255))  # set red
        else:
            self.traci.vehicle.setColor(vid, (255, 255, 0, 255)) # default yellow for AV_leader

    def _get_features2(self, leader):
        '''
        update from 4 features to 5 features (m or r)
        get features of the leader
        Features:
            platoon_type
            leader_to_pv_dis (dis_to_pv)
            leader_left_dis (remain_dis_leader)

        :param leader:
               dic_platoon_info: {head_id:[['AHHH', tail_id], [length1, length2, ...]]}
        :return:
        '''
        # 1. platoon type
        platoon_type = self.data_recorder.dic_leader_ptype[leader]
        # 2. distance between this leader and its previous vehicle
        p_veh_info = self.traci.vehicle.getLeader(leader, self.length_mcz)  # p_veh_info = [p_id, dis]
        if p_veh_info is not None:
            leader_to_pv_dis = p_veh_info[1] # dis to pv (leader dis to pv)
        else:
            leader_to_pv_dis = self.length_mcz # equal to the length of merging control section
        # 3. speed of platoon leader AV
        dic_head_states = self.data_recorder.get_vid_states(leader)
        speed_leader = dic_head_states['v'] # this_speed
        # 4. remain dis of platoon leader AV
        remain_dis_leader = dic_head_states['dis'] # this_remain_dis
        # 5. speed of tail vid
        if self.dic_platoon_info.get(leader, None) is not None:
            tail_id = self.dic_platoon_info[leader][0][1]
            if tail_id == None:
                pass
            dic_tail_states = self.data_recorder.get_vid_states(tail_id)
            speed_tail = dic_tail_states['v']
        # 6. dis of tail vid
            remaining_dis_tail = dic_tail_states['dis']
        else:
            tail_id = None
            speed_tail = None
            remaining_dis_tail = None
        # 7. mainline platoon or ramp platoon
        if 'm' in leader:
            m = 1 # True
        else:
            m = 0 # False

        if leader == 'm_av385':
            pass
        return (remain_dis_leader, remaining_dis_tail, leader_to_pv_dis,
                platoon_type, speed_leader, speed_tail, tail_id, m)

    def _update_info(self, vid, ts_head_adj):
        """
        update dic_mavh_info/dic_ravh_info when take new action
        :param vid:
        :param ts_head_adj:
        :return:
        """
        if vid == 'mav239':
            pass
        platoon_type = self.dic_mplatoon_et[vid][0] if 'm' in vid else self.dic_rplatoon_et[vid][0]
        ts_head = self.dic_mplatoon_et[vid][1] if 'm' in vid else self.dic_rplatoon_et[vid][1]
        ts_tail = self.dic_mplatoon_et[vid][2] if 'm' in vid else self.dic_rplatoon_et[vid][2]
        dev = ts_head_adj - ts_head
        ts_tail_adj = ts_tail + dev
        if 'm' in vid:
            self.dic_mplatoon_et[vid] = [platoon_type, ts_head_adj, ts_tail_adj]
        else:
            self.dic_rplatoon_et[vid] = [platoon_type, ts_head_adj, ts_tail_adj]

    def _update_dic_rm_leader_map(self): # update dic_rm_leader_map
        # ramp veh list before merging
        dic_vid_groups = self.data_recorder.dic_vid_groups
        ls_vehid = dic_vid_groups['ls_vehid']
        ls_m_veh_up_asc = dic_vid_groups['ls_m_veh_up_asc']  # m_leader list before merging
        ls_r_veh_up = dic_vid_groups['ls_r_veh_up']
        # scripts veh list before merging
        keys_to_remove = []
        for r_leader, m_leader in self.dic_rm_leader_map.items():
            # check r_leader fleet state
            if r_leader in self.dic_platoon_info and m_leader in self.dic_platoon_info:
                # r_tail_id = self.dic_platoon_info[r_leader][1]
                # m_tail_id = self.dic_platoon_info[m_leader][1]
                r_tail_id = self.dic_platoon_info[r_leader][0][1]
                m_tail_id = self.dic_platoon_info[m_leader][0][1]
                if r_tail_id in ls_vehid and m_tail_id in ls_vehid:
                    if r_tail_id not in ls_r_veh_up or m_tail_id not in ls_m_veh_up_asc:
                        keys_to_remove.append(r_leader)
            # check m_leader fleet state
        for key in keys_to_remove:
            del self.dic_rm_leader_map[key]

    def _compare_delay_loss(self):
        '''
        Params: dic_rm_leader_actor = {(r_leader: m_leader): r_leader, ...}

        '''
        for r_leader, m_leader in self.dic_rm_leader_map.items():
            if (r_leader, m_leader) in self.dic_rm_leader_actor: # update in 260601!
                continue # already compared, skip
            if r_leader is not None and m_leader is not None:  # make sure r_leader/m_leader is not None
                if r_leader == 'ravh7310':
                    pass
                ts_rp_head = self.dic_rplatoon_et[r_leader][1] # ramp platoon leader (head) estimate arrival timestamp (head_tr)
                ts_rp_tail = self.dic_rplatoon_et[r_leader][2] # tail time (tail_tr)
                ts_mp_head= self.dic_mplatoon_et[m_leader][1] # head_tm
                ts_mp_tail = self.dic_mplatoon_et[m_leader][2] # tail_tm
                m_give = ts_rp_tail + self.t_buffer - ts_mp_head
                r_give = ts_mp_tail + self.t_buffer - ts_rp_head
                if m_give <= 0 or r_give <= 0:
                    continue
                if m_give >= r_give:
                    # r_leader take action
                    # dic_rm_leader_actor: # {(r_leader: m_leader): r_leader, ...}, which one as actor
                    self.dic_rm_leader_actor[(r_leader, m_leader)] = r_leader
                else: # m_give < r_give
                    # m_leader take action
                    self.dic_rm_leader_actor[(r_leader, m_leader)] = m_leader
        return self.dic_rm_leader_actor

    def _extract_number(self, s):
        """
        input vid and get digital number (depature time)
        "mav110"
        :return: 110 int
        """
        return int(''.join(filter(str.isdigit, s)))




