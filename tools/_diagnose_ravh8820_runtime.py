import os

from functions import merging_controller as mc
from scripts.multi_lane import run_mpgc_multi_lane as run


VID = "ravh8820"
OUT_DIR = "/tmp/codex_ravh8820_diag"
os.makedirs(OUT_DIR, exist_ok=True)
os.environ["TRAJ_DIR"] = OUT_DIR

original_step = mc.MergingController.step
last_signature = None


def diagnostic_step(self, st, step, r_dpt_type):
    global last_signature
    result = original_step(self, st, step, r_dpt_type)
    traci = self.traci
    now = traci.simulation.getTime()
    if VID not in traci.vehicle.getIDList():
        return result

    lane = traci.vehicle.getLaneID(VID)
    pos = traci.vehicle.getLanePosition(VID)
    speed = traci.vehicle.getSpeed(VID)
    signature = (lane, round(pos, 1), round(speed, 2),
                 self.mode_switch.regular_mode, self.mode_switch.jam_mode)
    should_log = (
        last_signature is None
        or signature != last_signature
        or speed < 0.05
        or (now >= 1550 and abs(now - round(now)) < 1e-9)
    )
    if should_log:
        try:
            stops = traci.vehicle.getStops(VID)
        except Exception as exc:
            stops = f"ERROR: {exc}"
        try:
            next_links = traci.vehicle.getNextLinks(VID)
        except Exception as exc:
            next_links = f"ERROR: {exc}"
        try:
            leader = traci.vehicle.getLeader(VID, 500)
        except Exception as exc:
            leader = f"ERROR: {exc}"
        leader_actions = self.action_mgr.dic_leader_action_mgr or {}
        followup_actions = self.action_mgr.dic_m_leader_followup_action or {}
        print({
            "time": now,
            "vid": VID,
            "lane": lane,
            "pos": pos,
            "speed": speed,
            "acc": traci.vehicle.getAcceleration(VID),
            "stopState": traci.vehicle.getStopState(VID),
            "stops": stops,
            "leader": leader,
            "nextLinks": next_links,
            "regular": self.mode_switch.regular_mode,
            "jam": self.mode_switch.jam_mode,
            "jam_r_leader_stop": self.merge_jam.r_leader_stop,
            "regular_action": leader_actions.get(VID),
            "followup_action": followup_actions.get(VID),
        }, flush=True)
    last_signature = signature
    return result


mc.MergingController.step = diagnostic_step
run.prc.PRINT_ENABLED = False
run.mpgc_main(
    av_p=0.1,
    r_fr=1400,
    m_fr=1500,
    seed=2,
    r_autoFollow_p=0,
    r_platoon_p=1,
    loss_rate=0,
    gui=False,
    plot=False,
    display=False,
    lc=True,
    st=1500,
    tsg_mode="predict",
    max_team_size=12,
)
