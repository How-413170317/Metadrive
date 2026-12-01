"""IDM with a longer steering preview that follows the route into the next lanes.

MetaDrive's IDMPolicy steers with heading_pid(lane heading 1 m ahead on the *current* lane) +
lateral_pid(lateral offset). At the joint between a straight lane and a sharp curve (e.g. the
roundabout entry 3S0_0_ -> 4O0_0_) the target heading jumps when the lane switches, and the
derivative term (k_d 3.5) turns that jump into a steering spike (often clipped at 1.0).

LookaheadIDM looks `look` metres ahead along the route (crossing into the next route lanes),
so the turn starts earlier and the heading target changes smoothly. `blocks` limits the change to
some block letters (e.g. {"O"}); elsewhere it is the stock IDM steering. Speed control is unchanged.
"""
import re

from metadrive.policy.idm_policy import IDMPolicy
from metadrive.utils.math import wrap_to_pi


def block_letter(node):
    m = re.match(r"-?\d+([A-Za-z])", node)
    return m.group(1) if m else ""


class LookaheadIDM(IDMPolicy):
    def __init__(self, control_object, random_seed, look=5.0, blocks=None, k_d=None):
        super().__init__(control_object, random_seed)
        self.look = float(look)
        self.blocks = set(blocks) if blocks else None
        if k_d is not None:
            self.heading_pid.k_d = float(k_d)

    def _active(self, lane):
        if self.blocks is None:
            return True
        # the lane's end node names the block the lane belongs to; also start on the lane that leads in
        return block_letter(lane.index[1]) in self.blocks or block_letter(lane.index[0]) in self.blocks

    def _next_route_lane(self, lane):
        nav = self.control_object.navigation
        net = nav.map.road_network
        cps = nav.checkpoints
        end = lane.index[1]
        if end not in cps:
            return None
        k = cps.index(end)
        if k + 1 >= len(cps):
            return None
        lanes = net.graph.get(end, {}).get(cps[k + 1])
        if not lanes:
            return None
        return lanes[min(lane.index[2], len(lanes) - 1)]

    def preview_heading(self, lane, long, dist):
        rem = long + dist
        cur = lane
        for _ in range(4):
            if rem <= cur.length:
                return cur.heading_theta_at(max(rem, 0.0))
            nxt = self._next_route_lane(cur)
            if nxt is None:
                return cur.heading_theta_at(cur.length)
            rem -= cur.length
            cur = nxt
        return cur.heading_theta_at(min(rem, cur.length))

    def steering_control(self, target_lane) -> float:
        if not self._active(target_lane):
            return super().steering_control(target_lane)
        ego = self.control_object
        long, lat = target_lane.local_coordinates(ego.position)
        lane_heading = self.preview_heading(target_lane, long, self.look)
        steering = self.heading_pid.get_result(-wrap_to_pi(lane_heading - ego.heading_theta))
        steering += self.lateral_pid.get_result(-lat)
        return float(steering)
