from _helpers import check
import config as c

check(c.ACTIVE_AGENTS_PER_VILLAGE <= c.AGENT_SLOTS_PER_VILLAGE, "active agents exceed slots")
check(c.N_VILLAGES == len(c.RESOURCES), "need one resource type per village")
check(c.GRID_W == c.GRID_H, "map should be a full square")
check(c.GRID_W % c.ZONES_X == 0 and c.GRID_H % c.ZONES_Y == 0, "map must divide evenly into zones")
pos = list(c.RESOURCE_POSITIONS.values())
check(set(c.RESOURCE_POSITIONS) == set(c.RESOURCES), "a fixed position is needed for every resource")
check(all(0 <= x < c.GRID_W and 0 <= y < c.GRID_H for x, y in pos), "resource outside the map")
check(len(set(pos)) == len(pos), "two resources share a tile")
for i in range(len(pos)):
    for j in range(i + 1, len(pos)):
        d = max(abs(pos[i][0] - pos[j][0]), abs(pos[i][1] - pos[j][1]))
        check(d >= c.MIN_RESOURCE_DISTANCE, "resources closer than MIN_RESOURCE_DISTANCE")
check(c.VOCAB_SIZE ** c.MSG_LEN >= c.ZONES_X * c.ZONES_Y * len(c.TASKS), "message space too small")
check(c.WORKER_VIEW_RADIUS >= 1, "view radius must be at least 1")
check(c.TRADE_ENABLED is False and c.WOLVES_ENABLED is False, "trade and wolves must start off")
print("config OK")