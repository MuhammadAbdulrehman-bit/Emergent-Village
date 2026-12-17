"""Central settings. Every module reads from here."""
SEED = 0

# World: one full square map shared by everyone, no preassigned village regions
GRID_W = 32
GRID_H = 32
CELL_PX = 32
MAX_STEPS = 500

# Villages and agents
N_VILLAGES = 2
AGENT_SLOTS_PER_VILLAGE = 3
ACTIVE_AGENTS_PER_VILLAGE = 2
ROLES = ("observer", "worker", "trader")   # slot 3 reserved for trading later

# Resources: fixed layout (x, y), not in corners
RESOURCES = ("wood", "stone")
RESOURCE_POSITIONS = {"wood": (9, 12), "stone": (22, 21)}
SPAWN_RADIUS = 3
RANDOMIZE_RESOURCES_IN_TRAINING = True   # new positions each training episode
MIN_RESOURCE_DISTANCE = 10
EDGE_MARGIN = 4
RESOURCE_STOCK = 40
RESOURCE_REGROW_EVERY = 10

# Boundary
WALL_COST = 1

# Communication
VOCAB_SIZE = 8
MSG_LEN = 2
MESSAGE_INTERVAL = 5
TASKS = ("harvest", "build")
ZONES_X, ZONES_Y = 4, 4

# Observations
WORKER_VIEW_RADIUS = 2   # 5x5 patch

# Rewards (initial values)
R_HARVEST = 0.10
R_WALL_CONNECTED = 0.20
R_TERRITORY_TILE = 0.05
R_STEP = -0.01

# Later phases, off for the base
TRADE_ENABLED = False
WOLVES_ENABLED = False

# Wolves (later phase, off by default)
N_WOLVES = 2
WOLF_PENALTY = -1.0
WOLF_SPAWN_MIN_DISTANCE = 8

# Curriculum stage "start": workers spawn this close to their resource
START_SPAWN_RADIUS = 2
