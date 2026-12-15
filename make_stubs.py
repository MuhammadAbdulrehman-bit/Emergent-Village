specs = {
 "test_02_grid": ("Grid", "One shared square map, no preassigned village regions; every tile maps to a zone id (4x4 zones over the whole map)."),
 "test_03_resources": ("Resources", "Spots use RESOURCE_POSITIONS; in training the layout is re-drawn per episode within MIN_RESOURCE_DISTANCE and EDGE_MARGIN; each village's agents spawn within SPAWN_RADIUS of its own spot; harvest lowers stock, stock regrows, never below 0 or above max."),
 "test_04_agents_roles": ("Agent roles", "Observer sees the whole map and can only send messages. Worker sees a 5x5 patch and can move/harvest/build. Third slot exists but is inactive."),
 "test_05_messages": ("Messages", "Observer sends MSG_LEN tokens below VOCAB_SIZE; worker receives the latest one; sending only every MESSAGE_INTERVAL steps; env never interprets tokens."),
 "test_06_walls": ("Walls", "Wall costs WALL_COST native resource; fails without resource; blocks movement; walls of different villages cannot overlap or sit on another village's wall or resource; connection check and enclosed-area flood fill correct on a hand-made example."),
 "test_07_actions": ("Worker actions", "Move respects edges and walls; harvest only on a resource tile; build places a wall tile; invalid actions do nothing."),
 "test_08_rewards": ("Rewards", "Harvest, connected wall tile, enclosed tiles and step cost match config.py; both agents of a village get the same reward."),
 "test_09_env_api": ("Environment API", "reset() gives observations for active agents; step() returns obs, rewards, done; episode ends at MAX_STEPS; same seed gives same start; runs with no pygame window."),
 "test_10_wolves": ("Wolves (later)", "With WOLVES_ENABLED wolves spawn, chase nearest agent, cannot pass walls, catching gives a penalty; with it off there are none."),
 "test_11_checkpoints": ("Checkpoints", "Save then load gives identical weights; step count stored; start/mid/final files created in checkpoints/."),
 "test_12_render": ("Pygame render", "With SDL_VIDEODRIVER=dummy one frame of a fresh env draws without error and does not change env state."),
 "test_13_training_smoke": ("Training smoke test", "A few hundred headless steps run without error and losses are finite."),
 "test_14_analysis": ("Language analysis", "From a fake log of (message, task, zone) the token-meaning table is correct; scrambled-message ablation runs."),
}
for name, (title, spec) in specs.items():
    open(f"tests/{name}.py", "w").write(
        f'"""TEST: {title}\nSPEC: {spec}\nReplace todo() with real checks using check(cond, msg)."""\n'
        f'from _helpers import todo, check\n\ntodo("{title}: write this test once the feature exists")\n')