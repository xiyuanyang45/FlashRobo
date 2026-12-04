"""Has RoboDojo's physics write its results to Fabric (needed on Isaac Sim 6.x; nothing changes on 5.1).

Under Isaac Sim 6.1 the renderer reads the scene from Fabric. RoboDojo's default (use_fabric off) never writes the
physics there, so every camera frame of an episode stays that of its reset while the state moves (found 2026-11-17:
40 of 40 episodes). The official 6.1 recipe turns it on for its garment tasks only; PEAR's env builds the config
itself, so the switch is added there.
    python patch_robodojo_fabric.py <PEAR checkout>
"""
import os
import sys

path = f"{sys.argv[1]}/pear/envs/robodojo/env.py"
source = open(path).read()
OLD = """        config = OmegaConf.create(config)
        config.sim.scene.num_envs = 1
"""
NEW = OLD + """        # FlashRobo: the Isaac Sim 6.1 renderer reads the scene from Fabric, where the physics writes its
        # results only with use_fabric: without it every frame of an episode stays that of its reset
        from importlib.metadata import version

        if version("isaacsim").startswith("6."):
            config.sim.use_fabric = True
"""
if "use_fabric" in source:
    print("patch_robodojo_fabric: already there")
else:
    if source.count(OLD) != 1:
        raise SystemExit(f"patch_robodojo_fabric: expected one config block in {path}, found {source.count(OLD)}")
    source = source.replace(OLD, NEW)
    compile(source, path, "exec")
    with open(path + ".new", "w") as file:
        file.write(source)
    os.replace(path + ".new", path)
    print("patch_robodojo_fabric: patched", path)
