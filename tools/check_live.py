"""Opens a Swirrel export in a real Blender window, in Rendered shading, and checks that the fluid shows there
and follows the view. Says how fast it goes.

    blender --factory-startup --python check_live.py -- <bake folder> <frame> <out folder> [EEVEE|CYCLES]

Set SWIRREL_APP to the program to test. Needs a screen, but takes no picture of it."""
import faulthandler
import importlib.util
import os
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Quaternion

args = sys.argv[sys.argv.index("--") + 1:]
bake, frame, out, rest = os.path.abspath(args[0]), int(args[1]), os.path.abspath(args[2]), (args + ["EEVEE"])[3]
os.makedirs(out, exist_ok=True)
faulthandler.dump_traceback_later(float(os.environ.get("LIMIT", "240")), exit=True)

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("swirrel_blender", os.path.join(here, "../blender/swirrel_blender.py"))
swirrel = importlib.util.module_from_spec(spec)
sys.modules["swirrel_blender"] = swirrel
spec.loader.exec_module(swirrel)
swirrel.register()
bpy.context.preferences.view.show_splash = False

made = []
finish = swirrel.Live._finish


def _finish(self, view, job, result):
    if "pixels" in result:
        (wide, high), pixels = result["pixels"]
        made.append((result["took"], job, pixels.reshape(high, wide, 4)))
    finish(self, view, job, result)


swirrel.Live._finish = _finish


def settled():
    if swirrel.LIVE.trouble:
        raise SystemExit(f"the live view stopped: {swirrel.LIVE.trouble}")
    views = list(swirrel.LIVE.views)
    return made and views and not swirrel.LIVE.busy and all(
        v.made == v.wanted and v.step >= len(v.steps(bpy.context.scene)) for v in views)


def save(name, pixels):
    high, wide, _ = pixels.shape
    image = bpy.data.images.new(name, wide, high, float_buffer=True)
    image.pixels.foreach_set(pixels.astype(np.float32).ravel())
    image.save_render(os.path.join(out, name + ".png"))
    bpy.data.images.remove(image)


def story():
    """Each step says what to wait for."""
    scene = bpy.context.scene
    for item in list(scene.objects):
        bpy.data.objects.remove(item)
    manifest = os.path.join(bake, "swirrel.json")
    swirrel.match_scene(bpy.context, manifest)
    fluid = swirrel.import_bake(bpy.context, manifest)
    scene.swirrel.rest, scene.render.engine = rest, "SWIRREL"
    scene.frame_set(frame)
    area = next(a for a in bpy.context.window_manager.windows[0].screen.areas if a.type == "VIEW_3D")
    space = area.spaces.active
    space.region_3d.view_perspective = "CAMERA"
    space.shading.type = "RENDERED"
    yield settled
    name = f"{os.path.basename(bake)}_{rest.lower()}_live"
    save(name, made[-1][2])
    size = made[-1][1]["size"]
    print(f"live view of {size[0]}x{size[1]}, first picture after {made[0][0]:.2f} s, sharp ones take {made[-1][0]:.2f} s", flush=True)

    # Around the fluid, a new view as soon as the last picture is there.
    place = space.region_3d
    place.view_perspective = "PERSP"
    place.view_location = [sum(c[i] for c in fluid.bound_box) / 8 for i in range(3)]
    place.view_distance = max(fluid.dimensions) * 3
    yield settled
    # EEVEE starts with a size when it is first asked for it.
    turns, made[:] = 30, []
    times = [time.monotonic()]
    for i in range(turns):
        count = len(made)
        place.view_rotation = Quaternion((0, 0, 1), i * 0.05) @ Quaternion((1, 0, 0), 1.2)
        yield lambda: len(made) > count
        times.append(time.monotonic())
    pace = 1 / float(np.median(np.diff(times)))
    print(f"while orbiting: {pace:.1f} pictures a second, the last at {made[-1][1]['size']}", flush=True)
    print("each took:", ", ".join(f"{t:.3f} s at {j['size'][0]}x{j['size'][1]}" for t, j, _ in made), flush=True)
    yield settled
    seen = made[-1][2]

    fluid.hide_set(True)
    for other in scene.objects:
        if other.type == "VOLUME":
            other.hide_set(True)
    yield settled
    changed = np.abs(seen - made[-1][2])[..., :3].max(-1) > 0.02
    print("pixels the fluid changes:", int(changed.sum()), "of", changed.size, flush=True)
    assert changed.sum() > changed.size * 0.01, "the fluid does not show"
    print(f"{name} looks right", flush=True)


steps = story()
waiting = [None, time.monotonic()]


def step():
    try:
        # A moment for Blender to notice what the last step changed.
        if waiting[0] and (time.monotonic() - waiting[1] < (0.4 if waiting[0] is settled else 0) or not waiting[0]()):
            return 0.005
        waiting[:] = [next(steps), time.monotonic()]
        return 0.005
    except StopIteration:
        code = 0
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    swirrel.unregister()
    os._exit(code)


bpy.app.timers.register(step, first_interval=1)
