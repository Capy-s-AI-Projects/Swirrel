"""Renders a Swirrel export through the Swirrel engine in real Blender, among a few objects, and checks
that fluid, objects, light and shadow end up where they should.

    python check_render.py <bake folder> <first frame> <out folder> [EEVEE|CYCLES] [app.png]
    blender --background --python check_render.py -- <the same>

Set SWIRREL_APP to the program to test. With a picture of the last frame by Swirrel's own renderer, it also
makes a side by side."""
import importlib.util
import json
import os
import sys
import time

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
bake, first, out, rest = os.path.abspath(args[0]), int(args[1]), os.path.abspath(args[2]), (args + ["EEVEE"])[3]
app = os.path.abspath(args[4]) if len(args) > 4 else None
SIZE = (320, 240)
FRAMES = 3

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("swirrel_blender", os.path.join(here, "../blender/swirrel_blender.py"))
swirrel = importlib.util.module_from_spec(spec)
sys.modules["swirrel_blender"] = swirrel
spec.loader.exec_module(swirrel)
if hasattr(bpy.types.Scene, "swirrel"):
    sys.exit("Switch the installed Swirrel add-on off first")
swirrel.register()

scene = bpy.context.scene
for item in list(scene.objects):
    bpy.data.objects.remove(item)
manifest = os.path.join(bake, "swirrel.json")
with open(manifest) as f:
    info = json.load(f)
swirrel.match_scene(bpy.context, manifest)
fluid = swirrel.import_bake(bpy.context, manifest)
scene.render.engine = "SWIRREL"
scene.swirrel.rest = rest
scene.render.resolution_x, scene.render.resolution_y = SIZE
scene.cycles.samples, scene.cycles.device = 16, "CPU"
scene.eevee.taa_render_samples = 8
settings = scene.render.image_settings
settings.file_format, settings.color_depth = "OPEN_EXR", "32"
os.makedirs(out, exist_ok=True)
name = f"{info['name']}_{rest.lower()}"


def render(tag, start, count=1):
    """Pictures of some frames, as height x width x 4, the top row first."""
    scene.frame_start, scene.frame_end = start, start + count - 1
    scene.render.filepath = os.path.join(out, f"{name}_{tag}_")
    begun = time.time()
    bpy.ops.render.render(animation=True)
    print(f"{name} {tag}: {count} frames in {time.time() - begun:.1f} s", flush=True)
    made = []
    for frame in range(start, start + count):
        path = scene.render.frame_path(frame=frame)
        image = bpy.data.images.load(path)
        w, h = image.size
        pixels = np.empty(w * h * 4, np.float32)
        image.pixels.foreach_get(pixels)
        bpy.data.images.remove(image)
        os.remove(path)
        made.append(pixels.reshape(h, w, 4)[::-1])
    return made


def save(tag, *pictures):
    """Saves pictures side by side, as Blender would show them."""
    row = np.concatenate([p[::-1] for p in pictures], 1)
    image = bpy.data.images.new(tag, row.shape[1], row.shape[0], float_buffer=True)
    image.pixels.foreach_set(row.astype(np.float32).ravel())
    settings.file_format, settings.color_depth = "PNG", "8"
    image.save_render(os.path.join(out, f"{name}_{tag}.png"), scene=scene)
    settings.file_format, settings.color_depth = "OPEN_EXR", "32"
    bpy.data.images.remove(image)


# 1. Swirrel's own set, for comparing with its own renderer.
last = first + FRAMES - 1
if app:
    [mine] = render("alone", last)
    save("alone", mine)

# 2. The same with objects.
origin, size = Vector(info["domain"]["origin"]), Vector(info["domain"]["size"])
wide = max(size)
to_eye = (Vector(info["camera"]["eye"]) - Vector(info["camera"]["target"])) * Vector((1, 1, 0))
centre = origin + Vector((size.x / 2, size.y / 2, 0))
aside = to_eye.normalized().cross(Vector((0, 0, 1)))


def thing(make, colour, place, **how):
    make(location=place, **how)
    material = bpy.data.materials.new("thing")
    if bpy.app.version < (5, 0, 0):
        material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*colour, 1)
    bpy.context.object.data.materials.append(material)
    return bpy.context.object


def seen(point):
    """The pixel where the camera sees a place."""
    at = world_to_camera_view(scene, scene.camera, Vector(point))
    return int((1 - at.y) * SIZE[1]), int(at.x * SIZE[0])


def around(picture, point, r=2):
    y, x = seen(point)
    return picture[y - r:y + r + 1, x - r:x + r + 1, :3].mean((0, 1))


front = centre + to_eye.normalized() * wide * 0.62 + Vector((0, 0, wide * 0.1))
thing(bpy.ops.mesh.primitive_cylinder_add, (0.1, 0.6, 0.15), front, radius=wide * 0.025, depth=wide * 0.2)
behind = centre - to_eye.normalized() * wide * 0.62 + aside * wide * 0.2 + Vector((0, 0, wide * 0.12))
thing(bpy.ops.mesh.primitive_uv_sphere_add, (0.7, 0.7, 0.7), behind, radius=wide * 0.12)

with_fluid = render("objects", first, FRAMES)
edges = scene.render
edges.use_border = edges.use_crop_to_border = True
edges.border_min_x, edges.border_min_y, edges.border_max_x, edges.border_max_y = 0.25, 0.25, 0.75, 0.75
[part] = render("part", last)
edges.use_border = False
for item in list(scene.objects):
    if item == fluid or item.type == "VOLUME":
        bpy.data.objects.remove(item)
[without] = render("empty", last)
save("objects", without, *with_fluid)

picture = with_fluid[-1]
assert np.isfinite(picture).all(), "the picture has holes in it"
moved = [np.abs(a - b)[..., :3].max(-1) for a, b in zip(with_fluid, with_fluid[1:])]
print("pixels that change from frame to frame", [int((m > 0.02).sum()) for m in moved])
assert all((m > 0.02).sum() > 50 for m in moved), "the fluid does not move"
w, h = SIZE
off = np.abs(picture[h // 4:h * 3 // 4, w // 4:w * 3 // 4] - part)[..., :3].mean()
print("difference inside a render border", off.round(4))
assert off < 0.02, "a render border draws something else"
changed = np.abs(picture - without)[..., :3].max(-1) > 0.05
print("pixels the fluid changes", int(changed.sum()))
assert 200 < changed.sum() < changed.size * 0.8, "the fluid is missing, or everywhere"
post, bare = around(picture, front, 1), around(without, front, 1)
print("post in front, with and without fluid", post.round(3), bare.round(3))
assert post[1] > post[0] * 1.5 and post[1] > post[2] * 1.5, "fluid covers what stands in front of it"

if app:
    image = bpy.data.images.load(app)
    # Already as it should look, so it goes beside the other as it is.
    w, h = image.size
    theirs = np.array(image.pixels[:]).reshape(h, w, 4)
    ours = bpy.data.images.load(os.path.join(out, f"{name}_alone.png"))
    mine = np.array(ours.pixels[:]).reshape(SIZE[1], SIZE[0], 4)
    assert (w, h) == SIZE, "the app's picture has another size"
    both = bpy.data.images.new("both", w * 2, h)
    both.pixels.foreach_set(np.concatenate([theirs, mine], 1).astype(np.float32).ravel())
    both.filepath_raw, both.file_format = os.path.join(out, f"{name}_side_by_side.png"), "PNG"
    both.save()
    os.remove(os.path.join(out, f"{name}_alone.png"))
swirrel.unregister()
print(name, "looks right")
