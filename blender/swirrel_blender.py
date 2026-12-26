"""Connects Blender and Swirrel.

As an add-on it puts a Swirrel tab in the 3D view's sidebar (press N):
  * Send to Swirrel passes the selected objects over, animation included.
  * Bring in simulation adds Swirrel's latest export to the scene.
  * Match Swirrel's look adds its sun, sky and ground.
File > Import > Swirrel (.json) opens any other export.

Swirrel also runs it as a script to open an export in a fresh Blender:
  blender --python open_in_blender.py -- swirrel.json
"""

bl_info = {
    "name": "Swirrel",
    "author": "Swirrel",
    "version": (0, 5, 0),
    "blender": (4, 0, 0),
    "location": "3D View > Sidebar > Swirrel",
    "description": "Send animated objects to Swirrel, and bring its smoke, fire and liquid back",
    "category": "Import-Export",
}

import atexit
import collections
import contextlib
import json
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import weakref
import zlib

import bpy
import numpy as np
from mathutils import Matrix, Vector


# Swirrel watches the second folder, and notes its latest export beside it.
HOME = os.path.join(os.path.expanduser("~"), "Swirrel Exports")
INBOX = os.path.join(HOME, "From Blender")
LATEST = os.path.join(HOME, "latest.txt")

SOLID = {"MESH", "CURVE", "SURFACE", "META", "FONT"}


def solid_objects(objects):
    """The objects with a surface, counting everything parented to them, such as a rig's body."""
    found = {}
    todo = list(objects)
    while todo:
        item = todo.pop()
        if item.name not in found:
            found[item.name] = item
            todo.extend(item.children)
    return [o for o in found.values() if o.type in SOLID and not o.hide_get()]


def separate_shapes(objects):
    """Groups objects that belong together, such as a rig and its body. Everything else goes on its own."""
    groups = {}
    for item in objects:
        top = item
        while top.parent:
            top = top.parent
        groups.setdefault(top.name, []).append(item)
    groups = list(groups.values())
    # Swirrel takes four at once. More are most likely loose parts of one thing, perhaps on a floor.
    if len(groups) <= 4:
        return groups
    floors = [g for g in groups if len(g) == 1 and _is_floor(g[0], objects)][:3]
    rest = [o for g in groups if g not in floors for o in g]
    return ([rest] if rest else []) + floors


def _is_floor(item, objects):
    """Flat, and the widest thing there."""
    size = item.dimensions
    return min(size) < max(size) * 0.05 and max(size) >= max(max(o.dimensions) for o in objects)


def _surface(depsgraph, objects):
    """Corners and triangles of the objects as they look right now, in world space."""
    points, triangles, count = [], [], 0
    for item in objects:
        shown = item.evaluated_get(depsgraph)
        mesh = shown.to_mesh()
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        tri = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri)
        world = np.array(shown.matrix_world, np.float32)
        points.append(co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3])
        triangles.append(tri + count)
        count += len(mesh.vertices)
        shown.to_mesh_clear()
    if not points:
        return np.empty((0, 3), np.float32), np.empty(0, np.int32)
    return np.concatenate(points), np.concatenate(triangles)


def _pack(whole):
    """Whole numbers, small ones mostly, as a zip block with matching bytes side by side."""
    data = zlib.compress(whole.astype("<i4").reshape(-1, 1).view(np.uint8).T.tobytes(), 4)
    return struct.pack("<I", len(data)) + data


def export_objects(context, objects, path):
    """Writes the objects as one moving surface over the scene's frame range. Returns the frames written."""
    scene = context.scene
    frames = range(scene.frame_start, scene.frame_end + 1)
    now, half = scene.frame_current, scene.frame_subframe
    waiting = path + ".saving"
    first = before = last = None
    step = 0.0
    moves = False
    empty = True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    window = context.window_manager
    window.progress_begin(0, len(frames))
    try:
        with open(waiting, "wb") as f:
            f.write(b"SWIRMESH" + struct.pack("<IfIf", 2, scene.render.fps / scene.render.fps_base, len(frames), 1.0))
            for i, frame in enumerate(frames):
                scene.frame_set(frame)
                points, triangles = _surface(context.evaluated_depsgraph_get(), objects)
                if step == 0 and len(points):
                    # 1/16384 of the object's size, about a tenth of a millimetre for a person.
                    step = float(max(np.ptp(points, axis=0).max(), 1e-6)) / 16384
                points = np.round(points.astype(np.float64) / (step or 1)).clip(-2**30, 2**30).astype(np.int32)
                same = last is not None and len(last) == len(points) and np.array_equal(before, triangles)
                f.write(struct.pack("<II", len(points), 0xFFFFFFFF if same else len(triangles) // 3))
                # Only what changed: since the last frame, or else since the point before.
                if same:
                    f.write(_pack(points - last))
                else:
                    f.write(_pack(np.diff(triangles, prepend=0)))
                    f.write(_pack(np.diff(points, axis=0, prepend=np.zeros((1, 3), np.int32))))
                last = points
                if first is None:
                    first, end = points, f.tell()
                moves |= not (same or i == 0) or not np.array_equal(first, points)
                empty &= len(triangles) == 0
                before = triangles
                window.progress_update(i)
            if not moves:
                f.truncate(end)
                f.seek(16)
                f.write(struct.pack("<I", 1))
            f.seek(20)
            f.write(struct.pack("<f", step or 1))
        if empty:
            raise ValueError("The selected objects have no surface")
        os.replace(waiting, path)
    finally:
        window.progress_end()
        scene.frame_set(now, subframe=half)
        if os.path.exists(waiting):
            os.remove(waiting)
    return len(frames) if moves else 1


def _value(tree, value, label):
    node = tree.nodes.new("ShaderNodeValue")
    node.outputs[0].default_value = value
    node.label = label
    return node.outputs[0]


def _math(tree, operation, a, b):
    node = tree.nodes.new("ShaderNodeMath")
    node.operation = operation
    for socket, source in zip(node.inputs, (a, b)):
        if isinstance(source, (int, float)):
            socket.default_value = source
        else:
            tree.links.new(source, socket)
    return node.outputs[0]


def _attribute(tree, name):
    node = tree.nodes.new("ShaderNodeAttribute")
    node.attribute_name = name
    return node.outputs["Fac"]


def _new_material(name):
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    material.node_tree.nodes.clear()
    return material, material.node_tree


def _arrange(tree):
    """Spread nodes out by distance from the output so the graph is readable."""
    depth = {n: 0 for n in tree.nodes}
    for _ in tree.nodes:
        for link in tree.links:
            depth[link.from_node] = max(depth[link.from_node], depth[link.to_node] + 1)
    rows = {}
    for node in tree.nodes:
        d = depth[node]
        node.location = (-240 * d, -190 * rows.get(d, 0))
        rows[d] = rows.get(d, 0) + 1


def _flame_colour(kelvin):
    """Glow of hot gas by Wien's law, brightest channel 1. Matches Swirrel's viewport."""
    raw = [math.exp(-c * (1 / kelvin - 1 / 6500)) for c in (23587, 26160, 30942)]
    return [c / max(raw) for c in raw]


def _moving_noise(tree, detail, fps, voxel):
    """What to multiply smoke and flame by for detail finer than the grid. As in Swirrel, the noise is carried
    along with the gas, and before it is pulled out of shape a fresh one has faded in. Two take turns."""
    carry = 0.5
    time = _value(tree, 0, "Seconds")
    time.driver_add("default_value").driver.expression = f"frame / {fps:g}"
    turn = _math(tree, "DIVIDE", time, carry)
    place = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    moving = tree.nodes.new("ShaderNodeAttribute")
    moving.attribute_name = "velocity"
    total = weight = None
    for i in range(2):
        phase = _math(tree, "ADD", turn, i * 0.5)
        age = _math(tree, "SUBTRACT", _math(tree, "FRACT", phase, 0), 0.5)
        strength = _math(tree, "SUBTRACT", 1, _math(tree, "MULTIPLY", _math(tree, "ABSOLUTE", age, 0), 2))
        back = tree.nodes.new("ShaderNodeVectorMath")
        back.operation = "MULTIPLY_ADD"
        tree.links.new(moving.outputs["Vector"], back.inputs[0])
        tree.links.new(_math(tree, "MULTIPLY", age, -carry), back.inputs[1])
        tree.links.new(place, back.inputs[2])
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.noise_dimensions = "4D"
        noise.inputs["Scale"].default_value = 1 / (3 * voxel)
        noise.inputs["Detail"].default_value = 1
        tree.links.new(back.outputs[0], noise.inputs["Vector"])
        # A new pattern every turn.
        tree.links.new(_math(tree, "ADD", _math(tree, "MULTIPLY", _math(tree, "FLOOR", phase, 0), 7.3), i * 3.1), noise.inputs["W"])
        part = _math(tree, "MULTIPLY", _math(tree, "SUBTRACT", noise.outputs[0], 0.5), strength)
        square = _math(tree, "MULTIPLY", strength, strength)
        total = part if total is None else _math(tree, "ADD", total, part)
        weight = square if weight is None else _math(tree, "ADD", weight, square)
    grain = _math(tree, "MULTIPLY", _math(tree, "DIVIDE", total, _math(tree, "SQRT", weight, 0)), 3.4)
    much = _math(tree, "MULTIPLY", _value(tree, detail, "Fine detail"), 1.6)
    # The second part keeps the average as it was.
    drop = _math(tree, "MULTIPLY", _math(tree, "MULTIPLY", much, much), 0.085)
    return _math(tree, "EXPONENT", _math(tree, "SUBTRACT", _math(tree, "MULTIPLY", much, grain), drop), 0)


def gas_material(name, look, fps=24, voxel=None):
    """`voxel` is needed for fine detail, and only given if the export knows how the gas moves."""
    material, tree = _new_material(name)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    volume = tree.nodes.new("ShaderNodeVolumePrincipled")
    volume.inputs["Color"].default_value = (*look["color"], 1)
    volume.inputs["Anisotropy"].default_value = look["anisotropy"]
    volume.inputs["Density Attribute"].default_value = ""
    volume.inputs["Temperature Attribute"].default_value = ""
    volume.inputs["Blackbody Intensity"].default_value = 0
    thickness = _value(tree, look["density"], "Smoke thickness")
    density, flame = _attribute(tree, "density"), _attribute(tree, "flame")
    if look.get("detail", 0) > 0 and voxel:
        more = _moving_noise(tree, look["detail"], fps, voxel)
        density, flame = (_math(tree, "MULTIPLY", x, more) for x in (density, flame))
    # The same curves as in Swirrel. Thin smoke may be all there is, so it keeps some.
    contrast = _value(tree, look.get("contrast", 0), "Contrast")
    thick = _math(tree, "DIVIDE", _math(tree, "ADD", _math(tree, "DIVIDE", density, 0.5), 0.4), 1.4)
    density = _math(tree, "MULTIPLY", density, _math(tree, "POWER", thick, contrast))
    flame = _math(tree, "MULTIPLY", flame, _math(tree, "POWER", _math(tree, "DIVIDE", flame, 0.55), contrast))
    tree.links.new(_math(tree, "MULTIPLY", density, thickness), volume.inputs["Density"])

    # Glow where fuel is burning, with the same colours Swirrel shows. Heat runs 0 to 2.5.
    heat = _attribute(tree, "temperature")
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.label = "Flame colour by heat"
    stops = ramp.color_ramp.elements
    for t in (0.14, 0.24, 0.32, 0.4, 0.5, 0.65, 0.8, 1.0):
        stop = stops[0] if t == 0.14 else stops[-1] if t == 1.0 else stops.new(t)
        stop.position = t
        stop.color = (*_flame_colour(max(t * 2.5, 0.35) * look["kelvin"]), 1)
    tree.links.new(_math(tree, "DIVIDE", heat, 2.5), ramp.inputs[0])
    tree.links.new(ramp.outputs[0], volume.inputs["Emission Color"])
    glow = _math(tree, "MULTIPLY", flame, _value(tree, look["flame"], "Flame brightness"))
    tree.links.new(_math(tree, "MULTIPLY", glow, _math(tree, "POWER", heat, 2)), volume.inputs["Emission Strength"])
    tree.links.new(volume.outputs[0], out.inputs["Volume"])
    _arrange(tree)
    return material


def liquid_material(name, look):
    """Clear at the surface and coloured in the depths, as in Swirrel's viewport."""
    material, tree = _new_material(name)
    colour = (*look["color"], 1)
    clear = max(look["clarity"], 0.01)

    def surface(label, target):
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        out.target = target
        water = tree.nodes.new("ShaderNodeBsdfPrincipled")
        water.label = label
        water.inputs["Roughness"].default_value = 0.02
        water.inputs["IOR"].default_value = look["ior"]
        water.inputs["Transmission Weight"].default_value = 1
        tree.links.new(water.outputs[0], out.inputs["Surface"])
        return out, water

    out, _ = surface("Water, Cycles", "CYCLES")
    absorb = tree.nodes.new("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = colour
    absorb.inputs["Density"].default_value = 2 / clear
    tree.links.new(absorb.outputs[0], out.inputs["Volume"])

    # EEVEE cannot tell how deep liquid is, so there it gets a hint of colour all over.
    _, water = surface("Water, EEVEE", "EEVEE")
    water.inputs["Base Color"].default_value = (*[0.4 + 0.6 * c for c in look["color"]], 1)
    water.inputs["Emission Color"].default_value = colour
    water.inputs["Emission Strength"].default_value = 0.01 * (look["sun"] + look["ambient"])
    if hasattr(material, "use_raytrace_refraction"):
        material.use_raytrace_refraction = True
    _arrange(tree)
    return material


def import_bake(context, manifest_path, start=None):
    """Adds a Swirrel export to the current scene and returns the visible object."""
    with open(manifest_path, encoding="utf-8") as f:
        info = json.load(f)
    if info.get("swirrel") != 1:
        raise ValueError("This is not a Swirrel export, or it needs a newer importer")
    first = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), info["first_file"])
    if not os.path.isfile(first):
        raise FileNotFoundError(f"The export is missing {info['first_file']}")
    start = context.scene.frame_start if start is None else start

    volume = bpy.data.volumes.new(info["name"])
    volume.filepath = first
    if hasattr(volume, "swirrel"):
        volume.swirrel.fill(info)
    # Grid names are only known once a file is read. Read it before this becomes a sequence: a sequence
    # looks for frame 0 until Blender next updates, and showed nothing after failing to find it.
    if info["velocity"] and volume.grids.load():
        volume.velocity_grid = "velocity"
        volume.velocity_unit = "SECOND"
    volume.grids.unload()
    volume.is_sequence = info["frames"] > 1
    volume.frame_start = start
    volume.frame_duration = info["frames"]
    volume.frame_offset = 0
    volume.sequence_mode = "CLIP"
    cache = bpy.data.objects.new(info["name"], volume)
    context.collection.objects.link(cache)

    sharpen_eevee(context.scene, info["kind"] == "gas")
    if info["kind"] == "gas":
        volume.materials.append(gas_material(info["name"], info["look"], info["fps"], info["voxel"] if info.get("velocity") else None))
        volume.render.space = "WORLD"
        volume.render.step_size = 0
        return cache

    # Liquid: a mesh that follows the baked surface.
    cache.name = info["name"] + " cache"
    cache.hide_render = True
    cache.display_type = "BOUNDS"
    mesh = bpy.data.meshes.new(info["name"])
    mesh.materials.append(liquid_material(info["name"], info["look"]))
    surface = bpy.data.objects.new(info["name"], mesh)
    context.collection.objects.link(surface)
    modifier = surface.modifiers.new("Swirrel surface", "VOLUME_TO_MESH")
    modifier.object = cache
    modifier.grid_name = "surface"
    modifier.resolution_mode = "GRID"
    modifier.threshold = 0.5
    modifier.use_smooth_shade = True
    return surface


def match_scene(context, manifest_path, fresh=True):
    """Light and colours to match Swirrel's viewport. A fresh file also takes its camera, timing and Cycles."""
    with open(manifest_path, encoding="utf-8") as f:
        info = json.load(f)
    scene = context.scene
    if fresh:
        fps = info["fps"]
        scene.render.fps = max(1, round(fps))
        scene.render.fps_base = scene.render.fps / fps
        scene.frame_end = scene.frame_start + info["frames"] - 1
        scene.render.engine = "CYCLES"
    # Matching again replaces what the last time added.
    for name in ("Swirrel sun", "Swirrel ground"):
        if name in scene.objects:
            bpy.data.objects.remove(scene.objects[name])
    # Blender's default view turns saturated flames pink.
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
    except TypeError:
        pass

    look = info["look"]
    scene.view_settings.exposure = math.log2(max(look.get("exposure", 1), 1e-3))
    sun = bpy.data.objects.new("Swirrel sun", bpy.data.lights.new("Swirrel sun", "SUN"))
    sun.data.energy = look["sun"]
    sun.data.angle = 0.03
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = Vector(look["sun_direction"]).to_track_quat("Z", "Y")
    scene.collection.objects.link(sun)

    if fresh or scene.camera is None:
        _camera(scene, info["camera"])
    scene.world = _sky(look)
    if look.get("ground") and "domain" in info:
        scene.collection.objects.link(_ground(look, info["domain"], info["voxel"]))


def _camera(scene, view):
    camera = bpy.data.objects.new("Swirrel camera", bpy.data.cameras.new("Swirrel camera"))
    camera.data.sensor_fit = "VERTICAL"
    camera.data.angle_y = view["fov"]
    camera.location = view["eye"]
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = (Vector(view["eye"]) - Vector(view["target"])).to_track_quat("Z", "Y")
    scene.collection.objects.link(camera)
    scene.camera = camera


def _sky(look):
    """Soft light from above, and Swirrel's plain backdrop where the camera looks past everything."""
    world = bpy.data.worlds.new("Swirrel sky")
    if world.node_tree is None:
        world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputWorld")
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"], split.inputs[0])
    height = tree.nodes.new("ShaderNodeMapRange")
    height.interpolation_type = "SMOOTHSTEP"
    height.inputs["From Min"].default_value = -0.1
    height.inputs["From Max"].default_value = 0.8
    tree.links.new(split.outputs[2], height.inputs["Value"])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.label = "Sky, ground to top"
    low, high = ramp.color_ramp.elements
    low.color = (*[c * 1.5 for c in look["background"]], 1)
    high.color = (*[c * look["ambient"] for c in (0.55, 0.62, 0.7)], 1)
    tree.links.new(height.outputs[0], ramp.inputs[0])
    light, plain, mix = (tree.nodes.new(n) for n in ("ShaderNodeBackground", "ShaderNodeBackground", "ShaderNodeMixShader"))
    tree.links.new(ramp.outputs[0], light.inputs["Color"])
    plain.label = "Backdrop"
    plain.inputs["Color"].default_value = (*look["background"], 1)
    tree.links.new(tree.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
    tree.links.new(light.outputs[0], mix.inputs[1])
    tree.links.new(plain.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    _arrange(tree)
    return world


def _ground(look, domain, voxel):
    """A dark floor that catches light and shadow, and fades into the backdrop."""
    origin, size = domain["origin"], domain["size"]
    wide = max(size[0], size[1])
    r = wide * 4
    mesh = bpy.data.meshes.new("Swirrel ground")
    mesh.from_pydata([(-r, -r, 0), (r, -r, 0), (r, r, 0), (-r, r, 0)], [], [(0, 1, 2, 3)])
    ground = bpy.data.objects.new("Swirrel ground", mesh)
    # A little below the fluid, so liquid resting on the bottom never fights with it.
    ground.location = (origin[0] + size[0] / 2, origin[1] + size[1] / 2, origin[2] - voxel / 4)
    material, tree = _new_material("Swirrel ground")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    floor = tree.nodes.new("ShaderNodeBsdfDiffuse")
    floor.inputs["Color"].default_value = (*[c * 1.5 + 0.015 for c in look["background"]], 1)
    away = tree.nodes.new("ShaderNodeVectorMath")
    away.operation = "LENGTH"
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Object"], away.inputs[0])
    square = _math(tree, "POWER", _math(tree, "DIVIDE", away.outputs["Value"], wide), 2)
    fade = _math(tree, "EXPONENT", _math(tree, "MULTIPLY", square, -0.25), 0)
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(fade, mix.inputs[0])
    tree.links.new(tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    tree.links.new(floor.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    _arrange(tree)
    mesh.materials.append(material)
    return ground


def sharpen_eevee(scene, gas):
    """EEVEE starts with volumes too coarse for fire, and with refraction off. Raises what is lower."""
    eevee = scene.eevee
    if gas:
        if int(eevee.volumetric_tile_size) > 2:
            eevee.volumetric_tile_size = "2"
        eevee.volumetric_samples = max(eevee.volumetric_samples, 128)
        eevee.use_volumetric_shadows = True
    elif hasattr(eevee, "use_raytracing"):
        eevee.use_raytracing = True


def _is_untouched_startup(scene):
    return bpy.data.filepath == "" and {o.name for o in scene.objects} <= {"Cube", "Light", "Camera"}


class SWIRREL_OT_import(bpy.types.Operator):
    """Import a Swirrel export"""

    bl_idname = "import_scene.swirrel"
    bl_label = "Import Swirrel"
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            import_bake(context, self.filepath)
        except (OSError, ValueError, KeyError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class SWIRREL_OT_send(bpy.types.Operator):
    """Send the selected objects to Swirrel, animation included. Sending again updates them there"""

    bl_idname = "swirrel.send"
    bl_label = "Send to Swirrel"

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        objects = solid_objects(context.selected_objects)
        if not objects:
            self.report({"ERROR"}, "Select an object with a surface, or its rig")
            return {"CANCELLED"}
        lead = context.active_object if context.active_object in context.selected_objects else objects[0]
        mine = solid_objects([lead])
        names, frames = [], 1
        try:
            for group in separate_shapes(objects):
                name = lead.name if any(o in group for o in mine) else group[0].name
                path = os.path.join(INBOX, bpy.path.clean_name(name) + ".swirmesh")
                frames = max(frames, export_objects(context, group, path))
                names.append(name)
        except (OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Sent {', '.join(names)} to Swirrel" + (f", {frames} frames" if frames > 1 else ""))
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-b", "io.github.capy-s-ai-projects.swirrel"], stderr=subprocess.DEVNULL)
        return {"FINISHED"}


def latest_export():
    """Swirrel's newest export, or None before the first one."""
    try:
        with open(LATEST, encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


class SWIRREL_OT_fetch(bpy.types.Operator):
    """Add Swirrel's latest export to this scene"""

    bl_idname = "swirrel.fetch"
    bl_label = "Bring in simulation"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if latest_export() is None:
            cls.poll_message_set("Export from Swirrel first: Export > Blender")
            return False
        return True

    def execute(self, context):
        manifest = latest_export()
        if not os.path.isfile(manifest):
            self.report({"ERROR"}, f"The latest export is no longer at {manifest}. Export it again from Swirrel")
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            item = import_bake(context, manifest)
            with open(manifest, encoding="utf-8") as f:
                frames = json.load(f)["frames"]
        except (OSError, ValueError, KeyError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        # Leave it selected, like anything else added in Blender.
        layer = context.view_layer
        layer.update()
        if item.name in layer.objects:
            for other in list(context.selected_objects):
                other.select_set(False)
            item.select_set(True)
            layer.objects.active = item
        first = context.scene.frame_start
        last = first + frames - 1
        if not first <= context.scene.frame_current <= last:
            context.scene.frame_set(first)
        self.report({"INFO"}, f"Added {item.name}, frames {first} to {last}")
        return {"FINISHED"}


class SWIRREL_OT_match(bpy.types.Operator):
    """Add the sun, sky and ground of Swirrel's latest export, and use its colours. Your own lights, camera and render engine stay"""

    bl_idname = "swirrel.match"
    bl_label = "Match Swirrel's look"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return latest_export() is not None

    def execute(self, context):
        try:
            match_scene(context, latest_export(), fresh=False)
        except (OSError, ValueError, KeyError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, "Added Swirrel's sun, sky and ground")
        return {"FINISHED"}


class SWIRREL_PT_panel(bpy.types.Panel):
    bl_label = "Swirrel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Swirrel"

    def draw(self, context):
        column = self.layout.column()
        column.operator(SWIRREL_OT_send.bl_idname, icon="EXPORT")
        column.operator(SWIRREL_OT_fetch.bl_idname, icon="IMPORT")
        column.operator(SWIRREL_OT_match.bl_idname, icon="LIGHT_SUN")
        manifest = latest_export()
        name = os.path.basename(os.path.dirname(manifest)) if manifest else ""
        column.label(text=f"Latest: {name}" if manifest else "Export from Swirrel first")


# --- The render engine. Swirrel draws the fluid, and a second Blender without a window draws the rest.
# --- See docs/RENDER_ENGINE.md in Swirrel's repository.

PROTOCOL = 2
FINER = 2
EEVEE = "BLENDER_EEVEE_NEXT" if (4, 2, 0) <= bpy.app.version < (5, 0, 0) else "BLENDER_EEVEE"
REST = {"EEVEE": EEVEE, "CYCLES": "CYCLES"}


class Stopped(Exception):
    """The user pressed Esc."""


class Program:
    """Another program that answers questions, each a line of JSON."""

    def __init__(self, name, command):
        self.name = name
        self.said = collections.deque(maxlen=30)
        self.lines = queue.Queue()
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", **flags)
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def ask(self, question, stop=lambda: False, progress=lambda share, text: None):
        try:
            self.process.stdin.write(json.dumps(question) + "\n")
            self.process.stdin.flush()
        except OSError:
            pass  # It has ended. The loop below finds out why.
        while True:
            if stop():
                self.close()
                raise Stopped
            try:
                line = self.lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                self.close()
                last = next((s for s in reversed(self.said) if "rror" in s), self.said[-1] if self.said else "it gave no reason")
                raise RuntimeError(f"{self.name} stopped: {last}")
            if not line.startswith('{"'):
                if line.strip():
                    self.said.append(line.strip())
                continue
            answer = json.loads(line)
            if "progress" in answer:
                progress(answer["progress"], answer["text"])
            elif "error" in answer:
                raise RuntimeError(answer["error"])
            else:
                return answer

    @property
    def alive(self):
        return self.process.poll() is None

    def close(self):
        if self.alive:
            self.process.kill()
        self.process.wait()


def find_swirrel():
    """Swirrel's program: where it last ran, or where apps usually are."""
    inside = "Contents/MacOS/swirrel"
    places = [os.environ.get("SWIRREL_APP", "")]
    try:
        with open(os.path.join(HOME, "app.txt"), encoding="utf-8") as f:
            places.append(f.read().strip())
    except OSError:
        pass
    for folder in ("/Applications", "~/Applications", "~/Downloads", "~/Desktop"):
        places.append(os.path.join(os.path.expanduser(folder), "Swirrel.app", inside))
    places.append(shutil.which("swirrel") or "")
    found = next((p for p in places if os.path.isfile(p)), None)
    if not found and sys.platform == "darwin":
        search = ["mdfind", "kMDItemCFBundleIdentifier == 'io.github.capy-s-ai-projects.swirrel'"]
        apps = subprocess.run(search, capture_output=True, text=True).stdout.splitlines()
        found = next((p for p in (os.path.join(a, inside) for a in apps) if os.path.isfile(p)), None)
    return found


class Session:
    """What stays open between frames: both programs, and a folder for the files they pass on."""

    def __init__(self):
        self.folder = None
        self.programs = {}
        # The scene the helper has open.
        self.copied = None

    def path(self, name):
        if self.folder is None or not os.path.isdir(self.folder):
            self.folder = tempfile.mkdtemp(prefix="swirrel-")
        return os.path.join(self.folder, name)

    def swirrel(self):
        program = self.programs.get("swirrel")
        if program is None or not program.alive:
            path = find_swirrel()
            if path is None:
                raise RuntimeError("Swirrel was not found. Open the Swirrel app once, then render again")
            program = Program("Swirrel", [path, "blender"])
            if program.ask({"do": "hello"}).get("protocol") != PROTOCOL:
                program.close()
                raise RuntimeError("This add-on and the Swirrel app are from different versions. In Swirrel, choose File > Add Swirrel to Blender")
            self.programs["swirrel"] = program
        return program

    def helper(self):
        program = self.programs.get("helper")
        if program is None or not program.alive:
            me = os.path.abspath(__file__)
            # As the `bpy` module there is no Blender program, only Python.
            command = [bpy.app.binary_path, "--background", "--python", me, "--"] if bpy.app.binary_path else [sys.executable, me]
            program = self.programs["helper"] = Program("The second Blender", [*command, "--swirrel-helper"])
            self.copied = None
        return program

    def rest(self):
        """Lets go of the scene, keeping the programs ready for the next render."""
        self.copied = None
        helper = self.programs.get("helper")
        if helper and helper.alive:
            try:
                helper.ask({"do": "rest"})
            except RuntimeError:
                pass

    def close(self):
        for program in self.programs.values():
            program.close()
        self.programs = {}
        if self.folder:
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None


SESSION = Session()
atexit.register(SESSION.close)


def _rows(matrix):
    return [list(row) for row in matrix]


def manifest_of(volume):
    """The export a volume came from: its folder and what swirrel.json says. None if it is not Swirrel's."""
    if not volume.filepath:
        return None
    folder = os.path.dirname(os.path.abspath(bpy.path.abspath(volume.filepath, library=volume.library)))
    try:
        with open(os.path.join(folder, "swirrel.json"), encoding="utf-8") as f:
            info = json.load(f)
        return info if info.get("swirrel") == 1 else None
    except (OSError, ValueError):
        return None


def _cache_of(item):
    """The Swirrel volume an object shows, directly or as a liquid's surface."""
    if item.type == "VOLUME":
        return item if manifest_of(item.data) else None
    if item.type == "MESH":
        for modifier in item.modifiers:
            if modifier.type == "VOLUME_TO_MESH" and modifier.object and modifier.object.type == "VOLUME":
                if manifest_of(modifier.object.data):
                    return modifier.object
    return None


LOOK = ("color", "density", "anisotropy", "flame", "kelvin", "contrast", "detail", "clarity", "ior")


def _look_of(volume, info):
    own = volume.swirrel
    look = {**{"ior": 1.33, "clarity": 1.5, "contrast": 0, "detail": 0}, **info["look"]}
    return {k: (list(getattr(own, k)) if k == "color" else getattr(own, k)) if own.ready else look[k] for k in LOOK}


def scene_fluids(depsgraph):
    """Every Swirrel fluid the view layer shows, as Swirrel wants to hear about it."""
    fluids = []
    for instance in depsgraph.object_instances:
        item = instance.object
        if item.type not in {"VOLUME", "MESH"}:
            continue
        cache = _cache_of(item.original)
        if cache is None:
            continue
        info = manifest_of(cache.data)
        shown = cache.evaluated_get(depsgraph)
        grids = shown.data.grids
        # Blender works out which frame of the sequence this is.
        if not grids.load() or not os.path.isfile(grids.frame_filepath):
            continue
        matrix = shown.matrix_world
        if instance.is_instance:
            matrix = instance.matrix_world @ item.original.matrix_world.inverted() @ matrix
        if abs(matrix.determinant()) < 1e-12:
            continue
        fluids.append({
            "file": grids.frame_filepath, "liquid": info["kind"] == "liquid", "voxel": info["voxel"],
            "size": info.get("domain", {}).get("size"), "matrix": _rows(matrix), "look": _look_of(shown.data, info),
            "fps": info["fps"],
        })
    return fluids


def scene_lamps(depsgraph):
    lamps = []
    for instance in depsgraph.object_instances:
        if instance.object.type != "LIGHT":
            continue
        light, matrix = instance.object.data, instance.matrix_world
        strength = light.energy * 2 ** getattr(light, "exposure", 0)
        tint = light.temperature_color if getattr(light, "use_temperature", False) else (1, 1, 1)
        lamp = {
            "kind": light.type.lower(), "place": list(matrix.translation), "dir": list(-matrix.col[2].xyz.normalized()),
            "radius": getattr(light, "shadow_soft_size", 0), "shadow": light.use_shadow,
        }
        if light.type == "AREA":
            wide = light.size
            deep = light.size_y if light.shape in {"RECTANGLE", "ELLIPSE"} else wide
            area = wide * deep * (math.pi / 4 if light.shape in {"DISK", "ELLIPSE"} else 1) * abs(matrix.col[0].xyz.length * matrix.col[1].xyz.length)
            strength *= 1 / math.pi if getattr(light, "normalize", True) else area / math.pi
            lamp["radius"] = math.sqrt(area / math.pi)
        elif light.type != "SUN":
            strength /= 4 * math.pi
            if not getattr(light, "normalize", True):
                strength *= math.pi * light.shadow_soft_size ** 2 * 4
        if light.type == "SPOT":
            edge = math.cos(light.spot_size / 2)
            lamp["cone"] = [edge, edge + (1 - edge) * max(light.spot_blend, 1e-3)]
        lamp["color"] = [c * t * strength for c, t in zip(light.color, tint)]
        lamps.append(lamp)
    return lamps


def _axes(matrix):
    """Right, up and forward of something that looks along its own -Z."""
    turn = matrix.to_quaternion()
    return turn @ Vector((1, 0, 0)), turn @ Vector((0, 1, 0)), turn @ Vector((0, 0, -1))


def camera_eye(depsgraph, camera, size, part):
    """The camera as Swirrel wants it. `part` is the piece of the picture to draw, from 0 to 1."""
    if camera is None:
        raise RuntimeError("The scene has no camera")
    if camera.data.type not in {"PERSP", "ORTHO"}:
        raise RuntimeError("Swirrel can draw through perspective and orthographic cameras, not this one")
    render = depsgraph.scene.render
    lens = camera.calc_matrix_camera(
        depsgraph, x=size[0], y=size[1], scale_x=render.pixel_aspect_x, scale_y=render.pixel_aspect_y)
    return eye_from(lens, camera.matrix_world, part)


def eye_from(lens, matrix_world, part=(0, 0, 1, 1)):
    right, up, forward = _axes(matrix_world)
    place = matrix_world.translation
    flat = lens[3][3] == 1
    # The middle and half size of the part, as Blender's lens counts: -1 to 1.
    mid = [part[i] + part[i + 2] - 1 for i in (0, 1)]
    half = [part[i + 2] - part[i] for i in (0, 1)]
    shift = [(mid[i] - lens[i][3]) / lens[i][i] if flat else (mid[i] + lens[i][2]) / lens[i][i] for i in (0, 1)]
    aside = right * shift[0] + up * shift[1]
    return {
        "lens": "flat" if flat else "perspective",
        "place": list(place + aside if flat else place),
        "right": list(right * (half[0] / lens[0][0])), "up": list(up * (half[1] / lens[1][1])),
        "forward": list(forward if flat else forward + aside),
    }


def _crop(render, size):
    """The part of the picture to draw, in pixels: left, bottom, right, top."""
    if not render.use_border:
        return [0, 0, *size]
    edges = (render.border_min_x, render.border_min_y, render.border_max_x, render.border_max_y)
    return [int(np.float32(e) * np.float32(size[i % 2])) for i, e in enumerate(edges)]


# Passes both engines can make, with how Blender describes them.
PASSES = (
    ("use_pass_z", "Depth", "Z", "VALUE"), ("use_pass_mist", "Mist", "Z", "VALUE"),
    ("use_pass_position", "Position", "XYZ", "VECTOR"), ("use_pass_normal", "Normal", "XYZ", "VECTOR"),
    ("use_pass_vector", "Vector", "XYZW", "VECTOR"), ("use_pass_uv", "UV", "UVA", "VECTOR"),
    ("use_pass_object_index", "Object Index", "X", "VALUE"), ("use_pass_material_index", "Material Index", "X", "VALUE"),
    ("use_pass_diffuse_direct", "Diffuse Direct", "RGB", "COLOR"), ("use_pass_diffuse_indirect", "Diffuse Indirect", "RGB", "COLOR"),
    ("use_pass_diffuse_color", "Diffuse Color", "RGB", "COLOR"), ("use_pass_glossy_direct", "Glossy Direct", "RGB", "COLOR"),
    ("use_pass_glossy_indirect", "Glossy Indirect", "RGB", "COLOR"), ("use_pass_glossy_color", "Glossy Color", "RGB", "COLOR"),
    ("use_pass_transmission_direct", "Transmission Direct", "RGB", "COLOR"),
    ("use_pass_transmission_indirect", "Transmission Indirect", "RGB", "COLOR"),
    ("use_pass_transmission_color", "Transmission Color", "RGB", "COLOR"),
    ("use_pass_emit", "Emission", "RGB", "COLOR"), ("use_pass_environment", "Environment", "RGB", "COLOR"),
    ("use_pass_ambient_occlusion", "Ambient Occlusion", "RGB", "COLOR"), ("use_pass_shadow", "Shadow", "RGB", "COLOR"),
)


class SwirrelRenderEngine(bpy.types.RenderEngine):
    bl_idname = "SWIRREL"
    bl_label = "Swirrel"
    bl_use_eevee_viewport = True
    bl_use_preview = False

    def update_render_passes(self, scene, renderlayer):
        self.register_pass(scene, renderlayer, "Combined", 4, "RGBA", "COLOR")
        for setting, name, channels, kind in PASSES:
            if getattr(renderlayer, setting, False):
                self.register_pass(scene, renderlayer, name, len(channels), channels, kind)
        for setting, name in (("object", "CryptoObject"), ("material", "CryptoMaterial"), ("asset", "CryptoAsset")):
            if getattr(renderlayer, "use_pass_cryptomatte_" + setting):
                for i in range((min(16, renderlayer.pass_cryptomatte_depth) + 1) // 2):
                    self.register_pass(scene, renderlayer, f"{name}{i:02}", 4, "rgba", "COLOR")

    def render(self, depsgraph):
        try:
            self._render(depsgraph)
        except Stopped:
            pass
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            self.error_set(f"Swirrel: {error}")

    def _render(self, depsgraph):
        scene, layer = depsgraph.scene, depsgraph.view_layer
        render = scene.render
        full = [int(n * render.resolution_percentage / 100) for n in (render.resolution_x, render.resolution_y)]
        crop = _crop(render, full)
        part = [crop[i] / full[i % 2] for i in range(4)]
        self.update_stats("", "Swirrel: reading the fluid")
        fluids = scene_fluids(depsgraph)
        eye = camera_eye(depsgraph, self.camera_override or scene.camera, full, part)

        job = {
            "do": "render", "layer": layer.name, "frame": scene.frame_current, "subframe": scene.frame_subframe,
            "engine": REST[scene.swirrel.rest], "folder": os.path.dirname(SESSION.path("")), "size": full, "crop": crop,
        }
        if fluids:
            swirrel = SESSION.swirrel()
            plan = swirrel.ask({
                "do": "prepare", "fluids": fluids, "lamps": scene_lamps(depsgraph), "folder": job["folder"],
            }, self.test_break)
            job["plan"] = plan

        if SESSION.copied != scene.name_full or not SESSION.helper().alive:
            helper = SESSION.helper()
            job["open"] = SESSION.path("scene.blend")
            job["scene"] = scene.name
            bpy.data.libraries.write(job["open"], {scene.original}, path_remap="ABSOLUTE", fake_user=False)
        helper = SESSION.helper()

        def progress(share, text):
            self.update_progress(share)
            self.update_stats("", text)

        made = helper.ask(job, self.test_break, progress)
        SESSION.copied = scene.name_full

        # Blender's own numbers leave out the border.
        size = (crop[2] - crop[0], crop[3] - crop[1])
        result = self.begin_result(0, 0, *size, layer=layer.name)
        result.load_from_file(made["picture"])
        if fluids:
            self.update_stats("", "Swirrel: drawing the fluid")
            out = SESSION.path("done.bin")
            swirrel.ask({"do": "draw", "camera": eye, "frame": scene.frame_current, "out": out, **made}, self.test_break)
            pixels = np.fromfile(out, np.float32)
            if len(pixels) != size[0] * size[1] * 4:
                raise RuntimeError("the picture came back in the wrong size")
            result.layers[0].passes["Combined"].rect.foreach_set(pixels)
        self.end_result(result)

    # The viewport, in Rendered shading.

    def view_update(self, context, depsgraph):
        view = self._view()
        try:
            view.fluids, view.lamps = scene_fluids(depsgraph), scene_lamps(depsgraph)
        except RuntimeError as error:
            LIVE.trouble = str(error)

    def view_draw(self, context, depsgraph):
        import gpu
        from gpu_extras.presets import draw_texture_2d

        view, region = self._view(), context.region
        if view.fluids is None:
            self.view_update(context, depsgraph)
        view.look(context)
        LIVE.wake(view)
        if view.pixels is not None:
            (wide, high), pixels = view.pixels
            view.pixels = None
            view.texture = gpu.types.GPUTexture((wide, high), format="RGBA16F", data=gpu.types.Buffer("FLOAT", len(pixels), pixels))
            view.texture.filter_mode(True)
        if view.texture:
            gpu.state.blend_set("ALPHA_PREMULT")
            self.bind_display_space_shader(depsgraph.scene)
            draw_texture_2d(view.texture, (0, 0), region.width, region.height)
            self.unbind_display_space_shader()
            gpu.state.blend_set("NONE")
        self.update_stats("", f"Swirrel: {LIVE.trouble}" if LIVE.trouble else "" if view.texture else "Swirrel is starting")

    def _view(self):
        view = getattr(self, "live", None)
        if view is None:
            view = self.live = View()
        return view


@bpy.app.handlers.persistent
def _on_render_start(scene, *_):
    # The scene may have changed since the helper last saw it.
    SESSION.copied = None


@bpy.app.handlers.persistent
def _on_render_end(scene, *_):
    if scene.render.engine == "SWIRREL":
        SESSION.rest()


# --- The live view. Pictures are made in the background just like F12's: a quick one while things move, then finer
# --- ones once they are still.

# How large and how fine: the share of the viewport's size, and the most samples.
STEPS = {"EEVEE": ((0.5, 1), (1, 4), (1, 16)), "CYCLES": ((0.5, 2), (1, 16), (1, 64))}
# The sizes to choose from while things move. Only a few, because EEVEE takes a while to start with each.
SHARES = (0.25, 0.5, 1)
# Seconds a picture should take while things move.
QUICK = 0.1
# Seconds of stillness before the sharp ones. They take longer, and would be in the way of the next quick one.
STILL = 0.25


def _settings(scene):
    """Every setting of the engine that draws the rest. Blender does not say when one changes."""
    owner = scene.eevee if scene.swirrel.rest == "EEVEE" else scene.cycles
    values = [getattr(owner, p.identifier) for p in owner.bl_rna.properties if p.type in {"BOOLEAN", "INT", "FLOAT", "ENUM"}]
    return [v if isinstance(v, (bool, int, float, str)) else str(list(v)) for v in values] + [scene.render.film_transparent]


class View:
    """What one viewport looks at, and its latest picture."""

    def __init__(self):
        self.fluids = self.lamps = None
        self.wanted = self.made = None
        self.moved = 0
        self.step = 0
        self.pixels = self.texture = None

    def look(self, context):
        space, region, lens = context.space_data, context.region_data, context.region_data.window_matrix
        place = region.view_matrix.inverted()
        flat = not region.is_perspective if region.view_perspective != "CAMERA" else lens[3][3] == 1
        ends = [space.clip_start, space.clip_end]
        if region.view_perspective == "CAMERA" and space.camera and space.camera.type == "CAMERA":
            ends = [space.camera.data.clip_start, space.camera.data.clip_end]
        elif flat:
            # Without perspective the viewport also sees what is behind it.
            place = place @ Matrix.Translation((0, 0, space.clip_end / 2))
        scene, layer = context.scene, context.view_layer
        before = self.wanted
        self.wanted = {
            "scene": scene.name_full, "layer": layer.name, "rest": scene.swirrel.rest,
            "settings": _settings(scene),
            "frame": scene.frame_current, "subframe": scene.frame_subframe, "edits": LIVE.edits,
            "fluids": self.fluids, "lamps": self.lamps,
            "shown": sorted(o.name for o in layer.objects if o.visible_get(view_layer=layer, viewport=space)),
            "size": [context.region.width, context.region.height],
            "view": {
                "matrix": _rows(place), "flat": flat, "ends": ends,
                "from": _rows(region.view_matrix), "lens": _rows(lens),
                # Blender counts a camera's shift in widths of its picture.
                "wide": 1 / lens[0][0],
                "shift": [-lens[0][3] / 2, -lens[1][3] / 2 * lens[0][0] / lens[1][1]] if flat else
                         [lens[0][2] / 2, lens[1][2] / 2 * lens[0][0] / lens[1][1]],
            },
            "eye": eye_from(lens, place),
        }
        if self.wanted != before:
            self.moved = time.monotonic()

    def steps(self, scene):
        rest = scene.swirrel.rest
        most = (scene.eevee.taa_samples if rest == "EEVEE" else scene.cycles.preview_samples) or 1024
        return [(share, min(samples, most)) for share, samples in STEPS[rest]]


class Live:
    """Makes the viewports' pictures, one at a time."""

    # Of what is wanted, what the fluid's own light and shadow hang on.
    SETTING = ("scene", "layer", "rest", "settings", "frame", "subframe", "edits", "fluids", "lamps", "shown")

    def __init__(self):
        self.session = Session()
        self.views = weakref.WeakSet()
        self.edits = 0
        self.trouble = ""
        self.share = {rest: 1 for rest in REST}
        # How long each size took.
        self.times = {rest: {} for rest in REST}
        self.last_size = None
        # Set once keeping EEVEE running has failed here.
        self.plain = False
        self.busy = None
        self.idle_since = None
        self.setting = self.opened = None

    def wake(self, view):
        self.views.add(view)
        if not bpy.app.timers.is_registered(self.tick):
            bpy.app.timers.register(self.tick)

    def tick(self):
        """Runs between redraws, on Blender's own thread. Hands over finished pictures and starts the next."""
        if self.busy:
            thread, view, job, result = self.busy
            if thread.is_alive():
                return 0.01
            self.busy = None
            self._finish(view(), job, result)
        if bpy.app.is_job_running("RENDER"):
            return 0.25
        if not self.views:
            # Nobody is looking. Keep the programs for a while in case the user comes back.
            self.idle_since = self.idle_since or time.monotonic()
            if time.monotonic() - self.idle_since < 30:
                return 0.5
            self.close()
            return None
        self.idle_since = None
        for view in list(self.views):
            if self._start(view):
                return 0.01
        return 0.05

    def _start(self, view):
        wanted = view.wanted
        scene = wanted and bpy.data.scenes.get(wanted["scene"])
        if not scene or self.trouble and view.made == wanted:
            return False
        steps = view.steps(scene)
        if view.made != wanted:
            view.step = 0
        elif view.step >= len(steps) or time.monotonic() - view.moved < STILL:
            return False
        share, samples = steps[view.step]
        size = [max(round(n * (SHARES[self.share[wanted["rest"]]] if view.step == 0 else share)), 8) for n in wanted["size"]]
        job = {
            "do": "live", "size": size, "samples": samples, "engine": REST[wanted["rest"]], "sharp": view.step > 0, "last": view.step == len(steps) - 1,
            "steady": wanted["rest"] == "EEVEE" and not scene.render.film_transparent and not self.plain,
            "folder": os.path.dirname(self.session.path("")), "scene": scene.name, **{k: wanted[k] for k in ("layer", "frame", "subframe", "shown", "view")},
        }
        copy = [wanted[k] for k in ("scene", "rest", "settings", "edits")]
        helper = self.session.programs.get("helper")
        if self.opened != copy or not (helper and helper.alive):
            job["open"] = self.session.path("scene.blend")
            bpy.data.libraries.write(job["open"], {scene}, path_remap="ABSOLUTE", fake_user=False)
            self.opened, self.setting = copy, None
        setting = {k: wanted[k] for k in self.SETTING}
        fresh = self.setting != setting
        self.setting = setting
        view.made, self.trouble = wanted, ""
        result = {}
        thread = threading.Thread(target=self._make, args=(job, wanted, fresh, result), daemon=True)
        self.busy = (thread, weakref.ref(view), job, result)
        thread.start()
        return True

    def _make(self, job, wanted, fresh, result):
        """On a thread of its own, so nothing here may touch Blender."""
        start = time.monotonic()
        try:
            swirrel = self.session.swirrel()
            if fresh:
                plan = swirrel.ask({
                    "do": "prepare", "fluids": wanted["fluids"], "lamps": wanted["lamps"], "folder": job["folder"],
                })
                job["plan"] = plan if wanted["fluids"] else None
            made = self.session.helper().ask(job)
            out = os.path.join(job["folder"], "live.bin")
            swirrel.ask({"do": "draw", "camera": wanted["eye"], "frame": wanted["frame"], "out": out, **made})
            result["pixels"] = (job["size"], np.fromfile(out, np.float32))
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            result["error"] = str(error)
            helper = self.session.programs.get("helper")
            result["crashed"] = bool(helper and not helper.alive)
        result["took"] = time.monotonic() - start

    def _finish(self, view, job, result):
        if "error" in result:
            self.opened = None
            if job["steady"] and result["crashed"]:
                # Once more, the slower and simpler way.
                self.plain = True
                if view:
                    view.made = None
            else:
                self.trouble = result["error"]
        elif view:
            if view.step == 0 and "plan" not in job:
                rest = view.made["rest"]
                if job["size"] == self.last_size:
                    self.share[rest] = self._next_share(self.times[rest], self.share[rest], result["took"])
                self.last_size = job["size"]
            view.pixels = result["pixels"]
            view.step += 1
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D" and area.spaces.active.shading.type == "RENDERED":
                    area.tag_redraw()

    @staticmethod
    def _next_share(times, share, took):
        """Smaller only while that saves time, and larger when there is time to spare."""
        times[share] = took
        larger, smaller = times.get(share + 1), times.get(share - 1)
        if share + 1 < len(SHARES) and (took < QUICK * 0.3 or larger and larger * 0.7 < took):
            return share + 1
        if share > 0 and took > QUICK * 2 and (smaller is None or smaller < took * 0.7):
            return share - 1
        return share

    def close(self):
        if bpy.app.timers.is_registered(self.tick):
            bpy.app.timers.unregister(self.tick)
        self.session.close()
        self.busy = self.idle_since = self.setting = self.opened = None


LIVE = Live()
atexit.register(LIVE.close)


@bpy.app.handlers.persistent
def _on_edit(scene, depsgraph=None):
    """Notes when the scene's copy is out of date. Changes to a fluid alone, or to nothing visible, leave it as it is."""
    if not LIVE.views:
        return
    for update in depsgraph.updates if depsgraph else ():
        item = update.id.original
        fluid = manifest_of(item) if isinstance(item, bpy.types.Volume) else isinstance(item, bpy.types.Object) and _cache_of(item)
        if not fluid and (update.is_updated_geometry or update.is_updated_transform or update.is_updated_shading):
            LIVE.edits += 1
            return


@bpy.app.handlers.persistent
def _on_undo(*_):
    LIVE.edits += 1


# --- The helper: runs in the second Blender.


class Helper:
    def __init__(self):
        self.scene = None

    def run(self):
        threading.Thread(target=self._watch, args=(os.getppid(),), daemon=True).start()
        for line in sys.stdin:
            job = json.loads(line)
            try:
                if job["do"] == "rest":
                    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
                    self.scene = None
                    answer = {}
                else:
                    answer = self.live(job) if job["do"] == "live" else self.render(job)
            except Exception as error:
                traceback.print_exc()
                answer = {"error": str(error)}
            self._say(answer)

    def _watch(self, parent):
        """Quits when the Blender that asked is gone, even halfway through a render."""
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)

    def _say(self, answer):
        # On a line of its own, whatever Blender printed last.
        print("\n" + json.dumps({"ok": 1, **answer} if "progress" not in answer and "error" not in answer else answer), flush=True)

    def _stats(self, text, *_):
        now = time.monotonic()
        if not self.watched or now - self.told < 0.2 or not isinstance(text, str):
            return
        self.told = now
        found = re.search(r"(\d+) ?/ ?(\d+)", text)
        # Cycles puts its time, memory and view layer in front.
        parts = [p.strip() for p in text.split("|") if ":" not in p and ", " not in p]
        said = f"Rendering {found[1]} / {found[2]} samples" if found else " | ".join(parts)
        self._say({"progress": int(found[1]) / max(int(found[2]), 1) if found else 0, "text": said})

    told = 0
    watched = False

    def open(self, job):
        bpy.ops.wm.open_mainfile(filepath=job["open"], load_ui=False, use_scripts=True)
        # Opening a file clears these.
        bpy.app.handlers.render_stats.append(self._stats)
        self.scene = scene = bpy.data.scenes[job["scene"]]
        for window in bpy.context.window_manager.windows:
            window.scene = scene
        render = scene.render
        render.engine = job["engine"]
        render.use_compositing = render.use_sequencer = render.use_multiview = False
        render.use_file_extension = render.use_stamp = render.use_placeholder = False
        render.use_overwrite = True
        render.use_persistent_data = True
        render.resolution_percentage = 100
        settings = render.image_settings
        if hasattr(settings, "media_type"):
            settings.media_type = "MULTI_LAYER_IMAGE"
        settings.file_format = "OPEN_EXR_MULTILAYER"
        settings.color_depth = "32"
        settings.exr_codec = "NONE"
        # Swirrel draws its own fluids. Only their contents go, in case something is parented to them.
        fluids = [(o, _cache_of(o)) for o in scene.objects]
        nothing = None
        for item, cache in fluids:
            if cache is None:
                continue
            if item.type == "MESH":
                item.modifiers.clear()
            else:
                nothing = nothing or bpy.data.volumes.new("nothing")
                item.data = nothing
        self.camera = bpy.data.objects.new("Swirrel eye", bpy.data.cameras.new("Swirrel eye"))
        self.added = []
        self.switches = [(m, m.camera) for m in scene.timeline_markers if m.camera]
        self.see_through, self.raytracing = render.film_transparent, getattr(scene.eevee, "use_raytracing", False)
        self.bounces, self.shadows = scene.cycles.max_bounces, getattr(scene.eevee, "use_shadows", True)

    def render(self, job):
        """A finished frame, in all its parts."""
        if "open" in job:
            self.open(job)
        plan, folder = job.get("plan"), job["folder"]
        layer = self.stage(job, plan)
        made = {"picture": os.path.join(folder, "picture.exr")}
        self.shoot(made["picture"], job["size"], job["crop"], watched=True)
        if plan:
            with self.quickly(layer):
                made["depth"] = os.path.join(folder, "depth.exr")
                self.shoot(made["depth"], [n * FINER for n in job["size"]], [n * FINER for n in job["crop"]])
                made.update(self.surroundings(plan, folder))
        return made

    def live(self, job):
        """A picture for the viewport. What does not hang on where it looks from is kept."""
        scene, folder = self.scene, job["folder"]
        if "open" in job:
            self.open(job)
            scene = self.scene
            scene.render.use_border = scene.render.use_motion_blur = False
            scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
            # The viewport shows what is switched on there, not what is switched on for F12.
            for collection in scene.collection.children_recursive:
                collection.hide_render = False
            self.view = bpy.data.objects.new("Swirrel view", bpy.data.cameras.new("Swirrel view"))
            scene.collection.objects.link(self.view)
            self.window = None
            if job["steady"]:
                try:
                    self.window = Window(scene)
                except (AttributeError, RuntimeError, SystemError, IndexError) as error:
                    print("EEVEE cannot be kept running:", error)
        layer = scene.view_layers[job["layer"]]
        if "plan" in job:
            shown = set(job["shown"])
            for item in layer.objects:
                item.hide_render = item.name not in shown
            if self.window:
                self.window.show(layer, shown)
            self.stage(job, job["plan"])
            if self.window:
                self.window.unlight(self.added)
            self.kept = {}
            if job["plan"]:
                with self.quickly(layer):
                    self.kept = self.surroundings(job["plan"], folder, 2)
        if self.window:
            return {**self.window.shoot(job, layer, folder), **self.kept}
        self.look(job["view"])
        made = {"picture": os.path.join(folder, "picture.exr"), **self.kept}
        with self.quickly(layer):
            if job["sharp"]:
                made["depth"] = os.path.join(folder, "depth.exr")
                self.shoot(made["depth"], [n * FINER for n in job["size"]])
            with _Changed() as change:
                change(scene.render, film_transparent=self.see_through)
                change(scene.cycles, samples=job["samples"], use_denoising=True, max_bounces=self.bounces)
                change(scene.eevee, taa_render_samples=job["samples"], use_raytracing=self.raytracing, use_shadows=self.shadows)
                self.shoot(made["picture"], job["size"])
        return {"depth": made["picture"], **made}

    def look(self, view):
        """Points the live camera the way the viewport looks."""
        camera, scene = self.view.data, self.scene
        self.view.matrix_world = Matrix(view["matrix"])
        camera.sensor_fit = "HORIZONTAL"
        camera.clip_start, camera.clip_end = view["ends"]
        camera.shift_x, camera.shift_y = view["shift"]
        if view["flat"]:
            camera.type, camera.ortho_scale = "ORTHO", 2 * view["wide"]
        else:
            camera.type, camera.angle = "PERSP", 2 * math.atan(view["wide"])
        scene.camera = self.view

    def stage(self, job, plan):
        """Sets the scene to a frame, with the fluid's light and shadow in it."""
        scene = self.scene
        for item in self.added:
            data = item.data
            bpy.data.objects.remove(item)
            bpy.data.batch_remove([data])
        self.added = []
        for layer in scene.view_layers:
            layer.use = layer.name == job["layer"]
        # Markers can switch the camera. Once they have, they must not switch it back from Swirrel's own.
        for marker, camera in self.switches:
            marker.camera = camera
        scene.frame_set(job["frame"], subframe=job["subframe"])
        for marker, _ in self.switches:
            marker.camera = None
        if plan:
            if self.camera.name not in scene.collection.objects:
                scene.collection.objects.link(self.camera)
            self.centre = self.clear_place(scene.view_layers[job["layer"]].depsgraph, Vector(plan["centre"]), plan["radius"])
            sheets = [self.sheets(s) for s in plan["sheets"]]
            for flame in plan["fire"]:
                self.flame(flame, sheets)
        return scene.view_layers[job["layer"]]

    def surroundings(self, plan, folder, rougher=1):
        """What the fluid needs to know besides the picture: depth from every lamp, and the view all around."""
        scene, view = self.scene, self.scene.camera
        scene.camera = self.camera
        made = {"lamp_depths": []}
        try:
            for i, eye in enumerate(plan["lamp_eyes"]):
                path = eye and os.path.join(folder, f"lamp_{i}.exr")
                if eye:
                    self.aim(eye, plan["radius"])
                    self.shoot(path, [1024, 512] if eye["lens"] == "round" else [512, 512])
                made["lamp_depths"].append(path)
            # Among the fluid's own shadow sheets, shadows take most of the time. Smoke's average hardly needs them.
            with self.softly(rougher, shadows=plan["liquid"] and rougher == 1):
                made["around"] = {"file": os.path.join(folder, "around.exr"), "place": list(self.centre)}
                self.aim({"lens": "round", "place": self.centre, "right": (1, 0, 0), "up": (0, 0, 1), "forward": (0, 1, 0)}, plan["radius"])
                # Water reflects this view. Smoke only takes its average, for which a tiny one will do.
                wide = 512 // rougher if plan["liquid"] else 64
                self.shoot(made["around"]["file"], [wide, wide // 2])
        finally:
            scene.camera = view
        return made

    def shoot(self, path, size, crop=None, watched=False):
        """Renders one picture. The crop is in pixels: left, bottom, right, top."""
        render = self.scene.render
        render.resolution_x, render.resolution_y = size
        crop = crop or [0, 0, *size]
        render.use_border = crop != [0, 0, *size]
        render.use_crop_to_border = True
        if render.use_border:
            # A little past the pixel's edge, so rounding cannot fall to the wrong side of it.
            edges = [(c + 0.01) / size[i % 2] for i, c in enumerate(crop)]
            render.border_max_x, render.border_max_y = edges[2:]
            render.border_min_x, render.border_min_y = edges[:2]
        render.filepath = path
        self.watched = watched
        bpy.ops.render.render(write_still=True, scene=self.scene.name)
        self.watched = False

    @contextlib.contextmanager
    def quickly(self, layer):
        """Settings for pictures of which only the depth counts."""
        scene, cycles, eevee = self.scene, self.scene.cycles, self.scene.eevee
        with _Changed() as change:
            change(scene.render, use_motion_blur=False, film_transparent=True, use_freestyle=False)
            change(cycles, samples=1, use_adaptive_sampling=False, use_denoising=False, max_bounces=0)
            change(eevee, taa_render_samples=1, use_raytracing=False, use_shadows=False)
            for setting in dir(layer):
                if setting.startswith("use_pass_") and isinstance(getattr(layer, setting), bool):
                    change(layer, **{setting: setting in {"use_pass_combined", "use_pass_z"}})
            if scene.camera:
                change(scene.camera.data.dof, use_dof=False)
            yield

    @contextlib.contextmanager
    def softly(self, rougher, shadows):
        """Settings for the small view around the fluid, which water reflects."""
        scene = self.scene
        with _Changed() as change:
            change(scene.render, film_transparent=False)
            change(scene.cycles, samples=8 // rougher, max_bounces=4, use_denoising=True)
            change(scene.eevee, taa_render_samples=8 // rougher, use_shadows=shadows and self.shadows)
            if not hasattr(self.camera.data, "panorama_type"):
                # Older versions of EEVEE cannot look all around.
                change(scene.render, engine="CYCLES")
            with self.unseen_sky():
                yield

    @contextlib.contextmanager
    def unseen_sky(self):
        """Many scenes show the camera a plain backdrop and everything else the real sky. Water needs the real one."""
        world = self.scene.world
        tree = world.node_tree if world else None
        cut = []
        for link in list(tree.links) if tree else ():
            if link.from_node.type == "LIGHT_PATH" and link.from_socket.identifier in {"Is Camera Ray", "Is Glossy Ray"}:
                source, target = link.from_socket, link.to_socket
                cut.append((source, target))
                value = tree.nodes.new("ShaderNodeValue")
                value.outputs[0].default_value = source.identifier == "Is Glossy Ray"
                tree.links.new(value.outputs[0], target)
        try:
            yield
        finally:
            for source, target in cut:
                tree.nodes.remove(target.links[0].from_node)
                tree.links.new(source, target)

    def aim(self, eye, radius):
        camera, lens = self.camera.data, eye["lens"]
        right, up, forward = (Vector(eye[k]) for k in ("right", "up", "forward"))
        turn = Matrix((right.normalized(), up.normalized(), -forward.normalized())).transposed()
        self.camera.matrix_world = Matrix.LocRotScale(Vector(eye["place"]), turn, None)
        camera.sensor_fit = "AUTO"
        camera.clip_start, camera.clip_end = 0.01, 10000
        if lens == "round":
            camera.type = "PANO"
            holder = camera if hasattr(camera, "panorama_type") else camera.cycles
            holder.panorama_type = "EQUIRECTANGULAR"
        elif lens == "flat":
            camera.type = "ORTHO"
            camera.ortho_scale = 2 * right.length
            camera.clip_end = max(radius * 25, 210) + radius * 4
        else:
            camera.type = "PERSP"
            camera.angle = 2 * math.atan(right.length)

    def add(self, name, data):
        item = bpy.data.objects.new(name, data)
        self.scene.collection.objects.link(item)
        self.added.append(item)
        return item

    def sheets(self, plan):
        """The fluid's shadow: tinted sheets that only light can see."""
        width, height = plan["size"]
        pixels = np.fromfile(plan["file"], np.float32)
        if self.scene.render.engine != "CYCLES":
            # EEVEE darkens a tint to about this power's inverse. Measured in 5.3.
            pixels **= 0.75
        image = bpy.data.images.new("Swirrel shadow", width, height, float_buffer=True, is_data=True)
        image.pixels.foreach_set(pixels)
        image.update()
        points = [p for sheet in plan["corners"] for p in sheet]
        mesh = bpy.data.meshes.new("Swirrel shadow")
        mesh.from_pydata(points, [], [range(i, i + 4) for i in range(0, len(points), 4)])
        count = len(plan["corners"])
        uv = mesh.uv_layers.new()
        for i in range(count):
            for k, (u, v) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                uv.data[i * 4 + k].uv = (u, (i + v) / count)
        material, tree = _new_material("Swirrel shadow")
        picture = tree.nodes.new("ShaderNodeTexImage")
        picture.image = image
        picture.extension = "EXTEND"
        clear = tree.nodes.new("ShaderNodeBsdfTransparent")
        tree.links.new(picture.outputs[0], clear.inputs[0])
        tree.links.new(clear.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
        if hasattr(material, "surface_render_method"):
            material.surface_render_method = "DITHERED"
            material.use_transparent_shadow = True
        mesh.materials.append(material)
        item = self.add("Swirrel shadow", mesh)
        # Only shadows need them. Every other ray would have to pass through them all, which is slow.
        item.visible_camera = item.visible_diffuse = item.visible_glossy = False
        item.visible_transmission = item.visible_volume_scatter = False
        cycles = self.scene.cycles
        cycles.transparent_max_bounces = min(max(cycles.transparent_max_bounces, 8) + count, 1024)
        return item

    def flame(self, plan, sheets):
        """A lamp in place of some of the fire."""
        lamp = bpy.data.lights.new("Swirrel fire", "POINT")
        most = max(plan["color"])
        lamp.energy = most * 4 * math.pi
        lamp.color = [c / most for c in plan["color"]]
        lamp.shadow_soft_size = plan["radius"]
        # EEVEE stops a lamp where it gets dim. Many small ones together are still bright there.
        lamp.use_custom_distance = True
        lamp.cutoff_distance = max(math.sqrt(most / 1e-5), 1)
        item = self.add("Swirrel fire", lamp)
        item.location = plan["place"]
        # The fire sits among its own smoke's sheets, and should shine past them.
        if sheets and hasattr(item, "light_linking"):
            skip = bpy.data.collections.new("Swirrel shadow")
            for sheet in sheets:
                skip.objects.link(sheet)
            item.light_linking.blocker_collection = skip
            for member in skip.collection_objects:
                member.light_linking.link_state = "EXCLUDE"

    def clear_place(self, depsgraph, centre, radius):
        """A spot in or near the fluid that is not inside an object."""
        ways = [Vector(w) for w in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
        for step in [Vector(), Vector((0, 0, 0.5)), *(w * 0.5 for w in ways[:4]), Vector((0, 0, 1))]:
            place = centre + step * radius
            hits = [self.scene.ray_cast(depsgraph, place, way) for way in ways]
            if sum(hit[0] and hit[2].dot(way) > 0 for hit, way in zip(hits, ways)) < 4:
                return place
        return centre


class Window:
    """EEVEE's own viewport, kept running in the helper, where nobody sees it. A render starts from nothing every
    time, which takes far longer than the picture itself."""

    # Each size has an EEVEE of its own, with its own memory: colour and depth, while things move and once they are still.
    MOST = 4

    def __init__(self, scene):
        import gpu
        # New in Blender 5. Older versions have no graphics without a window.
        gpu.init()
        self.gpu, self.scene = gpu, scene
        screen = bpy.context.window_manager.windows[0].screen
        area = next((a for a in screen.areas if a.type == "VIEW_3D"), None)
        if area is None:
            area = max(screen.areas, key=lambda a: a.width * a.height)
            area.type = "VIEW_3D"
        self.space = space = area.spaces.active
        self.region = next(r for r in area.regions if r.type == "WINDOW")
        space.region_3d.view_perspective = "PERSP"
        space.region_3d.use_clip_planes = False
        space.overlay.show_overlays = space.show_gizmo = False
        for setting in dir(space):
            if setting.startswith("show_object_viewport_"):
                setattr(space, setting, True)
        shading = space.shading
        shading.type = "RENDERED"
        shading.use_scene_lights_render = shading.use_scene_world_render = True
        shading.use_compositor = "DISABLED"
        scene.render.preview_pixel_size = "1"
        self.screens = collections.OrderedDict()
        self.depth_of = None
        # A copy of the view layer without lamps. Depth needs no light, and shadows are slow.
        self.dark = self.dark_of = None
        self.shadows, self.pool = scene.eevee.shadow_resolution_scale, scene.eevee.shadow_pool_size

    def show(self, layer, shown):
        """Shows what the user's viewport shows."""
        self.depth_of = None
        if self.dark_of != layer.name:
            window = bpy.context.window_manager.windows[0]
            window.view_layer = layer
            with bpy.context.temp_override(window=window, scene=self.scene, view_layer=layer):
                bpy.ops.scene.view_layer_add(type="COPY")
            self.dark, self.dark_of = window.view_layer, layer.name
            self.dark.use = False
            window.view_layer = layer
        for one in (layer, self.dark):
            self._show(one, shown)

    def _show(self, layer, shown):
        waiting = [layer.layer_collection]
        while waiting:
            part = waiting.pop()
            waiting.extend(part.children)
            part.hide_viewport = False
            if part.collection != self.scene.collection:
                part.collection.hide_viewport = False
        for item in layer.objects:
            if item.name in shown:
                item.hide_viewport = False
            item.hide_set(item.name not in shown, view_layer=layer)

    def unlight(self, added):
        """Leaves the lamps out of the depth, and what only light can see."""
        self.dark.update()
        for item in self.dark.objects:
            if item.type == "LIGHT" or item in added:
                item.hide_set(True, view_layer=self.dark)

    def shoot(self, job, layer, folder):
        size, view = job["size"], job["view"]
        made = {"picture": os.path.join(folder, "picture.bin"), "depth": os.path.join(folder, "depth.bin")}
        self._save(made["picture"], size, self._draw(layer, size, view, "COMBINED", {
            "taa_samples": job["samples"], "shadow_pool_size": self.pool,
            # Every step of the camera needs new shadows. Coarser ones are many times faster.
            "shadow_resolution_scale": self.shadows * (1 if job["last"] else 0.5),
        }))
        finer = [n * FINER for n in size] if job["sharp"] else size
        if self.depth_of != (finer, view):
            # How far away each pixel is, from its place in the world. Where there is nothing, that is zero.
            place = self._draw(self.dark, finer, view, "POSITION", {"taa_samples": 1, "shadow_pool_size": "16"})[..., :3]
            back = np.array(Matrix(view["matrix"]).inverted(), np.float32)[2]
            depth = -(place @ back[:3] + back[3])
            depth[np.abs(place).max(-1) < 1e-3] = 1e10
            self._save(made["depth"], finer, depth)
            self.depth_of = finer, view
        return made

    def _draw(self, layer, size, view, what, settings):
        wide, high = size
        key = (what, wide, high)
        screen = self.screens.pop(key, None)
        while screen is None and len(self.screens) >= self.MOST:
            self.screens.popitem(last=False)[1].free()
        screen = self.screens[key] = screen or self.gpu.types.GPUOffScreen(wide, high, format="RGBA32F")
        for name, value in settings.items():
            if getattr(self.scene.eevee, name) != value:
                setattr(self.scene.eevee, name, value)
        layer.update()
        self.space.shading.render_pass = what
        screen.draw_view3d(
            self.scene, layer, self.space, self.region, Matrix(view["from"]), Matrix(view["lens"]), do_color_management=False)
        with screen.bind():
            pixels = self.gpu.state.active_framebuffer_get().read_color(0, 0, wide, high, 4, 0, "FLOAT")
        pixels.dimensions = wide * high * 4
        return np.array(pixels, np.float32).reshape(high, wide, 4)

    def _save(self, path, size, pixels):
        """Width and height, then plain floats from the bottom row up."""
        with open(path, "wb") as f:
            f.write(np.array(size, np.uint32).tobytes())
            f.write(pixels.astype(np.float32, "C", copy=False).tobytes())


class _Changed:
    """Changes settings and puts them back."""

    def __enter__(self):
        self.before = []
        return self

    def __call__(self, owner, **settings):
        for name, value in settings.items():
            if hasattr(owner, name):
                self.before.append((owner, name, getattr(owner, name)))
                setattr(owner, name, value)

    def __exit__(self, *_):
        for owner, name, value in reversed(self.before):
            setattr(owner, name, value)


# --- Settings and panels.


class SwirrelSceneSettings(bpy.types.PropertyGroup):
    rest: bpy.props.EnumProperty(
        name="Everything Else", description="What draws everything that is not fluid", default="EEVEE",
        items=(("EEVEE", "EEVEE", "Fast"), ("CYCLES", "Cycles", "Slower and more lifelike")),
        update=lambda self, context: share_panels())


def _look_changed(look, context):
    # Blender does not notice changes to an add-on's own settings.
    look.id_data.update_tag()


class SwirrelLook(bpy.types.PropertyGroup):
    """How Swirrel draws a fluid. Starts as it was in Swirrel."""

    ready: bpy.props.BoolProperty(options={"HIDDEN"})
    color: bpy.props.FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0, max=1, default=(0.8, 0.8, 0.8), update=_look_changed)
    density: bpy.props.FloatProperty(name="Density", description="How thick the smoke looks", min=0, soft_max=50, default=12, update=_look_changed)
    anisotropy: bpy.props.FloatProperty(name="Anisotropy", description="Above 0, smoke glows brightest with the light behind it", min=-0.9, max=0.9, default=0.2, update=_look_changed)
    flame: bpy.props.FloatProperty(name="Flame Brightness", min=0, soft_max=20, default=3, update=_look_changed)
    kelvin: bpy.props.FloatProperty(name="Flame Temperature", description="Low is red, high is white and blue", min=500, soft_max=6000, max=12000, default=1500, update=_look_changed)
    contrast: bpy.props.FloatProperty(name="Contrast", description="Brighter cores, darker gaps and crisper edges", min=0, max=2, default=0, update=_look_changed)
    detail: bpy.props.FloatProperty(name="Fine Detail", description="Adds wisps finer than the simulation", min=0, max=1, default=0, update=_look_changed)
    clarity: bpy.props.FloatProperty(name="Clarity", description="How far you can see into the liquid", min=0.01, soft_max=10, default=1.5, subtype="DISTANCE", update=_look_changed)
    ior: bpy.props.FloatProperty(name="IOR", description="How strongly the liquid bends light. Water is 1.33", min=1, max=3, default=1.33, update=_look_changed)

    def fill(self, info):
        for name, value in info["look"].items():
            if name in LOOK:
                setattr(self, name, value)
        self.ready = True


@bpy.app.handlers.persistent
def _on_load(*_):
    """Gives fluids from older versions of the add-on their settings, and shows the right panels."""
    for volume in bpy.data.volumes:
        info = None if volume.swirrel.ready or not volume.is_editable else manifest_of(volume)
        if info:
            volume.swirrel.fill(info)
    LIVE.edits += 1
    share_panels()


def _panels(kind=bpy.types.Panel):
    for item in kind.__subclasses__():
        yield item
        yield from _panels(item)


def share_panels(on=True):
    """Shows the settings of whichever engine draws the rest, as if it had been chosen itself."""
    scene = getattr(bpy.context, "scene", None)
    chosen = REST[scene.swirrel.rest] if on and scene else EEVEE
    for panel in _panels():
        engines = getattr(panel, "COMPAT_ENGINES", None)
        if isinstance(engines, set) and not panel.__name__.startswith("SWIRREL"):
            if on and chosen in engines:
                engines.add("SWIRREL")
            else:
                engines.discard("SWIRREL")


class SWIRREL_PT_render(bpy.types.Panel):
    bl_label = "Swirrel"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    bl_options = {"HIDE_HEADER"}

    @classmethod
    def poll(cls, context):
        return context.engine == "SWIRREL"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.row().prop(context.scene.swirrel, "rest", expand=True)
        if context.scene.swirrel.rest == "CYCLES":
            layout.prop(context.scene.cycles, "device")


class SWIRREL_PT_look(bpy.types.Panel):
    bl_label = "Swirrel Look"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.engine == "SWIRREL" and context.object and _cache_of(context.object)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        volume = _cache_of(context.object).data
        look = volume.swirrel
        column = layout.column()
        column.prop(look, "color")
        if manifest_of(volume)["kind"] == "liquid":
            names = ("clarity", "ior")
        else:
            names = ("density", "anisotropy", "flame", "kelvin", "contrast", "detail")
        for name in names:
            column.prop(look, name)


CLASSES = (
    SWIRREL_OT_import, SWIRREL_OT_send, SWIRREL_OT_fetch, SWIRREL_OT_match, SWIRREL_PT_panel,
    SwirrelSceneSettings, SwirrelLook, SwirrelRenderEngine, SWIRREL_PT_render, SWIRREL_PT_look,
)
HANDLERS = (
    (bpy.app.handlers.load_post, _on_load), (bpy.app.handlers.render_init, _on_render_start),
    (bpy.app.handlers.render_complete, _on_render_end), (bpy.app.handlers.render_cancel, _on_render_end),
    (bpy.app.handlers.depsgraph_update_post, _on_edit), (bpy.app.handlers.undo_post, _on_undo), (bpy.app.handlers.redo_post, _on_undo),
)


def _menu(self, context):
    self.layout.operator(SWIRREL_OT_import.bl_idname, text="Swirrel (.json)")


def register():
    for item in CLASSES:
        bpy.utils.register_class(item)
    bpy.types.Scene.swirrel = bpy.props.PointerProperty(type=SwirrelSceneSettings)
    bpy.types.Volume.swirrel = bpy.props.PointerProperty(type=SwirrelLook)
    bpy.types.TOPBAR_MT_file_import.append(_menu)
    for when, what in HANDLERS:
        when.append(what)
    # While Blender starts, its data and the other engines' panels are not there yet.
    bpy.app.timers.register(_on_load, first_interval=0.1)


def unregister():
    if bpy.app.timers.is_registered(_on_load):
        bpy.app.timers.unregister(_on_load)
    SESSION.close()
    LIVE.close()
    share_panels(on=False)
    for when, what in HANDLERS:
        when.remove(what)
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    del bpy.types.Scene.swirrel, bpy.types.Volume.swirrel
    for item in reversed(CLASSES):
        bpy.utils.unregister_class(item)


def main(manifest):
    # Without the add-on, the engine is there for as long as this Blender is open.
    if "swirrel_blender" not in bpy.context.preferences.addons:
        register()
    context = bpy.context
    if _is_untouched_startup(context.scene):
        for item in list(context.scene.objects):
            bpy.data.objects.remove(item)
        match_scene(context, manifest)
    item = import_bake(context, manifest)
    context.scene.frame_set(context.scene.frame_start)
    return item


if __name__ == "__main__":
    if "--swirrel-helper" in sys.argv:
        Helper().run()
    elif "--" in sys.argv:
        main(sys.argv[sys.argv.index("--") + 1])
    else:
        register()
