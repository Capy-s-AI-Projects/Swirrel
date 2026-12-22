"""Connects Blender and Swirrel.

As an add-on it puts a Swirrel tab in the 3D view's sidebar (press N):
  * Send to Swirrel passes the selected objects over, animation included.
  * Bring in simulation adds Swirrel's latest export to the scene.
File > Import > Swirrel (.json) opens any other export.

Swirrel also runs it as a script to open an export in a fresh Blender:
  blender --python open_in_blender.py -- swirrel.json
"""

bl_info = {
    "name": "Swirrel",
    "author": "Swirrel",
    "version": (0, 2, 2),
    "blender": (4, 0, 0),
    "location": "3D View > Sidebar > Swirrel",
    "description": "Send animated objects to Swirrel, and bring its smoke, fire and liquid back",
    "category": "Import-Export",
}

import json
import math
import os
import struct
import subprocess
import sys

import bpy
import numpy as np
from mathutils import Vector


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


def export_objects(context, objects, path):
    """Writes the objects as one moving surface over the scene's frame range. Returns the frames written."""
    scene = context.scene
    frames = range(scene.frame_start, scene.frame_end + 1)
    now, half = scene.frame_current, scene.frame_subframe
    waiting = path + ".saving"
    first = before = None
    moves = False
    empty = True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    window = context.window_manager
    window.progress_begin(0, len(frames))
    try:
        with open(waiting, "wb") as f:
            f.write(b"SWIRMESH" + struct.pack("<IfI", 1, scene.render.fps / scene.render.fps_base, len(frames)))
            for i, frame in enumerate(frames):
                scene.frame_set(frame)
                points, triangles = _surface(context.evaluated_depsgraph_get(), objects)
                same = before is not None and np.array_equal(before, triangles)
                f.write(struct.pack("<II", len(points), 0xFFFFFFFF if same else len(triangles) // 3))
                if not same:
                    f.write(triangles.astype("<u4").tobytes())
                f.write(points.astype("<f4").tobytes())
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


def gas_material(name, look):
    material, tree = _new_material(name)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    volume = tree.nodes.new("ShaderNodeVolumePrincipled")
    volume.inputs["Color"].default_value = (*look["color"], 1)
    volume.inputs["Anisotropy"].default_value = look["anisotropy"]
    volume.inputs["Density Attribute"].default_value = ""
    volume.inputs["Temperature Attribute"].default_value = ""
    volume.inputs["Blackbody Intensity"].default_value = 0
    thickness = _value(tree, look["density"], "Smoke thickness")
    tree.links.new(_math(tree, "MULTIPLY", _attribute(tree, "density"), thickness), volume.inputs["Density"])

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
    glow = _math(tree, "MULTIPLY", _attribute(tree, "flame"), _value(tree, look["flame"], "Flame brightness"))
    tree.links.new(_math(tree, "MULTIPLY", glow, _math(tree, "POWER", heat, 2)), volume.inputs["Emission Strength"])
    tree.links.new(volume.outputs[0], out.inputs["Volume"])
    _arrange(tree)
    return material


def liquid_material(name, look):
    material, tree = _new_material(name)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    surface = tree.nodes.new("ShaderNodeBsdfPrincipled")
    surface.inputs["Roughness"].default_value = 0.02
    surface.inputs["IOR"].default_value = look["ior"]
    surface.inputs["Transmission Weight"].default_value = 1
    absorb = tree.nodes.new("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = (*look["color"], 1)
    absorb.inputs["Density"].default_value = 2 / max(look["clarity"], 0.01)
    tree.links.new(surface.outputs[0], out.inputs["Surface"])
    tree.links.new(absorb.outputs[0], out.inputs["Volume"])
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

    if info["kind"] == "gas":
        volume.materials.append(gas_material(info["name"], info["look"]))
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


def match_scene(context, manifest_path):
    """Timing, light and camera to match Swirrel's viewport. Used for a fresh file only."""
    with open(manifest_path, encoding="utf-8") as f:
        info = json.load(f)
    scene = context.scene
    fps = info["fps"]
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    scene.frame_end = scene.frame_start + info["frames"] - 1
    scene.render.engine = "CYCLES"
    # Blender's default view turns saturated flames pink.
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
    except TypeError:
        pass

    look = info["look"]
    sun = bpy.data.objects.new("Swirrel sun", bpy.data.lights.new("Swirrel sun", "SUN"))
    sun.data.energy = look["sun"]
    sun.data.angle = 0.03
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = Vector(look["sun_direction"]).to_track_quat("Z", "Y")
    scene.collection.objects.link(sun)

    view = info["camera"]
    camera = bpy.data.objects.new("Swirrel camera", bpy.data.cameras.new("Swirrel camera"))
    camera.data.sensor_fit = "VERTICAL"
    camera.data.angle_y = view["fov"]
    camera.location = view["eye"]
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = (Vector(view["eye"]) - Vector(view["target"])).to_track_quat("Z", "Y")
    scene.collection.objects.link(camera)
    scene.camera = camera

    world = bpy.data.worlds.new("Swirrel sky")
    if world.node_tree is None:
        world.use_nodes = True
    sky = world.node_tree.nodes.get("Background")
    level = look["ambient"] * 0.12
    sky.inputs[0].default_value = (*[max(c, level) for c in look["background"]], 1)
    sky.inputs[1].default_value = 1
    scene.world = world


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
    """Send the selected objects to Swirrel as one shape, animation included. Sending again updates it there"""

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
        path = os.path.join(INBOX, bpy.path.clean_name(lead.name) + ".swirmesh")
        try:
            frames = export_objects(context, objects, path)
        except (OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Sent {lead.name} to Swirrel" + (f", {frames} frames" if frames > 1 else ""))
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


class SWIRREL_PT_panel(bpy.types.Panel):
    bl_label = "Swirrel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Swirrel"

    def draw(self, context):
        column = self.layout.column()
        column.operator(SWIRREL_OT_send.bl_idname, icon="EXPORT")
        column.operator(SWIRREL_OT_fetch.bl_idname, icon="IMPORT")
        manifest = latest_export()
        name = os.path.basename(os.path.dirname(manifest)) if manifest else ""
        column.label(text=f"Latest: {name}" if manifest else "Export from Swirrel first")


CLASSES = (SWIRREL_OT_import, SWIRREL_OT_send, SWIRREL_OT_fetch, SWIRREL_PT_panel)


def _menu(self, context):
    self.layout.operator(SWIRREL_OT_import.bl_idname, text="Swirrel (.json)")


def register():
    for item in CLASSES:
        bpy.utils.register_class(item)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    for item in reversed(CLASSES):
        bpy.utils.unregister_class(item)


def main(manifest):
    context = bpy.context
    if _is_untouched_startup(context.scene):
        for item in list(context.scene.objects):
            bpy.data.objects.remove(item)
        match_scene(context, manifest)
    item = import_bake(context, manifest)
    context.scene.frame_set(context.scene.frame_start)
    return item


if __name__ == "__main__":
    if "--" in sys.argv:
        main(sys.argv[sys.argv.index("--") + 1])
    else:
        register()
