"""Brings a Swirrel export into Blender, ready to render.

Three ways to use it:
  * Swirrel's "Open in Blender" button runs it for you.
  * blender --python open_in_blender.py -- swirrel.json
  * Install it as an add-on, then use File > Import > Swirrel (.json).
"""

bl_info = {
    "name": "Swirrel Importer",
    "author": "Swirrel",
    "version": (0, 1, 0),
    "blender": (4, 0, 0),
    "location": "File > Import > Swirrel (.json)",
    "description": "Import smoke, fire and liquid baked by Swirrel",
    "category": "Import-Export",
}

import json
import math
import os
import sys

import bpy
from mathutils import Vector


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
    volume.is_sequence = info["frames"] > 1
    volume.frame_start = start
    volume.frame_duration = info["frames"]
    volume.frame_offset = 0
    volume.sequence_mode = "CLIP"
    # Grid names are only known once the first file is read.
    if info["velocity"] and volume.grids.load():
        volume.velocity_grid = "velocity"
        volume.velocity_unit = "SECOND"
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


def _menu(self, context):
    self.layout.operator(SWIRREL_OT_import.bl_idname, text="Swirrel (.json)")


def register():
    bpy.utils.register_class(SWIRREL_OT_import)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    bpy.utils.unregister_class(SWIRREL_OT_import)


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
