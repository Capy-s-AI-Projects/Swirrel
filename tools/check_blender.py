"""Opens a Swirrel bake in Blender (as the `bpy` module) with the script it ships with, checks what
arrived and renders one frame.   python check_blender.py <bake folder> <frame> <out.png>"""
import os
import runpy
import sys

import bpy

folder, frame, out = os.path.abspath(sys.argv[1]), int(sys.argv[2]), os.path.abspath(sys.argv[3])
sys.argv = ["blender", "--", os.path.join(folder, "swirrel.json")]
runpy.run_path(os.path.join(folder, "open_in_blender.py"), run_name="__main__")

scene = bpy.context.scene
print("objects", sorted((o.name, o.type) for o in scene.objects))
# The fluid must show at once, not only after the first change of frame.
graph = bpy.context.evaluated_depsgraph_get()
for item in scene.objects:
    if item.type == "VOLUME":
        grids = item.evaluated_get(graph).data.grids
        assert grids.load(), grids.error_message
scene.frame_set(frame)
graph = bpy.context.evaluated_depsgraph_get()
for item in scene.objects:
    if item.type == "VOLUME":
        volume = item.evaluated_get(graph).data
        assert volume.grids.load(), volume.grids.error_message
        print("frame file", os.path.basename(volume.grids.frame_filepath), [g.name for g in volume.grids])
        assert volume.velocity_grid == "velocity", "velocity not set up"
        assert volume.grids.frame_filepath.endswith(f"_{frame:04}.vdb"), "wrong frame"
    if item.type == "MESH" and item.name != "Swirrel ground":
        mesh = item.evaluated_get(graph).to_mesh()
        size = [max(v.co[a] for v in mesh.vertices) - min(v.co[a] for v in mesh.vertices) for a in range(3)]
        print("surface", len(mesh.vertices), "vertices, size", [round(s, 2) for s in size])
        assert len(mesh.vertices) > 1000, "no surface"

scene.cycles.device = "CPU"
scene.cycles.samples = 24
scene.cycles.use_denoising = False
scene.render.resolution_x = scene.render.resolution_y = 420
scene.render.filepath = out
bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, -0.01))
floor = bpy.data.materials.new("floor")
floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.03, 0.03, 0.03, 1)
bpy.context.object.data.materials.append(floor)
bpy.ops.render.render(write_still=True)
print("rendered", out)
