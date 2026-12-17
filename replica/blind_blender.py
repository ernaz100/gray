"""Blender side of blind_render.py: a generated body in a Replica scan, seen from above and behind where it started.

    blender -b -P blind_blender.py -- <work folder>

The work folder holds scene.json (the scan's mesh.ply, where to cut it open, camera, size), verts.npy (frames x vertices x 3,
the scan's frame), faces.npy and inside.npy (per frame: is the body in something). Writes frames/0000.png ...
scene.json may list "boxes": things put into the room (scan.Box), each with centre (x, y), size (along, across, height),
yaw, floor, colour and "since", the frame from which it stands there.
"""
import json
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

work = Path(sys.argv[sys.argv.index("--") + 1])
spec = json.loads((work / "scene.json").read_text())
verts, faces, inside = np.load(work / "verts.npy"), np.load(work / "faces.npy"), np.load(work / "inside.npy")

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.image_settings.file_format = "PNG"
scene.render.resolution_x, scene.render.resolution_y = spec["size"]
scene.eevee.taa_render_samples = 16
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("light")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0

bpy.ops.wm.ply_import(filepath=spec["mesh"])
room = bpy.context.object
bm = bmesh.new()
bm.from_mesh(room.data)
lo, hi = Vector(spec["keep_lo"]), Vector(spec["keep_hi"])
gone = [v for v in bm.verts if v.co.z > spec["cut"] or v.co.x < lo.x or v.co.x > hi.x or v.co.y < lo.y or v.co.y > hi.y]
bmesh.ops.delete(bm, geom=gone, context="VERTS")
bm.to_mesh(room.data)
bm.free()
colour = room.data.color_attributes[0].name if room.data.color_attributes else None
shown = bpy.data.materials.new("scan")
shown.use_nodes = True
nodes, links = shown.node_tree.nodes, shown.node_tree.links
bsdf = nodes["Principled BSDF"]
bsdf.inputs["Roughness"].default_value = 1.0
if colour:
    attribute = nodes.new("ShaderNodeVertexColor")
    attribute.layer_name = colour
    gamma = nodes.new("ShaderNodeGamma")
    gamma.inputs["Gamma"].default_value = spec.get("gamma", 1.0)
    links.new(attribute.outputs["Color"], gamma.inputs["Color"])
    links.new(gamma.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(gamma.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.55
room.data.materials.clear()
room.data.materials.append(shown)

bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.data.energy = 2.0
sun.rotation_euler = Vector((-0.3, -0.2, -1.0)).to_track_quat("-Z", "Y").to_euler()

mesh = bpy.data.meshes.new("body")
mesh.from_pydata(verts[0].tolist(), [], faces.tolist())
for poly in mesh.polygons:
    poly.use_smooth = True
skin = bpy.data.materials.new("body")
skin.use_nodes = True
paint = skin.node_tree.nodes["Principled BSDF"]
paint.inputs["Roughness"].default_value = 0.5
mesh.materials.append(skin)
scene.collection.objects.link(bpy.data.objects.new("body", mesh))

things = []
for k, box in enumerate(spec.get("boxes", [])):
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    thing = bpy.context.object
    thing.scale = Vector(box["size"])
    thing.rotation_euler = (0.0, 0.0, box["yaw"])
    thing.location = Vector((box["centre"][0], box["centre"][1], box["floor"] + box["size"][2] / 2))
    look = bpy.data.materials.new(f"box{k}")
    look.use_nodes = True
    look.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*box["colour"], 1.0)
    look.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    thing.data.materials.append(look)
    things.append((thing, int(box["since"])))

camera_data = bpy.data.cameras.new("camera")
camera = bpy.data.objects.new("camera", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
camera_data.lens = spec.get("lens", 28)
camera.location = Vector(spec["eye"])
camera.rotation_euler = (Vector(spec["centre"]) - camera.location).to_track_quat("-Z", "Y").to_euler()

(work / "frames").mkdir(exist_ok=True)
for f in range(len(verts)):
    mesh.vertices.foreach_set("co", verts[f].reshape(-1))
    mesh.update()
    for thing, since in things:
        thing.hide_render = f < since
    paint.inputs["Base Color"].default_value = (*(spec["colour_in"] if inside[f] else spec["colour"]), 1.0)
    scene.render.filepath = str(work / "frames" / f"{f:04d}.png")
    bpy.ops.render.render(write_still=True)
print("rendered", len(verts), "frames")
