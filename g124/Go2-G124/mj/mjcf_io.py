"""Read a generated MJCF and its meshes through Python, including Unicode paths on Windows."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


def load_scene(path):
    path = Path(path)
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    mesh_folder = path.parent / compiler.attrib.pop("meshdir", ".")
    assets = {}
    for mesh in root.findall("./asset/mesh"):
        filename = mesh.get("file")
        if filename:
            assets[filename] = (mesh_folder / filename).read_bytes()
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
