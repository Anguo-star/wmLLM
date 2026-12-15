"""Use the pinned Stationary AI contact shapes without loading render meshes or replacing the controller."""

import hashlib
import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

SHA256 = "9d19c15e532cfb9d94ff6c42c9218a59c699fe0ae6f9d1f77f230a9e3fa45792"


@lru_cache(maxsize=1)
def _source(path: Path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"Unexpected Trossen Stationary AI MJCF: {path}")
    return ET.fromstring(content)


def _copy_shape(geom, shape):
    geom.attrib.pop("fromto", None)
    geom.attrib.update({k: shape.attrib[k] for k in ("type", "pos", "quat", "size")})


def apply_gripper_geometry(mj, urdf):
    default = urdf.parent.parent / "fineart_trossen_mujoco_20261207/stationary_ai/stationary_ai.xml"
    source = _source(Path(os.getenv("WM_TROSSEN_MJCF", default)))
    equality = ET.SubElement(mj, "equality")
    for arm in ("left", "right"):
        # The old link-4 capsule runs through the wrist cylinder, even at rest.
        for i in (4, 5):
            part = source.find(f".//body[@name='follower_{arm}_link_{i}']")
            _copy_shape(mj.find(f".//geom[@name='{arm}_geom_{i}']"), part.find("geom[@class='collision']"))
        link = mj.find(f".//body[@name='{arm}_link_6']")
        wrist = source.find(f".//body[@name='follower_{arm}_link_6']")
        # Replace the wrist, bridge and camera proxies. Keep engine names and materials.
        shapes = wrist.findall("geom[@class='collision']")
        for shape, name in zip(shapes, ("geom_6", "gripper_bar", "wrist_cam_box"), strict=True):
            _copy_shape(link.find(f"geom[@name='{arm}_{name}']"), shape)
        for jaw in ("left", "right"):
            body = link.find(f"body[@name='{arm}_carriage_{jaw}']")
            carriage = wrist.find(f"body[@name='follower_{arm}_carriage_{jaw}']")
            body.set("pos", carriage.attrib["pos"])
            tip = body.find("geom")
            for shape in carriage.findall("geom[@class='collision']"):
                name = shape.attrib["name"]
                geom = tip if name.endswith("_tip") else ET.SubElement(body, "geom", {**tip.attrib, "name": name})
                _copy_shape(geom, shape)
        ET.SubElement(equality, "joint", joint1=f"{arm}_right_carriage_joint", joint2=f"{arm}_left_carriage_joint")
