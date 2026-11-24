"""Generate the URDF of the button-wall assembly (wall slab + spring-loaded prismatic cap).

The assembly is ONE fixed-base articulation. Its root frame ("button_base") sits at the centre of the
cap's rest front face; the wall-frame +x axis points INTO the wall (the press direction), so the face
normal points toward the robot at -x. The wall slab is a static collision box behind the cap; the cap
is a cylinder (axis = x) on prismatic joint ``button_slide`` (limits 0..travel). The spring is the
joint's position drive (target 0), configured by the Isaac actuator, not by the URDF.
Because the pose of the root is written per environment at run time, one URDF serves every
button position, height, lateral offset and depth.

Example:
    >>> from agentic_humanoids.sim.config import ButtonSceneConfig
    >>> xml = build_button_urdf(ButtonSceneConfig())
    >>> 'name="button_slide"' in xml and 'type="prismatic"' in xml
    True
"""

from __future__ import annotations

from pathlib import Path

from .config import ButtonSceneConfig

JOINT_NAME = "button_slide"
BASE_LINK = "button_base"
CAP_LINK = "button_cap"
ASSET_PRIM = "ButtonScene"     # spawned at /World/envs/env_<e>/ButtonScene; links are child prims (.../button_cap)


def _inertia(m: float, sx: float, sy: float, sz: float) -> str:
    ixx, iyy, izz = m / 12 * (sy**2 + sz**2), m / 12 * (sx**2 + sz**2), m / 12 * (sx**2 + sy**2)
    return f'<inertia ixx="{ixx:.6g}" ixy="0" ixz="0" iyy="{iyy:.6g}" iyz="0" izz="{izz:.6g}"/>'


def build_button_urdf(cfg: ButtonSceneConfig) -> str:
    """Return the URDF XML string for ``cfg``.

    Args:
        cfg: scene configuration.

    Returns:
        URDF text with links ``button_base`` (wall) and ``button_cap`` joined by ``button_slide``.

    Example:
        >>> xml = build_button_urdf(ButtonSceneConfig())
        >>> xml.count("<link name=")
        2
    """
    w, b = cfg.wall, cfg.button
    wall_cx = b.protrusion_m + w.thickness_m / 2.0  # wall front face is `protrusion` behind the cap face
    wall_cy = 0.0
    wall_cz = (w.above_m - w.below_m) / 2.0
    wall_sz = w.above_m + w.below_m
    cap_cx = b.cap_length_m / 2.0  # cap spans x in [0, cap_length] at joint = 0
    return f"""<?xml version="1.0"?>
<robot name="button_scene">
  <link name="{BASE_LINK}">
    <inertial><origin xyz="{wall_cx:.6g} 0 {wall_cz:.6g}"/><mass value="{b.wall_mass_kg}"/>
      {_inertia(b.wall_mass_kg, w.thickness_m, w.width_m, wall_sz)}</inertial>
    <visual><origin xyz="{wall_cx:.6g} {wall_cy} {wall_cz:.6g}"/>
      <geometry><box size="{w.thickness_m} {w.width_m} {wall_sz}"/></geometry>
      <material name="wall"><color rgba="0.75 0.75 0.78 1"/></material></visual>
    <collision><origin xyz="{wall_cx:.6g} {wall_cy} {wall_cz:.6g}"/>
      <geometry><box size="{w.thickness_m} {w.width_m} {wall_sz}"/></geometry></collision>
  </link>
  <link name="{CAP_LINK}">
    <inertial><origin xyz="{cap_cx:.6g} 0 0"/><mass value="{b.cap_mass_kg}"/>
      {_inertia(b.cap_mass_kg, b.radius_m * 2, b.radius_m * 2, b.cap_length_m)}</inertial>
    <visual><origin xyz="{cap_cx:.6g} 0 0" rpy="0 1.5707963 0"/>
      <geometry><cylinder radius="{b.radius_m}" length="{b.cap_length_m}"/></geometry>
      <material name="cap"><color rgba="0.9 0.2 0.1 1"/></material></visual>
    <collision><origin xyz="{cap_cx:.6g} 0 0" rpy="0 1.5707963 0"/>
      <geometry><cylinder radius="{b.radius_m}" length="{b.cap_length_m}"/></geometry></collision>
  </link>
  <joint name="{JOINT_NAME}" type="prismatic">
    <parent link="{BASE_LINK}"/><child link="{CAP_LINK}"/>
    <origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="{b.travel_m}" effort="1000" velocity="1"/>
    <dynamics damping="{b.damping_ns_per_m}"/>
  </joint>
</robot>
"""


def write_button_urdf(cfg: ButtonSceneConfig, out_dir: str | Path) -> Path:
    """Write the URDF to ``out_dir/button_scene.urdf`` and return the path.

    Example:
        >>> import tempfile
        >>> p = write_button_urdf(ButtonSceneConfig(), tempfile.mkdtemp())
        >>> p.name
        'button_scene.urdf'
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "button_scene.urdf"
    path.write_text(build_button_urdf(cfg))
    return path
