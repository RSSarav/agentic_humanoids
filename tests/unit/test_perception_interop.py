"""CPU tests of the teammate-API interop layer (humanoid_skill_execution@c14f5de).

Tests that compare with the teammate's original code load it read-only through ``interop.hse_reference`` and are
skipped when ``submodules/humanoid_skill_execution`` is absent. Measured numbers on the RTX captures:
`docs/modules/perception.md`.
"""

from __future__ import annotations

import dataclasses
import os
import warnings

import numpy as np
import pytest

from agentic_humanoids.common.errors import perception_failed
from agentic_humanoids.frames import Pose
from agentic_humanoids.perception.config import CameraConfig, load_perception_config
from agentic_humanoids.perception.interop import hse_schema as S
from agentic_humanoids.perception.interop.backend import GrounderBackend, load_grounder, make_grounder_backend
from agentic_humanoids.perception.interop.config import RansacCfg, load_interop_config
from agentic_humanoids.perception.interop.convert import (
    candidate_to_detection2d,
    detection2d_to_mask,
    error_to_status,
    from_rgbd_frame,
    intrinsics_from_K,
    result_to_scene_object,
    scene_graph_to_result,
    table_plane_to_estimate,
    to_rgbd_frame,
)
from agentic_humanoids.perception.interop.extrinsics import compare_chains, hse_head_cam_in_pelvis, hse_mount_override
from agentic_humanoids.perception.interop.grounders import HsvGrounder, OpenVocabGrounder, label_components, rgb_to_hsv
from agentic_humanoids.perception.interop.hse_reference import default_path, load_reference, submodule_commit
from agentic_humanoids.perception.interop.lifter import MaskPlaneLifter
from agentic_humanoids.perception.interop.locator import ComposedTargetLocator, PipelineTargetLocator, SimFrameSource
from agentic_humanoids.perception.interop.planes import TablePlaneEstimator, ransac_surface_mask
from agentic_humanoids.perception.localize_tabletop import (
    fit_table_plane,
    localize_tabletop,
    mask_points_w,
    synthetic_tabletop_frame,
    tabletop_errors,
)
from agentic_humanoids.perception.plane_ransac import ransac_plane
from agentic_humanoids.perception.types import PerceptionFrame

SMALL = ["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5", "camera.cx=160",
         "camera.cy=120", "tabletop.reachability=false"]
HAS_HSE = os.path.isfile(os.path.join(default_path(), "perception", "api", "schema.py"))
needs_hse = pytest.mark.skipif(not HAS_HSE, reason="submodules/humanoid_skill_execution not checked out")


@pytest.fixture(scope="module")
def ref():
    if not HAS_HSE:
        pytest.skip("submodules/humanoid_skill_execution not checked out")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_reference()


@pytest.fixture(scope="module")
def cfg():
    return load_perception_config(SMALL)


@pytest.fixture(scope="module")
def icfg():
    return load_interop_config()


@pytest.fixture(scope="module")
def tab(cfg):
    return synthetic_tabletop_frame(3, cfg)


def with_floor(f: PerceptionFrame) -> PerceptionFrame:
    """Copy of a synthetic tabletop frame with the empty pixels filled by the ground plane z = 0 (label 'ground')."""
    o = f.obs
    h, w = o.depth.shape
    K = o.K
    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d_cam = np.stack([(cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones_like(cols)], axis=-1)
    d_w = d_cam @ o.T_world_cam.matrix()[:3, :3].T
    t = -o.T_world_cam.pos[2] / np.where(d_w[..., 2] < -1e-6, d_w[..., 2], np.nan)
    fill = (o.depth <= 0) & np.isfinite(t) & (t > 0) & (t < 20.0)
    depth = o.depth.copy()
    depth[fill] = t[fill]
    ids = o.instance_ids.copy()
    gid = max(f.labels) + 1
    ids[fill] = gid
    obs = o.model_copy(update={"depth": depth.astype(np.float32), "instance_ids": ids})
    return dataclasses.replace(f, obs=obs, labels={**f.labels, gid: "ground"})


# ----------------------------------------------------------------------------- (f) schema parity with their code
@needs_hse
def test_vendored_schema_matches_their_fields_and_enum(ref):
    for name in ("CameraIntrinsics", "RGBDFrame", "Detection2D", "LiftedPoint", "PlaneEstimate", "SkillSpec",
                 "TargetResult"):
        theirs = [(f.name, str(f.type), f.default if f.default is not dataclasses.MISSING else None)
                  for f in dataclasses.fields(getattr(ref.api, name))]
        ours = [(f.name, str(f.type), f.default if f.default is not dataclasses.MISSING else None)
                for f in dataclasses.fields(getattr(S, name))]
        assert str(theirs) == str(ours), name
    assert [s.value for s in ref.api.TargetStatus] == [s.value for s in S.TargetStatus]
    for proto in ("FrameSource", "Grounder", "Lifter", "PlaneEstimator", "TargetLocator"):
        theirs = {k for k in vars(getattr(ref.api, proto)) if not k.startswith("_")}
        ours = {k for k in vars(getattr(S, proto)) if not k.startswith("_")}
        assert theirs == ours, proto


@needs_hse
def test_reference_loader_guards_and_commit(ref):
    assert ref.commit.startswith("c14f5de")
    assert submodule_commit(default_path()) == ref.commit
    for m in (ref.api, ref.plane_fitting, ref.g1_camera):
        assert os.path.realpath(m.__file__).startswith(os.path.realpath(default_path()))
    with pytest.warns(UserWarning, match="interop was written against"):
        load_reference(expect_commit="deadbee")


# ----------------------------------------------------------------------------- (a) + (b) frames
def test_points_base_equals_mask_points_w_vendored():
    f = PerceptionFrame.synthetic_example()
    m = f.obs.instance_ids == 1
    ours = mask_points_w(m, f.obs.depth, f.obs.K, f.obs.T_world_cam)
    np.testing.assert_allclose(to_rgbd_frame(f, "world").points_base(m), ours, atol=1e-9)


@needs_hse
def test_points_base_equals_mask_points_w_their_class(ref):
    f = PerceptionFrame.synthetic_example()
    m = f.obs.instance_ids == 1
    theirs = S.to_api(to_rgbd_frame(f, "world"), ref.api)
    assert type(theirs) is ref.api.RGBDFrame
    np.testing.assert_allclose(theirs.points_base(m), mask_points_w(m, f.obs.depth, f.obs.K, f.obs.T_world_cam),
                               atol=1e-9)
    # without the half-pixel shift the cloud moves by half a pixel in u and v (0.5 z / fx each)
    k = theirs.intrinsics
    unshifted = ref.api.RGBDFrame(theirs.rgb, theirs.depth_m, ref.api.CameraIntrinsics(k.fx, k.fy, k.cx + 0.5,
                                                                                       k.cy + 0.5, k.width, k.height),
                                  theirs.T_base_cam, theirs.stamp)
    bias = np.linalg.norm((unshifted.points_base(m) - theirs.points_base(m)).mean(axis=0))
    assert abs(bias - np.sqrt(2) * 0.5 * 0.99 / k.fx) < 1e-9


def test_depth_zero_becomes_nan_and_frame_validates(tab):
    assert (tab.obs.depth == 0).any()
    f = to_rgbd_frame(tab, "pelvis")
    assert not (f.depth_m == 0).any() and np.isnan(f.depth_m[tab.obs.depth == 0]).all()
    assert f.depth_m.dtype == np.float32 and f.rgb.dtype == np.uint8
    T_pc = (tab.robot.pelvis_w.inverse() @ tab.obs.T_world_cam).matrix()
    np.testing.assert_allclose(f.T_base_cam, T_pc, atol=1e-12)
    np.testing.assert_allclose(to_rgbd_frame(tab, "robot_base").T_base_cam, tab.obs.T_robot_base_cam.matrix(),
                               atol=1e-9)
    with pytest.raises(ValueError, match="zeros"):
        S.RGBDFrame(f.rgb, np.zeros_like(f.depth_m), f.intrinsics, f.T_base_cam, 0.0)
    no_rgb = dataclasses.replace(tab, obs=tab.obs.model_copy(update={"rgb": None}))
    with pytest.raises(ValueError, match="no RGB"):
        to_rgbd_frame(no_rgb)
    with pytest.raises(ValueError, match="base must be"):
        to_rgbd_frame(tab, "head")


@needs_hse
def test_their_rgbdframe_accepts_our_frames(ref, tab):
    theirs = S.to_api(to_rgbd_frame(tab, "pelvis"), ref.api)
    assert type(theirs.intrinsics) is ref.api.CameraIntrinsics and theirs.intrinsics.cx == 159.5


def test_from_rgbd_frame_round_trip(tab):
    back = from_rgbd_frame(to_rgbd_frame(tab, "pelvis"), base_pose_world=tab.robot.pelvis_w)
    np.testing.assert_allclose(back.obs.K, tab.obs.K)
    np.testing.assert_allclose(back.obs.depth, tab.obs.depth)
    assert back.obs.T_world_cam.almost_equal(tab.obs.T_world_cam, 1e-9)
    m = tab.obs.instance_ids == tab.label_index("mug_red")
    np.testing.assert_allclose(mask_points_w(m, back.obs.depth, back.obs.K, back.obs.T_world_cam),
                               mask_points_w(m, tab.obs.depth, tab.obs.K, tab.obs.T_world_cam), atol=1e-9)


def test_intrinsics_and_detection_conversions():
    from agentic_humanoids.perception.backends.sensing import Candidate

    k = intrinsics_from_K([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1]], 640, 480)
    assert (k.cx, k.cy) == (319.5, 239.5)
    m = np.zeros((20, 30), bool)
    m[4:8, 10:16] = True
    d = candidate_to_detection2d(Candidate("box_1", "box", "blue", m, 1.7, [10.0, 4.0, 16.0, 8.0], "hsv"))
    assert d.uv == (12.5, 5.5) and d.score == 1.0 and d.box.tolist() == [9.5, 3.5, 15.5, 7.5]
    mm, kind = detection2d_to_mask(d, m.shape)
    assert kind == "mask" and (mm == m).all()
    bm, kind = detection2d_to_mask(S.Detection2D(d.uv, 0.5, box=d.box), m.shape, inner_crop=1.0)
    assert kind == "box_inner" and (bm == m).all()
    dm, kind = detection2d_to_mask(S.Detection2D((12.0, 5.0), 0.5), m.shape, fallback="disc", disc_radius_px=2)
    assert kind == "disc" and dm[5, 12] and int(dm.sum()) == 13


def test_error_status_and_plane_conversions():
    assert error_to_status(perception_failed("table: 3 points < 30")).value == "no_depth"
    assert error_to_status(perception_failed("b: no plane inliers")).value == "no_depth"
    assert error_to_status(perception_failed("no ball detected")).value == "not_found"
    assert error_to_status(None).value == "not_found"
    from agentic_humanoids.perception.localize_tabletop import TablePlane

    n = np.array([0.0, 0.1, -1.0])
    p = table_plane_to_estimate(TablePlane(np.array([0.8, 0.0, 0.86]), n / np.linalg.norm(n), 50, 0.001), 100)
    assert p.normal[2] > 0 and p.inlier_ratio == 0.5 and abs(p.height_at(0.8, 0.0) - 0.86) < 1e-12


def test_scene_graph_and_scene_object_conversions(icfg):
    from agentic_humanoids.perception.backends import make_backend

    f = PerceptionFrame.synthetic_example()
    g = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle").observe(f)
    rb = f.robot.robot_base_w()
    r = scene_graph_to_result(g, "button_1", icfg.skill_spec("button_press"),
                              T_base_robot_base=f.robot.pelvis_w.inverse() @ rb)
    assert r.status is S.TargetStatus.OUT_OF_DISTRIBUTION
    np.testing.assert_allclose(r.raw_base, [1.07, 0.0, 0.24], atol=1e-3)
    o = result_to_scene_object(r, rb.inverse() @ f.robot.pelvis_w, class_name="button")
    np.testing.assert_allclose(o.centroid, g.objects[0].centroid, atol=1e-3)
    with pytest.raises(ValueError):
        result_to_scene_object(S.TargetResult(S.TargetStatus.NOT_FOUND, "s", "q"), Pose())


# ----------------------------------------------------------------------------- (c) extrinsics
def test_their_chain_vs_ours_documented_difference():
    d = compare_chains((0.0, 0.0, 0.0), CameraConfig())
    assert 29.0 < d["pos_mm"] < 31.0 and abs(d["rot_deg"] - 42.6) < 0.1
    ovr = CameraConfig(**hse_mount_override())
    for q in ((0.0, 0.0, 0.0), (np.radians(30), 0.0, 0.0)):
        assert compare_chains(q, ovr) == {"pos_mm": 0.0, "rot_deg": 0.0}
    for q, lim in (((0.0, 0.2, 0.0), 2.0), ((0.0, 0.0, 0.3), 3.1), ((0.3, 0.15, 0.2), 3.1)):
        d = compare_chains(q, ovr)
        assert 0.5 < d["pos_mm"] <= lim and d["rot_deg"] == 0.0
    assert CameraConfig().mount_pos == [0.08, 0.0, 0.42] and CameraConfig().pitch_deg == 5.0   # our mount unchanged


@needs_hse
def test_vendored_chain_equals_their_T_base_cam(ref):
    for q in ((0.0, 0.0, 0.0), (0.4, -0.2, 0.3), (-0.5, 0.1, -0.2)):
        np.testing.assert_allclose(hse_head_cam_in_pelvis(q), ref.g1_camera.T_base_cam(q), atol=1e-12)


# ----------------------------------------------------------------------------- (d) protocols, lazy models
def _components():
    return [SimFrameSource(PerceptionFrame.synthetic_example), HsvGrounder(), OpenVocabGrounder(), MaskPlaneLifter(),
            TablePlaneEstimator(), PipelineTargetLocator("gt", PerceptionFrame.synthetic_example),
            ComposedTargetLocator(None, HsvGrounder(), MaskPlaneLifter())]


def _check_protocols(api):
    src, hsv, ov, lift, plane, loc, comp = _components()
    assert isinstance(src, api.FrameSource)
    assert isinstance(hsv, api.Grounder) and isinstance(ov, api.Grounder)
    assert isinstance(lift, api.Lifter)
    assert isinstance(plane, api.PlaneEstimator)
    assert isinstance(loc, api.TargetLocator) and isinstance(comp, api.TargetLocator)
    assert ov._det is None and ov._seg is None   # nothing loaded at construction


def test_components_satisfy_vendored_protocols():
    _check_protocols(S)


@needs_hse
def test_components_satisfy_their_protocols(ref):
    _check_protocols(ref.api)


def test_interop_import_registers_nothing():
    from agentic_humanoids.perception.backends import available_backends

    import agentic_humanoids.perception.interop  # noqa: F401
    assert available_backends() == ["gt", "hybrid", "learned", "oracle"]
    import agentic_humanoids.perception as P
    assert "interop" not in P.__all__ and "PipelineTargetLocator" not in P.__all__


# ----------------------------------------------------------------------------- (e) locator statuses
class _Fixed:
    """Grounder returning one fixed detection (mask of an instance id), with a chosen score."""

    def __init__(self, frame: PerceptionFrame, idx: int, score: float):
        self.m, self.score, self.name = frame.obs.instance_ids == idx, score, "fixed"

    def ground(self, rgb, query):
        return [S.Detection2D((0.0, 0.0), self.score, "x", mask=self.m)] if query else []


def test_locator_statuses(icfg):
    pc = load_perception_config(["localize.min_pixels=10"])
    f = PerceptionFrame.synthetic_example()
    any_, press = icfg.skill_spec("any"), icfg.skill_spec("button_press")
    loc = PipelineTargetLocator("oracle", lambda: f, pc)
    ok = loc.locate("button", any_)
    assert ok.status is S.TargetStatus.OK and ok.ok and ok.debug["base_frame"] == "pelvis"
    np.testing.assert_allclose(ok.to_target_loc()[:3], [1.07, 0.0, 0.24], atol=1e-3)
    assert ok.detection.mask.sum() == 36
    ood = loc.locate("button", press)
    assert ood.status is S.TargetStatus.OUT_OF_DISTRIBUTION and ood.target_base is not None
    with pytest.raises(ValueError):
        ood.to_target_loc()
    assert len(ood.to_target_loc(allow_out_of_distribution=True)) == 7
    assert loc.locate("mug", any_).status is S.TargetStatus.NOT_FOUND
    nd = PipelineTargetLocator("oracle", lambda: f, load_perception_config(["localize.min_pixels=100"]))
    assert nd.locate("button", any_).status is S.TargetStatus.NO_DEPTH
    low = PipelineTargetLocator(GrounderBackend(pc, _Fixed(f, 1, 0.05)), lambda: f, pc)
    assert low.locate("button", any_).status is S.TargetStatus.LOW_CONFIDENCE
    # a skill's fixed_z / grasp offset adapt target_base, never raw_base
    sk = S.SkillSpec("lift", [[-9, 9]] * 3, fixed_z=0.2, grasp_offset=[0.0, 0.05, 0.0])
    r = loc.locate("button", sk)
    np.testing.assert_allclose(r.target_base, [r.raw_base[0], r.raw_base[1] + 0.05, 0.2])
    # bases
    rb = PipelineTargetLocator("oracle", lambda: f, pc, base="robot_base").locate("button", any_)
    np.testing.assert_allclose(rb.raw_base, [1.07, 0.0, 1.0], atol=1e-3)


@needs_hse
def test_locator_result_converts_to_their_classes(ref, icfg):
    f = PerceptionFrame.synthetic_example()
    r = PipelineTargetLocator("oracle", lambda: f, load_perception_config(["localize.min_pixels=10"])).locate(
        "button", icfg.skill_spec("any"))
    t = S.to_api(r, ref.api)
    assert type(t) is ref.api.TargetResult and t.status is ref.api.TargetStatus.OK
    assert type(t.detection) is ref.api.Detection2D and t.to_target_loc() == r.to_target_loc()
    back = S.to_api(t, S)
    assert back.status is S.TargetStatus.OK


def test_locator_tabletop_targets_and_grounder_backend(cfg, tab, icfg):
    any_ = icfg.skill_spec("any")
    for target, attr in (("centroid", "center_w"), ("side_grasp", "grasp_point_w"), ("top_grasp", "top_grasp_point_w")):
        loc = PipelineTargetLocator("oracle", lambda: tab, cfg, base="world", target=target)
        r = loc.locate("box", any_)
        res = localize_tabletop(tab, cfg, "oracle")
        assert r.status is S.TargetStatus.OK and r.debug["mode"] == "tabletop"
        np.testing.assert_allclose(r.raw_base, getattr(res.targets["box_blue"], attr), atol=1e-9)
    g = PipelineTargetLocator(make_grounder_backend(cfg), lambda: tab, cfg, base="world").locate("green ball", any_)
    assert g.status is S.TargetStatus.OK and g.detection is not None and g.detection.label == "green"
    assert g.debug["sources"]["mask"] == "hsv:mask"


def test_composed_locator_and_lifter(icfg):
    f = PerceptionFrame.synthetic_example()
    src = SimFrameSource(lambda: f, base="pelvis")
    r = ComposedTargetLocator(src, HsvGrounder(), MaskPlaneLifter(min_pixels=10)).locate("a red button",
                                                                                         icfg.skill_spec("any"))
    assert r.status is S.TargetStatus.OK
    np.testing.assert_allclose(r.raw_base, [1.07, 0.0, 0.24], atol=1e-3)
    r2 = ComposedTargetLocator(src, HsvGrounder(), MaskPlaneLifter(min_pixels=100)).locate("a red button",
                                                                                          icfg.skill_spec("any"))
    assert r2.status is S.TargetStatus.NO_DEPTH


# ----------------------------------------------------------------------------- (b) RANSAC planes
def _noisy_plane(rng, n, z, sigma=0.003, nan_frac=0.05):
    """Their demo_plane_fitting.py noise model: 3 mm Gaussian noise + 5 % NaN dropout."""
    P = np.c_[rng.uniform(-0.5, 0.5, (n, 2)), np.full(n, z)]
    P[:, 2] += rng.normal(0.0, sigma, n)
    P[rng.random(n) < nan_frac] = np.nan
    return P


def test_ransac_noise_model_tilt_gate_band_and_seed():
    rng = np.random.default_rng(7)
    table = _noisy_plane(rng, 3000, 0.86)
    floor = _noisy_plane(rng, 8000, 0.0) * [3, 3, 1]
    wall = np.c_[np.full(9000, 1.2), rng.uniform(-1, 1, 9000), rng.uniform(0, 2, 9000)]
    P = np.r_[table, floor, wall]
    r = ransac_plane(P, band=(0.3, 1.5))
    assert abs(r.height_at(0.0, 0.0) - 0.86) < 5e-4 and r.normal[2] > 0.9999
    assert not r.inliers[np.isnan(P).any(axis=1)].any() and r.inliers.shape == (len(P),)
    assert abs(ransac_plane(P).height_at(0.0, 0.0)) < 5e-4                       # no band: the floor wins
    w = ransac_plane(P, axis_mode="perpendicular", viewpoint=[0, 0, 1])
    np.testing.assert_allclose(w.normal, [-1.0, 0.0, 0.0], atol=1e-4)
    r2 = ransac_plane(P, band=(0.3, 1.5))
    assert r2.offset == r.offset and (r2.inliers == r.inliers).all()            # seeded
    with pytest.raises(ValueError):
        ransac_plane(wall, max_tilt_deg=5.0)                                     # no hypothesis passes the gate
    with pytest.raises(ValueError):
        ransac_plane(P, band=(3.0, 4.0))


def test_table_estimator_finds_table_not_floor(tab):
    f = with_floor(tab)
    ti, gi = f.label_index("table"), f.label_index("ground")
    assert (f.obs.instance_ids == gi).sum() > (f.obs.instance_ids == ti).sum()   # floor has more pixels
    for base, z_table in (("robot_base", 0.86), ("pelvis", 0.86 - 0.76), ("world", 0.86)):
        e = TablePlaneEstimator(base=base)
        p = e.estimate(to_rgbd_frame(f, base))
        assert e.last_method == "ransac" and abs(p.height_at(0.0, 0.0) - z_table) < 2e-3
    rb = to_rgbd_frame(f, "robot_base")
    m = f.obs.instance_ids == ti
    e = TablePlaneEstimator(base="robot_base")
    p = e.estimate(rb, m)
    t = fit_table_plane(rb.points_base(m), load_perception_config().tabletop)
    assert e.last_method == "table" and abs(p.offset + t.normal_w @ t.centroid_w) < 1e-12
    mask, plane = ransac_surface_mask(f.obs.depth, f.obs.K, f.obs.T_world_cam, RansacCfg())
    assert (f.obs.instance_ids[mask] == ti).mean() > 0.99


@needs_hse
def test_their_estimator_locks_onto_the_floor_without_mask(ref, tab):
    f = with_floor(tab)
    theirs = ref.plane_fitting.RansacPlaneEstimator().estimate(S.to_api(to_rgbd_frame(f, "world"), ref.api))
    assert abs(theirs.height_at(0.0, 0.0)) < 0.01                              # the floor, not the table
    ours = TablePlaneEstimator(base="world").estimate(to_rgbd_frame(f, "world"))
    assert abs(ours.height_at(0.0, 0.0) - 0.86) < 2e-3


# ----------------------------------------------------------------------------- (c) HSV grounder
def test_label_components_matches_scipy():
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(3)
    for p in (0.2, 0.45, 0.6):
        m = rng.random((60, 80)) < p
        lab, n = label_components(m)
        ref_lab, ref_n = ndimage.label(m)
        assert n == ref_n
        # same partition (label ids may differ)
        pairs = {(a, b) for a, b in zip(lab[m].tolist(), ref_lab[m].tolist())}
        assert len(pairs) == n
    assert label_components(np.zeros((3, 3), bool))[1] == 0


def test_rgb_to_hsv_matches_colorsys():
    import colorsys

    rng = np.random.default_rng(0)
    px = rng.integers(0, 256, (200, 3)).astype(np.uint8)
    h, s, v = rgb_to_hsv(px)
    for i in range(len(px)):
        hh, ss, vv = colorsys.rgb_to_hsv(*(px[i] / 255.0))
        assert abs(ss - s[i]) < 1e-9 and abs(vv - v[i]) < 1e-9
        assert min(abs(hh * 360 - h[i]), 360 - abs(hh * 360 - h[i])) < 1e-6 or ss == 0


def test_hsv_grounder_on_synthetic_tabletop(tab):
    g = HsvGrounder.from_config()
    for oid, query in (("mug_red", "a red mug"), ("box_blue", "box"), ("ball_green", "a green ball")):
        dets = g.ground(tab.obs.rgb, query)
        assert dets, oid
        truth = tab.obs.instance_ids == tab.label_index(oid)
        iou = (dets[0].mask & truth).sum() / (dets[0].mask | truth).sum()
        assert iou > 0.8, (oid, iou)
        assert all(0.0 <= d.score <= 1.0 for d in dets) and dets[0].score == max(d.score for d in dets)
    assert g.ground(tab.obs.rgb, "a brown table") == []            # no colour word, no class colour
    assert g.ground(tab.obs.rgb, "a purple lamp") == []            # colour absent from the image
    full = g.ground(tab.obs.rgb, "box")[0].mask
    shrunk = HsvGrounder.from_config(icfg=load_interop_config(["hsv.shrink_px=1"])).ground(tab.obs.rgb, "box")[0].mask
    assert shrunk.sum() < full.sum() and not (shrunk & ~full).any()


def test_grounder_backend_tabletop_with_ransac_table(cfg, tab):
    b = make_grounder_backend(cfg)
    r = localize_tabletop(tab, cfg, b)
    assert r.table is not None and abs(r.table.height_m - 0.86) < 1e-3
    rows = tabletop_errors(r, tab, cfg)
    assert all(x["detected"] for x in rows) and max(x["grasp_err_mm"] for x in rows) < 10.0
    assert "ransac_table" in r.timings_ms and set(b.last_detections) == {"mug", "box", "ball", "table"}
    full = b.last_detections["mug"][0].mask                                 # tabletop masks are eroded by 1 px
    cand = b.candidates(tab, "mug")[0].mask
    assert cand.sum() < full.sum() and not (cand & ~full).any()
    assert (b.candidates(PerceptionFrame.synthetic_example(), "button")[0].mask
            == (PerceptionFrame.synthetic_example().obs.instance_ids == 1)).all()   # other classes stay full
    nofb = make_grounder_backend(cfg, icfg=load_interop_config(["grounder.table_fallback=none"]))
    r2 = localize_tabletop(tab, cfg, nofb)
    assert r2.table is None and any("no table detected" in e.message for e in r2.errors)


def test_grounder_backend_button_and_spec_loading():
    pc = load_perception_config(["localize.min_pixels=10"])
    b = make_grounder_backend(pc, icfg=load_interop_config(
        ["grounder.spec=agentic_humanoids.perception.interop.grounders:HsvGrounder"]))
    assert isinstance(b.grounder, HsvGrounder)
    res = b.observe_detailed(PerceptionFrame.synthetic_example())        # default_classes = [button]
    np.testing.assert_allclose(res.objects["button_1"]["position_w"], [0.99, 0.0, 1.0], atol=1e-3)
    with pytest.raises(ValueError):
        load_grounder("no_colon")
    with pytest.raises(TypeError):
        GrounderBackend(pc, object())


def test_open_vocab_grounder_with_injected_models():
    from agentic_humanoids.perception.models.detector import Detection

    class Det:
        def __init__(self):
            self.calls = []

        def detect(self, rgb, prompts, threshold=0.1):
            self.calls.append(list(prompts))
            return [Detection([10.0, 10.0, 30.0, 30.0], 0.8, prompts[0])]

    class Seg:
        def __init__(self, frag):
            self.frag = frag

        def segment(self, rgb, box, multimask=False):
            m = np.zeros(rgb.shape[:2], bool)
            if self.frag:
                m[15, 15] = True
            else:
                m[12:28, 12:28] = True
            return m, 0.9

    rgb = np.zeros((40, 40, 3), np.uint8)
    det = Det()
    g = OpenVocabGrounder(prompts={"button": ["a red round button", "a red button on a wall"]}, detector=det,
                          segmenter=Seg(False))
    d = g.ground(rgb, "button")[0]
    assert det.calls[-1] == ["a red round button", "a red button on a wall"] and int(d.mask.sum()) == 256
    g.ground(rgb, "a lamp")
    assert det.calls[-1] == ["a lamp"]
    frag = OpenVocabGrounder(detector=Det(), segmenter=Seg(True)).ground(rgb, "x")[0]
    assert int(frag.mask.sum()) == 100                                      # SAM fragment -> inner box crop
