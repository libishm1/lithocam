# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Qt3D view of the cell: robot (official visual meshes, decimated), part, stock box, toolpath, tool, frames.

Mouse: left drag rotates about the view centre, right or middle drag pans, wheel zooms.
World units are metres, z up. Parts are given in mm in their work frame.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.Qt3DCore import Qt3DCore
from PySide6.Qt3DExtras import Qt3DExtras
from PySide6.Qt3DRender import Qt3DRender
from PySide6.QtCore import QByteArray, QPoint, Qt
from PySide6.QtGui import QColor, QMatrix4x4, QVector3D

from .. import viz
from . import theme
from .gizmo import Camera, Gizmo, ring_points
from .kinematics import Robot

# the rotations that turn the unit arrow (drawn along +z) onto handle axis k: column k of the handle frame, the axis
# studio.gizmo picks and drags along (Rk @ z = +e_k; the y arrow was drawn along -y before 2026-12-04, so the drawn
# green arrow and the picked one pointed opposite ways)
GIZMO_ARROW_ROT = (np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),      # z -> +x
                   np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),      # z -> +y
                   np.eye(3))                                                # z -> +z


# ---------------------------------------------------------------- geometry helpers
def box_tris(size: Sequence[float]) -> np.ndarray:
    sx, sy, sz = (s / 2 for s in size)
    c = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    return c[np.array(f)]


def cylinder_tris(r: float, length: float, segs: int = 24, z0: Optional[float] = None) -> np.ndarray:
    """Cylinder along z, from z0 to z0 + length (centred when z0 is None)."""
    lo = -length / 2 if z0 is None else z0
    hi = lo + length
    a = np.linspace(0, 2 * math.pi, segs + 1)[:-1]
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    t = []
    for i in range(segs):
        j = (i + 1) % segs
        p0, p1 = ring[i], ring[j]
        t += [((*p0, lo), (*p1, lo), (*p1, hi)), ((*p0, lo), (*p1, hi), (*p0, hi)),
              ((0, 0, hi), (*p0, hi), (*p1, hi)), ((0, 0, lo), (*p1, lo), (*p0, lo))]
    return np.array(t, dtype=float)


def sphere_tris(r: float, rings: int = 8, segs: int = 16) -> np.ndarray:
    t = []
    for i in range(rings):
        p0, p1 = math.pi * i / rings, math.pi * (i + 1) / rings
        z0, r0 = r * math.cos(p0), r * math.sin(p0)
        z1, r1 = r * math.cos(p1), r * math.sin(p1)
        for j in range(segs):
            a0, a1 = 2 * math.pi * j / segs, 2 * math.pi * (j + 1) / segs
            q00 = (r0 * math.cos(a0), r0 * math.sin(a0), z0)
            q01 = (r0 * math.cos(a1), r0 * math.sin(a1), z0)
            q10 = (r1 * math.cos(a0), r1 * math.sin(a0), z1)
            q11 = (r1 * math.cos(a1), r1 * math.sin(a1), z1)
            t += [(q00, q10, q11), (q00, q11, q01)]
    return np.array(t, dtype=float)


def apply(T: np.ndarray, tris: np.ndarray) -> np.ndarray:
    return (tris.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(-1, 3, 3)


def qmatrix(T: np.ndarray) -> QMatrix4x4:
    return QMatrix4x4(*[float(v) for v in np.asarray(T, dtype=float).reshape(-1)])


def link_meshes(robot: Robot, cell: float = 0.003) -> Dict[str, List[Tuple[np.ndarray, Tuple[float, float, float]]]]:
    """Per link: [(triangles in the link frame, rgb)] from the URDF visuals; meshes decimated to `cell` metres."""
    out = {}
    for link, visuals in robot.visuals.items():
        parts = []
        for v in visuals:
            try:
                if v.mesh:
                    if v.mesh.lower().endswith(".dae"):
                        loaded = viz.read_dae(v.mesh)
                    else:
                        loaded = [(viz.read_stl(v.mesh) * np.asarray(v.scale), theme.rgb("scene_cell_mesh"))]
                    for tris, rgb in loaded:
                        parts.append((apply(v.origin, viz.decimate(tris, cell)), rgb))
                elif v.box:
                    parts.append((apply(v.origin, box_tris(v.box)), theme.rgb("scene_cell_box")))
                elif v.cylinder:
                    parts.append((apply(v.origin, cylinder_tris(*v.cylinder)), theme.rgb("scene_cell_cyl")))
            except Exception:   # noqa: BLE001 - a missing visual must not stop the view
                continue
        if parts:
            out[link] = parts
    return out


# ---------------------------------------------------------------- Qt3D entities
def _buffer(parent, data: np.ndarray):
    buf = Qt3DCore.QBuffer(parent)
    buf.setData(QByteArray(np.ascontiguousarray(data, dtype=np.float32).tobytes()))
    return buf


def _attr(geom, buf, name, size, stride, offset, count):
    a = Qt3DCore.QAttribute(geom)
    a.setName(name)
    a.setVertexBaseType(Qt3DCore.QAttribute.Float)
    a.setVertexSize(size)
    a.setAttributeType(Qt3DCore.QAttribute.VertexAttribute)
    a.setBuffer(buf)
    a.setByteStride(stride)
    a.setByteOffset(offset)
    a.setCount(count)
    geom.addAttribute(a)
    return a


def mesh_entity(parent, tris: np.ndarray, rgb, alpha: float = 1.0):
    tris = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    data = np.concatenate([tris.reshape(-1, 3), np.repeat(n, 3, axis=0)], axis=1)
    ent = Qt3DCore.QEntity(parent)
    geom = Qt3DCore.QGeometry(ent)
    buf = _buffer(geom, data)
    cnt = len(data)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultPositionAttributeName(), 3, 24, 0, cnt)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultNormalAttributeName(), 3, 24, 12, cnt)
    rend = Qt3DRender.QGeometryRenderer(ent)
    rend.setGeometry(geom)
    rend.setPrimitiveType(Qt3DRender.QGeometryRenderer.Triangles)
    if alpha < 1.0:
        mat = Qt3DExtras.QPhongAlphaMaterial(ent)
        mat.setAlpha(alpha)
    else:
        mat = Qt3DExtras.QPhongMaterial(ent)
    c = QColor.fromRgbF(*rgb)
    mat.setDiffuse(c)
    mat.setAmbient(c.darker(260))
    mat.setSpecular(QColor(theme.c("scene_specular")))
    tf = Qt3DCore.QTransform(ent)
    for comp in (rend, mat, tf):
        ent.addComponent(comp)
    return ent, tf


def colored_mesh_entity(parent, tris: np.ndarray, colors: np.ndarray):
    """Triangles (m, 3, 3) with a colour per triangle corner (m, 3, 3) or per triangle (m, 3), 0..1; flat normals,
    lit by the per-vertex-colour material."""
    tris = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
    col = np.asarray(colors, dtype=float)
    col = np.repeat(col.reshape(-1, 1, 3), 3, axis=1) if col.ndim == 2 else col.reshape(-1, 3, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    data = np.concatenate([tris.reshape(-1, 3), np.repeat(n, 3, axis=0), col.reshape(-1, 3)], axis=1)
    ent = Qt3DCore.QEntity(parent)
    geom = Qt3DCore.QGeometry(ent)
    buf = _buffer(geom, data)
    cnt = len(data)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultPositionAttributeName(), 3, 36, 0, cnt)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultNormalAttributeName(), 3, 36, 12, cnt)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultColorAttributeName(), 3, 36, 24, cnt)
    rend = Qt3DRender.QGeometryRenderer(ent)
    rend.setGeometry(geom)
    rend.setPrimitiveType(Qt3DRender.QGeometryRenderer.Triangles)
    mat = Qt3DExtras.QPerVertexColorMaterial(ent)
    tf = Qt3DCore.QTransform(ent)
    for comp in (rend, mat, tf):
        ent.addComponent(comp)
    return ent, tf


# Lines are drawn unlit: Qt3D's per-vertex-colour material is Phong with the vertex colour as ambient AND diffuse,
# which pushed every line colour toward white and yellow (the grid came out white, the air moves white, the cut
# moves yellow). The shaders below replace its programs in each technique (OpenGL 3, OpenGL 2 / ES 2, RHI), so the
# line shows the colour of the table; `alpha` < 1 blends it (a dense pass lets the surface under it show).
_UNLIT = {
    "gl3": ("#version 150 core\nin vec3 vertexPosition;\nin vec4 vertexColor;\nout vec4 color;\nuniform mat4 mvp;\n"
            "void main() { color = vertexColor; gl_Position = mvp * vec4(vertexPosition, 1.0); }\n",
            "#version 150 core\nin vec4 color;\nout vec4 fragColor;\n"
            "void main() { fragColor = vec4(color.rgb, ALPHA); }\n"),
    "es2": ("attribute vec3 vertexPosition;\nattribute vec4 vertexColor;\nvarying vec4 color;\nuniform mat4 mvp;\n"
            "void main() { color = vertexColor; gl_Position = mvp * vec4(vertexPosition, 1.0); }\n",
            "#define FP highp\nvarying FP vec4 color;\nvoid main() { gl_FragColor = vec4(color.rgb, ALPHA); }\n"),
    "rhi": ("#version 450\nlayout(location = 0) in vec3 vertexPosition;\nlayout(location = 2) in vec4 vertexColor;\n"
            "layout(location = 0) out vec4 color;\n"
            "layout(std140, binding = 1) uniform qt3d_command_uniforms {\n  mat4 modelMatrix;\n  mat4 inverseModelMatrix;\n"
            "  mat4 modelViewMatrix;\n  mat3 modelNormalMatrix;\n  mat4 inverseModelViewMatrix;\n  mat4 mvp;\n"
            "  mat4 inverseModelViewProjectionMatrix;\n};\n"
            "void main() { color = vertexColor; gl_Position = mvp * vec4(vertexPosition, 1.0); }\n",
            "#version 450\nlayout(location = 0) in vec4 color;\nlayout(location = 0) out vec4 fragColor;\n"
            "void main() { fragColor = vec4(color.rgb, ALPHA); }\n"),
}


# HOLDER_TF_LAST (task 102, 2026-12-07): on Linux with PySide6 6.12.1, QMaterial.effect() never returns (100 % CPU in
# Shiboken::Object::setParentReturnValueHeuristics) when the material sits two or more levels under an entity that was
# given a component from Python (holder.addComponent(QTransform)). PySide6 6.12.0 on Windows is not affected. So
# nothing calls effect() (unlit_material, points_entity, CellView._on_top) under such a holder: a holder gets its
# transform after its children are built, or its lines carry their own transform under a plain holder.
def unlit_material(ent, alpha: float = 1.0):
    """A per-vertex-colour material without lighting (see _UNLIT). Marked `lithocam_unlit` for the tests."""
    mat = Qt3DExtras.QPerVertexColorMaterial(ent)
    a = "{:.3f}".format(max(0.0, min(1.0, float(alpha))))
    for tech in mat.effect().techniques():
        f = tech.graphicsApiFilter()
        key = "rhi" if f.api() == Qt3DRender.QGraphicsApiFilter.RHI else (
            "gl3" if f.api() == Qt3DRender.QGraphicsApiFilter.OpenGL and f.majorVersion() >= 3 else "es2")
        vert, frag = _UNLIT[key]
        for rp in tech.renderPasses():
            prog = rp.shaderProgram()
            prog.setVertexShaderCode(QByteArray(vert.encode()))
            prog.setFragmentShaderCode(QByteArray(frag.replace("ALPHA", a).encode()))
            if float(a) < 1.0:
                args = Qt3DRender.QBlendEquationArguments(rp)
                args.setSourceRgb(Qt3DRender.QBlendEquationArguments.SourceAlpha)
                args.setDestinationRgb(Qt3DRender.QBlendEquationArguments.OneMinusSourceAlpha)
                rp.addRenderState(args)
                eq = Qt3DRender.QBlendEquation(rp)
                eq.setBlendFunction(Qt3DRender.QBlendEquation.Add)
                rp.addRenderState(eq)
                rp.addRenderState(Qt3DRender.QNoDepthMask(rp))
    mat.setObjectName("lithocam_unlit")
    return mat


def lines_entity(parent, segments: np.ndarray, colors: np.ndarray, alpha: float = 1.0):
    """segments (m, 2, 3); colors (m, 3) 0..1, drawn unlit (the colour as given); alpha < 1 blends them."""
    seg = np.asarray(segments, dtype=float).reshape(-1, 3)
    col = np.repeat(np.asarray(colors, dtype=float).reshape(-1, 3), 2, axis=0)
    nrm = np.tile([0.0, 0.0, 1.0], (len(seg), 1))   # the per-vertex-colour shader also reads a normal
    data = np.concatenate([seg, nrm, col], axis=1)
    ent = Qt3DCore.QEntity(parent)
    geom = Qt3DCore.QGeometry(ent)
    buf = _buffer(geom, data)
    cnt = len(data)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultPositionAttributeName(), 3, 36, 0, cnt)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultNormalAttributeName(), 3, 36, 12, cnt)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultColorAttributeName(), 3, 36, 24, cnt)
    rend = Qt3DRender.QGeometryRenderer(ent)
    rend.setGeometry(geom)
    rend.setPrimitiveType(Qt3DRender.QGeometryRenderer.Lines)
    mat = unlit_material(ent, alpha)
    tf = Qt3DCore.QTransform(ent)
    for comp in (rend, mat, tf):
        ent.addComponent(comp)
    ent.colours = np.asarray(colors, dtype=float).reshape(-1, 3)      # as drawn (the tests read them)
    return ent, tf


def points_entity(parent, points: np.ndarray, colors: np.ndarray, size: float = 1.0):
    """A point cloud (n, 3) with a colour per point (n, 3) 0..1 (scans without faces), `size` pixels per point."""
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    col = np.asarray(colors, dtype=float).reshape(-1, 3)
    data = np.concatenate([P, np.tile([0.0, 0.0, 1.0], (len(P), 1)), col], axis=1)
    ent = Qt3DCore.QEntity(parent)
    geom = Qt3DCore.QGeometry(ent)
    buf = _buffer(geom, data)
    cnt = len(data)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultPositionAttributeName(), 3, 36, 0, cnt)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultNormalAttributeName(), 3, 36, 12, cnt)
    _attr(geom, buf, Qt3DCore.QAttribute.defaultColorAttributeName(), 3, 36, 24, cnt)
    rend = Qt3DRender.QGeometryRenderer(ent)
    rend.setGeometry(geom)
    rend.setPrimitiveType(Qt3DRender.QGeometryRenderer.Points)
    mat = Qt3DExtras.QPerVertexColorMaterial(ent)
    if size != 1.0 and mat.effect() is not None:
        for tech in mat.effect().techniques():
            for rp in tech.renderPasses():
                ps = Qt3DRender.QPointSize(rp)
                ps.setSizeMode(Qt3DRender.QPointSize.Fixed)
                ps.setValue(float(size))
                rp.addRenderState(ps)
    tf = Qt3DCore.QTransform(ent)
    for comp in (rend, mat, tf):
        ent.addComponent(comp)
    return ent, tf


def dashes(segments: np.ndarray, dash: float = 0.006) -> np.ndarray:
    """Segments (m, 2, 3) cut into dashes of length `dash` (m): every other piece is kept."""
    out = []
    for a, b in np.asarray(segments, dtype=float).reshape(-1, 2, 3):
        L = float(np.linalg.norm(b - a))
        n = max(1, int(L / dash))
        t = np.linspace(0.0, 1.0, n + 1)
        for k in range(0, n, 2):
            out.append([a + (b - a) * t[k], a + (b - a) * t[k + 1]])
    return np.array(out).reshape(-1, 2, 3)


def end_marks(points: np.ndarray, size: float = 0.012) -> np.ndarray:
    """A three-axis cross at each point (m, 3): 3 segments per point."""
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    out = []
    for p in P:
        for ax in np.eye(3):
            out.append([p - ax * size, p + ax * size])
    return np.array(out).reshape(-1, 2, 3)


def feature_edges(V: np.ndarray, F: np.ndarray, angle_deg: float = 25.0) -> np.ndarray:
    """The outline of a mesh: boundary edges and edges whose two faces meet at more than `angle_deg` (m, 2, 3)."""
    V, F = np.asarray(V, dtype=float), np.asarray(F, dtype=np.int64)
    if not len(F):
        return np.zeros((0, 2, 3))
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    faces = {}
    for fi, f in enumerate(F):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    cos = np.cos(np.radians(angle_deg))
    keep = [e for e, fs in faces.items() if len(fs) != 2 or float(n[fs[0]] @ n[fs[1]]) < cos]
    return np.array([[V[a], V[b]] for a, b in keep]).reshape(-1, 2, 3)


def link_rgb(rgb) -> tuple:
    """The colour a robot link is drawn in: a link the robot file colours near black is lifted to scene_dark_link,
    so the lights still shade it (the large KUKA base was a flat black shape)."""
    r = tuple(float(x) for x in rgb)
    return theme.rgb("scene_dark_link") if max(r) < 0.18 else r


def fit_distance(radius: float, fov_deg: float = 40.0, aspect: float = 16 / 9, margin: float = 1.08) -> float:
    """The camera distance that shows a sphere of `radius` whole in a view of vertical field `fov_deg` and width /
    height `aspect` (the narrower of the two fields decides)."""
    half_v = math.radians(fov_deg) / 2
    half_h = math.atan(math.tan(half_v) * max(aspect, 1e-3))
    return margin * float(radius) / math.sin(min(half_v, half_h))


def eye_position(center, yaw: float, pitch: float, dist: float) -> np.ndarray:
    cp = math.cos(pitch)
    return np.asarray(center, dtype=float) + dist * np.array([cp * math.cos(yaw), cp * math.sin(yaw), math.sin(pitch)])


def frame_segments(T: np.ndarray, size: float):
    o = T[:3, 3]
    segs = np.array([[o, o + T[:3, 0] * size], [o, o + T[:3, 1] * size], [o, o + T[:3, 2] * size]])
    return segs, np.array([theme.rgb("frame_x"), theme.rgb("frame_y"), theme.rgb("frame_z")])


class CellWindow(Qt3DExtras.Qt3DWindow):
    def apply_theme(self):
        """The ground of the 3D view in the look shown (studio.theme view_bg)."""
        try:
            self.defaultFrameGraph().setClearColor(QColor(theme.c("view_bg")))
        except RuntimeError:          # the window was deleted
            theme.remove_callback(self.apply_theme)

    def __init__(self):
        super().__init__()
        self.apply_theme()
        theme.on_change(self.apply_theme)        # the ground follows the look
        self.root = Qt3DCore.QEntity()
        self.setRootEntity(self.root)
        cam = self.camera()
        cam.lens().setPerspectiveProjection(40.0, 16 / 9, 0.01, 200.0)
        cam.setUpVector(QVector3D(0, 0, 1))
        self.center = np.array([0.5, 0.0, 0.4])
        self.yaw, self.pitch, self.dist = math.radians(-50), math.radians(25), 3.2
        for d in ((-1, -0.6, -1.5), (1, 0.8, -0.6)):
            le = Qt3DCore.QEntity(self.root)
            light = Qt3DRender.QDirectionalLight(le)
            light.setWorldDirection(QVector3D(*d))
            light.setIntensity(0.75)
            le.addComponent(light)
        self._last: Optional[QPoint] = None
        self._button = None
        self.gizmo = Gizmo()
        self.gizmo_on = False
        self.on_gizmo = None             # callback(frame 4x4, final: bool)
        self.on_gizmo_hover = None       # callback(mode or None)
        self.on_camera = None            # callback() after the camera moves
        self.snap = (0.005, math.radians(5))
        self._dragging = False
        self._hover = None
        self.update_camera()

    def camera_model(self) -> Camera:
        cam = self.camera()
        p, c = cam.position(), cam.viewCenter()
        return Camera(np.array([p.x(), p.y(), p.z()]), np.array([c.x(), c.y(), c.z()]), np.array([0, 0, 1.0]),
                      40.0, max(self.width(), 1), max(self.height(), 1))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.camera().lens().setPerspectiveProjection(40.0, max(self.width(), 1) / max(self.height(), 1), 0.01,
                                                      200.0)
        if self.on_camera:
            self.on_camera()

    # camera
    def update_camera(self):
        cp = math.cos(self.pitch)
        eye = self.center + self.dist * np.array([cp * math.cos(self.yaw), cp * math.sin(self.yaw), math.sin(self.pitch)])
        cam = self.camera()
        cam.setPosition(QVector3D(*eye))
        cam.setViewCenter(QVector3D(*self.center))
        cam.setUpVector(QVector3D(0, 0, 1))
        if getattr(self, "on_camera", None):
            self.on_camera()

    def aspect(self) -> float:
        return max(self.width(), 1) / max(self.height(), 1)

    def frame_box(self, lo, hi, min_dist: float = 0.3) -> None:
        """Centre on a box and back off until its bounding sphere is whole in view: the camera is then outside
        the box (and outside every body inside it)."""
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        self.center = (lo + hi) / 2
        self.dist = max(min_dist, fit_distance(0.5 * float(np.linalg.norm(hi - lo)), 40.0, self.aspect()))

    def view(self, which: str, bbox: Optional[Tuple[np.ndarray, np.ndarray]] = None):
        if bbox is not None:
            lo, hi = bbox
            self.frame_box(lo, hi)
        if which == "iso":
            self.yaw, self.pitch = math.radians(-50), math.radians(25)
        elif which == "top":
            self.yaw, self.pitch = math.radians(-90), math.radians(89)
        elif which == "front":
            self.yaw, self.pitch = math.radians(-90), 0.0
        elif which == "right":
            self.yaw, self.pitch = 0.0, 0.0
        self.update_camera()

    on_click = None                      # callback(x, y) for a left click without a drag (scan point picking)

    def mousePressEvent(self, e):
        self._last, self._button = e.position().toPoint(), e.button()
        self._press = e.position().toPoint()
        if e.button() == Qt.LeftButton and self.gizmo_on:
            shift = bool(e.modifiers() & Qt.ShiftModifier)
            self.gizmo.snap_m, self.gizmo.snap_rad = (self.snap if shift else (0.0, 0.0))
            pos = e.position()
            if self.gizmo.begin(self.camera_model(), pos.x(), pos.y()):
                self._dragging = True

    def mouseReleaseEvent(self, e):
        self._last = None
        if self._dragging:
            self._dragging = False
            if self.on_gizmo:
                self.on_gizmo(self.gizmo.frame.copy(), True)
            self.gizmo.end()
        elif self.on_click and e.button() == Qt.LeftButton and getattr(self, "_press", None) is not None:
            p = e.position().toPoint()
            if abs(p.x() - self._press.x()) + abs(p.y() - self._press.y()) <= 4:
                self.on_click(float(p.x()), float(p.y()))

    def mouseMoveEvent(self, e):
        if self._dragging:
            pos = e.position()
            F = self.gizmo.drag(self.camera_model(), pos.x(), pos.y())
            if F is not None and self.on_gizmo:
                self.on_gizmo(F, False)
            return
        if self._last is None:
            if self.gizmo_on:
                pos = e.position()
                h = self.gizmo.pick(self.camera_model(), pos.x(), pos.y())
                if h != self._hover:
                    self._hover = h
                    if self.on_gizmo_hover:
                        self.on_gizmo_hover(h)
            return
        p = e.position().toPoint()
        dx, dy = p.x() - self._last.x(), p.y() - self._last.y()
        self._last = p
        if self._button == Qt.LeftButton:
            self.yaw -= dx * 0.008
            self.pitch = max(-1.5, min(1.5, self.pitch + dy * 0.008))
        else:
            right = np.array([-math.sin(self.yaw), math.cos(self.yaw), 0.0])
            up = np.cross(right, [math.cos(self.yaw), math.sin(self.yaw), 0.0])
            k = self.dist * 0.0015
            self.center = self.center - right * dx * k + np.array([0, 0, 1.0]) * dy * k + up * 0
        self.update_camera()

    def wheelEvent(self, e):
        self.dist = max(0.05, self.dist * (0.88 if e.angleDelta().y() > 0 else 1.13))
        self.update_camera()


class CellView:
    """Owns the entities; the main window calls these setters."""

    def __init__(self):
        self.win = CellWindow()
        self.root = self.win.root
        self.robot_links: Dict[str, Qt3DCore.QTransform] = {}
        self.robot_entities: List = []
        self._ents: Dict[str, List] = {}
        self._gizmo_tf = None
        self.win.on_camera = self._place_gizmo
        self.win.on_gizmo_hover = self.highlight_gizmo
        self._args: Dict[str, tuple] = {}               # the last arguments of what depends on the look
        self._grid()
        theme.on_change(self.restyle)

    def restyle(self) -> None:
        """The look changed: the grid, the stock outline, the path and the freed pieces are drawn again in its
        colours (the 3D ground follows by itself: CellWindow.apply_theme). The part's frame axes and the table's
        mark keep theirs until they are drawn again (they turn with the table: rebuilding them here would lose the
        turn)."""
        self._grid()
        for key, fn in (("stock", self.set_stock), ("path", self.set_path), ("pieces", self.set_pieces)):
            if key in self._args:
                fn(*self._args[key])

    def _replace(self, key: str, ents: List):
        for e in self._ents.get(key, []):
            e.setParent(None)
            e.deleteLater()
        self._ents[key] = ents

    def _grid(self, half: float = 2.0, step: float = 0.25):
        segs, cols = [], []
        for v in np.arange(-half, half + 1e-9, step):
            c = theme.rgb("view_grid") if abs(v) > 1e-9 else theme.rgb("view_grid_axis")
            segs += [[[v, -half, 0], [v, half, 0]], [[-half, v, 0], [half, v, 0]]]
            cols += [c, c]
        fs, fc = frame_segments(np.eye(4), 0.3)
        e1, _ = lines_entity(self.root, np.array(segs), np.array(cols))
        e2, _ = lines_entity(self.root, fs, fc)
        self._replace("grid", [e1, e2])

    # robot
    def set_robot(self, robot: Robot, meshes):
        for e in self.robot_entities:
            e.setParent(None)
            e.deleteLater()
        self.robot_entities, self.robot_links, self._wire_entities = [], {}, []
        self._alert, self._alert_saved = False, {}       # new entities carry their own colours
        for link, parts in meshes.items():
            holder = Qt3DCore.QEntity(self.root)
            tf = Qt3DCore.QTransform(holder)
            holder.addComponent(tf)
            for tris, rgb in parts:
                mesh_entity(holder, tris, link_rgb(rgb))
            self.robot_links[link] = tf
            self.robot_entities.append(holder)
            if link.startswith("wiresaw"):
                self._wire_entities = getattr(self, "_wire_entities", []) + [holder]
        self.show_wire_tool(False)

    ALERT_RGB = theme.rgb("view_alert")

    def set_robot_alert(self, on: bool):
        """Colour the robot red (the jog collision check found contact) or back to its own colours."""
        on = bool(on)
        if getattr(self, "_alert", False) == on:
            return
        self._alert = on
        if not hasattr(self, "_alert_saved"):
            self._alert_saved = {}
        red = QColor.fromRgbF(*self.ALERT_RGB)
        for holder in self.robot_entities:
            for ent in [holder] + list(holder.findChildren(Qt3DCore.QEntity)):
                for c in ent.components():
                    if not isinstance(c, (Qt3DExtras.QPhongMaterial, Qt3DExtras.QPhongAlphaMaterial)):
                        continue
                    if on:
                        self._alert_saved.setdefault(id(c), (c.diffuse(), c.ambient()))
                        c.setDiffuse(red)
                        c.setAmbient(red.darker(260))
                    elif id(c) in self._alert_saved:
                        d, a = self._alert_saved.pop(id(c))
                        c.setDiffuse(d)
                        c.setAmbient(a)

    def show_wire_tool(self, on: bool):
        """The diamond-wire bow is part of the cell URDF; show it only while a wire tool is active."""
        for e in getattr(self, "_wire_entities", []):
            e.setEnabled(on)

    def update_robot(self, link_tf: Dict[str, np.ndarray], tcp: Optional[np.ndarray] = None):
        for link, tf in self.robot_links.items():
            if link in link_tf:
                tf.setMatrix(qmatrix(link_tf[link]))
        if tcp is not None:
            if "tcp" not in self._ents:
                segs, cols = frame_segments(np.eye(4), 0.08)
                e, tf = lines_entity(self.root, segs, cols)
                self._ents["tcp"] = [e]
                self._tcp_tf = tf
            self._tcp_tf.setMatrix(qmatrix(tcp))
            if getattr(self, "_tool_tf", None) is not None:
                self._tool_tf.setMatrix(qmatrix(self._tool_flange(tcp)))
            if getattr(self, "_cone_tf", None) is not None:     # the cones stand at the tool tip, axes in the world
                T = np.eye(4)
                T[:3, 3] = np.asarray(tcp, float)[:3, 3]
                self._cone_tf.setMatrix(qmatrix(T))

    # the cell (studio.cell_setup.display): enclosure bodies see-through, zones as outlines, the cones at the tool
    # until 2026-12-07 the bodies were faces only, alpha 0.22, one light grey in both themes, and did not show in a
    # visible Studio. Likely causes (not confirmed offscreen): faint alpha on the light floor, back faces culled when
    # a fence box is seen from inside, the alpha pass writing no depth. Now each body also has its edges as opaque
    # lines in the theme's text colour (as the zones' outlines), and alpha 0.3
    CELL_ALPHA = 0.3

    @staticmethod
    def _body_edges(box, capsule, T) -> Optional[np.ndarray]:
        """The edges (m, 2, 3) of a cell body in the world: a box's 12 edges, or the holding cylinder's two rings and
        four lines."""
        T = np.asarray(T, float)
        if box is not None:
            from .cell_setup import box_edges
            return box_edges(box, T)
        if capsule is None:
            return None
        r, h = float(capsule[0]), float(capsule[1]) / 2.0 + float(capsule[0])
        a = np.linspace(0, 2 * math.pi, 25)
        segs = []
        for z in (-h, h):
            ring = np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, z)], 1)
            segs += [[ring[i], ring[i + 1]] for i in range(len(a) - 1)]
        for k in range(4):
            c, s = r * math.cos(k * math.pi / 2), r * math.sin(k * math.pi / 2)
            segs.append([[c, s, -h], [c, s, h]])
        P = np.asarray(segs, float).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
        return P.reshape(-1, 2, 3)

    def set_cell(self, shown: Optional[dict]):
        """Draw the cell's enclosure bodies (see-through boxes and capsules; a plane as its slab), its keep-out and
        keep-in zones (outlines: keep-out in the alert colour, keep-in in the ready colour) and every tool-direction cone
        in force at the tool tip. `shown`: cell_setup.display(station), or None to clear. Display only: the checks use
        the cell's own bodies."""
        if not shown:
            self._replace("cell", [])
            self._cone_tf = None
            return
        ents = []
        for label, kind, box, T, capsule in shown.get("bodies", []):
            if box is not None:
                tris = box_tris(box)
            elif capsule is not None:
                # the cylinder that holds the capsule (its two half-sphere ends included): never drawn smaller
                tris = cylinder_tris(float(capsule[0]), float(capsule[1]) + 2.0 * float(capsule[0]), 20)
            else:
                continue                       # a mesh body: drawn by its outline only when it is loaded (not here)
            e, tf = mesh_entity(self.root, tris, theme.rgb("scene_cell_box"), self.CELL_ALPHA)
            tf.setMatrix(qmatrix(T))
            ents.append(e)
            edges = self._body_edges(box, capsule, T)
            if edges is not None and len(edges):
                le, _ = lines_entity(self.root, edges, np.tile(theme.rgb("text"), (len(edges), 1)))
                ents.append(le)
        for name, kind, segs in shown.get("zones", []):
            rgb = theme.rgb("view_alert") if kind == "keep_out" else theme.rgb("state_ready")
            e, _ = lines_entity(self.root, np.asarray(segs, float), np.tile(rgb, (len(segs), 1)))
            ents.append(e)
        self._cone_tf = None
        if shown.get("cones"):
            # every cone in one line entity that carries its own transform, under a plain holder (no component) on the
            # root (task 102, 2026-12-07): the lines were drawn under a holder that already carried a QTransform, and on
            # Linux (PySide6 6.12.1) mat.effect() spun for ever there (see HOLDER_TF_LAST)
            from .cell_setup import cone_segments
            holder = Qt3DCore.QEntity(self.root)
            segs = np.concatenate([np.asarray(cone_segments(axis, half), float).reshape(-1, 2, 3)
                                   for axis, half, name in shown["cones"]])
            _, tf = lines_entity(holder, segs, np.tile(theme.rgb("view_mark"), (len(segs), 1)))
            ents.append(holder)
            self._cone_tf = tf
        self._replace("cell", ents)

    # TCP handle (studio.gizmo): arrows translate, rings rotate, the centre square moves in the screen plane
    @property
    def AXIS_RGB(self):
        return (theme.rgb("axis_x"), theme.rgb("axis_y"), theme.rgb("axis_z"))   # the look shown now

    def show_gizmo(self, on: bool):
        self.win.gizmo_on = on
        if not on:
            self._replace("gizmo", [])
            self._gizmo_tf = None
            return
        self._draw_gizmo(None)

    def set_gizmo(self, frame: np.ndarray, axes: np.ndarray):
        g = self.win.gizmo
        g.frame = np.asarray(frame, dtype=float).copy()
        g.axes = np.asarray(axes, dtype=float).copy()
        self._place_gizmo()

    def _place_gizmo(self):
        if not self.win.gizmo_on or getattr(self, "_gizmo_tf", None) is None:
            return
        g = self.win.gizmo
        T = g.handle_frame()
        T[:3, :3] = T[:3, :3] * g.length(self.win.camera_model())
        self._gizmo_tf.setMatrix(qmatrix(T))

    def _draw_gizmo(self, hot):
        """Unit-size handle in its own frame; the transform scales it to a constant size on screen."""
        holder = Qt3DCore.QEntity(self.root)
        tf = Qt3DCore.QTransform(holder)       # added last (HOLDER_TF_LAST)
        Rk = GIZMO_ARROW_ROT
        for k in range(3):
            rgb = theme.rgb("gizmo_hot") if hot == ("axis", k) else self.AXIS_RGB[k]
            shaft = cylinder_tris(0.018, 0.62, 10, z0=0.22)
            tip = cylinder_tris(0.05, 0.16, 12, z0=0.84)
            tip[:, :, :2] *= ((tip[:, :, 2:3] - 0.84) / -0.16 + 1.0)    # taper to a cone
            for t in (shaft, tip):
                mesh_entity(holder, (t.reshape(-1, 3) @ Rk[k].T).reshape(-1, 3, 3), rgb)
        segs, cols = [], []
        for k in range(3):
            pts = ring_points(np.eye(4), k, Gizmo.RING, 72)
            rgb = theme.rgb("gizmo_hot") if hot == ("ring", k) else self.AXIS_RGB[k]
            segs += [[a, b] for a, b in zip(pts[:-1], pts[1:])]
            cols += [rgb] * (len(pts) - 1)
        s = 0.09
        sq = np.array([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]])
        rgb = theme.rgb("gizmo_hot") if hot == ("plane", -1) else theme.rgb("gizmo")
        segs += [[sq[i], sq[(i + 1) % 4]] for i in range(4)]
        cols += [rgb] * 4
        e2, _ = lines_entity(holder, np.array(segs), np.array(cols))
        self._on_top(holder)
        holder.addComponent(tf)
        self._replace("gizmo", [holder])
        self._gizmo_tf = tf
        self._place_gizmo()

    @staticmethod
    def _on_top(entity):
        """Draw an entity over everything (no depth test), so the handle is never hidden inside the tool."""
        for e in [entity] + entity.findChildren(Qt3DCore.QEntity):
            for comp in e.components():
                if isinstance(comp, Qt3DRender.QMaterial) and comp.effect() is not None:
                    for tech in comp.effect().techniques():
                        for rp in tech.renderPasses():
                            dt = Qt3DRender.QDepthTest(rp)
                            dt.setDepthFunction(Qt3DRender.QDepthTest.Always)
                            rp.addRenderState(dt)

    def highlight_gizmo(self, hot):
        if self.win.gizmo_on:
            self._draw_gizmo(hot)

    # spindle and cutter on the flange, drawn in the flange frame
    SPINDLE_RGB = {k: theme.rgb("spindle_" + k) for k in ("plate", "body", "nose", "shank", "flutes")}

    def set_tool(self, spindle, cutter_parts, tcp_offset: np.ndarray):
        """spindle: studio.spindles.Spindle or None; cutter_parts: [(name, D mm, z0 mm from the collet face,
        length mm)]; tcp_offset: cutter tip in the flange frame (m)."""
        self._tool_off = tcp_offset
        if spindle is None:
            self._replace("tool", [])
            self._tool_tf = None
            return
        holder = Qt3DCore.QEntity(self.root)
        tf = Qt3DCore.QTransform(holder)
        holder.addComponent(tf)
        for name, d, length, F in spindle.solids(cutter_parts):   # coaxial stack, angle head or side mount
            t = cylinder_tris(d / 2000, length / 1000, 40 if d > 150 else 28, z0=0.0)
            t = t @ F[:3, :3].T + F[:3, 3] / 1000
            mesh_entity(holder, t, self.SPINDLE_RGB.get(name, self.SPINDLE_RGB["body"]))
        self._replace("tool", [holder])
        self._tool_tf = tf

    def set_end_effector(self, ee, wire_diameter_mm: float = 0.0, tcp_offset: Optional[np.ndarray] = None):
        """Draw a lithocam.endeffector.EndEffector on the flange (replaces the cell URDF bow when a wire_saw file is
        active on the station)."""
        from .. import endeffector as _E
        self._tool_off = np.eye(4) if tcp_offset is None else tcp_offset
        if ee is None:
            self._replace("tool", [])
            self._tool_tf = None
            return
        holder = Qt3DCore.QEntity(self.root)
        tf = Qt3DCore.QTransform(holder)       # added last (HOLDER_TF_LAST)
        for b in ee.data.get("bodies", []):
            T = ee.body_frame(b).copy()
            T[:3, 3] *= 1e-3
            sh = b["shape"]
            if sh == "box":
                tris = box_tris([float(v) * 1e-3 for v in b["size"]])
                rgb = theme.rgb("scene_cell_box")
            elif sh == "cylinder":
                tris = cylinder_tris(float(b["diameter"]) * 0.5e-3, float(b["length"]) * 1e-3, 24)
                rgb = theme.rgb("spindle_flutes" if b.get("role") == "cutting" else "spindle_plate")
            elif sh == "sphere":
                tris = sphere_tris(float(b["diameter"]) * 0.5e-3)
                rgb = theme.rgb("spindle_plate")
            else:
                V, F = _E.read_mesh(ee.mesh_path(b["file"]), b.get("scale", 1.0))
                tris = (V * 1e-3)[F]
                rgb = theme.rgb("scene_cell_mesh")
            mesh_entity(holder, apply(T, tris), rgb)
        if ee.kind == "wire_saw":
            a_mm, b_mm = ee.wire_line()
            a, b_pt = a_mm * 1e-3, b_mm * 1e-3
            d_mm, _ = ee.wire_diameter(wire_diameter_mm)
            u = b_pt - a
            L = float(np.linalg.norm(u))
            if L > 1e-6:
                z = u / L
                ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                x = np.cross(ref, z)
                x /= np.linalg.norm(x)
                Tw = np.eye(4)
                Tw[:3, :3] = np.column_stack([x, np.cross(z, x), z])
                Tw[:3, 3] = 0.5 * (a + b_pt)
                mesh_entity(holder, apply(Tw, cylinder_tris(max(d_mm * 0.5e-3, 0.002), L, 12)),
                            theme.rgb("spindle_flutes"))
                lines_entity(holder, np.array([[a, b_pt]]), np.array([theme.rgb("spindle_flutes")]))
        holder.addComponent(tf)
        self._replace("tool", [holder])
        self._tool_tf = tf

    def _tool_flange(self, tcp: np.ndarray) -> np.ndarray:
        return tcp @ np.linalg.inv(self._tool_off)

    # part, stock, path
    def set_part(self, tris_mm: Optional[np.ndarray], work: np.ndarray):
        if tris_mm is None:
            self._replace("part", [])
            return
        e, tf = mesh_entity(self.root, tris_mm * 1e-3, theme.rgb("scene_part"))
        tf.setMatrix(qmatrix(work))
        e.setEnabled(self._part_on)
        fs, fc = frame_segments(work, 0.12)
        e2, _ = lines_entity(self.root, fs, fc)
        self._replace("part", [e, e2])

    _part_on = True

    def set_table(self, turntable: Optional[dict], work: np.ndarray):
        """A rotary table under the work frame origin (disc with a radial mark that turns with it)."""
        if not turntable:
            self._replace("table", [])
            return
        d, h = float(turntable.get("diameter", 0.8)), float(turntable.get("height", 0.04))
        disc = cylinder_tris(d / 2, h, 48, z0=-h - 0.002)
        e, tf = mesh_entity(self.root, disc, theme.rgb("scene_table"))
        tf.setMatrix(qmatrix(work))
        mark = np.array([[[0, 0, 0.001], [d / 2, 0, 0.001]]])
        mark = (mark.reshape(-1, 3) @ work[:3, :3].T + work[:3, 3]).reshape(-1, 2, 3)
        e2, _ = lines_entity(self.root, mark, np.array([theme.rgb("view_mark")]))
        self._replace("table", [e, e2])

    def set_stock(self, stock: Optional[dict], work: np.ndarray):
        self._args["stock"] = (stock, work)
        if not stock:
            self._replace("stock", [])
            return
        lo = np.array([stock["xmin"], stock["ymin"], stock["zmin"]]) * 1e-3
        hi = np.array([stock["xmax"], stock["ymax"], stock["zmax"]]) * 1e-3
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        segs = np.array([[c[a], c[b]] for a, b in edges])
        segs = (segs.reshape(-1, 3) @ work[:3, :3].T + work[:3, 3]).reshape(-1, 2, 3)
        e, _ = lines_entity(self.root, segs, np.tile(theme.rgb("scene_stock_edge"), (len(segs), 1)))
        e.setEnabled(not self._stock_mesh_on)
        self._replace("stock", [e])

    STOCK_RGB = theme.rgb("scene_stock")
    _stock_mesh_on = False

    def set_stock_mesh(self, V_mm: Optional[np.ndarray], F: Optional[np.ndarray], work: np.ndarray,
                       colors: Optional[np.ndarray] = None):
        """The simulated stock (studio.process): vertices in mm in the work frame, triangles F; `colors` (n, 3)
        0..1 per vertex (stress colours) or None for a plain Phong surface. It replaces the stock box outline while
        shown; V_mm None removes it and brings the outline back."""
        if V_mm is None or F is None or len(F) == 0:
            self._replace("stock_mesh", [])
            self._stock_mesh_on = False
        else:
            V = np.asarray(V_mm, dtype=float) * 1e-3
            F = np.asarray(F, dtype=np.int64)
            if colors is None:
                e, tf = mesh_entity(self.root, V[F], self.STOCK_RGB)
            else:
                c = 0.12 + 0.72 * np.clip(np.asarray(colors, dtype=float), 0.0, 1.0)   # unsaturated: shading shows
                e, tf = colored_mesh_entity(self.root, V[F], c[F])
            tf.setMatrix(qmatrix(work))
            self._replace("stock_mesh", [e])
            self._stock_mesh_on = True
        for e in self._ents.get("stock", []):
            e.setEnabled(not self._stock_mesh_on)

    def set_pieces(self, pieces, work: np.ndarray):
        """Pieces freed by wire cuts (Expansion.pieces, lithocam.offcut) where they were cut, in the work frame: red
        when it tips, slides or falls, amber when its fall zone meets something, else green; an arrow from the
        centre of mass in the tipping direction. Drawn as outlines (their sharp edges), so the part inside stays in
        view and nothing is sorted by transparency. An empty list removes them."""
        self._args["pieces"] = (pieces, work)
        ents = []
        for p in pieces or []:
            mesh = p.get("mesh")
            if mesh is None or len(mesh[1]) == 0:
                continue
            V, F = np.asarray(mesh[0], dtype=float) * 1e-3, np.asarray(mesh[1], dtype=np.int64)
            st = str(p.get("state", ""))
            rgb = theme.rgb("piece_fails") if (st.startswith("tips") or st.startswith("falls") or st == "slides") \
                else theme.rgb("piece_contact" if p.get("contacts") else "piece_ok")
            edges = feature_edges(V, F)
            if len(edges):
                e, tf = lines_entity(self.root, edges, np.tile(rgb, (len(edges), 1)))
                tf.setMatrix(qmatrix(work))
                ents.append(e)
            d = p.get("tip_dir")
            if d is not None and not p.get("stable", True):
                c = np.asarray(p["com_mm"], dtype=float) * 1e-3
                d = np.asarray(d, dtype=float)
                tip = c + d * 0.1
                side = np.cross(d, [0.0, 0.0, 1.0])
                side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-9 else np.array([1.0, 0, 0])
                segs = np.array([[c, tip], [tip, tip - d * 0.025 + side * 0.012], [tip, tip - d * 0.025 - side * 0.012]])
                segs = (segs.reshape(-1, 3) @ work[:3, :3].T + work[:3, 3]).reshape(-1, 2, 3)
                a, _ = lines_entity(self.root, segs, np.tile(rgb, (len(segs), 1)))
                ents.append(a)
        self._replace("pieces", ents)

    def show_part(self, on: bool):
        """Show or hide the part surface (its frame axes stay); kept across set_part calls."""
        self._part_on = bool(on)
        ents = self._ents.get("part", [])
        if ents:
            ents[0].setEnabled(on)

    CUT_ALPHA = 0.55          # a dense pass is blended: the surface under it stays readable

    def set_path(self, pts: Optional[np.ndarray], feed: Optional[np.ndarray], ok: Optional[np.ndarray] = None):
        """The toolpath: cut moves in path_cut, blended (CUT_ALPHA); moves in air in path_air; refused moves
        (ok False) in path_bad, dashed, with a cross at each end of a refused run, drawn over everything."""
        self._args["path"] = (pts, feed, ok)
        if pts is None or len(pts) < 2:
            self._replace("path", [])
            return
        pts = np.asarray(pts, dtype=float)
        segs = np.stack([pts[:-1], pts[1:]], 1)
        f = np.asarray(feed[1:], bool)
        bad = ~np.asarray(ok[1:], bool) if ok is not None else np.zeros(len(segs), bool)
        ents = []
        cut, air = f & ~bad, ~f & ~bad
        if cut.any():
            e, _ = lines_entity(self.root, segs[cut], np.tile(theme.rgb("path_cut"), (int(cut.sum()), 1)),
                                self.CUT_ALPHA)
            ents.append(e)
        if air.any():
            e, _ = lines_entity(self.root, segs[air], np.tile(theme.rgb("path_air"), (int(air.sum()), 1)))
            ents.append(e)
        if bad.any():
            d = dashes(segs[bad])
            k = np.flatnonzero(bad)
            starts = k[np.r_[True, np.diff(k) > 1]]
            ends = k[np.r_[np.diff(k) > 1, True]]
            marks = end_marks(np.vstack([segs[starts, 0], segs[ends, 1]]))
            allb = np.vstack([d, marks])
            e, _ = lines_entity(self.root, allb, np.tile(theme.rgb("path_bad"), (len(allb), 1)))
            self._on_top(e)
            ents.append(e)
        for e in ents:
            e.setEnabled(self._path_on)
        self._replace("path", ents)

    _path_on = True

    def show_path(self, on: bool):
        """Show or hide the toolpath lines; kept across set_path calls."""
        self._path_on = bool(on)
        for e in self._ents.get("path", []):
            e.setEnabled(on)
