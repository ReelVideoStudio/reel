"""3D layers, rendered on the GPU (OpenGL 4 via headless EGL, moderngl) and composited into the skia frame.

- `model` layer: built-in primitives (cube, sphere, torus, coin, diamond...), imported models (glTF/GLB,
  OBJ+MTL, STL natively; FBX, PLY, DAE, USD, .blend... through a cached Blender conversion), images /
  emoji / video extruded into thick 3D cards.
- `text3d` layer: extruded text with optional rounded bevel.

World units are design pixels: a model is scaled so its largest bounding-box side is `size` px, cards and
text keep their pixel size. Each layer has its own perspective camera centered on the layer, and only
the projected bounding rectangle is rendered (MSAA), read back and drawn as an image, so every 2D layer
feature (in/out presets, loops, opacity, shadow, blur, blend, camera moves) works on 3D layers too.
"""
from __future__ import annotations

import base64
import json
import math
import os
import pickle
import shutil
import struct
import urllib.parse
from pathlib import Path

import numpy as np
import skia

from .util import CACHE, ReelError, cache_dir, file_sig, log, rgba, run, sha

LOADER_VERSION = 3

# ---------------------------------------------------------------- GL context
_CTX = None


def _probe_devices():
    import moderngl
    best, best_score = None, -1
    for i in range(8):
        try:
            ctx = moderngl.create_context(standalone=True, backend="egl", device_index=i)
        except Exception as e:
            if "found" in str(e) or "device index" in str(e):
                break
            continue
        name = ctx.info.get("GL_RENDERER", "")
        ok = ctx.version_code >= 400
        ctx.release()
        low = name.lower()
        score = 0 if not ok else 1 if ("llvmpipe" in low or "softpipe" in low or "swrast" in low) else \
            3 if any(k in low for k in ("radeon rx", "radeon pro", "geforce", "rtx", "quadro", "arc ", "nvidia")) else 2
        if score > best_score:
            best, best_score = (i, name), score
    return best


def gl():
    """Per-process GL 4 context on the best EGL device (discrete GPU > integrated > llvmpipe).
    Override with REEL_GL_DEVICE=<EGL device index>; the choice is cached in ~/.cache/reel/gl-device.json."""
    global _CTX
    if _CTX is not None:
        return _CTX
    try:
        import moderngl
    except ImportError:
        raise ReelError("3D layers need moderngl: pip install moderngl (inside Reel's venv)")
    env = os.environ.get("REEL_GL_DEVICE")
    cache = CACHE / "gl-device.json"
    idx = None
    if env is not None:
        idx = int(env)
    elif cache.exists():
        try:
            idx = json.loads(cache.read_text())["index"]
        except Exception:
            idx = None
    for attempt in range(2):
        if idx is None:
            found = _probe_devices()
            if found is None:
                raise ReelError("no OpenGL 4 device found for 3D layers (EGL). Is mesa installed?")
            idx = found[0]
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"index": idx, "renderer": found[1]}))
            except OSError:
                pass
        try:
            _CTX = moderngl.create_context(standalone=True, backend="egl", device_index=idx, require=400)
            return _CTX
        except Exception as e:
            if attempt or env is not None:
                raise ReelError(f"cannot create an OpenGL 4 context for 3D layers: {e}")
            idx = None  # stale cache: probe again
    return _CTX


def gl_info() -> str:
    c = gl()
    return f"{c.info['GL_RENDERER']} (GL {c.version_code / 100:.1f})"


# ---------------------------------------------------------------- shaders
LIGHTING = """
uniform vec3 key_dir; uniform vec3 key_col; uniform vec3 fill_dir; uniform vec3 fill_col;
uniform vec3 sky; uniform vec3 ground; uniform float rim_k;
uniform float metal; uniform float rough; uniform int shading; uniform vec3 emissive;

vec3 srgb2lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

vec3 studio(vec3 R, float r) {
    vec3 c = mix(vec3(0.03, 0.03, 0.035), vec3(0.62, 0.64, 0.68), smoothstep(-0.35, 0.55, R.y));
    float w = mix(0.015, 0.4, r);
    float s = 1.0 - r * 0.6;
    c += vec3(3.2) * s * smoothstep(1.0 - w - 0.05, 1.0 - w * 0.25, dot(R, normalize(vec3(-0.45, 0.65, 0.6))));
    c += vec3(1.5) * s * smoothstep(1.0 - w - 0.04, 1.0 - w * 0.25, dot(R, normalize(vec3(0.85, 0.2, 0.3))));
    c += vec3(0.8) * s * smoothstep(1.0 - w - 0.04, 1.0 - w * 0.25, dot(R, normalize(vec3(0.0, -0.2, 1.0))));
    return c;
}

vec3 light(vec3 albedo, vec3 N, vec3 P) {
    if (shading == 3) return albedo;
    vec3 V = normalize(-P);
    if (dot(N, V) < 0.0) N = -N;
    float nv = max(dot(N, V), 0.0);
    float kd = max(dot(N, key_dir), 0.0);
    float fd = max(dot(N, fill_dir), 0.0);
    vec3 amb = mix(ground, sky, N.y * 0.5 + 0.5);
    float shin = mix(400.0, 5.0, rough);
    vec3 H = normalize(key_dir + V);
    float sp = pow(max(dot(N, H), 0.0), shin) * (shin + 8.0) / 60.0;
    float rim = pow(1.0 - nv, 3.0) * rim_k;
    if (shading == 2) {  // toon: hard bands, hard highlight, hard rim
        kd = smoothstep(0.22, 0.26, kd) * 0.85 + 0.15 * smoothstep(0.0, 0.04, kd);
        fd = smoothstep(0.4, 0.44, fd) * 0.5;
        amb = mix(ground, sky, 0.5);
        sp = smoothstep(0.55, 0.6, sp / (1.0 + sp)) * 0.6 * (1.0 - rough);
        rim = smoothstep(0.6, 0.65, 1.0 - nv) * rim_k * 1.5;
        return albedo * (amb + key_col * kd + fill_col * fd) + vec3(sp) + rim * sky + emissive;
    }
    vec3 F0 = mix(vec3(0.04), albedo, metal);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - nv, 5.0) * (1.0 - rough * 0.75);
    vec3 diff = albedo * (1.0 - metal) * (amb + key_col * kd + fill_col * fd);
    vec3 spec = F * sp * key_col;
    vec3 env = studio(reflect(-V, N), rough) * F * mix(1.0, 0.3, rough);
    return diff + spec + env + rim * sky * (1.0 - metal * 0.5) + emissive;
}

vec3 tonemap(vec3 c) {
    vec3 hi = 0.8 + 0.2 * (1.0 - exp(-(c - 0.8) / 0.2));
    c = mix(c, hi, step(0.8, c));
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}
"""

MESH_VS = """
#version 400
uniform mat4 mvp; uniform mat4 mv; uniform mat3 nmat;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv; in vec4 in_col;
out vec3 v_pos; out vec3 v_nrm; out vec2 v_uv; out vec4 v_col;
void main() {
    v_pos = (mv * vec4(in_pos, 1.0)).xyz;
    v_nrm = nmat * in_nrm;
    v_uv = in_uv;
    v_col = in_col;
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""

MESH_FS = """
#version 400
""" + LIGHTING + """
uniform vec4 base; uniform int has_tex; uniform sampler2D tex; uniform float alpha_cut; uniform int flat_n;
uniform int blend; uniform float opacity;
in vec3 v_pos; in vec3 v_nrm; in vec2 v_uv; in vec4 v_col;
out vec4 frag;
void main() {
    vec4 c = base * v_col;
    if (has_tex == 1) { vec4 t = texture(tex, v_uv); c *= vec4(srgb2lin(t.rgb), t.a); }
    if (c.a < alpha_cut) discard;
    vec3 N = flat_n == 1 ? normalize(cross(dFdx(v_pos), dFdy(v_pos))) : normalize(v_nrm);
    vec3 col = tonemap(light(c.rgb, N, v_pos));
    float a = blend == 1 ? c.a * opacity : 1.0;
    frag = vec4(col * a, a);
}
"""

CARD_VS = """
#version 400
uniform mat4 mvp; uniform mat4 mv; uniform vec3 dims; uniform int nsl;
in vec2 in_xy;
sample out vec2 v_uv; sample out vec3 v_pos; flat out float v_z;
void main() {
    float z = nsl > 1 ? -dims.z * 0.5 + dims.z * float(gl_InstanceID) / float(nsl - 1) : 0.0;
    vec3 p = vec3(in_xy * dims.xy, z);
    v_uv = vec2(in_xy.x + 0.5, 0.5 - in_xy.y);
    v_pos = (mv * vec4(p, 1.0)).xyz;
    v_z = z;
    gl_Position = mvp * vec4(p, 1.0);
}
"""

CARD_FS = """
#version 400
""" + LIGHTING + """
uniform sampler2D colmap; uniform sampler2D shapemap; uniform mat3 nmat;
uniform vec3 dims; uniform float bevel; uniform vec3 side_col; uniform int side_tex; uniform float side_k;
uniform vec3 tint;
sample in vec2 v_uv; sample in vec3 v_pos; flat in float v_z;
out vec4 frag;
void main() {
    vec4 sm = texture(shapemap, v_uv);
    float hz = dims.z * 0.5;
    float az = abs(v_z);
    float k = bevel > 0.0 ? clamp((az - (hz - bevel)) / bevel, 0.0, 1.0) : 0.0;
    float thr = bevel > 0.0 ? 0.5 + 0.47 * (1.0 - sqrt(max(0.0, 1.0 - k * k))) : 0.5;
    float cov = bevel > 0.0 ? sm.b : sm.a;
    if (cov < thr) discard;
    bool face = az >= hz - 1e-3;
    float zs = v_z >= 0.0 ? 1.0 : -1.0;
    vec3 n;
    if (face && (bevel <= 0.0 || k >= 0.999)) {
        n = vec3(0.0, 0.0, zs);
    } else {
        vec2 g = sm.rg * 2.0 - 1.0;
        float s = sqrt(max(0.0, 1.0 - k * k));
        n = normalize(vec3(g.x * s, -g.y * s, zs * k + 1e-4));
    }
    vec4 tc = texture(colmap, v_uv);
    vec3 tcol = srgb2lin(tc.a > 0.004 ? tc.rgb / tc.a : vec3(0.0));
    vec3 albedo = (face || k > 0.0) ? tcol * tint : (side_tex == 1 ? tcol * side_k : side_col);
    frag = vec4(tonemap(light(albedo, normalize(nmat * n), v_pos)), 1.0);
}
"""

_progs: dict = {}


def program(name):
    p = _progs.get(name)
    if p is None:
        ctx = gl()
        vs, fs = {"mesh": (MESH_VS, MESH_FS), "card": (CARD_VS, CARD_FS)}[name]
        p = _progs[name] = ctx.program(vertex_shader=vs, fragment_shader=fs)
    return p


def setu(prog, name, value):
    u = prog.get(name, None)
    if u is None:
        return
    if isinstance(value, np.ndarray):
        u.write(value.astype("f4").T.tobytes() if value.ndim == 2 else value.astype("f4").tobytes())
    else:
        u.value = value


# ---------------------------------------------------------------- math
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], np.float64)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], np.float64)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)


def translate(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def scale3(sx, sy, sz):
    return np.diag([sx, sy, sz, 1.0])


def orient(rx, ry, rz):
    """Degrees, camera-style, y-up view space: +rx = seen from above (the top tips toward the viewer, a cube
    shows its top), +ry = seen from the right (the right edge comes forward, a cube shows its right face),
    +rz = turned clockwise on screen. Roll, then yaw, then pitch."""
    return rot_x(math.radians(rx)) @ rot_y(math.radians(-ry)) @ rot_z(math.radians(-rz))


def frustum(l, r, b, t, n, f):
    return np.array([[2 * n / (r - l), 0, (r + l) / (r - l), 0],
                     [0, 2 * n / (t - b), (t + b) / (t - b), 0],
                     [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)],
                     [0, 0, -1, 0]], np.float64)


def perspective_m44(rx, ry, d):
    """skia M44 (y-down canvas) rotating a flat layer around its origin with perspective distance d px."""
    R = orient(rx, ry, 0)
    P = np.eye(4)
    P[3, 2] = -1.0 / d
    S = np.diag([1.0, -1.0, 1.0, 1.0])
    M = S @ P @ R @ S
    return skia.M44.Rows(*[tuple(float(v) for v in M[i]) for i in range(4)])


def srgb_lin(c):
    r, g, b, a = rgba(c)
    return (pow(r / 255, 2.2), pow(g / 255, 2.2), pow(b / 255, 2.2), a / 255)


# ---------------------------------------------------------------- meshes
class Mesh:
    """One draw batch. Arrays float32; idx uint32 triangles. mat: color (linear rgba), tex (RGBA uint8 or
    None), metal, rough, emissive, alpha ('opaque'|'mask'|'blend'), cutoff."""

    def __init__(self, pos, nrm=None, uv=None, col=None, idx=None, mat=None):
        self.pos = np.ascontiguousarray(pos, np.float32).reshape(-1, 3)
        n = len(self.pos)
        self.idx = np.ascontiguousarray(idx if idx is not None else np.arange(n), np.uint32).reshape(-1)
        self.nrm = np.ascontiguousarray(nrm, np.float32).reshape(-1, 3) if nrm is not None else None
        self.uv = np.ascontiguousarray(uv, np.float32).reshape(-1, 2) if uv is not None else np.zeros((n, 2), np.float32)
        self.col = np.ascontiguousarray(col, np.float32).reshape(n, -1) if col is not None else None
        self.mat = dict(mat or {})

    def ensure_normals(self):
        if self.nrm is None:
            self.nrm = smooth_normals(self.pos, self.idx)

    def ntris(self):
        return len(self.idx) // 3


def smooth_normals(pos, idx):
    tri = idx.reshape(-1, 3)
    # weld identical positions so split vertices (UV seams) still shade smoothly
    q = np.round(pos / (np.abs(pos).max() + 1e-9) * 1e5).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)  # area weighted
    acc = np.zeros((inv.max() + 1, 3), np.float64)
    for k in range(3):
        np.add.at(acc, inv[tri[:, k]], fn)
    n = acc[inv]
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), np.array([0, 1.0, 0]))
    return n.astype(np.float32)


def _grid(nu, nv, f):
    """Parametric surface: f(u, v) -> (pos, nrm) arrays for u,v in [0,1]. Returns Mesh with UVs."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    pos, nrm = f(u.ravel(), v.ravel())
    uv = np.stack([u.ravel(), v.ravel()], 1)
    i = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    idx = np.stack([a, b, c, a, c, d], 1).ravel()
    return Mesh(pos, nrm, uv, idx=idx)


def _sphere(nu=96, nv=48):
    def f(u, v):
        th, ph = u * 2 * np.pi, v * np.pi
        p = np.stack([-np.sin(ph) * np.sin(th), np.cos(ph), -np.sin(ph) * np.cos(th)], 1)
        return p, p
    return [_grid(nu, nv, f)]


def _torus(R=1.0, r=0.42, nu=128, nv=48):
    def f(u, v):
        th, ph = u * 2 * np.pi, v * 2 * np.pi
        cx, cz = np.cos(th), -np.sin(th)
        n = np.stack([np.cos(ph) * cx, np.sin(ph), np.cos(ph) * cz], 1)
        p = np.stack([R * cx, np.zeros_like(th), R * cz], 1) + r * n
        return p, n
    return [_grid(nu, nv, f)]


def _disk(r, y, up, n=96, uv_scale=1.0, axis="y"):
    th = np.linspace(0, 2 * np.pi, n + 1)
    x, z = r * np.cos(th), r * np.sin(th)
    if axis == "y":
        pos = np.concatenate([[[0, y, 0]], np.stack([x, np.full_like(x, y), z], 1)])
        nrm = np.tile([0, 1.0 if up else -1.0, 0], (n + 2, 1))
        uv = np.concatenate([[[0.5, 0.5]], np.stack([0.5 + x / (2 * r), 0.5 + (z if up else -z) / (2 * r)], 1)])
    else:  # facing +z / -z (coins)
        pos = np.concatenate([[[0, 0, y]], np.stack([x, z, np.full_like(x, y)], 1)])
        nrm = np.tile([0, 0, 1.0 if up else -1.0], (n + 2, 1))
        uv = np.concatenate([[[0.5, 0.5]], np.stack([0.5 + (x if up else -x) / (2 * r), 0.5 - z / (2 * r)], 1)])
    idx = np.stack([np.zeros(n, int), np.arange(1, n + 1), np.arange(2, n + 2)], 1).ravel()
    return Mesh(pos, nrm, uv, idx=idx)


def _cylinder(r_top=1.0, r_bot=1.0, h=2.0, n=96, caps=True):
    def f(u, v):
        th = u * 2 * np.pi
        r = r_top + (r_bot - r_top) * v
        y = h / 2 - v * h
        p = np.stack([r * np.cos(th), y, -r * np.sin(th)], 1)
        slope = (r_bot - r_top) / h
        nn = np.stack([np.cos(th), np.full_like(th, slope), -np.sin(th)], 1)
        return p, nn / np.linalg.norm(nn, axis=1, keepdims=True)
    out = [_grid(n, 1 if r_top == r_bot else 24, f)]
    if caps:
        if r_top > 0:
            out.append(_disk(r_top, h / 2, True, n))
        if r_bot > 0:
            out.append(_disk(r_bot, -h / 2, False, n))
    return out


def _coin(n=128, thick=0.16, ridges=True):
    # disk in the XY plane facing the camera: caps carry the image, the rim is ridged
    def f(u, v):
        th = u * 2 * np.pi
        rr = 1.0 - (0.012 * (np.sin(th * 90) > 0) if ridges else 0)
        p = np.stack([rr * np.cos(th), rr * np.sin(th), thick / 2 - v * thick], 1)
        nn = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], 1)
        return p, nn
    rim = _grid(n * 4, 1, f)
    rim.mat["no_image"] = True  # an `image` goes on the faces; the ridged rim stays metal
    front = _disk(0.985, thick / 2, True, n, axis="z")
    back = _disk(0.985, -thick / 2, False, n, axis="z")
    return [front, back, rim]


def _rounded_box(a=1.0, b=1.0, c=1.0, r=0.1, m=7):
    """Box with half-extents (a,b,c) and rounded edges of radius r; each face carries the full texture."""
    r = max(0.0, min(r, a, b, c) * 0.999)
    half = np.array([a, b, c], float)
    inner = half - r
    X, Y, Z = np.eye(3)
    # (u axis, v axis, outward normal): cross(u, v) = n; texture up = +v
    faces = [(X, Y, Z), (-X, Y, -Z), (-Z, Y, X), (Z, Y, -X), (X, -Z, Y), (X, Z, -Y)]
    meshes = []

    def samples(h):
        if r <= 0:
            return np.array([-h, h])
        th = np.linspace(0, np.pi / 4, m)
        edge = (h - r) + r * np.tan(th)  # densify where the bevel is
        return np.unique(np.concatenate([-edge[::-1], edge]))
    for u, v, n in faces:
        hu, hv, hn = abs(u @ half), abs(v @ half), abs(n @ half)
        su, sv = samples(hu), samples(hv)
        U, V = np.meshgrid(su, sv)
        P = U.reshape(-1, 1) * u + V.reshape(-1, 1) * v + hn * n
        cl = np.clip(P, -inner, inner)
        d = P - cl
        ln = np.linalg.norm(d, axis=1, keepdims=True)
        N = np.where(ln > 1e-9, d / np.maximum(ln, 1e-9), n)
        if r > 0:
            P = cl + N * r
        uv = np.stack([(U.ravel() / hu + 1) / 2, 1 - (V.ravel() / hv + 1) / 2], 1)
        nu, nv = len(su), len(sv)
        i = np.arange(nu * nv).reshape(nv, nu)
        A, B, C, D = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        meshes.append(Mesh(P, N, uv, idx=np.stack([A, B, C, A, C, D], 1).ravel()))
    return meshes


def _flat(pos_tris):
    """Triangle soup with per-face normals (gems, pyramids)."""
    p = np.asarray(pos_tris, np.float64).reshape(-1, 3, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return Mesh(p.reshape(-1, 3), np.repeat(n, 3, 0), None)


def _pyramid():
    b = [(-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)]
    top = (0, 1, 0)
    tris = [(b[i], b[(i + 1) % 4], top) for i in range(4)] + [(b[0], b[3], b[2]), (b[0], b[2], b[1])]
    return [_flat(tris)]


def _diamond(n=10):
    tris = []
    ty, gy, by = 0.55, 0.2, -1.0
    rt, rg = 0.55, 1.0
    for i in range(n):
        a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
        am = (a0 + a1) / 2
        g0 = (rg * np.cos(a0), gy, rg * np.sin(a0))
        g1 = (rg * np.cos(a1), gy, rg * np.sin(a1))
        t0 = (rt * np.cos(am), ty, rt * np.sin(am))
        tp = (rt * np.cos(am - 2 * np.pi / n), ty, rt * np.sin(am - 2 * np.pi / n))
        tris.append((g0, t0, g1))
        tris.append((g0, tp, t0))
        tris.append(((0, ty, 0), t0, tp))
        tris.append((g1, g0, (0, by, 0)))
    return [_flat(tris)]


def _capsule(r=0.5, h=1.0, nu=96, nv=48):
    def f(u, v):
        th = u * 2 * np.pi
        ph = v * np.pi
        y = np.cos(ph) * r + np.where(ph < np.pi / 2, h / 2, -h / 2)
        n = np.stack([np.sin(ph) * np.cos(th), np.cos(ph), -np.sin(ph) * np.sin(th)], 1)
        p = np.stack([r * n[:, 0], y, r * n[:, 2]], 1)
        return p, n
    return [_grid(nu, nv, f)]


def _plane():
    p = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    return [Mesh(p, np.tile([0, 0, 1.0], (4, 1)), np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), idx=[0, 1, 2, 0, 2, 3])]


PRIMITIVES = {
    "cube": lambda L: _rounded_box(1, 1, 1, float(L.get("bevel", 0.12))),
    "box": lambda L: _rounded_box(*[float(x) / 2 for x in (L.get("dims") or [2, 1, 1])], float(L.get("bevel", 0.08))),
    "sphere": lambda L: _sphere(),
    "ball": lambda L: _sphere(),
    "torus": lambda L: _torus(r=float(L.get("tube", 0.42))),
    "donut": lambda L: _torus(r=float(L.get("tube", 0.45))),
    "ring": lambda L: _torus(r=float(L.get("tube", 0.12))),
    "cylinder": lambda L: _cylinder(),
    "cone": lambda L: _cylinder(0.0, 1.0),
    "pyramid": lambda L: _pyramid(),
    "diamond": lambda L: _diamond(),
    "gem": lambda L: _diamond(),
    "capsule": lambda L: _capsule(),
    "pill": lambda L: _capsule(),
    "coin": lambda L: _coin(),
    "plane": lambda L: _plane(),
}
# (rx, ry, color, metal, rough) defaults per primitive
PRIM_DEFAULTS = {
    "cube": (20, -30, "#5B8CFF", 0.0, 0.45), "box": (20, -30, "#5B8CFF", 0.0, 0.45),
    "sphere": (0, 0, "#FF5C7A", 0.0, 0.35), "ball": (0, 0, "#FF5C7A", 0.0, 0.35),
    "torus": (55, 0, "#FFB020", 0.0, 0.35), "donut": (55, 0, "#F4A6C0", 0.0, 0.5),
    "ring": (60, 0, "#FFD23F", 1.0, 0.2), "cylinder": (20, 0, "#34D399", 0.0, 0.4),
    "cone": (15, 0, "#F97316", 0.0, 0.4), "pyramid": (15, -25, "#FACC15", 0.0, 0.4),
    "diamond": (12, 0, "#7DD3FC", 0.3, 0.05), "gem": (12, 0, "#E879F9", 0.3, 0.05),
    "capsule": (0, 0, "#A78BFA", 0.0, 0.35), "pill": (0, 0, "#A78BFA", 0.0, 0.35),
    "coin": (0, -25, "#F5C542", 0.9, 0.28), "plane": (0, 0, "#ffffff", 0.0, 0.6),
}


def primitive(name, L):
    f = PRIMITIVES.get(name)
    if f is None:
        raise ReelError(f"unknown 3D model {name!r}. Built-in: {', '.join(PRIMITIVES)} (or `src` a .glb/.obj/.stl/.fbx file)")
    ms = f(L)
    for m in ms:
        m.ensure_normals()
    return ms


# ---------------------------------------------------------------- loaders
class NeedsBlender(Exception):
    pass


COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def _decode_tex(data: bytes, max_px=2048):
    im = skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(data))
    if im is None:
        return None
    from .images import downscale, to_array
    return to_array(downscale(im, max_px))


def _quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
                     [0, 0, 0, 1]], np.float64)


def load_gltf(path):
    path = Path(path)
    data = path.read_bytes()
    binchunk = None
    if data[:4] == b"glTF":
        length = struct.unpack_from("<I", data, 8)[0]
        off, js = 12, None
        while off + 8 <= min(length, len(data)):
            clen, ctype = struct.unpack_from("<II", data, off)
            off += 8
            chunk = data[off:off + clen]
            off += clen
            if ctype == 0x4E4F534A:
                js = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942:
                binchunk = chunk
        if js is None:
            raise ReelError(f"{path}: broken GLB (no JSON chunk)")
    else:
        js = json.loads(data.decode("utf-8"))
    for ext in js.get("extensionsRequired", []) + js.get("extensionsUsed", []):
        if ext in ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_texture_basisu"):
            raise NeedsBlender(ext)
    base = path.parent
    buffers = []
    for b in js.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(binchunk or b"")
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append((base / urllib.parse.unquote(uri)).read_bytes())

    def view(i):
        bv = js["bufferViews"][i]
        buf = buffers[bv["buffer"]]
        o = bv.get("byteOffset", 0)
        return buf[o:o + bv["byteLength"]], bv.get("byteStride")

    acc_cache = {}

    def accessor(i):
        if i in acc_cache:
            return acc_cache[i]
        a = js["accessors"][i]
        dt = np.dtype(COMP[a["componentType"]])
        nc = NCOMP[a["type"]]
        cnt = a["count"]
        if "bufferView" in a:
            buf, stride = view(a["bufferView"])
            o = a.get("byteOffset", 0)
            item = dt.itemsize * nc
            if stride and stride != item:
                arr = np.ndarray((cnt, nc), dtype=dt, buffer=buf, offset=o, strides=(stride, dt.itemsize)).copy()
            else:
                arr = np.frombuffer(buf, dtype=dt, count=cnt * nc, offset=o).reshape(cnt, nc).copy()
        else:
            arr = np.zeros((cnt, nc), dt)
        if a.get("sparse"):
            sp = a["sparse"]
            ib, _ = view(sp["indices"]["bufferView"])
            ii = np.frombuffer(ib, COMP[sp["indices"]["componentType"]], sp["count"], sp["indices"].get("byteOffset", 0))
            vb, _ = view(sp["values"]["bufferView"])
            vv = np.frombuffer(vb, dt, sp["count"] * nc, sp["values"].get("byteOffset", 0)).reshape(-1, nc)
            arr = arr.copy()
            arr[ii.astype(np.int64)] = vv
        if a.get("normalized") and dt.kind in "iu":
            arr = arr.astype(np.float32) / float(np.iinfo(dt).max)
            if dt.kind == "i":
                arr = np.maximum(arr, -1.0)
        acc_cache[i] = arr
        return arr

    img_cache = {}

    def image(i):
        if i in img_cache:
            return img_cache[i]
        im = js["images"][i]
        if "bufferView" in im:
            raw, _ = view(im["bufferView"])
        elif im.get("uri", "").startswith("data:"):
            raw = base64.b64decode(im["uri"].split(",", 1)[1])
        elif im.get("uri"):
            p = base / urllib.parse.unquote(im["uri"])
            raw = p.read_bytes() if p.exists() else None
        else:
            raw = None
        img_cache[i] = _decode_tex(bytes(raw)) if raw else None
        return img_cache[i]

    def texture(tinfo):
        if not tinfo or "textures" not in js:
            return None
        t = js["textures"][tinfo["index"]]
        src = t.get("source")
        ex = t.get("extensions", {})
        for k in ("EXT_texture_webp", "KHR_texture_basisu", "MSFT_texture_dds"):
            if k in ex:
                src = ex[k].get("source", src)
        return image(src) if src is not None else None

    def material(i):
        if i is None:
            return {"color": (0.8, 0.8, 0.8, 1.0), "metal": 0.0, "rough": 0.6}
        m = js["materials"][i]
        pbr = m.get("pbrMetallicRoughness", {})
        sg = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness")
        color = tuple(pbr.get("baseColorFactor", [1, 1, 1, 1]))
        tex = texture(pbr.get("baseColorTexture"))
        metal = float(pbr.get("metallicFactor", 1.0))
        rough = float(pbr.get("roughnessFactor", 1.0))
        if sg:
            color = tuple(sg.get("diffuseFactor", [1, 1, 1, 1]))
            tex = texture(sg.get("diffuseTexture")) if tex is None else tex
            metal, rough = 0.0, 1.0 - float(sg.get("glossinessFactor", 1.0)) * 0.8
        mr = texture(pbr.get("metallicRoughnessTexture"))
        if mr is not None:  # one average value per material (no per-pixel maps)
            metal *= float(mr[..., 2].mean()) / 255
            rough *= float(mr[..., 1].mean()) / 255
        em = m.get("emissiveFactor", [0, 0, 0])
        if m.get("emissiveTexture") and max(em) > 0:
            et = texture(m["emissiveTexture"])
            if et is not None:
                em = [e * float(et[..., k].mean()) / 255 for k, e in enumerate(em)]
        unlit = "KHR_materials_unlit" in m.get("extensions", {})
        return {"color": color, "tex": tex, "metal": metal, "rough": max(0.04, rough), "emissive": tuple(em),
                "alpha": m.get("alphaMode", "OPAQUE").lower(), "cutoff": float(m.get("alphaCutoff", 0.5)),
                "unlit": unlit}

    meshes = []

    def node(ni, parent):
        nd = js["nodes"][ni]
        if "matrix" in nd:
            local = np.array(nd["matrix"], np.float64).reshape(4, 4).T
        else:
            t = nd.get("translation", [0, 0, 0])
            r = nd.get("rotation", [0, 0, 0, 1])
            s = nd.get("scale", [1, 1, 1])
            local = translate(*t) @ _quat(r) @ scale3(*s)
        M = parent @ local
        if "mesh" in nd:
            N3 = np.linalg.inv(M[:3, :3]).T
            for pr in js["meshes"][nd["mesh"]]["primitives"]:
                mode = pr.get("mode", 4)
                at = pr["attributes"]
                if "POSITION" not in at or mode not in (4, 5, 6):
                    continue
                pos = accessor(at["POSITION"]).astype(np.float64)
                pos = pos @ M[:3, :3].T + M[:3, 3]
                nrm = accessor(at["NORMAL"]).astype(np.float64) @ N3.T if "NORMAL" in at else None
                if nrm is not None:
                    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
                uv = accessor(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else None
                col = None
                if "COLOR_0" in at:
                    col = accessor(at["COLOR_0"]).astype(np.float32)
                    if col.shape[1] == 3:
                        col = np.concatenate([col, np.ones((len(col), 1), np.float32)], 1)
                idx = accessor(pr["indices"]).reshape(-1).astype(np.uint32) if "indices" in pr else np.arange(len(pos), dtype=np.uint32)
                if mode == 5:  # strip
                    tri = [(idx[i], idx[i + 1], idx[i + 2]) if i % 2 == 0 else (idx[i + 1], idx[i], idx[i + 2]) for i in range(len(idx) - 2)]
                    idx = np.array(tri, np.uint32).reshape(-1)
                elif mode == 6:  # fan
                    idx = np.array([(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)], np.uint32).reshape(-1)
                meshes.append(Mesh(pos, nrm, uv, col, idx, material(pr.get("material"))))
        for ch in nd.get("children", []):
            node(ch, M)

    scenes = js.get("scenes")
    if scenes:
        roots = scenes[js.get("scene", 0)].get("nodes", [])
    else:
        kids = {c for n in js.get("nodes", []) for c in n.get("children", [])}
        roots = [i for i in range(len(js.get("nodes", []))) if i not in kids]
    for r in roots:
        node(r, np.eye(4))
    if not meshes:
        raise ReelError(f"{path}: no triangle meshes found")
    return meshes


def _parse_mtl(path):
    mats, cur = {}, None
    if not path.exists():
        return mats
    for line in path.read_text(errors="replace").splitlines():
        t = line.strip().split(None, 1)
        if len(t) < 2:
            continue
        k, v = t[0], t[1].strip()
        if k == "newmtl":
            cur = mats[v] = {"color": [0.8, 0.8, 0.8, 1.0], "metal": 0.0, "rough": 0.6}
        elif cur is None:
            continue
        elif k == "Kd":
            cur["color"][:3] = [pow(float(x), 1.0) for x in v.split()[:3]]
        elif k in ("d",):
            cur["color"][3] = float(v.split()[0])
        elif k == "Tr":
            cur["color"][3] = 1 - float(v.split()[0])
        elif k == "Ns":
            cur["rough"] = max(0.05, min(1.0, 1 - math.sqrt(max(0.0, float(v.split()[0])) / 1000)))
        elif k == "Pm":
            cur["metal"] = float(v.split()[0])
        elif k == "Pr":
            cur["rough"] = float(v.split()[0])
        elif k == "Ke":
            cur["emissive"] = tuple(float(x) for x in v.split()[:3])
        elif k == "map_Kd":
            tp = path.parent / v.split()[-1].replace("\\", "/")
            if tp.exists():
                cur["tex"] = _decode_tex(tp.read_bytes())
    for m in mats.values():
        m["color"] = tuple(m["color"])
    return mats


def load_obj(path):
    path = Path(path)
    V, VT, VN, VC = [], [], [], []
    groups: dict = {}
    mats: dict = {}
    cur = None
    for line in path.read_text(errors="replace").splitlines():
        if not line or line[0] == "#":
            continue
        t = line.split()
        if not t:
            continue
        k = t[0]
        if k == "v":
            V.append([float(x) for x in t[1:4]])
            if len(t) >= 7:
                VC.append([float(x) for x in t[4:7]])
        elif k == "vt":
            VT.append([float(x) for x in t[1:3]] if len(t) >= 3 else [float(t[1]), 0.0])
        elif k == "vn":
            VN.append([float(x) for x in t[1:4]])
        elif k == "f":
            corners = []
            for c in t[1:]:
                p = c.split("/")
                vi = int(p[0])
                ti = int(p[1]) if len(p) > 1 and p[1] else 0
                ni = int(p[2]) if len(p) > 2 and p[2] else 0
                corners.append((vi - 1 if vi > 0 else len(V) + vi, (ti - 1 if ti > 0 else len(VT) + ti) if ti else -1,
                                (ni - 1 if ni > 0 else len(VN) + ni) if ni else -1))
            g = groups.setdefault(cur, [])
            for i in range(1, len(corners) - 1):
                g += [corners[0], corners[i], corners[i + 1]]
        elif k == "usemtl":
            cur = " ".join(t[1:])
        elif k == "mtllib":
            for name in line.split(None, 1)[1].split():
                mats.update(_parse_mtl(path.parent / name))
    if not V:
        raise ReelError(f"{path}: no vertices")
    V = np.array(V, np.float64)
    VT = np.array(VT, np.float32) if VT else None
    VN = np.array(VN, np.float64) if VN else None
    VC = np.array(VC, np.float32) if len(VC) == len(V) else None
    meshes = []
    for name, corners in groups.items():
        c = np.array(corners, np.int64)
        pos = V[c[:, 0]]
        nrm = VN[c[:, 2]] if VN is not None and (c[:, 2] >= 0).all() else None
        uv = VT[np.maximum(c[:, 1], 0)] if VT is not None and (c[:, 1] >= 0).all() else None
        if uv is not None:
            uv = np.stack([uv[:, 0], 1 - uv[:, 1]], 1)
        col = np.concatenate([VC[c[:, 0]], np.ones((len(c), 1), np.float32)], 1) if VC is not None else None
        mat = mats.get(name, {"color": (0.8, 0.8, 0.8, 1.0), "metal": 0.0, "rough": 0.6})
        meshes.append(Mesh(pos, nrm, uv, col, None, mat))
    return meshes


def load_stl(path):
    data = Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
    if len(data) == 84 + 50 * n and n > 0:
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
        pos = rec["v"].reshape(-1, 3).astype(np.float64)
    else:
        vs = [line.split()[1:4] for line in data.decode(errors="replace").splitlines() if line.strip().startswith("vertex")]
        if not vs:
            raise ReelError(f"{path}: not an STL file")
        pos = np.array(vs, np.float64)
    m = Mesh(pos, None, None, None, None, {"color": (0.75, 0.75, 0.78, 1.0), "metal": 0.0, "rough": 0.5})
    m.mat["flat"] = True
    return [m]


NATIVE = {".glb": load_gltf, ".gltf": load_gltf, ".obj": load_obj, ".stl": load_stl}

BLENDER_SCRIPT = r'''
import bpy, sys
src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
ext = src.lower().rsplit(".", 1)[-1]
if ext == "blend":
    bpy.ops.wm.open_mainfile(filepath=src)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ops = {"fbx": "import_scene.fbx", "obj": "wm.obj_import", "stl": "wm.stl_import", "ply": "wm.ply_import",
           "dae": "wm.collada_import", "gltf": "import_scene.gltf", "glb": "import_scene.gltf",
           "usd": "wm.usd_import", "usda": "wm.usd_import", "usdc": "wm.usd_import", "usdz": "wm.usd_import",
           "abc": "wm.alembic_import", "x3d": "import_scene.x3d", "wrl": "import_scene.x3d", "3ds": "import_scene.max3ds"}
    op = ops.get(ext)
    if op is None:
        raise SystemExit("REEL: no importer for ." + ext)
    mod, name = op.split(".")
    fn = getattr(getattr(bpy.ops, mod), name, None)
    try:
        fn(filepath=src)
    except Exception as e:
        raise SystemExit("REEL: import failed (" + op + "): " + str(e))
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_apply=True, export_yup=True)
'''


def ensure_native_model(path: Path, force_glb=False) -> Path:
    """Return a file the native loaders read: the file itself, or a Blender-converted .glb (cached)."""
    path = Path(path)
    if not force_glb and path.suffix.lower() in NATIVE:
        return path
    out = cache_dir("models") / f"{sha('blender', file_sig(path))}.glb"
    if out.exists():
        return out
    blender = shutil.which("blender")
    if not blender:
        raise ReelError(f"{path.suffix} models need Blender for conversion (or export as .glb yourself)")
    log(f"[reel] converting {path.name} to glTF with Blender ...")
    r = __import__("subprocess").run([blender, "-b", "--factory-startup", "--python-expr", BLENDER_SCRIPT, "--",
                                      str(path), str(out)], capture_output=True, text=True, timeout=600)
    if not out.exists():
        msg = [ln for ln in (r.stdout + r.stderr).splitlines() if "REEL:" in ln or "Error" in ln]
        raise ReelError(f"Blender could not convert {path}: {' / '.join(msg[-3:]) or r.stderr[-400:]}")
    return out


def prepare_model(src, base: Path | None = None) -> str:
    """Plan time: load/convert a model file once and cache the parsed meshes (pickle) for the workers."""
    from .images import fetch, is_url
    if is_url(src):
        p = fetch(src)
    else:
        from .util import resolve_path
        p = resolve_path(src, base if base is not None else Path.cwd())
    if not p.exists():
        raise ReelError(f"model file not found: {p}")
    out = cache_dir("models") / f"{sha('model', LOADER_VERSION, file_sig(p))}.pkl"
    if out.exists():
        return str(out)
    q = ensure_native_model(p)
    try:
        meshes = NATIVE[q.suffix.lower()](q)
    except NeedsBlender as e:
        log(f"[reel] {p.name} uses {e}; converting with Blender")
        q = ensure_native_model(p, force_glb=True)
        meshes = load_gltf(q)
    for m in meshes:
        if not m.mat.get("flat"):
            m.ensure_normals()
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"meshes": [m.__dict__ for m in meshes], "name": p.name}, f, protocol=5)
    tmp.replace(out)
    return str(out)


def load_prepared(pkl) -> list:
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    out = []
    for md in d["meshes"]:
        m = Mesh.__new__(Mesh)
        m.__dict__.update(md)
        out.append(m)
    return out


def model_info(path) -> dict:
    meshes = load_prepared(prepare_model(path))
    pos = np.concatenate([m.pos for m in meshes])
    lo, hi = pos.min(0), pos.max(0)
    return {"meshes": len(meshes), "triangles": int(sum(m.ntris() for m in meshes)),
            "textures": sum(1 for m in meshes if m.mat.get("tex") is not None),
            "dims": [round(float(x), 3) for x in hi - lo]}


UP_FIX = {"y": np.eye(4), "+y": np.eye(4), "z": rot_x(-math.pi / 2), "+z": rot_x(-math.pi / 2),
          "-z": rot_x(math.pi / 2), "-y": rot_x(math.pi), "x": rot_z(math.pi / 2), "+x": rot_z(math.pi / 2),
          "-x": rot_z(-math.pi / 2)}


# ---------------------------------------------------------------- GPU resources
SAMPLES = 4  # 8x looked identical in tests and costs ~30% more


class _Targets:
    """MSAA render target + resolve target, reused while the size fits."""

    def __init__(self):
        self.size = (0, 0)
        self.ms = self.res = None

    def get(self, w, h):
        ctx = gl()
        if w > self.size[0] or h > self.size[1]:
            W = max(w, self.size[0], 64)
            H = max(h, self.size[1], 64)
            W, H = (W + 63) // 64 * 64, (H + 63) // 64 * 64
            for f in (self.ms, self.res):
                if f is not None:
                    for a in f.color_attachments:
                        a.release()
                    if f.depth_attachment is not None:
                        f.depth_attachment.release()
                    f.release()
            s = min(SAMPLES, ctx.max_samples)
            self.ms = ctx.framebuffer(color_attachments=[ctx.renderbuffer((W, H), 4, samples=s)],
                                      depth_attachment=ctx.depth_renderbuffer((W, H), samples=s))
            self.res = ctx.framebuffer(color_attachments=[ctx.renderbuffer((W, H), 4)])
            self.size = (W, H)
        return self.ms, self.res


_targets = _Targets()


def _texture(arr, mip=True):
    ctx = gl()
    import moderngl
    h, w = arr.shape[:2]
    t = ctx.texture((w, h), arr.shape[2] if arr.ndim == 3 else 1, data=np.ascontiguousarray(arr).tobytes())
    if mip:
        t.build_mipmaps()
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        t.anisotropy = 8.0
    else:
        t.filter = (moderngl.LINEAR, moderngl.LINEAR)
    return t


class GpuMesh:
    def __init__(self, m: Mesh):
        ctx = gl()
        n = len(m.pos)
        col = m.col if m.col is not None else np.ones((n, 4), np.float32)
        if col.shape[1] == 3:
            col = np.concatenate([col, np.ones((n, 1), np.float32)], 1)
        nrm = m.nrm if m.nrm is not None else np.zeros((n, 3), np.float32)
        inter = np.concatenate([m.pos, nrm, m.uv, col], 1).astype("f4")
        self.vbo = ctx.buffer(inter.tobytes())
        self.ibo = ctx.buffer(m.idx.astype("u4").tobytes())
        self.vao = ctx.vertex_array(program("mesh"), [(self.vbo, "3f 3f 2f 4f", "in_pos", "in_nrm", "in_uv", "in_col")],
                                    index_buffer=self.ibo, index_element_size=4)
        self.mat = m.mat
        self.flat = bool(m.mat.get("flat")) or m.nrm is None
        self.tex = _texture(m.mat["tex"]) if m.mat.get("tex") is not None else None
        self.n = len(m.idx)


# ---------------------------------------------------------------- the layer
LIGHTS = {
    # key_dir, key_col, fill_dir, fill_col, sky, ground, rim
    "studio": ((-0.45, 0.65, 0.6), (0.78, 0.76, 0.72), (0.6, 0.1, 0.8), (0.22, 0.24, 0.27), (0.46, 0.47, 0.5), (0.22, 0.21, 0.2), 0.25),
    "soft": ((-0.3, 0.6, 0.75), (0.55, 0.54, 0.52), (0.5, 0.2, 0.85), (0.3, 0.31, 0.33), (0.6, 0.61, 0.64), (0.36, 0.35, 0.34), 0.15),
    "dramatic": ((-0.85, 0.45, 0.3), (1.15, 1.05, 0.95), (0.7, 0.0, 0.5), (0.05, 0.06, 0.09), (0.12, 0.13, 0.16), (0.04, 0.04, 0.04), 0.6),
    "top": ((0.0, 1.0, 0.25), (0.9, 0.9, 0.88), (0.0, -0.2, 1.0), (0.18, 0.18, 0.2), (0.4, 0.41, 0.44), (0.12, 0.12, 0.12), 0.3),
    "flat": ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), 0.0),
}
SHADING = {"smooth": 0, "flat": 1, "toon": 2, "unlit": 3}
SCALE_STEPS = [0.25, 0.375, 0.5, 0.625, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]


class Model3DLayer:
    """`model` and `text3d` layers. Origin = layer center; draws its projected image there."""
    is3d = True

    def __init__(self, L, R):
        self.L, self.R = L, R
        self.kind = None
        self.meshes = None
        self.talk_meshes = None
        self.talk_gpu = None
        self.card = None
        self.anim_tex = None
        self.video = None
        self._tex_frame = None
        self._last = None
        self._shading = SHADING.get(L.get("shading", "smooth"))
        if self._shading is None:
            raise ReelError(f"shading {L.get('shading')!r} unknown. Options: {', '.join(SHADING)}")
        lt = L.get("light", "studio")
        if isinstance(lt, str) and lt not in LIGHTS:
            raise ReelError(f"light {lt!r} unknown. Options: {', '.join(LIGHTS)} or a direction [x, y, z]")
        name = L.get("model")
        if L["type"] == "text3d" or (L.get("text") is not None and not name and not L.get("_model")):
            self.kind = "card"
            self._init_text_card()
        elif L.get("_model"):
            self.kind = "mesh"
            self._init_file()
        elif name:
            self.kind = "mesh"
            self._init_primitive(name)
        elif L.get("emoji"):
            self.kind = "card"
            self._init_emoji_card()
        elif L.get("image") or L.get("video"):
            self.kind = "card"
            self._init_image_card()
        else:
            raise ReelError("model layer needs `model` (cube, sphere, ...), `src` (a 3D file), `image`, `video`, `emoji` or `text`")

    # ---------------------------------------------------------- setup
    def _default(self, key, value):
        return self.L.get(key, value)

    def _init_primitive(self, name):
        self.prim = name
        d = PRIM_DEFAULTS.get(name, (0, 0, "#ffffff", 0.0, 0.5))
        self.def_rx, self.def_ry = d[0], d[1]
        self.def_color, self.def_metal, self.def_rough = d[2], d[3], d[4]
        ms = primitive(name, self.L)
        self.src_meshes = ms
        self._norm(ms, cube_like=True)
        self.tex_src = self.L.get("image") or self.L.get("video")

    def _init_file(self):
        self.prim = None
        self.def_rx, self.def_ry = 0, 0
        self.def_color, self.def_metal, self.def_rough = None, None, None
        up = str(self.L.get("up", "y")).lower()
        if up not in UP_FIX:
            raise ReelError(f"up {up!r} unknown. Options: y, z, -z, -y, x, -x")
        U = UP_FIX[up]

        def load(pkl):
            ms = load_prepared(pkl)
            if up not in ("y", "+y"):
                for m in ms:
                    m.pos = (m.pos @ U[:3, :3].T).astype(np.float32)
                    if m.nrm is not None:
                        m.nrm = (m.nrm @ U[:3, :3].T).astype(np.float32)
            return ms
        ms = load(self.L["_model"])
        self.src_meshes = ms
        self._norm(ms)  # the talk model shares this frame, so the two line up exactly
        self.talk_meshes = load(self.L["_model_talk"]) if self.L.get("_model_talk") else None
        self.tex_src = self.L.get("image") or self.L.get("video")

    def _norm(self, ms, cube_like=False):
        pos = np.concatenate([m.pos for m in ms])
        lo, hi = pos.min(0), pos.max(0)
        self.center = (lo + hi) / 2
        self.extent = float((hi - lo).max()) / 2 or 1.0
        self.lo, self.hi = lo, hi

    def _texture_card(self, arr_premul, w, h, depth, bevel_px, tex_scale):
        """arr: (H, W, 4) premultiplied RGBA uint8 texture; w/h/depth in design px."""
        a = arr_premul[..., 3].astype(np.float32) / 255.0
        self.card = {"w": float(w), "h": float(h), "depth": float(depth), "bevel": float(bevel_px),
                     "col": arr_premul, "shape": _shape_map(a, bevel_px * tex_scale)}
        self.lo = np.array([-w / 2, -h / 2, -depth / 2])
        self.hi = -self.lo
        self.center = np.zeros(3)
        self.extent = 1.0

    def _init_text_card(self):
        from .draw import TextLayer
        L = self.L
        self.prim = "text"
        self.def_rx = self.def_ry = 0
        size = float(L.get("size", 140))
        tl = {k: v for k, v in L.items() if k in ("text", "font", "color", "stroke", "stroke_color", "align", "width",
                                                   "line_height", "tracking", "upper", "box", "box_pad", "box_radius",
                                                   "highlight", "highlight_color", "gradient", "angle")}
        tl.setdefault("color", "#FFE600")
        tl["_in"] = None
        from .util import px
        base_w = px(tl.get("width", 940), self.R.W)
        P = lambda name, default=None: tl.get(name, default)  # noqa: E731
        tl["size"] = size
        w1, h1 = TextLayer(dict(tl), self.R).size(P)
        k = max(0.5, min(2.0, 3600 / max(1.0, w1, h1)))  # texture ~2x design size, capped near 4K
        tl["size"] = size * k
        tl["width"] = base_w * k
        if "stroke" in tl:
            tl["stroke"] = float(tl["stroke"]) * k
        if "box_pad" in tl:
            bp = tl["box_pad"]
            tl["box_pad"] = bp * k if isinstance(bp, (int, float)) else [v * k for v in bp]
        if "box_radius" in tl:
            tl["box_radius"] = float(tl["box_radius"]) * k
        tobj = TextLayer(tl, self.R)
        w, h = tobj.size(P)
        pad = int(6 * k)
        W, H = int(math.ceil(w)) + 2 * pad, int(math.ceil(h)) + 2 * pad
        surf = skia.Surface(W, H)
        c = surf.getCanvas()
        c.clear(skia.Color(0, 0, 0, 0))
        c.translate(W / 2, H / 2)
        from .anim import State
        tobj.draw(c, 10.0, State(), P)
        arr = surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
        depth = float(L.get("depth", size * 0.28))
        bevel = float(L.get("bevel", min(depth * 0.35, size * 0.03)))
        self.def_side = _darker(tl["color"] if not tl.get("gradient") else (tl["gradient"][-1] if isinstance(tl["gradient"], list) else "#888888"), 0.5)
        self.side_tex = False
        self._texture_card(arr, W / k, H / k, depth, bevel, k)

    def _init_emoji_card(self):
        from .text import fallbacks, word as shaped_word
        L = self.L
        self.prim = "emoji"
        self.def_rx = self.def_ry = 0
        size = float(L.get("size", 300))
        face = next((f for f in fallbacks() if f.is_emoji), None)
        if face is None:
            raise ReelError("no emoji font found")
        k = 2.0
        s = size * k
        W = H = int(s * 1.1)
        surf = skia.Surface(W, H)
        c = surf.getCanvas()
        c.clear(skia.Color(0, 0, 0, 0))
        wd = shaped_word(str(L["emoji"]), face, s * 0.8)
        asc, desc = face.metrics(s * 0.8)
        c.drawTextBlob(wd.blob(), W / 2 - wd.width / 2, H / 2 + (asc - desc) / 2, skia.Paint(AntiAlias=True))
        arr = surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
        depth = float(L.get("depth", size * 0.16))
        bevel = float(L.get("bevel", min(depth * 0.4, size * 0.04)))
        self.side_tex = True
        self.def_side = None
        self._texture_card(arr, W / k, H / k, depth, bevel, k)

    def _init_image_card(self):
        L = self.L
        self.prim = "image"
        self.def_rx = self.def_ry = 0
        from .util import px
        if L.get("video"):
            info = L["_vinfo"]
            iw, ih = info["width"], info["height"]
        else:
            iw, ih = self._image_size()
        w, h = L.get("w"), L.get("h")
        if w is None and h is None:
            k = 640 / max(iw, ih)
            w, h = iw * k, ih * k
        elif w is None:
            h = px(h, self.R.H)
            w = iw * h / ih
        elif h is None:
            w = px(w, self.R.W)
            h = ih * w / iw
        else:
            w, h = px(w, self.R.W), px(h, self.R.H)
        depth = float(L.get("depth", 16))
        bevel = float(L.get("bevel", 0))
        self.side_tex = "side_color" not in L
        self.def_side = "#d9d9d9"
        tex_scale = 1.0
        if L.get("video"):
            from .draw import VideoReader
            from .util import parse_time
            trim = L.get("trim") or [0, None]
            vin = parse_time(trim[0]) or 0.0
            vout = parse_time(trim[1]) if len(trim) > 1 and trim[1] is not None else info["duration"]
            tw = int(min(1280, w * 1.5)) // 2 * 2
            th = max(2, int(tw * h / w) // 2 * 2)
            self.video = VideoReader(L["video"], tw, th, self.R.fps, "stretch", vin, vout, float(L.get("speed", 1.0)),
                                     bool(L.get("video_loop", True)))
            self.R.readers.append(self.video)
            arr = np.full((th, tw, 4), 255, np.uint8)
            tex_scale = tw / w
        else:
            arr = self._image_frame(0.0)
            tex_scale = arr.shape[1] / w
        self._texture_card(arr, w, h, depth, bevel, tex_scale)

    def _image_size(self):
        from .images import frame_count, load_anim, load_static
        src = self.L["image"]
        if frame_count(src) > 1:
            a = load_anim(src)
            return a.w, a.h
        im = load_static(src, crop=self.L.get("crop"))
        return im.width(), im.height()

    def _image_frame(self, lt):
        """Premultiplied RGBA array of the card/texture image at layer time lt (animated GIFs advance)."""
        from .images import frame_count, load_anim, load_static
        src = self.L["image"]
        if self.anim_tex is None:
            self.anim_tex = load_anim(src) if frame_count(src) > 1 else False
        if self.anim_tex:
            im = self.anim_tex.image(lt * float(self.L.get("speed", 1.0)))
        else:
            im = load_static(src, crop=self.L.get("crop"))
        from .images import downscale
        im = downscale(im, 2048)
        return im.toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)

    # ---------------------------------------------------------- GPU upload (lazy, in the render process)
    def _upload(self):
        if self.meshes is not None or self.card is not None and "gpu" in self.card:
            return
        if self.kind == "mesh":
            L = self.L
            override = L.get("color")
            self.tex_override = None
            if self.tex_src:
                if L.get("video"):
                    from .draw import VideoReader
                    from .util import parse_time
                    info = L["_vinfo"]
                    trim = L.get("trim") or [0, None]
                    vin = parse_time(trim[0]) or 0.0
                    vout = parse_time(trim[1]) if len(trim) > 1 and trim[1] is not None else info["duration"]
                    tw = min(1280, info["width"])
                    th = int(tw * info["height"] / info["width"]) // 2 * 2
                    self.video = VideoReader(L["video"], tw, th, self.R.fps, "stretch", vin, vout,
                                             float(L.get("speed", 1.0)), bool(L.get("video_loop", True)))
                    self.R.readers.append(self.video)
                    self.tex_override = _texture(np.full((th, tw, 4), 255, np.uint8))
                else:
                    arr = self._image_frame(0.0)
                    self.tex_override = _texture(_unpremul(arr))
            self.meshes = [GpuMesh(m) for m in self.src_meshes]
            if self.talk_meshes is not None:
                self.talk_gpu = [GpuMesh(m) for m in self.talk_meshes]
            self.override_color = override
        else:
            c = self.card
            ctx = gl()
            quad = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, -.5], [.5, .5], [-.5, .5]], "f4")
            vbo = ctx.buffer(quad.tobytes())
            vao = ctx.vertex_array(program("card"), [(vbo, "2f", "in_xy")])
            c["gpu"] = {"vbo": vbo, "vao": vao, "col": _texture(c["col"]), "shape": _texture(c["shape"], mip=True)}

    def _update_texture(self, lt):
        L = self.L
        if self.video is not None:
            fr = self.video.frame(int(round(lt * self.R.fps)))
            if fr is None:
                return
            tex = self.tex_override if self.kind == "mesh" else self.card["gpu"]["col"]
            if fr.shape[1] != tex.width or fr.shape[0] != tex.height:
                return
            tex.write(np.ascontiguousarray(fr).tobytes())
            tex.build_mipmaps()
            return
        if L.get("image") and self.anim_tex:
            i = self.anim_tex.index(lt * float(L.get("speed", 1.0)))
            if i == self._tex_frame:
                return
            self._tex_frame = i
            arr = self._image_frame(lt)
            if self.kind == "mesh":
                self.tex_override.write(_unpremul(arr).tobytes())
                self.tex_override.build_mipmaps()
            else:
                g = self.card["gpu"]
                g["col"].write(arr.tobytes())
                g["col"].build_mipmaps()
                g["shape"].write(_shape_map(arr[..., 3].astype(np.float32) / 255, self.card["bevel"]).tobytes())
                g["shape"].build_mipmaps()

    # ---------------------------------------------------------- per frame
    def size(self, P):
        if self.kind == "card":
            return (self.card["w"], self.card["h"])
        s = float(P("size", 500))
        ext = (self.hi - self.lo) / 2 / self.extent * s
        return (float(ext[0]) * 2 * 1.0, float(ext[1]) * 2 * 1.0)

    def model_matrix(self, P, lt, st):
        L = self.L
        rx = float(P("rx", self.def_rx) or 0) + st.rx
        ry = float(P("ry", self.def_ry) or 0) + st.ry
        rz = float(P("rz", 0) or 0)
        spin = L.get("spin", 0) or 0
        sv = [0.0, float(spin), 0.0] if isinstance(spin, (int, float)) else [float(x) for x in (list(spin) + [0, 0, 0])[:3]]
        S = rot_y(math.radians(sv[1] * lt)) @ rot_x(math.radians(-sv[0] * lt)) @ rot_z(math.radians(-sv[2] * lt))
        if self.kind == "card":
            N = np.eye(4)
            yb = -self.card["h"] / 2
        else:
            k = float(P("size", 500)) / 2 / self.extent
            N = scale3(k, k, k) @ translate(*(-self.center))
            yb = float(self.lo[1] - self.center[1]) * k
        e = self._talk_env()
        if e > 0 and self.talk_meshes is None:  # no mouth-open model: squash-bounce on the base, like images
            N = translate(0, yb, 0) @ scale3(1 - 0.03 * e, 1 + 0.06 * e, 1 - 0.03 * e) @ translate(0, -yb, 0) @ N
        return orient(rx, ry, rz) @ S @ N

    def _talk_env(self):
        talk = self.L.get("talk", bool(self.L.get("_model_talk")))
        if not talk:
            return 0.0
        who = self.L.get("speaker") or (talk if isinstance(talk, str) else "*")
        return float(self.R.env(who, self.R.t))

    def _frame(self, P, lt, st):
        """Camera + projected rect (px, y up) for this frame; cached so bounds() and draw() share it."""
        key = (lt, id(st), st.rx, st.ry)
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        L = self.L
        M = self.model_matrix(P, lt, st)
        corners = np.array([[x, y, z, 1.0] for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1])
                            for z in (self.lo[2], self.hi[2])])
        if self.kind == "mesh":
            k = float(P("size", 500)) / 2 / self.extent
            Nm = scale3(k, k, k) @ translate(*(-self.center))
            rad = float(np.linalg.norm((Nm @ corners.T).T[:, :3], axis=1).max())
        else:
            rad = float(np.linalg.norm(corners[:, :3], axis=1).max())
        fov = max(1.0, min(120.0, float(P("fov", 30))))
        D = rad / math.tan(math.radians(fov) / 2) + rad * 0.05  # camera distance: bounding sphere fills the fov
        MV = translate(0, 0, -D) @ M
        pc = (MV @ corners.T).T
        zc = -pc[:, 2]
        res = None
        if not (zc <= 1e-3).any():
            sx, sy = pc[:, 0] * D / zc, pc[:, 1] * D / zc
            pad = 3.0 + (float(L.get("outline", 0) or 0))
            res = (MV, D, zc, float(sx.min()) - pad, float(sx.max()) + pad, float(sy.min()) - pad, float(sy.max()) + pad)
        self._last = (key, res)
        return res

    def bounds(self, P, lt, st):
        """Local (y-down) rect this frame covers, so opacity/shadow layers stay small."""
        f = self._frame(P, lt, st)
        if f is None:
            return None
        _, _, _, x0, x1, y0, y1 = f
        return skia.Rect.MakeLTRB(x0, -y1, x1, -y0)

    def draw(self, c, lt, st, P):
        L = self.L
        R = self.R
        f = self._frame(P, lt, st)
        if f is None:
            return
        MV, D, zc, x0, x1, y0, y1 = f
        self._D = D
        # resolution: canvas scale, quantized so FBOs and textures are reused frame to frame
        m = c.getTotalMatrix()
        s_raw = math.sqrt(abs(m.getScaleX() * m.getScaleY() - m.getSkewX() * m.getSkewY())) or R.scale
        s = next((v for v in SCALE_STEPS if v >= s_raw * 0.97), SCALE_STEPS[-1])
        # fast path: canvas is plain scale+translate at exactly our render scale -> snap the frustum to whole
        # device pixels and blit 1:1 (a resampled draw of the readback costs ~10x more in skia)
        blit = m.isScaleTranslate() and abs(m.getScaleX() - s) < 1e-4 and abs(m.getScaleY() - s) < 1e-4
        if blit:
            tx, ty = m.getTranslateX(), m.getTranslateY()
            dl, dt = math.floor(tx + x0 * s), math.floor(ty - y1 * s)
            x0, y1 = (dl - tx) / s, -(dt - ty) / s
        pw, ph = int(math.ceil((x1 - x0) * s)), int(math.ceil((y1 - y0) * s))
        if pw < 2 or ph < 2:
            return
        lim = 4096
        if pw > lim or ph > lim:
            k = lim / max(pw, ph)
            s *= k
            blit = False
            pw, ph = min(lim, int(pw * k)), min(lim, int(ph * k))
        x1, y0 = x0 + pw / s, y1 - ph / s
        near = max(1e-2, float(zc.min()) * 0.98)
        far = float(zc.max()) * 1.02 + 1
        # y flipped so GL's bottom-up rows read back top-down
        proj = np.diag([1.0, -1.0, 1.0, 1.0]) @ frustum(x0 * near / D, x1 * near / D, y0 * near / D, y1 * near / D, near, far)
        img, arr = self._render(proj, MV, pw, ph, lt, P, s)
        paint = skia.Paint(AntiAlias=True)
        if L.get("outline"):
            from .images import outline_filter
            paint.setImageFilter(outline_filter(float(L["outline"]) * (s if blit else 1.0), L.get("outline_color", "#ffffff")))
        c.save()
        if blit:
            c.resetMatrix()
            if L.get("shadow"):
                self._draw_shadow(c, arr, s, L["shadow"], dl, dt, 1.0)
            c.drawImage(img, dl, dt, skia.SamplingOptions(skia.FilterMode.kNearest), paint)
        else:
            if L.get("shadow"):
                self._draw_shadow(c, arr, s, L["shadow"], x0, -y1, 1.0 / s)
            c.drawImageRect(img, skia.Rect.MakeLTRB(x0, -y1, x1, -y0), skia.SamplingOptions(skia.FilterMode.kLinear), paint)
        c.restore()

    def _lights(self, prog, P):
        L = self.L
        lt = L.get("light", "studio")
        if isinstance(lt, (list, tuple)):
            base = list(LIGHTS["studio"])
            base[0] = tuple(lt)
        else:
            base = list(LIGHTS[lt])
        kd = np.array(base[0], float)
        kd /= np.linalg.norm(kd) + 1e-9
        fd = np.array(base[2], float)
        fd /= np.linalg.norm(fd) + 1e-9
        amb = float(L.get("ambient", 1.0))
        setu(prog, "key_dir", tuple(kd))
        setu(prog, "key_col", tuple(v * float(L.get("light_power", 1.0)) for v in base[1]))
        setu(prog, "fill_dir", tuple(fd))
        setu(prog, "fill_col", base[3])
        setu(prog, "sky", tuple(v * amb for v in base[4]))
        setu(prog, "ground", tuple(v * amb for v in base[5]))
        setu(prog, "rim_k", float(L.get("rim", base[6])))

    def _render(self, proj, MV, pw, ph, lt, P, s=1.0):
        import moderngl
        ctx = gl()
        self._upload()
        self._update_texture(lt)
        ms, res = _targets.get(pw, ph)
        ms.use()
        ms.viewport = (0, 0, pw, ph)
        ms.clear(0.0, 0.0, 0.0, 0.0, depth=1.0, viewport=(0, 0, pw, ph))
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)
        mvp = proj @ MV
        nmat = np.linalg.inv(MV[:3, :3]).T
        L = self.L
        shading = self._shading
        if self.kind == "mesh":
            prog = program("mesh")
            self._lights(prog, P)
            setu(prog, "mvp", mvp)
            setu(prog, "mv", MV)
            setu(prog, "nmat", nmat)
            setu(prog, "tex", 0)
            wire = L.get("wireframe")
            ctx.wireframe = bool(wire)
            gms = self.talk_gpu if self.talk_gpu is not None and self._talk_env() > 0.2 else self.meshes
            opaque = [g for g in gms if g.mat.get("alpha") != "blend"]
            blended = [g for g in gms if g.mat.get("alpha") == "blend"]
            for group, is_blend in ((opaque, False), (blended, True)):
                if is_blend and group:
                    ctx.enable(moderngl.BLEND)
                    ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
                    ctx.depth_mask = False
                for g in group:
                    mat = g.mat
                    col = P("color", None) if self.override_color is not None else None
                    if col is not None:
                        base = srgb_lin(col)
                    elif self.tex_override is not None:
                        base = (1.0, 1.0, 1.0, 1.0)
                    elif self.prim is not None:
                        base = srgb_lin(self.def_color)
                    else:
                        base = tuple(mat.get("color", (0.8, 0.8, 0.8, 1.0)))
                    if L.get("tint"):
                        t = srgb_lin(L["tint"])
                        base = tuple(a * b for a, b in zip(base, t))
                    tex = self.tex_override if self.tex_override is not None else (g.tex if col is None else None)
                    if mat.get("no_image") and self.tex_override is not None:
                        tex = None
                        base = srgb_lin(col or self.def_color)
                    if isinstance(wire, str):
                        base = srgb_lin(wire)
                    setu(prog, "base", tuple(float(x) for x in base))
                    setu(prog, "has_tex", 1 if tex is not None else 0)
                    if tex is not None:
                        tex.use(0)
                    dm = self.def_metal if self.prim is not None else mat.get("metal", 0.0)
                    dr = self.def_rough if self.prim is not None else mat.get("rough", 0.6)
                    if tex is not None and self.tex_override is not None and self.prim == "coin" and "metal" not in L:
                        dm = 0.25  # a picture on a coin face should stay readable
                    setu(prog, "metal", float(P("metal", dm)))
                    setu(prog, "rough", float(max(0.02, min(1.0, float(P("rough", dr))))))
                    em = L.get("glow")
                    setu(prog, "emissive", tuple(srgb_lin(em)[:3]) if em else tuple(mat.get("emissive", (0, 0, 0))))
                    sh = 3 if (wire or mat.get("unlit")) else shading
                    setu(prog, "shading", sh)
                    setu(prog, "flat_n", 1 if (shading == 1 or (g.flat and shading != 3)) else 0)
                    setu(prog, "alpha_cut", float(mat.get("cutoff", 0.5)) if mat.get("alpha") == "mask" else -1.0)
                    setu(prog, "blend", 1 if is_blend else 0)
                    setu(prog, "opacity", 1.0)
                    g.vao.render(moderngl.TRIANGLES)
            ctx.wireframe = False
            ctx.depth_mask = True
            ctx.disable(moderngl.BLEND)
        else:
            cd = self.card
            g = cd["gpu"]
            prog = program("card")
            self._lights(prog, P)
            setu(prog, "mvp", mvp)
            setu(prog, "mv", MV)
            setu(prog, "nmat", nmat)
            depth = float(P("depth", cd["depth"]))
            # slices: one per ~0.75 output px of the depth as it appears on screen right now (a frontal card
            # needs few, a card seen edge-on needs many) so the sides read as solid at any angle
            nsl = 1
            if depth > 0.01:
                ext = 0.0
                for x in (-cd["w"] / 2, cd["w"] / 2):
                    for y in (-cd["h"] / 2, cd["h"] / 2):
                        a = MV @ np.array([x, y, depth / 2, 1.0])
                        b = MV @ np.array([x, y, -depth / 2, 1.0])
                        pa, pb = a[:2] * self._D / -a[2], b[:2] * self._D / -b[2]
                        ext = max(ext, float(np.hypot(*(pa - pb))))
                nsl = int(max(4, min(256, math.ceil(ext * s / 0.75) + 2)))
            setu(prog, "dims", (cd["w"], cd["h"], depth if nsl > 1 else 0.0))
            setu(prog, "nsl", nsl)
            setu(prog, "bevel", float(min(cd["bevel"], depth / 2)) if nsl > 1 else 0.0)
            side = L.get("side_color")
            side_tex = self.side_tex and not side
            setu(prog, "side_col", tuple(srgb_lin(side or self.def_side or "#888888")[:3]))
            setu(prog, "side_tex", 1 if side_tex else 0)
            setu(prog, "side_k", float(L.get("side_shade", 0.7)))
            tint = srgb_lin(L["tint"])[:3] if L.get("tint") else (1.0, 1.0, 1.0)
            setu(prog, "tint", tuple(tint))
            setu(prog, "metal", float(P("metal", 0.0)))
            setu(prog, "rough", float(max(0.02, min(1.0, float(P("rough", 0.45))))))
            em = L.get("glow")
            setu(prog, "emissive", tuple(srgb_lin(em)[:3]) if em else (0.0, 0.0, 0.0))
            setu(prog, "shading", shading if shading != 1 else 0)
            setu(prog, "colmap", 0)
            setu(prog, "shapemap", 1)
            g["col"].use(0)
            g["shape"].use(1)
            g["vao"].render(moderngl.TRIANGLES, instances=nsl)
        ctx.copy_framebuffer(res, ms)
        buf = res.read(viewport=(0, 0, pw, ph), components=4, alignment=1)
        arr = np.frombuffer(buf, np.uint8).reshape(ph, pw, 4)
        return skia.Image.fromarray(arr, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType), arr

    def _draw_shadow(self, c, arr, s, spec, left, top, unit):
        """Soft drop shadow from the rendered alpha, blurred at low resolution in numpy (skia's CPU image
        filters cost ~30 ms per layer at this size; this is ~1 ms). (left, top) = where arr's top-left pixel
        goes on c; unit = canvas units per arr pixel."""
        sd = spec if isinstance(spec, dict) else {}
        blur = float(sd.get("blur", 16))
        dx, dy = float(sd.get("dx", 0)), float(sd.get("dy", 10))
        k = max(1, int(round(blur * s / 3)))
        a = arr[::k, ::k, 3].astype(np.float32) / 255.0
        sig = max(0.5, blur * s / k)
        pad = int(math.ceil(sig * 3)) + 1
        a = np.pad(a, pad)
        r = max(1, int(round((math.sqrt(12 * sig * sig / 3 + 1) - 1) / 2)))
        for ax in (0, 1):
            for _ in range(3):
                a = _box(a, r, ax)
        # alpha-only mask tinted by the paint: ~3x cheaper for skia to upscale than an RGBA image
        im = skia.Image.fromarray(np.ascontiguousarray((np.clip(a, 0, 1) * 255).astype(np.uint8)),
                                  colorType=skia.kAlpha_8_ColorType)
        from .draw import sk
        u = k * unit  # canvas units per shadow pixel
        off = s * unit  # design px -> canvas units
        c.drawImageRect(im, skia.Rect.MakeXYWH(left + dx * off - pad * u, top + dy * off - pad * u,
                                               a.shape[1] * u, a.shape[0] * u),
                        skia.SamplingOptions(skia.FilterMode.kLinear), skia.Paint(Color=sk(sd.get("color", "#000000aa"))))


def _box(a, r, axis):
    """Box filter of radius r along one axis (same size, zero outside)."""
    n = a.shape[axis]
    pw = [(0, 0), (0, 0)]
    pw[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pw), axis=axis)
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def _darker(c, k):
    r, g, b, a = rgba(c)
    return "#%02x%02x%02x" % (int(r * k), int(g * k), int(b * k))


def _unpremul(arr):
    a = arr[..., 3:4].astype(np.float32)
    rgb = np.where(a > 0, arr[..., :3].astype(np.float32) * 255.0 / np.maximum(a, 1), 0)
    return np.concatenate([np.clip(rgb, 0, 255).astype(np.uint8), arr[..., 3:4]], 2)


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a float [0,1] map using skia; returns float32 [0,1]."""
    if sigma <= 0.05:
        return a.astype(np.float32)
    h, w = a.shape
    g = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    rgba_ = np.repeat(g[..., None], 4, 2)
    im = skia.Image.fromarray(np.ascontiguousarray(rgba_), colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    surf = skia.Surface(w, h)
    cv = surf.getCanvas()
    cv.clear(skia.Color(0, 0, 0, 0))
    cv.drawImage(im, 0, 0, skia.SamplingOptions(), skia.Paint(ImageFilter=skia.ImageFilters.Blur(sigma, sigma, skia.TileMode.kDecal)))
    out = surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    return out[..., 3].astype(np.float32) / 255.0


def _shape_map(alpha: np.ndarray, bevel_tex_px: float) -> np.ndarray:
    """RG = outward edge normal (texture space), B = bevel profile (blurred alpha), A = alpha."""
    prof = _blur(alpha, bevel_tex_px / 2.05) if bevel_tex_px > 0.5 else alpha
    sm = _blur(alpha, 1.6)
    gy, gx = np.gradient(sm)
    n = np.stack([-gx, -gy], -1)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(ln > 1e-6, n / np.maximum(ln, 1e-6), 0.0)
    out = np.empty(alpha.shape + (4,), np.uint8)
    out[..., 0] = ((n[..., 0] * 0.5 + 0.5) * 255).astype(np.uint8)
    out[..., 1] = ((n[..., 1] * 0.5 + 0.5) * 255).astype(np.uint8)
    out[..., 2] = (np.clip(prof, 0, 1) * 255).astype(np.uint8)
    out[..., 3] = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    return out
