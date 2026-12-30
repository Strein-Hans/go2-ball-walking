"""Build a portable, network-free replay of one MuJoCo run. No simulation or OpenGL."""
import base64
from html import escape
import json
from pathlib import Path

import mujoco as mj
import numpy as np


def _encode(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode('ascii')


def _part(verts, faces, body, rgb):
    if len(verts) > 65535:
        raise ValueError('Display mesh exceeds the WebGL 1 index limit')
    a, b, c = verts[faces].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    normals = np.zeros_like(verts)
    for col in faces.T:
        np.add.at(normals, col, area)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    return dict(body=int(body), color=rgb, v=_encode(np.c_[verts, normals], '<f4'),
                f=_encode(faces, '<u2'))


def _display(model, sphere, ball):
    """Reduce visual meshes only. The physics and scoring data stay unchanged."""
    parts = []
    for i in range(model.ngeom):
        j = model.geom_dataid[i]
        if model.geom_group[i] != 2 or model.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
            continue
        start = model.mesh_vertadr[j]
        verts = model.mesh_vert[start:start + model.mesh_vertnum[j]].astype(float)
        start = model.mesh_faceadr[j]
        faces = model.mesh_face[start:start + model.mesh_facenum[j]]
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, model.geom_quat[i])
        verts = verts @ rotation.reshape(3, 3).T + model.geom_pos[i]
        _, keep, remap = np.unique(np.rint(verts / .0028).astype(int), axis=0,
                                   return_index=True, return_inverse=True)
        faces = remap.reshape(-1)[faces]
        a, b, c = faces.T
        faces = faces[(a != b) & (b != c) & (a != c)]
        if len(faces):
            color = model.mat_rgba[model.geom_matid[i], :3]
            rgb = np.maximum(color, [.095, .12, .145]).tolist()
            parts.append(_part(verts[keep], faces, model.geom_bodyid[i], rgb))
    u, v = np.meshgrid(np.arange(80) * np.pi / 40, np.linspace(-np.pi / 2, np.pi / 2, 41))
    vertices = model.geom_size[sphere, 0] * np.stack(
        (np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)), axis=-1).reshape(-1, 3)
    faces = []
    for row in range(40):
        for col in range(80):
            a, b = 80 * row + col, 80 * row + (col + 1) % 80
            faces.extend([[a, b, a + 80], [a + 80, b, b + 80]])
    parts.append(_part(vertices, np.array(faces), ball, [.05, .64, .60]))
    floor = np.array([[-18., -18., 0.], [18., -18., 0.], [18., 18., 0.], [-18., 18., 0.]])
    parts.append(_part(floor, np.array([[0, 1, 2], [0, 2, 3]]), 0, [.15, .19, .24]))
    return parts


def write_replay(engine, trace, stats, out_file):
    """Embed only this run's poses, foot loads and exchange confirmations in one HTML."""
    from mjcf_io import load_scene

    engine, out_file = Path(engine), Path(out_file)
    model = load_scene(engine / 'scene.xml')
    data = mj.MjData(model)
    base = model.body('base').id
    ball = model.body('balance_ball').id
    sphere = model.geom('balance_sphere').id
    times = np.asarray(trace['times'], dtype=float).reshape(-1)
    if not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('Replay needs a nonempty, increasing time axis')
    times = times - times[0]
    n = len(times)

    def read(name, shape):
        a = np.asarray(trace[name])
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'Invalid {name} in replay trace, expected {shape}')
        return a

    qpos = read('qpos', (n, model.nq))
    tilt = read('tilt_deg', (n,))
    loads = read('force_n', (n, 4))
    poses = np.empty((n, model.nbody - 1, 7))
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        poses[i, :, :3] = data.xpos[1:]
        poses[i, :, 3:] = data.xquat[1:]
    for idx, key in [(base, 'base_xyz'), (ball, 'ball_xyz')]:
        np.testing.assert_allclose(poses[:, idx - 1, :3], read(key, (n, 3)), atol=1e-6, rtol=1e-6)
    # Keep floating point translations even for unusually long trials.
    events = [int(end) + 2 for _, end in stats.get('exchange_ticks', ()) if end + 2 < n]
    support = np.packbits((loads > 1).astype('uint8'), axis=1, bitorder='little')
    payload = dict(seed=int(stats['seed']), time=_encode(times, '<f8'),
                   tilt=_encode(tilt, '<f4'), load=_encode(support, 'u1'), events=events,
                   poses=_encode(poses, '<f4'), stride=7 * (model.nbody - 1),
                   base=base, ball=ball, parts=_display(model, sphere, ball),
                   stopped=bool(stats.get('reason') or not stats.get('success', True)))
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    license_path = engine / 'third_party' / 'unitree_go2' / 'LICENSE'
    page = template.replace('__MODEL_LICENSE__', escape(license_path.read_text(encoding='utf-8')))
    page = page.replace('__REPLAY__', json.dumps(payload, separators=(',', ':'), allow_nan=False))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(page, encoding='utf-8')
    return out_file
