"""Interactive MuJoCo viewer for the first recorded trial from validate.py."""
import argparse
import json
import math
from pathlib import Path
import time
import traceback

import glfw
import mujoco as mj
import numpy as np

from mjcf_io import load_scene


def play(folder):
    results = json.loads((folder / 'results.json').read_text(encoding='utf-8'))
    trial = results['trials'][0]
    with np.load(folder / 'trace.npz') as f:
        t, q, tilt, feet, ball, base = [f[k].copy() for k in
            ('times', 'qpos', 'tilt_deg', 'feet_on_support', 'ball_xyz', 'base_xyz')]
    m = load_scene(folder / 'scene.xml')
    d = mj.MjData(m)
    assert q.shape == (len(t), m.nq) and np.isfinite(q).all()
    end = float(t[-1])
    threshold = trial['survival_s']
    fail = not trial['success']
    if not glfw.init():
        raise RuntimeError('GLFW initialization failed.')
    glfw.window_hint(glfw.SAMPLES, 4)
    win = glfw.create_window(1100, 680, 'Go2  |  MuJoCo 本机回放   ·   空格 暂停或重播   ·   R 重新开始   ·   1/2/3 调速', None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError('Window creation failed.')
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_150.value)
    scn = mj.MjvScene(m, maxgeom=1200)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 105., -14., 2.85
    cursor, speed, paused, hud, last = 0., 1., False, True, None

    def on_key(w, key, scan, action, mods):
        nonlocal cursor, paused, speed, hud
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            paused = True
            cursor = min(end, max(0., cursor + (.02 if key == glfw.KEY_RIGHT else -.02)))
        elif action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            if key == glfw.KEY_SPACE:
                if cursor >= end:
                    cursor, paused = 0., False
                else:
                    paused = not paused
            if key == glfw.KEY_R:
                cursor, paused = 0., False
            if key == glfw.KEY_H:
                hud = not hud
            if key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3):
                speed = (.25, .5, 1.)[key - glfw.KEY_1]

    def zoom(w, x, y):
        cam.distance = float(np.clip(cam.distance * math.exp(-.09*y), 1.0, 7.))

    def move(w, x, y):
        nonlocal last
        prev, last = last, (x, y)
        if prev and glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT):
            h = max(1, glfw.get_window_size(w)[1])
            mj.mjv_moveCamera(m, mj.mjtMouse.mjMOUSE_ROTATE_V, (x-prev[0])/h,
                              (y-prev[1])/h, scn, cam)

    glfw.set_key_callback(win, on_key)
    glfw.set_scroll_callback(win, zoom)
    glfw.set_cursor_pos_callback(win, move)
    stamp = time.perf_counter()
    shown = False
    try:
        while not glfw.window_should_close(win):
            glfw.poll_events()
            now = time.perf_counter()
            if not paused and shown:
                cursor = min(end, cursor + speed * min(.1, now - stamp))
            stamp = now
            if cursor >= end and not paused:
                paused = True
                print('Replay complete. SPACE to play again.', flush=True)
            i = max(0, int(np.searchsorted(t, cursor + 1e-8, side='right')) - 1)
            d.qpos[:] = q[i]
            d.time = float(t[i])
            mj.mj_forward(m, d)
            cam.lookat[:2] = (base[i, :2] + ball[i, :2]) * .5
            cam.lookat[2] = .70
            w, h = glfw.get_framebuffer_size(win)
            if w < 2 or h < 2:
                glfw.wait_events_timeout(.1)
                continue
            rect = mj.MjrRect(0, 0, w, h)
            mj.mjv_updateScene(m, d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL.value, scn)
            mj.mjr_render(rect, scn, ctx)
            if hud:
                status = 'PAUSED' if paused else 'REPLAY'
                state = f'Failed at {threshold:.2f} s' if fail and t[i]+1e-7 >= threshold else 'On trial'
                if not fail and cursor >= end:
                    state = 'Completed'
                label = f"Go2  /  MuJoCo    {status}    {speed:g}x    |    seed {trial['seed']}"
                metrics = f'{t[i]:05.2f} s     Tilt {tilt[i]:.1f} deg     Feet on ball {feet[i]}     {state}'
                mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_TOPLEFT, rect, label, '', ctx)
                mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_TOPRIGHT, rect, metrics, '', ctx)
                controls = 'SPACE  Pause / replay     R  Restart     1/2/3  Speed     Arrows  Step     H  Hide'
                if w > 800:
                    mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_BOTTOMLEFT, rect, controls, '', ctx)
                mj.mjr_rectangle(mj.MjrRect(0, 0, max(1, round(w*cursor/end)), 5), .1, .8, .72, 1.)
                if fail:
                    mj.mjr_rectangle(mj.MjrRect(round(w*threshold/end)-2, 0, 4, 11), 1., .46, .24, 1.)
            glfw.swap_buffers(win)
            if not shown:
                print(f'MuJoCo rendered first frame. {len(t)} recorded poses, {end:.2f} seconds.', flush=True)
                shown = True
                stamp = time.perf_counter()
            if paused:
                glfw.wait_events_timeout(.06)
    finally:
        ctx.free()
        glfw.destroy_window(win)
        glfw.terminate()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    try:
        play(args.folder)
    except Exception:
        traceback.print_exc()
        raise
