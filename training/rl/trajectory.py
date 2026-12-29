from math import ceil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from envs import SnakeEnv

SCALE = 480  # pixels per metre
LEFT, TOP = 60, 80


def record_epoch(model, directory, epoch, seed=48763, stage=5):
    """Record one fixed scenario independently of the evaluation episodes."""
    path = Path(directory) / 'videos' / f'epoch_{epoch:03d}.mp4'
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = 20
    with SnakeEnv(stage, rays=model.observation_space.shape == (83,)) as env, imageio.get_writer(
        str(path), fps=fps, codec='libx264', pixelformat='yuv420p'
    ) as video:
        sim = env.sim
        obs, _ = env.reset(seed=seed)
        arena = env.arena  # the map this episode drew

        width, height = arena.high
        right, bottom = round(LEFT + width * SCALE), round(TOP + height * SCALE)

        def pixels(xy):
            return np.rint(xy * [SCALE, -SCALE] + [LEFT, bottom]).astype(int).tolist()

        # Video codecs need a frame size in multiples of 16.
        size = [ceil(side / 16) * 16 for side in (right + LEFT, bottom + 64)]
        base = Image.new('RGB', size, '#f4f7fb')
        draw = ImageDraw.Draw(base)
        font = ImageFont.load_default(size=23)
        small = ImageFont.load_default(size=17)
        ink, blue, orange = '#172635', '#176391', '#e35616'
        draw.text((LEFT, 14), f'Stage {stage}    /    Epoch {epoch:03d}    /    {env.scene}', ink, font)
        draw.rectangle((LEFT, TOP, right, bottom), 'white', ink, 2)
        for x in range(0, round(width * 100) + 1, 25):
            draw.text((LEFT + x * SCALE / 100, bottom + 16), str(x), ink, small, anchor='mt')
        for y in range(0, round(height * 100) + 1, 25):
            draw.text((LEFT - 12, bottom - y * SCALE / 100), str(y), ink, small, anchor='rm')
        draw.text((right + 20, bottom + 16), 'cm', ink, small)
        for segment in arena.lines:
            draw.line([tuple(p) for p in pixels(segment)], 'black', round(arena.width * SCALE))
        for waypoint in env.route[:-1]:
            draw.circle(pixels(waypoint), 6, orange)
        goal = pixels(env.route[-1])
        draw.circle(goal, arena.radius * SCALE, '#b6efd6', '#148052', 3)
        draw.circle(goal, 4, '#148052')
        trail = []

        def frame(status, xy, time):
            image = base.copy()
            draw = ImageDraw.Draw(image)
            body = [tuple(p) for p in pixels(xy)]
            trail.append(body[0])
            if len(trail) > 1:
                draw.line(trail, orange, 4)
            draw.line(body, blue, 13, joint='curve')
            for point in body[1:]:
                draw.circle(point, 10, blue, 'white', 2)
            draw.circle(body[0], 11, orange, 'white', 2)
            draw.text((right, 14), f'{time:.2f} s    /    {status}', ink, font, anchor='rt')
            draw.text((60, 48), 'Head path', orange, small)
            draw.text((175, 48), 'Body', blue, small)
            draw.text((245, 48), 'Goal', '#148052', small)
            return np.asarray(image)

        def capture():
            if sim.time + 1e-9 >= len(trail) / fps:
                video.append_data(frame('Running', sim.get_positions(), sim.time))

        env.on_running = capture
        video.append_data(frame('Running', sim.get_positions(), sim.time))
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, timeout, info = env.step(action)
            if done or timeout:
                last = frame(info['reason'] or 'timeout', sim.get_positions(), sim.time)
                for _ in range(fps):
                    video.append_data(last)
                break
    return path
