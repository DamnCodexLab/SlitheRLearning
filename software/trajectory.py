from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from envs.curriculum import CurriculumEnv


def record_epoch(model, directory, epoch, seed=123, stage=6, env_kwargs=None):
    """Record one fixed scenario independently of the evaluation episodes."""
    path = Path(directory) / 'videos' / f'epoch_{epoch:03d}.mp4'
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = 20
    with CurriculumEnv(**dict(dict(stage=stage, randomize=True), **(env_kwargs or {}))) as env, imageio.get_writer(
        str(path), fps=fps, codec='libx264', pixelformat='yuv420p'
    ) as video:
        obs, _ = env.reset(seed=seed)
        sim, arena = env.sim, env.arena

        def pixels(xy):
            return np.rint(xy * [480, -480] + [60, 800]).astype(int).tolist()

        base = Image.new('RGB', (960, 864), '#f4f7fb')
        draw = ImageDraw.Draw(base)
        font = ImageFont.load_default(size=23)
        small = ImageFont.load_default(size=17)
        ink, blue, orange = '#172635', '#176391', '#e35616'
        draw.text((60, 14), f'Stage {stage}    /    Epoch {epoch:03d}    /    Seed {seed}', ink, font)
        draw.rectangle((60, 80, 900, 800), 'white', ink, 2)
        for x in range(0, 176, 25):
            draw.text((60 + x * 4.8, 816), str(x), ink, small, anchor='mt')
        for y in range(0, 151, 25):
            draw.text((48, 800 - y * 4.8), str(y), ink, small, anchor='rm')
        draw.text((920, 816), 'cm', ink, small)
        for segment in arena.lines:
            draw.line([tuple(p) for p in pixels(segment)], 'black', round(arena.width * 480))
        goal = pixels(arena.goal)
        draw.circle(goal, arena.radius * 480, '#b6efd6', '#148052', 3)
        draw.circle(goal, 4, '#148052')
        trail = []

        def frame(status):
            image = base.copy()
            draw = ImageDraw.Draw(image)
            body = [tuple(p) for p in pixels(sim.get_positions())]
            trail.append(body[0])
            if len(trail) > 1:
                draw.line(trail, orange, 4)
            draw.line(body, blue, 13, joint='curve')
            for point in body[1:]:
                draw.circle(point, 10, blue, 'white', 2)
            draw.circle(body[0], 11, orange, 'white', 2)
            draw.text((900, 14), f'{sim.time:.2f} s    /    {status}', ink, font, anchor='rt')
            draw.text((60, 48), 'Head path', orange, small)
            draw.text((175, 48), 'Body', blue, small)
            draw.text((245, 48), 'Goal', '#148052', small)
            return np.asarray(image)

        check_end = sim.on_physics

        def capture():
            done = check_end()
            if not done and sim.time + 1e-9 >= len(trail) / fps:
                video.append_data(frame('Running'))
            return done

        sim.on_physics = capture
        video.append_data(frame('Running'))
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, timeout, info = env.step(action)
            if done or timeout:
                last = frame(info['reason'] or 'timeout')
                for _ in range(fps):
                    video.append_data(last)
                break
    return path
