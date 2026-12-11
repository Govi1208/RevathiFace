"""Build a 180-frame colour turn from the supplied portrait GIF."""
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from colors import NOSE_STUD_REMOVE, SCALE, tint_map
from decor import OUT_H, OUT_W, decorate
from landmarks import matched

HERE = Path(__file__).parent
WIDTH, HEIGHT, FRAME_COUNT = 436, 546, 180
SOURCE = HERE / "Wireframe Portrait Turntable Animation.gif"
CROP_BOTTOM = 507
CAPTION_TOP = 478


def load_views():
    gif = Image.open(SOURCE)
    if gif.n_frames != 10:
        raise ValueError(f"Expected 10 portrait views, found {gif.n_frames}")

    views = []
    for index in range(gif.n_frames):
        gif.seek(index)
        image = gif.convert("L").crop((0, 0, gif.width, CROP_BOTTOM))
        image.paste(255, (0, CAPTION_TOP, image.width, image.height))
        scale = min(WIDTH / image.width, HEIGHT / image.height)
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
        canvas = Image.new("L", (WIDTH, HEIGHT), 255)
        canvas.paste(image, ((WIDTH - size[0]) // 2, (HEIGHT - size[1]) // 2))
        removed = NOSE_STUD_REMOVE.get(index, [])
        if removed:
            pixels = np.asarray(canvas).copy()
            mask = np.zeros_like(pixels)
            for x, y in removed:
                centre = (round(x / 2 + 40), round(y / 2 + 60))
                cv2.circle(mask, centre, 6, 255, -1, cv2.LINE_AA)
            canvas = Image.fromarray(cv2.inpaint(pixels, mask, 3, cv2.INPAINT_TELEA))
        views.append(np.asarray(canvas))
    return views


def thin_plate_kernel(points, controls):
    distance2 = ((points[:, None] - controls[None]) ** 2).sum(-1) / 1e4
    return 0.5 * distance2 * np.log(distance2 + 1e-12)


def pose_maps(target, source):
    count = len(target)
    affine = np.c_[np.ones(count), target / 100]
    system = np.zeros((count + 3, count + 3))
    system[:count, :count] = thin_plate_kernel(target, target) + 0.08 * np.eye(count)
    system[:count, count:] = affine
    system[count:, :count] = affine.T
    coefficients = np.linalg.solve(
        system,
        np.r_[source - target, np.zeros((3, 2))],
    )

    grid_y, grid_x = np.mgrid[0:HEIGHT:4, 0:WIDTH:4].astype(np.float32)
    grid = np.c_[grid_x.ravel(), grid_y.ravel()]
    displacement = thin_plate_kernel(grid, target) @ coefficients[:count]
    displacement += np.c_[np.ones(len(grid)), grid / 100] @ coefficients[count:]
    displacement = displacement.reshape(*grid_x.shape, 2).astype(np.float32)
    displacement = cv2.resize(displacement, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    displacement = cv2.warpAffine(
        displacement,
        np.float32([[1, 0, -1.5], [0, 1, -1.5]]),
        (WIDTH, HEIGHT),
        borderMode=cv2.BORDER_REPLICATE,
    )

    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    return xx + displacement[..., 0], yy + displacement[..., 1]


def warp(image, maps, border=255):
    return cv2.remap(image, *maps, cv2.INTER_CUBIC, borderValue=(border,) * 3)


def visible_change(first, second):
    visible = (np.minimum(first, second) < 245).astype(np.uint8) * 255
    return cv2.mean(cv2.absdiff(first, second), visible)[0]


def blend_view_details(first, second, progress):
    first = first.astype(np.float32)
    second = second.astype(np.float32)
    low_first = cv2.GaussianBlur(first, (0, 0), 3.0)
    low_second = cv2.GaussianBlur(second, (0, 0), 3.0)
    detail = (first - low_first) * (1 - progress) + (second - low_second) * progress
    blended = low_first * (1 - progress) + low_second * progress + detail
    return np.clip(blended, 0, 255).astype(np.uint8)


def interpolate_segment(first, second, tint_a, tint_b, points_a, points_b, intervals,
                        blend_window=(0.3, 0.7)):
    frames, tints = [first], [tint_a]
    for step in range(1, intervals):
        progress = step / intervals
        target = points_a * (1 - progress) + points_b * progress
        maps_a = pose_maps(target, points_a)
        maps_b = pose_maps(target, points_b)
        # Shapes move evenly; the picture changes over quickly in the middle,
        # so few frames show both views at once.
        blend_start, blend_end = blend_window
        change = np.clip((progress - blend_start) / (blend_end - blend_start), 0, 1)
        change = float(change * change * (3 - 2 * change))
        frames.append(blend_view_details(warp(first, maps_a), warp(second, maps_b), change))
        tints.append(cv2.addWeighted(warp(tint_a, maps_a, SCALE), 1 - change,
                                     warp(tint_b, maps_b, SCALE), change, 0))
    frames.append(second)
    tints.append(tint_b)
    changes = [visible_change(a, b) for a, b in zip(frames, frames[1:])]
    return max(changes), frames, tints


def build_frames(views):
    edge = np.float32(
        [(x, y) for x in np.linspace(0, WIDTH - 1, 8) for y in (0, HEIGHT - 1)]
        + [(x, y) for y in np.linspace(0, HEIGHT - 1, 8) for x in (0, WIDTH - 1)]
    )
    pairs = []
    for pair in range(len(views) - 1):
        points_a, points_b = matched(pair, pair + 1)
        pairs.append((np.vstack((points_a, edge)), np.vstack((points_b, edge))))
        print(f"view {pair + 1} to {pair + 2}: {len(points_a)} matched points")

    intervals_per_pair = [20, 20, 20, 20, 20, 20, 20, 20, 19]
    offsets = [0]
    for intervals in intervals_per_pair:
        offsets.append(offsets[-1] + intervals)
    if offsets[-1] != FRAME_COUNT - 1:
        raise ValueError(f"Per-view intervals must add up to {FRAME_COUNT - 1}")
    print("intervals per view:", intervals_per_pair)
    layers = [tint_map(index, view) for index, view in enumerate(views)]
    frames, tints = [views[0]], [layers[0]]
    for pair, (points_a, points_b) in enumerate(pairs):
        intervals = intervals_per_pair[pair]
        peak_change, segment, tinted = interpolate_segment(
            views[pair], views[pair + 1], layers[pair], layers[pair + 1], points_a, points_b, intervals,
            blend_window=(0.1, 0.4) if pair == 0 else (0.3, 0.7),
        )
        frames.extend(segment[1:])
        tints.extend(tinted[1:])
        print(f"view {pair + 1} to {pair + 2}: largest adjacent change {peak_change:.1f}")
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} generated frames, found {len(frames)}")
    keyframes = [offsets[index] for index in (0, 2, 3, 4, 6, 9)]
    positions = [0.0]
    for pair, intervals in enumerate(intervals_per_pair):
        positions.extend(pair + step / intervals for step in range(1, intervals + 1))
    frames = decorate(frames, tints, positions)
    frames[0] = np.fliplr(frames[-1]).copy()
    frames[1] = frames[0].copy()
    return frames, keyframes


def write_gallery(template, paths):
    """Unlinked-from-search gallery page showing every frame, in the site's design."""
    style = template[template.index("<style>"):template.index("</style>") + 8]
    style = style.replace("</style>", """  .grid{width:min(100%,1100px);display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:10px;padding:12px}
  .grid a{display:block;position:relative;border-radius:12px;overflow:hidden;background:linear-gradient(160deg,#fff,#cdeef5);aspect-ratio:540/488}
  .grid img{width:100%;height:100%;object-fit:contain;display:block;mix-blend-mode:multiply}
  .grid span{position:absolute;left:6px;bottom:4px;padding:1px 7px;border-radius:999px;font-size:11px;background:rgba(2,18,25,.7);color:#bff4ff}
  .grid a:hover{outline:2px solid var(--cyan)}
</style>""")
    cells = "\n".join(
        f'<a href="{path}" target="_blank" rel="noopener"><img src="{path}" loading="lazy" decoding="async" '
        f'width="540" height="488" alt="Frame {index + 1}"><span>{index + 1}</span></a>'
        for index, path in enumerate(paths)
    )
    page = f"""<!DOCTYPE html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex,nofollow">
<title>For Revathi - all frames</title>
<link rel="icon" href="data:,">
{style}
<header><span class="badge">{len(paths)} frames</span><h1>For <span>Revathi</span></h1><p>Every frame of the animation. Tap one to open it full size.</p></header>
<main class="grid glass">
{cells}
</main>
<a class="linkbtn" href="index.html">&larr; Back to the animation</a>
<footer>For Revathi &middot; 3D ASCII animation</footer>
"""
    (HERE / "frames.html").write_text(page, encoding="utf-8")


def write_outputs(frames, keyframes):
    angles = np.linspace(-90, 90, FRAME_COUNT).round(1).tolist()
    encoded = []
    output = HERE / "frames"
    output.mkdir(exist_ok=True)

    for index, frame in enumerate(frames):
        picture = Image.fromarray(frame)
        picture.save(output / f"frame_{index + 1:02d}.jpg", quality=92)
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=90)
        encoded.append("data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode())

    gif_frames = [Image.fromarray(frame) for frame in frames + frames[-2:0:-1]]
    gif_frames[0].save(
        HERE / "face_turn.gif",
        save_all=True,
        append_images=gif_frames[1:],
        duration=70,
        loop=0,
    )

    template = (HERE / "page.html").read_text(encoding="utf-8")
    paths = [f"frames/frame_{index + 1:02d}.jpg" for index in range(len(frames))]
    # face.html embeds every frame (works from a single file); index.html loads
    # the frame files by relative path, which is what GitHub Pages serves.
    for filename, sources in (("face.html", encoded), ("index.html", paths)):
        replacements = {
            "__FRAMES__": sources,
            "__ANGLES__": angles,
            "__KEYS__": keyframes,
            "__W__": OUT_W,
            "__H__": OUT_H,
        }
        page = template
        for name, value in replacements.items():
            page = page.replace(name, json.dumps(value))
        (HERE / filename).write_text(page, encoding="utf-8")
    write_gallery(template, paths)
    (HERE / ".nojekyll").write_text("", encoding="utf-8")
    print(f"{len(frames)} frames; face.html, index.html, frames.html and face_turn.gif written")


write_outputs(*build_frames(load_views()))
