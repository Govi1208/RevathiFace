"""Add colour tidying, a hair flower and its clip to each frame.

Everything here is drawn after the warp, from smooth per-view settings, so the
additions move steadily from frame to frame.
"""
import cv2
import numpy as np

from colors import SCALE, colorize, gamma_of

OUT_W, OUT_H, WORK_H = 540, 488, 575
LEFT = 52  # where the original picture sits on the wider sheet

# One value per source view, 0 (looking left) to 9 (looking right).
FLOWER_X = [366, 362, 352, 318, 216, 104, 82, 84, 82, 84]
FLOWER_Y = [186, 182, 178, 176, 172, 170, 170, 168, 170, 172]
# Behind: how much of a flower tucked behind the head can peek past the hair.
# Front: how far it has come round on to the near side of the hair.
FLOWER_BEHIND = [1, 1, 0.9, 0, 0, 0, 0, 0, 0, 0]
FLOWER_FRONT = [0, 0, 0, 0, 0, 0, 0.8, 1, 1, 1]


def at_view(values, view):
    view = float(np.clip(view, 0, len(values) - 1))
    index = min(int(view), len(values) - 2)
    t = view - index
    p0, p1, p2, p3 = (
        float(values[max(0, index - 1)]),
        float(values[index]),
        float(values[index + 1]),
        float(values[min(len(values) - 1, index + 2)]),
    )
    delta = p2 - p1
    m1 = (p2 - p0) / 2 if index else delta
    m2 = (p3 - p1) / 2 if index + 2 < len(values) else delta
    if delta * (p1 - p0) <= 0:
        m1 = 0
    if delta * (p3 - p2) <= 0:
        m2 = 0
    t2, t3 = t * t, t * t * t
    value = ((2 * t3 - 3 * t2 + 1) * p1 + (t3 - 2 * t2 + t) * m1
             + (-2 * t3 + 3 * t2) * p2 + (t3 - t2) * m2)
    return float(np.clip(value, min(p1, p2), max(p1, p2)))


def cloth_top(tint, column):
    """First row in a column where the kurta starts."""
    cloth = np.abs(tint[300:500, column].astype(int) - gamma_of("cloth")).sum(-1) < 12
    rows = np.convolve(cloth, np.ones(8), "valid") >= 8
    return 300 + int(np.argmax(rows)) if rows.any() else 440


def picture_sides(grey):
    columns = np.where((grey[470:500] < 235).any(0))[0]
    return int(columns[0]) + 1, int(columns[-1]) - 1


def smooth(values, spread=4.0):
    padded = np.pad(np.float32(values), 12, mode="edge")[:, None]
    return cv2.GaussianBlur(padded, (1, 25), sigmaX=0, sigmaY=spread)[12:-12, 0]


def flower_sprite(size=480):
    """A yellow chrysanthemum, drawn large and scaled down when placed."""
    sprite = np.zeros((size, size, 4), np.uint8)
    centre = size / 2
    random = np.random.default_rng(3)
    for ring, (length, count) in enumerate([(0.48, 26), (0.39, 22), (0.30, 18), (0.21, 14), (0.12, 10)]):
        for angle in np.linspace(0, 360, count, endpoint=False) + ring * 9 + random.uniform(-5, 5, count):
            reach = length * size * random.uniform(0.9, 1.04)
            turn = np.radians(angle)
            middle = (int(centre + np.cos(turn) * reach * 0.52), int(centre + np.sin(turn) * reach * 0.52))
            axes = (int(reach * 0.50), max(3, int(reach * 0.115)))
            shade = (250 - ring * 4, 222 - ring * 6, 62 + ring * 4, 255)
            cv2.ellipse(sprite, middle, axes, angle, 0, 360, shade, -1, cv2.LINE_AA)
            cv2.ellipse(sprite, middle, axes, angle, 0, 360, (196, 150, 24, 255), 4, cv2.LINE_AA)
    cv2.circle(sprite, (int(centre), int(centre)), int(size * 0.06), (214, 160, 20, 255), -1, cv2.LINE_AA)
    return sprite


FLOWER = flower_sprite()


def paste(rgb, sprite, x, y, width, height, cover=None):
    """Blend an RGBA sprite centred on (x, y); cover limits where it may show."""
    matrix = np.float32([[width / sprite.shape[1], 0, x - width / 2], [0, height / sprite.shape[0], y - height / 2]])
    small = cv2.resize(sprite, (round(width * 4), round(height * 4)), interpolation=cv2.INTER_AREA)
    matrix = np.float32([[0.25, 0, x - width / 2], [0, 0.25, y - height / 2]])
    layer = cv2.warpAffine(small, matrix, (OUT_W, WORK_H), flags=cv2.INTER_LINEAR).astype(np.float32)
    alpha = layer[..., 3:] / 255
    if cover is not None:
        alpha = alpha * cover[..., None]
    return rgb * (1 - alpha) + layer[..., :3] * alpha


def add_flower(rgb, picture, view):
    x, y = at_view(FLOWER_X, view) + LEFT, at_view(FLOWER_Y, view)
    # Behind the head: only the pale background lets the flower through.
    paper = np.clip((cv2.GaussianBlur(picture, (0, 0), 2.5).astype(np.float32) - 120) / 100, 0, 1)
    behind = at_view(FLOWER_BEHIND, view)
    if behind > 0.01:
        rgb = paste(rgb, FLOWER, x, y, 44, 48, cover=paper * behind)
    front = at_view(FLOWER_FRONT, view)
    if front > 0.05:
        grow = 0.35 + 0.65 * front
        rgb = paste(rgb, FLOWER, x, y, 44 * grow, 48 * grow)
        # The metal clip just under the flower.
        for step, colour in ((0, (70, 70, 78)), (1, (186, 188, 198))):
            centre = (round(x + 6) - step, round(y + 33 * grow) - step)
            layer = np.clip(rgb, 0, 255).astype(np.uint8).copy()
            cv2.ellipse(layer, centre, (round(10 * grow), round(5 * grow)), 25, 0, 360, colour, 2, cv2.LINE_AA)
            cv2.line(layer, (centre[0] - 8, centre[1] - 3), (centre[0] + 9, centre[1] + 4), colour, 1, cv2.LINE_AA)
            rgb = layer.astype(np.float32)
    return rgb


def soften_hair(grey, top, bottom):
    """The source art is cut off flat at its sides; give the hair a natural edge."""
    rows = np.arange(WORK_H, dtype=np.float32)
    columns = np.arange(OUT_W, dtype=np.float32)
    result = grey.astype(np.float32)
    strands = np.zeros((WORK_H * 4, OUT_W * 4), np.uint8)
    for edge, inward, limit in ((LEFT + 58, 1, top), (LEFT + 377, -1, bottom)):
        band = grey[:, edge + inward : edge + 7 * inward : inward]
        runs = (band.min(1) < 140).astype(np.float32)[:, None]
        amount = np.clip(cv2.GaussianBlur(runs, (1, 31), 6)[:, 0] * 1.5, 0, 1)
        depth = 11 + 6 * np.sin(rows / 19 + edge) + 3.5 * np.sin(rows / 7.3) + 2 * np.sin(rows / 3.1)
        depth = depth * amount
        fade = np.clip((depth[:, None] - (columns[None, :] - edge) * inward) / 7, 0, 1)
        # Leave the shoulder and chest alone.
        fade *= np.clip((limit - rows) / 10, 0, 1)[:, None]
        result = result * (1 - fade) + 255 * fade
        for y in range(70, limit - 30, 9):
            strength = amount[y] * np.clip(
                (125 - grey[y : y + 6, edge + inward * 14].mean()) / 30, 0, 1
            )
            if strength < 0.01:
                continue
            t = np.linspace(0, 1, 24)
            start = edge + inward * (depth[y] + 7)
            out = depth[y] + 5 + 6 * np.sin(y * 2.3) ** 2
            curl_x = start - inward * out * np.sin(t * np.pi * 0.75) + 1.8 * np.sin(t * 7 + y)
            curl_y = y + (20 + 10 * np.sin(y * 1.3) ** 2) * t
            curve = np.round(np.stack((curl_x, curl_y), 1) * 64).astype(np.int32)
            cv2.polylines(strands, [curve], False, round(215 * strength), 3, cv2.LINE_AA, 4)
    ink = cv2.resize(strands, (OUT_W, WORK_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return np.clip(result * (1 - ink) + 35 * ink + 0.5, 0, 255).astype(np.uint8)


def decorate(greys, tints, views):
    """greys and tints are the warped frames; views gives each frame's view number."""
    sides = [picture_sides(grey) for grey in greys]
    lefts = [side[0] for side in sides]
    rights = [side[1] for side in sides]
    tops_l = [cloth_top(t, int(x) + 5) for t, x in zip(tints, lefts)]
    tops_r = [cloth_top(t, int(x) - 5) for t, x in zip(tints, rights)]

    frames = []
    for grey, tint, view, xl, xr, yl, yr in zip(greys, tints, views, lefts, rights, tops_l, tops_r):
        xl, xr = float(xl) + LEFT, float(xr) + LEFT
        pad = ((0, WORK_H - grey.shape[0]), (LEFT, OUT_W - LEFT - grey.shape[1]))
        sheet = np.pad(grey, pad, constant_values=255)
        sheet_tint = np.empty((WORK_H, OUT_W, 3), np.uint8)
        sheet_tint[:] = gamma_of("hair")
        sheet_tint[: grey.shape[0], LEFT : LEFT + grey.shape[1]] = tint
        sheet[508:] = 255
        sheet = soften_hair(sheet, int(yl), int(yr))
        # A thin pale fringe runs down the picture's own cut edges; colour turns it pink.
        for low, high in ((int(xl) - 3, int(xl) + 9), (int(xr) - 9, int(xr) + 3)):
            band = sheet[int(min(yl, yr)) - 6 :, low:high]
            band[band > 150] = 255

        rgb = colorize(sheet, sheet_tint).astype(np.float32)
        rgb = add_flower(rgb, sheet, view)
        frames.append(np.clip(rgb + 0.5, 0, 255).astype(np.uint8)[:OUT_H])
    return frames
