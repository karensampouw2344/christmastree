"""
Animated 3D ASCII Christmas Tree
Requirements:
    py -m pip install numpy pillow

Run:
    py christmas_tree_tk.py

Controls:
    SPACE = pause/resume
    R     = replay build-up
    ESC   = quit
"""

import math
import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

W = H = 805
CW, CH = 5, 7
COLS, ROWS = W // CW, H // CH

TREE_H = 2.5
TREE_R = 1.15
BASE_Y = -1.2
TIERS = 5

CAM_DIST = 9.0
FOCAL = 2250.0 * 805 / 900
TILT = 0.22

FPS = 30
NSNOW = 380

rng = np.random.default_rng(7)

GOLD = (255, 205, 70)
RED = (230, 45, 50)
BAUBLES = [
    RED,
    GOLD,
    (70, 130, 255),
    (255, 125, 190),
    (255, 150, 40),
    (170, 90, 230),
]

GIFTS = [
    (200, 1.20, (.55, .42, .50), 25, (150, 100, 210), GOLD, 0.00),
    (250, 1.05, (.42, .55, .42), -15, (60, 170, 90), RED, 0.25),
    (320, 1.30, (.60, .40, .50), 40, RED, GOLD, 0.50),
    (10, 1.20, (.45, .35, .45), 10, (60, 100, 230), RED, 0.75),
    (80, 1.25, (.50, .45, .50), -30, (235, 120, 40), GOLD, 1.00),
    (140, 1.10, (.38, .30, .38), 20, RED, GOLD, 1.25),
]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def rot_y(points, angle):
    """Rotate Nx3 points around the vertical Y axis."""
    c = math.cos(angle)
    s = math.sin(angle)
    matrix = np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ])
    return np.asarray(points) @ matrix.T


def tree_radius(height):
    """Tree radius at normalized height 0..1."""
    frac = (height * TIERS) % 1.0
    return TREE_R * (1.0 - height) * (0.62 + 0.38 * (1.0 - frac))


def sphere(center, radius, count):
    vectors = rng.normal(size=(count, 3))
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    vectors /= lengths
    return np.asarray(center, dtype=float) + vectors * radius


def box_surface(size, count):
    """Random points on a box surface, with face normals."""
    sx, sy, sz = size

    areas = np.array([
        sy * sz, sy * sz,
        sx * sz, sx * sz,
        sx * sy, sx * sy,
    ], dtype=float)

    faces = rng.choice(6, count, p=areas / areas.sum())
    points = rng.uniform(-0.5, 0.5, (count, 3)) * np.array(size)
    normals = np.zeros((count, 3), dtype=float)

    for face_index in range(6):
        selected = faces == face_index
        axis = face_index // 2
        sign = 1.0 if face_index % 2 else -1.0
        points[selected, axis] = sign * size[axis] / 2.0
        normals[selected, axis] = sign

    return points, normals


# ---------------------------------------------------------------------------
# Point cloud container
# ---------------------------------------------------------------------------

class Cloud:
    def __init__(self):
        self.positions = []
        self.colors = []
        self.appear_times = []

    def add(self, points, color, appear_time):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        count = len(points)

        colors = np.broadcast_to(
            np.asarray(color, dtype=float), (count, 3)
        ).copy()

        times = np.broadcast_to(
            np.asarray(appear_time, dtype=float), (count,)
        ).copy()

        self.positions.append(points)
        self.colors.append(colors)
        self.appear_times.append(times)

    def finish(self):
        self.pos = np.concatenate(self.positions, axis=0)
        self.col = np.clip(
            np.concatenate(self.colors, axis=0), 0, 255
        )
        self.t0 = np.concatenate(self.appear_times, axis=0)
        return self


# ---------------------------------------------------------------------------
# Scene construction
# ---------------------------------------------------------------------------

def build_scene():
    cloud = Cloud()

    # Snowy ground disc
    count = 12000
    radius = 1.8 * np.sqrt(rng.random(count))
    angle = rng.random(count) * 2.0 * np.pi

    points = np.column_stack((
        radius * np.cos(angle),
        np.full(count, BASE_Y - 0.02),
        radius * np.sin(angle),
    ))

    shade = 190 + rng.random((count, 1)) * 60
    colors = np.hstack((shade * 0.85, shade * 0.93, shade))
    cloud.add(points, colors, radius * 0.35)

    # Tree trunk
    count = 120
    angle = rng.random(count) * 2.0 * np.pi
    points = np.column_stack((
        0.13 * np.cos(angle),
        BASE_Y + rng.random(count) * 0.3,
        0.13 * np.sin(angle),
    ))
    cloud.add(points, (110, 70, 40), 0.2)

    # Main tree body
    count = 16000
    height = rng.random(count) ** 0.85
    angle = rng.random(count) * 2.0 * np.pi
    radius = tree_radius(height) * (
        1.0 - rng.random(count) ** 3 * 0.85
    )

    points = np.column_stack((
        radius * np.cos(angle),
        BASE_Y + height * TREE_H,
        radius * np.sin(angle),
    ))

    k = rng.random((count, 1))
    colors = np.hstack((
        15 + 35 * k,
        105 + 125 * k,
        25 + 40 * k,
    ))
    cloud.add(
        points,
        colors,
        0.4 + height * 2.8 + rng.random(count) * 0.25,
    )

    # Red spiral garland
    count = 2500
    height = np.sort(rng.uniform(0.07, 0.90, count))
    angle = height * 5.5 * 2.0 * np.pi
    radius = tree_radius(height) * 1.04

    points = np.column_stack((
        radius * np.cos(angle),
        BASE_Y + height * TREE_H + rng.uniform(-0.02, 0.02, count),
        radius * np.sin(angle),
    ))

    colors = np.asarray(RED) * rng.uniform(0.8, 1.1, (count, 1))
    cloud.add(points, colors, 3.4 + (height - 0.07) * 2.2)

    # Baubles
    for index in range(20):
        height = rng.uniform(0.08, 0.85)
        angle = rng.uniform(0.0, 2.0 * np.pi)
        radius = tree_radius(height) * 0.97

        center = (
            radius * math.cos(angle),
            BASE_Y + height * TREE_H - 0.03,
            radius * math.sin(angle),
        )

        cloud.add(
            sphere(center, 0.1, 150),
            BAUBLES[index % len(BAUBLES)],
            4.6 + index * 0.12,
        )

    # Star at the top
    star_points = []
    star_center_y = BASE_Y + TREE_H + 0.13

    while len(star_points) < 500:
        x, y = rng.uniform(-1.0, 1.0, 2)
        angle = math.atan2(y, x)
        radius = math.hypot(x, y)

        edge_angle = abs(
            (angle - math.pi / 2 + math.pi / 5)
            % (2 * math.pi / 5) - math.pi / 5
        )

        limit = 1.0 + (0.42 - 1.0) * edge_angle / (math.pi / 5)

        if radius <= limit:
            star_points.append((
                x * 0.19,
                star_center_y + y * 0.19,
                rng.uniform(-0.04, 0.04),
            ))

    cloud.add(star_points, (255, 215, 80), 4.2)

    # Gift boxes, ribbons and bows
    for degrees, distance, size, yaw, box_color, ribbon_color, delay in GIFTS:
        angle = math.radians(degrees)
        yaw = math.radians(yaw)
        sx, sy, sz = size

        base = np.array([
            distance * math.cos(angle),
            BASE_Y + sy / 2.0,
            distance * math.sin(angle),
        ])

        points, normals = box_surface(size, 1800)
        ribbon_width = 0.06 * (sx + sz)

        is_ribbon = (
            ((np.abs(points[:, 0]) < ribbon_width) & (normals[:, 0] == 0))
            | ((np.abs(points[:, 2]) < ribbon_width) & (normals[:, 2] == 0))
        )

        colors = np.where(
            is_ribbon[:, None],
            np.asarray(ribbon_color, dtype=float),
            np.asarray(box_color, dtype=float),
        )
        colors *= rng.uniform(0.85, 1.1, (len(points), 1))

        appear_times = (
            5.4 + delay
            + (points[:, 1] / sy + 0.5) * 0.4
            + is_ribbon * 0.35
        )

        cloud.add(rot_y(points, yaw) + base, colors, appear_times)

        for sign in (-1, 1):
            bow = sphere(
                (sign * 0.07, sy / 2.0 + 0.03, 0.0),
                0.055,
                30,
            )
            cloud.add(
                rot_y(bow, yaw) + base,
                ribbon_color,
                6.6 + delay,
            )

    return cloud.finish()


# ---------------------------------------------------------------------------
# Character-cell rendering
# ---------------------------------------------------------------------------

GLYPH_ROWS = {
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "#": [".#.#.", ".#.#.", "#####", ".#.#.", "#####", ".#.#.", ".#.#."],
    "$": ["..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."],
    "%": ["##..#", "##..#", "...#.", "..#..", ".#...", "#..##", "#..##"],
    "&": [".##..", "#..#.", "#.#..", ".#...", "#.#.#", "#..#.", ".##.#"],
    "*": [".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."],
    "+": [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
    "=": [".....", ".....", "#####", ".....", "#####", ".....", "....."],
    "@": [".###.", "#...#", "#.###", "#.#.#", "#.###", "#....", ".###."],
}

GLYPH_ORDER = "01#$%&*+=@"

GLYPHS = np.array([
    [[character == "#" for character in row] for row in GLYPH_ROWS[glyph]]
    for glyph in GLYPH_ORDER
], dtype=bool)

# Last glyph is an empty cell.
GLYPHS = np.concatenate((
    GLYPHS,
    np.zeros((1, CH, CW), dtype=bool),
), axis=0)


def project(points, rotation_angle):
    """Rotate around Y, tilt, and apply perspective projection."""
    points = rot_y(points, rotation_angle)

    cosine = math.cos(TILT)
    sine = math.sin(TILT)

    y = points[:, 1] * cosine - points[:, 2] * sine
    z = points[:, 1] * sine + points[:, 2] * cosine

    depth = CAM_DIST - z
    depth = np.maximum(depth, 0.1)
    scale = FOCAL / depth

    screen_x = W / 2.0 + points[:, 0] * scale
    screen_y = H / 2.0 - y * scale

    return screen_x, screen_y, z


def render(scene, snow, current_time, rotation_angle):
    visible = np.flatnonzero(scene.t0 <= current_time)

    image = np.zeros((H, W, 3), dtype=np.uint8)

    if len(visible):
        x, y, z = project(scene.pos[visible], rotation_angle)

        # Far points first; nearest point overwrites the same cell.
        order = np.argsort(z)
        visible = visible[order]
        x = x[order]
        y = y[order]
        z = z[order]

        cell_x = np.floor(x / CW).astype(np.int32)
        cell_y = np.floor(y / CH).astype(np.int32)

        valid = (
            (cell_x >= 0) & (cell_x < COLS)
            & (cell_y >= 0) & (cell_y < ROWS)
        )

        visible = visible[valid]
        z = z[valid]
        cell = (cell_y[valid] * COLS + cell_x[valid])

        brightness = np.clip(
            0.45 + 0.55 * (z + 2.2) / 4.4,
            0.45,
            1.0,
        )

        glyph_ids = np.full(ROWS * COLS, -1, dtype=np.int16)
        cell_colors = np.zeros((ROWS * COLS, 3), dtype=np.uint8)

        glyph_ids[cell] = visible % len(GLYPH_ORDER)
        cell_colors[cell] = (
            scene.col[visible] * brightness[:, None]
        ).clip(0, 255).astype(np.uint8)

        glyph_map = GLYPHS[glyph_ids.reshape(ROWS, COLS)]

        # Expand character cells into pixels.
        mask = glyph_map.transpose(0, 2, 1, 3).reshape(H, W)
        pixel_colors = np.repeat(
            np.repeat(cell_colors.reshape(ROWS, COLS, 3), CH, axis=0),
            CW,
            axis=1,
        )

        multiplier = np.where(mask, 255, 82).astype(np.uint16)
        image = (
            pixel_colors.astype(np.uint16) * multiplier[..., None] // 255
        ).astype(np.uint8)

    # Draw falling snow over the tree.
    snow_x, snow_y, snow_z = project(snow, rotation_angle)
    snow_x = np.rint(snow_x).astype(np.int32)
    snow_y = np.rint(snow_y).astype(np.int32)

    snow_brightness = (
        255 * np.clip(
            0.5 + 0.5 * (snow_z + 2.2) / 4.4,
            0.5,
            1.0,
        )
    ).astype(np.uint8)

    for dx in (0, 1):
        for dy in (0, 1):
            px = snow_x + dx
            py = snow_y + dy

            valid = (
                (px >= 0) & (px < W)
                & (py >= 0) & (py < H)
            )

            image[py[valid], px[valid]] = snow_brightness[valid, None]

    return image


# ---------------------------------------------------------------------------
# Tkinter application
# ---------------------------------------------------------------------------

def main():
    scene = build_scene()

    snow = np.column_stack((
        rng.uniform(-3.0, 3.0, NSNOW),
        rng.uniform(BASE_Y, 2.4, NSNOW),
        rng.uniform(-3.0, 3.0, NSNOW),
    ))

    fall_speed = rng.uniform(0.25, 0.7, NSNOW)
    snow_phase = rng.uniform(0.0, 6.28, NSNOW)

    root = tk.Tk()
    root.title("Christmas Tree - 3D ASCII Point Cloud")
    root.resizable(False, False)
    root.configure(bg="black")

    canvas = tk.Canvas(
        root,
        width=W,
        height=H,
        bg="black",
        highlightthickness=0,
    )
    canvas.pack()

    # Pillow image is retained on the application object to prevent
    # Tkinter from losing the image reference.
    initial_image = Image.new("RGB", (W, H), "black")
    photo = ImageTk.PhotoImage(initial_image)

    image_id = canvas.create_image(
        0, 0,
        image=photo,
        anchor="nw",
    )

    state = {
        "time": 0.0,
        "angle": 0.0,
        "paused": False,
        "last_frame": time.perf_counter(),
        "photo": photo,
    }

    def on_key(event):
        if event.keysym == "Escape":
            root.destroy()

        elif event.keysym == "space":
            state["paused"] = not state["paused"]
            # Reset frame clock so resuming does not cause a large time jump.
            state["last_frame"] = time.perf_counter()

        elif event.keysym.lower() == "r":
            state["time"] = 0.0
            state["angle"] = 0.0
            state["last_frame"] = time.perf_counter()

    root.bind("<Key>", on_key)
    root.focus_force()

    def update_frame():
        now = time.perf_counter()
        dt = min(now - state["last_frame"], 0.05)
        state["last_frame"] = now

        if not state["paused"]:
            state["time"] += dt
            state["angle"] += dt * 0.5

            # Move snow downward and gently sideways.
            snow[:, 1] -= fall_speed * dt
            snow[:, 0] += (
                np.sin(state["time"] * 1.3 + snow_phase)
                * 0.15 * dt
            )

            fallen = snow[:, 1] < BASE_Y
            fallen_count = int(fallen.sum())

            if fallen_count:
                snow[fallen, 1] = 2.4
                snow[fallen, 0] = rng.uniform(
                    -3.0, 3.0, fallen_count
                )

        frame = render(
            scene,
            snow,
            state["time"],
            state["angle"],
        )

        pil_image = Image.fromarray(frame, mode="RGB")
        new_photo = ImageTk.PhotoImage(pil_image)

        canvas.itemconfigure(image_id, image=new_photo)
        state["photo"] = new_photo

        root.after(int(1000 / FPS), update_frame)

    update_frame()
    root.mainloop()


if __name__ == "__main__":
    main()
