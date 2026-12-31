"""Executable grid transformations transcribed from the recorded procedures."""

import re
from collections import Counter, deque

import numpy as np


def decode(value):
    rows = value.strip().strip("|").split("|")
    return np.asarray([[int(c) for c in row] for row in rows])


def encode(array):
    return "|" + "|".join("".join(map(str, row)) for row in array) + "|"


def pixel_repeat(x, **_):
    return np.repeat(np.repeat(x, 2, axis=0), 2, axis=1)


def stencil(x, **_):
    y = np.zeros_like(x)
    pattern = np.asarray([[5, 1, 5], [1, 0, 1], [5, 1, 5]])
    for r, c in np.argwhere(x == 5):
        for dr, dc in np.ndindex(3, 3):
            i, j = r + dr - 1, c + dc - 1
            if 0 <= i < x.shape[0] and 0 <= j < x.shape[1] and pattern[dr, dc]:
                y[i, j] = pattern[dr, dc]
    return y


def rotate_arm(x, **_):
    centers = np.argwhere(x == 5)
    assert len(centers) == 1
    r, c = centers[0]
    y = np.where(x == 2, 3, x)
    for i, j in np.argwhere(x == 2):
        dr, dc = i - r, j - c
        y[r + dc, c - dr] = 2
    return y


def horizontal_fill(x, foreground=2, matching=False, vertical=False, **_):
    y = x.copy()
    for r, row in enumerate(x):
        positions = np.flatnonzero(row != 0)
        for left, right in zip(positions, positions[1:]):
            if not matching or row[left] == row[right]:
                y[r, left + 1 : right] = foreground
    if vertical:
        transposed = horizontal_fill(x.T, foreground=foreground, matching=matching).T
        y[(x == 0) & (transposed != 0)] = transposed[(x == 0) & (transposed != 0)]
    return y


def overlay(x, **_):
    assert x.shape == (3, 6)
    return np.where((x[:, :3] != 0) | (x[:, 3:] != 0), 6, 0)


def half_turn(x, **_):
    return np.rot90(x, 2)


def sorted_reversed_rows(x, **_):
    return x[np.argsort(x.sum(axis=1), kind="stable")][:, ::-1]


def block_summary(x, **_):
    h, w = np.asarray(x.shape) // 3
    assert np.asarray(x.shape).tolist() == [3 * h, 3 * w]
    y = np.zeros((3, 3), dtype=int)
    for r, c in np.ndindex(3, 3):
        values = np.unique(x[r * h : (r + 1) * h, c * w : (c + 1) * w])
        nonzero = values[values != 0]
        assert len(nonzero) == 1
        y[r, c] = nonzero[0]
    return y


def band_nonzero_order(x, **_):
    h = x.shape[0] // 3
    assert x.shape[0] == 3 * h
    y = np.zeros((3, 3), dtype=int)
    for r in range(3):
        band = x[r * h : (r + 1) * h]
        coordinates = np.argwhere(band != 0)
        assert len(coordinates) == 3
        coordinates = sorted(coordinates.tolist(), key=lambda rc: rc[1])
        y[r] = [band[i, j] for i, j in coordinates]
    return y


def crop(x, keep_nonzero_rows=False, shifted_final_row=False, zoom=False, **_):
    points = np.argwhere(x != 0)
    assert len(points)
    lo, hi = points.min(axis=0), points.max(axis=0)
    rows = (
        np.flatnonzero((x != 0).any(axis=1))
        if keep_nonzero_rows
        else np.arange(lo[0], hi[0] + 1)
    )
    if shifted_final_row:
        parts = []
        for k, r in enumerate(rows):
            left = int(lo[1] - (k != len(rows) - 1))
            right = int(hi[1] + (k == len(rows) - 1))
            if left < 0 or right >= x.shape[1]:
                raise ValueError("The stated crop extends outside the input")
            parts.append(x[r, left : right + 1])
        y = np.stack(parts)
    else:
        y = x[rows, lo[1] : hi[1] + 1]
    return pixel_repeat(y) if zoom else y


def gravity(x, reverse_values=False, conditional_single_move=False, **_):
    if conditional_single_move:
        y = x.copy()
        for r, c in np.argwhere(x[:-1] != 0):
            if not (x[:r, c] != 0).any():
                y[r, c] = 0
                if y[-1, c] == 0:
                    y[-1, c] = x[r, c]
        return y
    y = np.zeros_like(x)
    for c in range(x.shape[1]):
        values = x[:, c][x[:, c] != 0]
        if reverse_values:
            values = values[::-1]
        if len(values):
            y[-len(values) :, c] = values
    return y


def border_recolor(x, quadrants=False, **_):
    y = x.copy()
    h, w = x.shape
    for r, c in np.argwhere(x == 3):
        if quadrants:
            y[r, c] = x[0 if r < h / 2 else -1, 0 if c < w / 2 else -1]
        else:
            y[r, c] = x[0, 0] if r < h / 2 else x[-1, -1]
    return y


def connect_eights(x, **_):
    y = x.copy()
    for view, output in [(x, y), (x.T, y.T)]:
        for r, row in enumerate(view):
            positions = np.flatnonzero(row == 8)
            for left, right in zip(positions, positions[1:]):
                selected = row[left + 1 : right] == 0
                output[r, left + 1 : right][selected] = 3
    return y


def frame_seed(x, criterion="unique_colour", shift_odd=False, **_):
    if criterion == "single_in_row":
        rows = np.flatnonzero((x != 0).sum(axis=1) == 1)
        if not len(rows):
            raise ValueError("No row has exactly one nonzero cell")
        r = rows[0]
        c = np.flatnonzero(x[r] != 0)[0]
    elif criterion == "maximum_with_right_zero":
        candidates = [
            (r, c)
            for r, c in np.argwhere(x != 0)
            if c + 1 < x.shape[1] and x[r, c + 1] == 0
        ]
        highest = max(x[r, c] for r, c in candidates)
        candidates = [(r, c) for r, c in candidates if x[r, c] == highest]
        if len(candidates) != 1:
            raise ValueError("The stated criterion leaves multiple seed cells")
        r, c = candidates[0]
    else:
        colours, counts = np.unique(x[x != 0], return_counts=True)
        colours = colours[counts == 1]
        if len(colours) != 1:
            raise ValueError("The stated singleton colour is not unique")
        r, c = np.argwhere(x == colours[0])[0]
    value = x[r, c]
    c += int(shift_odd and value % 2 == 1 and c + 1 < x.shape[1])
    y = np.zeros_like(x)
    for dr, dc in np.ndindex(3, 3):
        i, j = r + dr - 1, c + dc - 1
        if 0 <= i < x.shape[0] and 0 <= j < x.shape[1]:
            y[i, j] = value if (dr, dc) == (1, 1) else 2
    return y


def reflected_tiles(x, **_):
    top = np.concatenate([x[::-1, ::-1], x[::-1]], axis=1)
    return np.concatenate([top, top[::-1]], axis=0)


def rank_zero_columns(x, modulo=False, **_):
    y = x.copy()
    columns = np.flatnonzero((x == 0).any(axis=0))
    for rank, c in enumerate(columns, 1):
        y[x[:, c] == 0, c] = ((c + 1) % 4 or 4) if modulo else rank
    return y


def recolor_fives(x, selection="minimum", **_):
    values = x[(x != 0) & (x != 5)]
    if selection == "minimum":
        value = values.min()
    else:
        counts = Counter(values.tolist())
        candidates = [k for k, n in counts.items() if n == max(counts.values())]
        if len(candidates) != 1:
            raise ValueError("The stated most frequent colour is tied")
        value = candidates[0]
    return np.where(x == 5, value, 0)


def mirror_recolor(x, **_):
    reflected = x[:, ::-1].copy()
    reflected = np.where(reflected == 0, 8, np.where(reflected == 2, 0, reflected))
    return (
        np.concatenate([x, reflected], axis=1)
        if x[0, 0] == 0
        else np.concatenate([reflected, x], axis=1)
    )


def move_terminal_threes(x, **_):
    rows = []
    for row in x:
        value = "".join(map(str, row))
        match = re.search(r"(0+)(3+)$", value)
        if match:
            value = value[: match.start()] + match[2] + match[1]
        rows.append([int(c) for c in value])
    return np.asarray(rows)


def flood_colour(x, **_):
    y = x.copy()
    visited = set()
    h, w = x.shape
    for r, c in np.argwhere(x == 0):
        if (r, c) in visited:
            continue
        queue, component, colours = deque([(r, c)]), [], set()
        visited.add((r, c))
        while queue:
            i, j = queue.popleft()
            component.append((i, j))
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                a, b = i + di, j + dj
                if not (0 <= a < h and 0 <= b < w):
                    continue
                if x[a, b] == 0 and (a, b) not in visited:
                    visited.add((a, b))
                    queue.append((a, b))
                elif x[a, b] not in [0, 5]:
                    colours.add(int(x[a, b]))
        if len(colours) > 1:
            raise ValueError("Multiple stated sources reach one zero component")
        if colours:
            for i, j in component:
                y[i, j] = next(iter(colours))
    return y


def shift_blocks(x, **_):
    y = np.full_like(x, 5)
    for r, row in enumerate(x):
        for match in re.finditer(r"[1-9]+", "".join(map(str, row))):
            left, right = match.span()
            if left:
                y[r, left - 1 : right - 1] = row[left:right]
            elif right - left > 1:
                y[r, left : right - 1] = row[left : right - 1]
    return y


def upward_stripes(x, marker_parity=True, **_):
    points = np.argwhere(x != 0)
    assert len(points) == 1
    r, c = points[0]
    y = np.zeros_like(x)
    parity = c % 2 if marker_parity else 0
    y[: r + 1, parity::2] = 4
    if r + 1 < x.shape[0]:
        y[r + 1, c] = x[r, c]
    return y


def bottom_seed_stripes(x, **_):
    positions = np.flatnonzero(x[-1] != 0)
    assert len(positions) == 1
    c = positions[0]
    value = x[-1, c]
    y = np.zeros_like(x)
    y[:, c::2] = value
    for row, offsets in [(0, [1, 5]), (-1, [3, 7])]:
        for offset in offsets:
            if c + offset < x.shape[1]:
                y[row, c + offset] = 5
    return y


def expanding_prefix(x, colour_lookup=False, **_):
    assert x.shape[0] == 1
    values = x[0][x[0] != 0]
    assert len(np.unique(values)) == 1
    value, size = values[0], len(values)
    steps = (
        {1: 3, 2: 4, 5: 5, 7: 3, 8: 3}[int(value)] if colour_lookup else x.shape[1] // 2
    )
    y = np.zeros((steps, x.shape[1]), dtype=int)
    for r in range(steps):
        y[r, : size + r] = value
    return y


def nine_tiles(x, alternate_triplets=False, **_):
    assert x.shape == (3, 3)
    if alternate_triplets:
        a, b, c, d, e, f, g, h, i = x.ravel()
        parts = [
            [c, b, g, g, h, i, c, b, g],
            [g, e, b, d, e, f, g, e, b],
            [c, b, e, a, b, c, c, b, e],
        ]
    else:
        parts = [
            np.concatenate([row[::-1], row, row[::-1]]).tolist() for row in x[::-1]
        ]
    return np.asarray([parts[i] for i in [0, 1, 2, 2, 1, 0, 0, 1, 2]])


def digit_template(x, **_):
    values = np.unique(x[x != 0])
    assert len(values) == 1
    return decode(
        {1: "050|555|050", 2: "555|050|050", 3: "005|005|555"}[int(values[0])]
    )


def shift_markers(x, **_):
    solid = [
        r for r, row in enumerate(x) if row[0] not in [0, 5] and (row == row[0]).all()
    ]
    assert len(solid) == 1
    r = solid[0]
    colour = x[r, 0]
    k = int((x[:, -1] == 5).sum())
    columns = np.unique(
        np.argwhere((x == colour) & (np.arange(len(x))[:, None] != r))[:, 1]
    )
    if len(columns) != 1 or columns[0] < k:
        raise ValueError("The non-solid rows do not specify one shifted column")
    y = np.zeros_like(x)
    y[:, columns[0] - k] = colour
    if r + k >= x.shape[0]:
        raise ValueError("The stated row shift exceeds the output")
    y[r + k] = colour
    return y


def palette_rings(x, skip_zeros=False, **_):
    points = np.argwhere(x[2:] != 0)
    assert len(points) == 1
    r, c = points[0] + [2, 0]
    palette = x[0][x[0] != 0] if skip_zeros else x[0]
    y = np.zeros_like(x)
    for i, j in np.ndindex(x.shape):
        distance = max(abs(i - r), abs(j - c))
        if i >= 2 and distance < len(palette):
            y[i, j] = palette[distance]
    y[:2] = x[:2]
    if x[0, c] != 0:
        y[0, c] = x[1, c]
    return y


def central_symmetry(x, horizontal_first=False, **_):
    h, w = x.shape
    assert h % 2 == w % 2 == 0
    if horizontal_first:
        top_left = x[: h // 2, : w // 2]
        top = np.concatenate([top_left, top_left[:, ::-1]], axis=1)
    else:
        top = x[h // 2 :][::-1, ::-1]
    return np.concatenate([top, top[::-1, ::-1]], axis=0)


def isolated_block(x, **_):
    candidates = []
    h, w = x.shape
    for r in range(h - 2):
        for c in range(w - 2):
            block = x[r : r + 3, c : c + 3]
            if not (block != 0).all():
                continue
            padded = x[max(0, r - 1) : min(h, r + 4), max(0, c - 1) : min(w, c + 4)]
            if np.count_nonzero(padded) == 9:
                candidates.append(block.copy())
    if not candidates:
        raise ValueError("No isolated nonzero three-by-three block")
    sums = [a.sum() for a in candidates]
    smallest = [a for a, total in zip(candidates, sums) if total == min(sums)]
    if len(smallest) != 1:
        raise ValueError("The stated minimum-sum rule leaves multiple blocks")
    return smallest[0]


def block_position_bins(x, normalized=True, **_):
    y = np.zeros((3, 3), dtype=int)
    h, w = x.shape
    for r in range(h - 1):
        for c in range(w - 1):
            if not (x[r : r + 2, c : c + 2] == 2).all():
                continue
            if normalized:
                row = sum(r / (h - 2) > edge for edge in [1 / 3, 2 / 3])
                col = sum(c / (w - 2) > edge for edge in [1 / 3, 2 / 3])
            else:
                row = min(2, r // int(np.ceil(h / 3)))
                col = min(2, c // int(np.ceil(w / 3)))
            y[row, col] = 1
    return y


def trim_runs(x, **_):
    runs = []
    for r, row in enumerate(x):
        for match in re.finditer(r"[1-9]+", "".join(map(str, row))):
            runs.append((r, *match.span()))
    counts = Counter(end - start for _, start, end in runs if end - start > 1)
    modes = [size for size, n in counts.items() if n == max(counts.values())]
    target = modes[0] if len(modes) == 1 else None
    y = np.zeros_like(x)
    for r, start, end in runs:
        if end - start > 1:
            stop = min(end, start + target) if target is not None else end
            y[r, start:stop] = x[r, start:stop]
    return y


def row_template_repair(x, **_):
    clean = np.unique(x[(x != 0).all(axis=1)], axis=0)
    y = x.copy()
    for r, row in enumerate(x):
        if (row != 0).all():
            continue
        compatible = clean[(clean[:, row != 0] == row[row != 0]).all(axis=1)]
        if len(compatible) != 1:
            raise ValueError(
                "Preserved cells do not identify one complete reference row"
            )
        y[r] = compatible[0]
    return y


def stepped_fill(x, from_marker_height=True, **_):
    points = np.argwhere(x == 5)
    columns = np.unique(points[:, 1])
    assert len(columns) == 1
    c = int(columns[0])
    rows = np.unique(points[:, 0])
    assert np.array_equal(rows, np.arange(len(rows)))
    m = len(rows)
    y = np.zeros_like(x)
    for r in range(x.shape[0]):
        left = c if r < m + 2 else max(0, c - 1 - (r - m - 2) // 2)
        y[r, :left] = 8
        if r < m:
            y[r, c] = 5
            if from_marker_height:
                initial = m // 2 if m % 2 else m // 2 - 1
                level = (r + 1) // 2 if m % 2 else r // 2
            else:
                initial = min(x.shape[1] - c - 1, c - 1)
                level = (r + 1) // 2
            count = max(0, initial - level)
            y[r, c + 1 : c + 1 + count] = 6
    return y


def pillar_sections(x, extend_right=False, **_):
    barriers = np.flatnonzero((x == 8).all(axis=1))
    assert len(barriers) == 2
    y = x.copy()
    for r, row in enumerate(x):
        if r in barriers:
            continue
        pillars = np.flatnonzero(row == 8)
        assert len(pillars) == 2
        left, right = map(int, pillars)
        outside = r < barriers[0] or r > barriers[1]
        if extend_right:
            right += 1
        elif outside and right - left - 1 > 6:
            right -= 1
        if right >= x.shape[1]:
            raise ValueError("The stated pillar shift exceeds the grid")
        y[r] = 0
        y[r, left] = y[r, right] = 8
        value = 2 if r < barriers[0] else 1 if r > barriers[1] else 6
        y[r, left + 1 : right] = value
        if not outside:
            y[r, :left], y[r, right + 1 :] = 4, 3
    return y


def median_row_extract(x, **_):
    data_rows = np.flatnonzero((x != 0).any(axis=1))
    assert len(data_rows) % 3 == 0 and x.shape[1] == 10
    y = [np.zeros(5, dtype=int)]
    for start in range(0, len(data_rows), 3):
        group = x[data_rows[start : start + 3]]
        values = group[:, 4] * 10 + group[:, 5]
        median = np.median(values)
        selected = group[values == median]
        if len(selected) != 1:
            raise ValueError("The stated median rule does not resolve the tie")
        y.append(selected[0, [0, 2, 4, 8, 9]])
    y.append(np.zeros(5, dtype=int))
    return np.asarray(y)


def numeric_row_recipe(x, **_):
    data_rows = np.flatnonzero((x != 0).any(axis=1))
    assert len(data_rows) % 3 == 0 and x.shape[1] == 10
    y = [np.zeros(5, dtype=int)]
    for start in range(0, len(data_rows), 3):
        group = x[data_rows[start : start + 3]]
        a, b, c = [
            [int("".join(map(str, row[i : i + 3]))) for i in [0, 3, 6]] for row in group
        ]
        xx = a[0] // 10
        if b[1] == min(a[1], b[1], c[1]):
            tens, units = c[1] // 10, a[2] % 10
        elif b[1] == a[1]:
            tens, units = b[1] // 10, b[2] % 10
        else:
            tens, units = b[1] // 10, a[2] % 10
        y.append([xx // 10, xx % 10, tens, units, 0])
    y.append(np.zeros(5, dtype=int))
    return np.asarray(y)


def centered_rows(x, **_):
    y = x.copy()
    for r, row in enumerate(x):
        positions = np.flatnonzero(row == 2)
        if not len(positions):
            continue
        y[r, positions] = 0
        start = (x.shape[1] - len(positions)) // 2
        y[r, start : start + len(positions)] = 2
    return y


def five_to_ten_recipe(
    x, bottom_right_corner=False, top_right_corner=False, suffix_bottom=False, **_
):
    assert x.shape == (5, 5)
    a, b, c = x[0, 0], x[2, 2], x[0, 2]
    d = x[0, -1] if top_right_corner else x[-1, -1] if bottom_right_corner else a
    suffix = np.asarray([a, b, c, d, b])
    top = np.concatenate([x, np.tile(suffix, (5, 1))], axis=1)
    bottom = np.asarray(
        [
            [a] * 5 + [b, b, c, d, b],
            [b] * 6 + [c, c, d, b],
            [c] * 7 + [d if suffix_bottom else a, d, b],
            [d if suffix_bottom else a] * 8 + [b, b],
            [b] * 9 + [c],
        ]
    )
    return np.concatenate([top, bottom], axis=0)


def symmetric_zero_repair(x, **_):
    y = x.copy()
    for r, row in enumerate(x):
        opposite = x[-r - 1]
        if "00000000" in "".join(map(str, row)):
            y[r] = opposite
        else:
            y[r, row == 0] = opposite[row == 0]
    return y


def count_marker_row(x, **_):
    solid = [
        r for r, row in enumerate(x) if row[0] not in [0, 5] and (row == row[0]).all()
    ]
    assert len(solid) == 1 and x.shape == (10, 10)
    colour = x[solid[0], 0]
    row = 10 - int((x[:, 9] == 5).sum())
    if not 0 <= row < len(x):
        raise ValueError("The stated output row exceeds the grid")
    y = np.zeros_like(x)
    y[:, 3] = colour
    y[row] = colour
    return y


def adjacent_context(x, **_):
    assert x.shape == (3, 6)
    y = np.zeros((3, 3), dtype=int)
    for r, row in enumerate(x):
        y[r, 0] = 6 * int(4 in row[:2])
        middle = 4 in row[2:4] or row[4] == 3
        middle |= bool(np.array_equal(row[2:4], [0, 3]) and row[4] == 0 and row[1] == 4)
        y[r, 1] = 6 * int(middle)
        y[r, 2] = 6 * int(4 in row[4:] or np.array_equal(row[4:], [0, 3]))
    return y


def odd_seed_stripes(x, **_):
    assert x.shape == (10, 10)
    positions = np.flatnonzero(x[-1] != 0)
    assert len(positions) == 1
    c = int(positions[0])
    value = int(x[-1, c])
    y = np.zeros_like(x)
    y[:, c::2] = value
    if c + 1 < 10:
        y[0, c + 1] = 5
    if value % 2 == 0 and c + 5 < 10:
        y[0, c + 5] = 5
    if value % 2:
        y[1:-1, -1] = value
    if c + 3 < 10:
        y[-1, c + 3] = 5
    return y


def common_aligned_runs(x, **_):
    groups = {}
    for r, row in enumerate(x):
        for match in re.finditer(r"[1-9]{2,}", "".join(map(str, row))):
            left, right = match.span()
            groups.setdefault(left, []).append((r, right))
    y = np.zeros_like(x)
    for left, entries in groups.items():
        sections = []
        for entry in entries:
            if not sections or entry[0] != sections[-1][-1][0] + 1:
                sections.append([])
            sections[-1].append(entry)
        for section in sections:
            if len(section) < 2:
                raise ValueError("A non-isolated run has no aligned neighbouring row")
            right = min(end for _, end in section)
            for r, _ in section:
                y[r, left:right] = x[r, left:right]
    return y


def blank_rows(x, local_gap_only=False, **_):
    y = x.copy()
    h, w = x.shape
    occupied = (x != 0).any(axis=1)
    data = x[occupied]
    columns = np.flatnonzero((data == 5).any(axis=0))
    for r, row in enumerate(x):
        if occupied[r]:
            positions = np.flatnonzero(row == 5)
            if local_gap_only:
                for c in range(1, w - 1):
                    if row[c] == 0 and row[c - 1] == row[c + 1] == 5:
                        y[r, c] = 2
            elif len(positions):
                segment = y[r, positions[0] : positions[-1] + 1]
                segment[segment == 0] = 2
            continue
        above = r > 0 and occupied[r - 1]
        below = r + 1 < h and occupied[r + 1]
        if local_gap_only:
            if above and below:
                y[r] = 2
                for c in range(w):
                    if (c < 2 or c >= w - 2) and (data[:, c] == 0).all():
                        y[r, c] = 1
            elif above or below:
                neighbour = x[r - 1 if above else r + 1]
                y[r] = [
                    1 if 2 <= c < w - 2 and neighbour[c] == 0 else 0 for c in range(w)
                ]
            else:
                y[r] = 1
        elif above and below:
            y[r] = 1
            y[r, columns[0] : columns[-1] + 1] = 2
        else:
            neighbours = [q for q in [r - 1, r + 1] if 0 <= q < h and occupied[q]]
            if not neighbours:
                raise ValueError("The stated blank-row cases omit this row")
            positions = np.flatnonzero(x[neighbours[0]] == 5)
            if len(positions):
                for c in range(positions[0] + 1, positions[-1]):
                    if x[neighbours[0], c] == 0:
                        y[r, c] = 1
    return y


def components(x):
    seen = set()
    groups = []
    for r, c in np.argwhere(x != 0):
        if (r, c) in seen:
            continue
        queue = deque([(r, c)])
        seen.add((r, c))
        group = []
        while queue:
            i, j = queue.popleft()
            group.append((i, j))
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                a, b = i + di, j + dj
                if (
                    0 <= a < len(x)
                    and 0 <= b < x.shape[1]
                    and x[a, b] != 0
                    and (a, b) not in seen
                ):
                    seen.add((a, b))
                    queue.append((a, b))
        groups.append(group)
    return groups


def nearest_colour(x, **_):
    shape = np.argwhere(x == 5)
    distances = {}
    for r, c in np.argwhere((x != 0) & (x != 5)):
        colour = int(x[r, c])
        distance = int(np.abs(shape - [r, c]).sum(axis=1).min())
        distances[colour] = min(distance, distances.get(colour, np.inf))
    selected = [v for v, d in distances.items() if d == min(distances.values())]
    if len(selected) != 1:
        raise ValueError("The nearest-colour criterion does not select one colour")
    return np.where(x == 5, selected[0], 0)


def minimum_neighbours(x, minimum=2, **_):
    y = x.copy()
    for r, c in np.argwhere(x != 0):
        count = sum(
            0 <= r + dr < len(x) and 0 <= c + dc < x.shape[1] and x[r + dr, c + dc] != 0
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
        )
        if count < minimum:
            y[r, c] = 0
    return y


def retain_components(x, **_):
    y = np.zeros_like(x)
    for group in components(x):
        if len(group) > 1:
            for r, c in group:
                y[r, c] = x[r, c]
    return y


def alternating_columns(x, **_):
    locations = np.argwhere(x != 0)
    assert len(locations) == 1
    r, c = locations[0]
    value = int(x[r, c])
    y = np.zeros_like(x)
    y[:, c::2] = value
    for k, column in enumerate(range(c + 1, x.shape[1], 2)):
        y[0 if k % 2 == 0 else -1, column] = 5
    return y


def block_colour_count(x, count=None, **_):
    blocks = []
    for group in components(x):
        points = np.asarray(group)
        low, high = points.min(axis=0), points.max(axis=0)
        if len(group) != 9 or not np.array_equal(high - low, [2, 2]):
            raise ValueError("A component is not a fully occupied three-by-three block")
        block = x[low[0] : high[0] + 1, low[1] : high[1] + 1]
        blocks.append((len(np.unique(block)), block))
    wanted = max(n for n, _ in blocks) if count is None else count
    selected = [block for n, block in blocks if n == wanted]
    if len(selected) != 1:
        raise ValueError("The stated colour count does not identify one block")
    return selected[0]


def translate_twos(x, down=1, right=1, **_):
    y = np.where(x == 2, 0, x)
    for r, c in np.argwhere(x == 2):
        if 0 <= r + down < len(x) and 0 <= c + right < x.shape[1]:
            y[r + down, c + right] = 2
    return y


def enclosed_fill(x, **_):
    y = x.copy()
    groups = components(np.where(x == 0, 1, 0))
    for group in groups:
        if not any(r in [0, len(x) - 1] or c in [0, x.shape[1] - 1] for r, c in group):
            for r, c in group:
                y[r, c] = 1
    return y


def majority_blocks(x, **_):
    blocks = []
    for group in components(x):
        points = np.asarray(group)
        low = points.min(axis=0)
        values, counts = np.unique([x[r, c] for r, c in group], return_counts=True)
        choices = values[counts == counts.max()]
        if len(choices) != 1:
            raise ValueError("No unique majority colour in a component")
        blocks.append((int(low[0]), int(low[1]), int(choices[0])))
    if len(blocks) != 6:
        raise ValueError("The described output requires six input components")
    blocks.sort()
    y = np.zeros((4, 5), dtype=int)
    for row in range(2):
        group = sorted(blocks[row * 3 : row * 3 + 3], key=lambda b: b[1])
        y[row + 1, 1:4] = [b[2] for b in group]
    return y


def count_blocks_to_x(x, **_):
    count = sum(
        (x[r : r + 2, c : c + 2] == 2).all()
        for r in range(len(x) - 1)
        for c in range(x.shape[1] - 1)
    )
    if not 0 <= count <= 5:
        raise ValueError("The count exceeds the five-cell sequence")
    y = np.zeros((3, 3), dtype=int)
    for r, c in [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)][:count]:
        y[r, c] = 1
    return y


def prefix_from_example(x, **_):
    values = x[0][x[0] != 0]
    if len(values) != 3:
        raise ValueError(
            "The source selects five rows only for a three-cell initial run"
        )
    y = np.zeros((5, x.shape[1]), dtype=int)
    for r in range(5):
        y[r, : 3 + r] = values[0]
    return y


def frequency_crop(x, cap=None, omit_empty_rows=False, **_):
    values, counts = np.unique(x[x != 0], return_counts=True)
    choices = values[counts == counts.max()]
    if len(choices) != 1:
        raise ValueError("The most frequent nonzero colour is tied")
    locations = np.argwhere(x == choices[0])
    low, high = locations.min(axis=0), locations.max(axis=0)
    rows = (
        np.unique(locations[:, 0])
        if omit_empty_rows
        else np.arange(low[0], high[0] + 1)
    )
    width = high[1] - low[1] + 1
    return x[rows, low[1] : low[1] + min(width, cap) if cap else high[1] + 1]


def self_tiles(x, **_):
    return np.kron(x != 0, x)


def fixed_twos_template(x, **_):
    if not np.isin(x, [0, 2]).all():
        raise ValueError("The stated final template is specified for digit 2")
    return np.kron(x == 2, decode("2002|2222|2002|0202"))


def column_summary(x, **_):
    assert len(x) % 2 == 0
    y = np.zeros((len(x) // 2, x.shape[1]), dtype=int)
    y[0] = np.where((x[len(x) // 2 :] == 1).all(axis=0), 0, 2)
    return y


def edge_centre(x, add_one=False, **_):
    assert x.shape == (3, 3)
    edge = x[[0, 1, 1, 2], [1, 0, 2, 1]]
    if add_one:
        rows = [x[1], x[:, 1]]
        common = [int(r[0]) for r in rows if (r == r[0]).all()]
        if not common or len(set(common)) != 1:
            raise ValueError("The source does not specify a unique uniform centre line")
        return np.asarray([[common[0] + 1]])
    if len(set(edge)) != 1:
        value = 3
    elif x[1, 1] == 0:
        value = 1
    elif edge[0] == 0:
        value = 2
    elif edge[0] == x[1, 1]:
        value = 6
    else:
        raise ValueError("The stated centre rule omits this configuration")
    return np.asarray([[value]])


def zero_parity(x, **_):
    return np.asarray([[0 if np.count_nonzero(x == 0) % 2 else 8]])


def grouped_columns(x, mode=True, **_):
    indices = [0, 1, 4, 8, 9] if mode else [0, 1, 4, 7, 9]
    occupied = np.flatnonzero((x != 0).any(axis=1))
    assert len(occupied) == 6 and x.shape[1] == 10
    y = np.zeros((4, 5), dtype=int)
    for group in range(2):
        rows = x[occupied[3 * group : 3 * group + 3]][:, indices]
        if mode:
            for c in range(5):
                counts = Counter(rows[:, c])
                selected = [v for v, n in counts.items() if n == max(counts.values())]
                if len(selected) != 1:
                    raise ValueError("The column mode is tied")
                y[group + 1, c] = selected[0]
        else:
            y[group + 1] = np.median(rows, axis=0).astype(int)
    return y


def triplet_tiles(x, conditional=False, **_):
    assert len(x) == 3
    a, b, c = x
    if conditional:
        if not np.array_equal(a, c):
            raise ValueError(
                "The source restricts this construction to equal outer rows"
            )
        outer = np.concatenate([a, c])[::-1]
        middle = np.concatenate([b, b])
    else:
        outer = np.concatenate([c[::-1], a])
        middle = np.concatenate([b[::-1], b])
    return np.asarray([outer, middle, outer] * 3)


def half_equality(x, **_):
    assert len(x) % 2 == 0
    h = len(x) // 2
    return np.where(x[:h] == x[h:], 2, 0)


def manhattan_path(x, **_):
    start = np.argwhere(x == 8)
    end = np.argwhere(x == 2)
    assert len(start) == len(end) == 1
    r, c = start[0]
    a, b = end[0]
    y = x.copy()
    for i in range(min(r, a), max(r, a) + 1):
        if y[i, c] == 0:
            y[i, c] = 4
    for j in range(min(c, b), max(c, b) + 1):
        if y[a, j] == 0:
            y[a, j] = 4
    return y


def run_positions(x, rectangle=False, **_):
    y = x.copy()
    for r, c in np.argwhere(x == 5):
        horizontal_end = (
            c == 0 or c == x.shape[1] - 1 or x[r, c - 1] != 5 or x[r, c + 1] != 5
        )
        vertical_end = r == 0 or r == len(x) - 1 or x[r - 1, c] != 5 or x[r + 1, c] != 5
        y[r, c] = (
            1
            if horizontal_end and vertical_end
            else 4 if horizontal_end or vertical_end else 2
        )
    return y


def retain_long_runs(x, **_):
    y = np.zeros_like(x)
    for r, row in enumerate(x):
        for match in re.finditer(r"([1-9])\1{2,}", "".join(map(str, row))):
            left, right = match.span()
            y[r, left:right] = row[left:right]
    return y


def crop_reflect(x, **_):
    return crop(x)[:, ::-1]


def subtract_first(x, zero_row_exception=False, **_):
    y = np.maximum(0, x - x[:, :1])
    if zero_row_exception:
        assert x.shape[1] == 3
        y[(x == 0).all(axis=1)] = [2, 5, 5]
    return y


def colour_frequency_list(x, **_):
    values, counts = np.unique(x[x != 0], return_counts=True)
    if len(set(counts)) != len(counts):
        raise ValueError("The source does not resolve colour-count ties")
    return values[np.argsort(-counts)][:, None]


def fixed_columns(x, **_):
    values = []
    for column in [2, 4, 6]:
        nonzero = x[:, column][x[:, column] != 0]
        if not len(nonzero):
            raise ValueError("A selected column has no nonzero digit")
        values.append(nonzero[0])
    return np.asarray(values)[:, None]


def alternating_row_tiles(x, plain=False, **_):
    return (
        np.tile(x, (1, 4))
        if plain
        else np.concatenate([x[:, ::-1], x, x[:, ::-1], x], axis=1)
    )


def central_frequency(x, **_):
    h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError(
            "The final response defines the central two-by-two selection for even dimensions"
        )
    region = x[h // 2 - 1 : h // 2 + 1, w // 2 - 1 : w // 2 + 1]
    return np.asarray([[8 if (region == 8).sum() >= (region == 0).sum() else 0]])


def classify_column_blocks(x, **_):
    assert len(x) == 3 and x.shape[1] % 3 == 0
    y = np.zeros_like(x)
    for c in range(0, x.shape[1], 3):
        block = x[:, c : c + 3]
        if (block == 5).all(axis=0).any():
            value = 3
        elif (block == 0).all(axis=0).any():
            value = 4
        elif (block == block[:, :1]).all():
            if np.array_equal(block[:, 0], [5, 0, 0]):
                value = 6
            elif np.array_equal(block[:, 0], [0, 0, 5]):
                value = 1
            else:
                raise ValueError(
                    "The repeated-column case is not given an output value"
                )
        else:
            value = 9
        y[:, c : c + 3] = value
    return y


def majority_position_value(block, column):
    five_rows = int((block == 5).all(axis=1).sum())
    zero_rows = int((block == 0).all(axis=1).sum())
    if five_rows == 1 and zero_rows == 2:
        return 6 if column == 0 else 1
    if five_rows == zero_rows == 0:
        five_count = int((block == 5).sum())
        return 3 if five_count > 9 - five_count else 4
    raise ValueError("The source gives no completed rule for this block configuration")


def majority_position_blocks(x, **_):
    """Replay the cases explicitly selected at the end of A016."""
    assert x.shape == (3, 9) and np.isin(x, [0, 5]).all()
    y = np.zeros_like(x)
    for c in range(0, 9, 3):
        y[:, c : c + 3] = majority_position_value(x[:, c : c + 3], c)
    return y


def middle_row_plus_five(x, **_):
    assert x.shape[1] == 11
    y = x.copy()
    r = 0
    while r < len(x):
        if (x[r] == 5).all():
            r += 1
            continue
        if r + 2 >= len(x) or (x[r : r + 3] == 5).all(axis=1).any():
            raise ValueError("The stated three-row grouping is incomplete")
        values = x[r + 1, [1, 5, 9]] + 5
        if (values > 9).any():
            raise ValueError("The stated addition produces a value above nine")
        row = np.concatenate(
            [
                np.repeat(values[0], 3),
                [5],
                np.repeat(values[1], 3),
                [5],
                np.repeat(values[2], 3),
            ]
        )
        y[r : r + 3] = row
        r += 3
    return y


def uniform_section_zero_union(x, **_):
    colours = []
    for row in x:
        values = np.unique(row[row != 0])
        if len(values) != 1:
            raise ValueError(
                "The source does not determine the grouping of mixed-colour or blank rows"
            )
        colours.append(values[0])
    y = x.copy()
    start = 0
    while start < len(x):
        end = start + 1
        while end < len(x) and colours[end] == colours[start]:
            end += 1
        zeros = (x[start:end] == 0).any(axis=0)
        y[start:end, zeros] = 0
        start = end
    return y


def context_template(x, **_):
    if x.shape[1] != 11 or len(x) < 2 or not np.array_equal(x[1, :3], [0, 2, 0]):
        raise ValueError(
            "The final response chooses its first-row template for the stated 020 context"
        )
    y = np.tile(decode("77758885999"), (len(x), 1))
    y[0] = decode("99956665777")[0]
    y[(x == 5).all(axis=1)] = 5
    return y


def prefix_row_cycle(x, first_three=False, **_):
    if first_three:
        count, cycle, remove = 3, 3, 1
    else:
        matches = np.flatnonzero((x[:, :2] == 0).all(axis=1))
        if not len(matches) or matches[0] == 0:
            raise ValueError("No nonempty source set precedes the first 00 row")
        count, cycle, remove = int(matches[0] + 1), int(matches[0]), 2
    if len(x) < count:
        raise ValueError("The input has fewer rows than the retained prefix")
    y = x.copy()
    for r in range(count, len(x)):
        y[r] = x[(r - count) % cycle]
        y[r, :remove] = 0
    return y


def rightward_carry(x, two_stage=False, **_):
    y = x.copy()
    carry = 0
    for r, row in enumerate(x):
        positions = np.flatnonzero(row != 0)
        if len(positions):
            c = positions[0]
            y[r, c:] = row[c]
            carry = row[c]
        elif not two_stage:
            y[r, -1] = carry
    if two_stage:
        for c in range(x.shape[1]):
            carry = 0
            for r in range(len(x)):
                if y[r, c] != 0:
                    carry = y[r, c]
                elif carry:
                    y[r, c] = carry
    return y


def diagonal_string(x, clip_to_input=False, **_):
    assert len(x) == 1
    width = x.shape[1]
    size = width * int((x != 0).sum())
    y = np.zeros((size, size), dtype=int)
    for r in range(size):
        for j, value in enumerate(x[0]):
            if clip_to_input and r >= width:
                shift = r - width + 1
                column = size - width + j - shift
                if j < shift:
                    continue
            else:
                column = size - 1 - r + j
            if 0 <= column < size:
                y[r, column] = value
    return y


def shifted_path_columns(x, **_):
    blue, red = np.argwhere(x == 8), np.argwhere(x == 2)
    assert len(blue) == len(red) == 1
    r, c = blue[0]
    a, b = red[0]
    if c == 0:
        raise ValueError("The stated below-blue column falls outside the grid")
    y = x.copy()
    y[:r, c] = 4
    y[r + 1 :, c - 1] = 4
    y[a, :b] = 4
    y[r, c], y[a, b] = 8, 2
    return y


def marked_row_cycle(x, **_):
    marked = np.flatnonzero(x[:, 0] == 5)
    assert len(marked)
    y = x.copy()
    last = np.flatnonzero((x != 0).any(axis=1))[-1]
    for r in range(last + 1, len(x)):
        y[r] = x[marked[(r - last - 1) % len(marked)]]
        y[r, 0] = 0
    return y


def shape_lookup(x, examples, **_):
    lookup = {}
    for a, b in examples:
        assert a.shape == b.shape == (3, 9)
        for c in range(0, 9, 3):
            key = tuple(a[:, c : c + 3].ravel())
            values = np.unique(b[:, c : c + 3])
            assert len(values) == 1
            value = int(values[0])
            if key in lookup and lookup[key] != value:
                raise ValueError(
                    "The demonstrated shape-to-colour relation is inconsistent"
                )
            lookup[key] = value
    y = np.zeros_like(x)
    for c in range(0, 9, 3):
        key = tuple(x[:, c : c + 3].ravel())
        if key not in lookup:
            raise ValueError("The input shape has no demonstrated colour")
        y[:, c : c + 3] = lookup[key]
    return y


def blocks(x):
    assert x.shape[1] == 11
    for r in range(len(x) - 2):
        if (r == 0 or (x[r - 1] == 5).all()) and not (x[r : r + 3] == 5).all(
            axis=1
        ).any():
            for c in [0, 4, 8]:
                yield r, c, x[r : r + 3, c : c + 3]


def centre_lookup(x, examples, **_):
    lookup = {}
    for a, b in examples:
        for r, c, block in blocks(a):
            centre = int(block[1, 1])
            values = np.unique(b[r : r + 3, c : c + 3])
            assert len(values) == 1
            value = int(values[0])
            if centre in lookup and lookup[centre] != value:
                raise ValueError(
                    "The demonstrated centre-to-colour relation is inconsistent"
                )
            lookup[centre] = value
    y = x.copy()
    for r, c, block in blocks(x):
        if int(block[1, 1]) not in lookup:
            raise ValueError("The central colour has no demonstrated output")
        y[r : r + 3, c : c + 3] = lookup[int(block[1, 1])]
    return y


def perpendicular_bands(x, **_):
    results = []
    for a in [x, x.T]:
        try:
            y = uniform_section_zero_union(a)
            results.append(y if a is x else y.T)
        except ValueError:
            continue
    if not results or any(not np.array_equal(y, results[0]) for y in results):
        raise ValueError("The strip orientation is not uniquely specified")
    return results[0]


def mirrored_row_stack(x, **_):
    return np.tile(np.concatenate([x[:, ::-1], x], axis=1), (3, 1))


def neither_vertical_half(x, **_):
    assert len(x) % 2 == 0
    half = len(x) // 2
    return np.where((x[:half] == 0) & (x[half:] == 0), 2, 0)


def ascending_colour_frequency_list(x, **_):
    return colour_frequency_list(x)[::-1]


def flip_top_bottom(x, **_):
    return x[::-1]


def interior_extensions(x, **_):
    points = np.argwhere(x == 5)
    if not len(points):
        raise ValueError("No grey frame is present")
    lo, hi = points.min(axis=0), points.max(axis=0)
    y = x.copy()
    for r, c in np.argwhere(x == 0):
        if lo[0] <= r <= hi[0] and lo[1] <= c <= hi[1]:
            y[r, c] = 2
    red = np.argwhere(y == 2)
    for r, c in red:
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            a, b = r + dr, c + dc
            while 0 <= a < len(x) and 0 <= b < x.shape[1] and x[a, b] != 5:
                if y[a, b] == 0:
                    y[a, b] = 1
                a += dr
                b += dc
    return y


def nearest_side_colour(x, **_):
    y = x.copy()
    h, w = x.shape
    left = np.unique(x[:, 0])
    right = np.unique(x[:, -1])
    if len(left) != 1 or len(right) != 1:
        raise ValueError("The two side bars have no unique colours")
    for r, c in np.argwhere(x == 3):
        if c == w - 1 - c:
            raise ValueError("The marker is equally close to the two bars")
        y[r, c] = left[0] if c < w - 1 - c else right[0]
    return y


def compartment_colours(x, **_):
    rs = np.flatnonzero((x == 8).all(axis=1))
    cs = np.flatnonzero((x == 8).all(axis=0))
    if len(rs) != 2 or len(cs) != 2:
        raise ValueError("Two horizontal and two vertical dividers are required")
    y = x.copy()
    r0, r1 = rs
    c0, c1 = cs
    y[:r0, c0 + 1 : c1] = 2
    y[r0 + 1 : r1, :c0] = 4
    y[r0 + 1 : r1, c0 + 1 : c1] = 6
    y[r0 + 1 : r1, c1 + 1 :] = 3
    y[r1 + 1 :, c0 + 1 : c1] = 1
    return y


def height_steps(x, **_):
    points = np.argwhere(x == 5)
    cols = np.unique(points[:, 1])
    rows = np.unique(points[:, 0])
    if len(cols) != 1 or not np.array_equal(rows, np.arange(len(rows))):
        raise ValueError("A top-aligned grey bar is required")
    center = int(cols[0])
    height = len(rows)
    y = x.copy()
    for c in range(x.shape[1]):
        if c == center:
            continue
        extent = height + 2 * (center - c)
        y[: max(0, min(len(x), extent)), c] = 8 if c < center else 6
    return y


def solid_rectangles(x, mask):
    rectangles = []
    h, w = x.shape
    for top in range(h):
        valid = np.ones(w, dtype=bool)
        for bottom in range(top, h):
            valid &= mask[bottom]
            starts = np.flatnonzero(valid & np.r_[True, ~valid[:-1]])
            ends = np.flatnonzero(valid & np.r_[~valid[1:], True])
            for a, b in zip(starts, ends):
                rectangles.append(
                    ((bottom - top + 1) * (b - a + 1), top, bottom, int(a), int(b))
                )
    return rectangles


def rectangle_cores(x, **_):
    y = np.zeros_like(x)
    for group in components(x):
        mask = np.zeros_like(x, dtype=bool)
        for r, c in group:
            mask[r, c] = True
        options = solid_rectangles(x, mask)
        best = max(v[0] for v in options)
        chosen = [v for v in options if v[0] == best]
        if best == 1:
            continue
        if len(chosen) != 1:
            raise ValueError(
                "The component has multiple equally large rectangular cores"
            )
        _, top, bottom, left, right = chosen[0]
        y[top : bottom + 1, left : right + 1] = x[top : bottom + 1, left : right + 1]
    return y


def largest_solid_rectangle(x, **_):
    options = []
    for value in np.unique(x[x != 0]):
        options += [(v, int(value)) for v in solid_rectangles(x, x == value)]
    largest = max(v[0][0] for v in options)
    chosen = [v for v in options if v[0][0] == largest]
    if largest <= 1 or len(chosen) != 1:
        raise ValueError("No unique multisquare monochrome rectangle is specified")
    (_, top, bottom, left, right), value = chosen[0]
    y = np.zeros_like(x)
    y[top : bottom + 1, left : right + 1] = value
    return y


def concentric_rings(x, **_):
    key = x[0]
    last = np.flatnonzero(key)[-1]
    palette = key[: last + 1]
    points = np.argwhere(x[2:] != 0)
    if len(points) != 1:
        raise ValueError("One starting cell below the key is required")
    r, c = points[0] + [2, 0]
    y = x.copy()
    for i, j in np.ndindex(x.shape):
        if i < 2:
            continue
        distance = max(abs(i - r), abs(j - c))
        y[i, j] = palette[distance] if distance < len(palette) else 0
    return y


def repair_yellow_symmetry(x, **_):
    y = x.copy()
    h, w = x.shape
    for r, c in np.argwhere(x == 4):
        options = {
            int(x[a, b])
            for a, b in [(h - 1 - r, c), (r, w - 1 - c), (h - 1 - r, w - 1 - c)]
            if x[a, b] != 4
        }
        if len(options) != 1:
            raise ValueError("The reflected cells do not give one replacement colour")
        y[r, c] = next(iter(options))
    return y


def blue_cross(x, **_):
    colours = np.unique(x[x != 0])
    if len(colours) != 1 or colours[0] not in [1, 8]:
        raise ValueError("The description specifies only blue inputs")
    return decode("050|555|050")


def repeat_colored_rows(x, **_):
    y = x.copy()
    end = np.flatnonzero((x != 0).any(axis=1))[-1] + 1
    pattern = x[: end - 1].copy()
    pattern[pattern == 5] = 0
    for r in range(end, len(x)):
        y[r] = pattern[(r - end) % len(pattern)]
    return y


def nearest_bar(x, **_):
    if np.all(x[0] == x[0, 0]) and np.all(x[-1] == x[-1, 0]):
        return nearest_side_colour(x.T).T
    return nearest_side_colour(x)


def cross_color(x, edge_centers=False, **_):
    mid = np.asarray([x[0, 1], x[1, 0], x[1, 2], x[2, 1]])
    if edge_centers:
        return np.array([[2 if np.all(mid == 0) else 1]])
    if not np.array_equal(
        x != 0, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    ):
        raise ValueError("Only the cross is specified")
    return np.array([[2]])


def fixed_tile_positions(x, **_):
    return np.kron(
        np.array([[1, 0, 0, 1], [1, 1, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1]]), x
    )


def unmarked_stripes(x, **_):
    ((r, c),) = np.argwhere(x != 0)
    y = np.zeros_like(x)
    y[: r + 1, c::2] = x[r, c]
    return y


def center_between_markers(x, **_):
    green, red = np.argwhere(x == 3), np.argwhere(x == 2)
    delta = green.max(0) + green.min(0) - red.min(0) - red.max(0)
    if np.any(delta % 2):
        raise ValueError("Two centers are equally close")
    y = np.where(x == 2, 0, x)
    y[tuple((red + delta // 2).T)] = 2
    return y


def block_corners(x, **_):
    y = np.zeros((4, 5), dtype=int)
    y[1, 1:4] = x[1, [1, 4, 7]]
    y[2, 1:4] = x[7, [2, 5, 8]]
    return y


def fixed_regions(x, top=7, middle=6, **_):
    y = compartment_colours(x)
    y[y == 2] = top
    y[y == 6] = middle
    return y


def red_rays(x, **_):
    # With no red source cells the operation leaves the input intact.
    if (x == 2).any():
        raise ValueError("Red seed cells require explicit line tracing")
    return x.copy()


def corner_bands(x, **_):
    """Apply the final lower-corner conditions as well as the initial band definitions."""
    height, width = x.shape
    i, j = np.where(x == 2)
    top, bottom = (height + 2) // 3, height - height // 3
    left, right = (width + 2) // 3, width - width // 3
    y = np.zeros((3, 3), dtype=int)
    y[0, 0] = i.min() < top and j.min() < left
    y[0, 2] = i.min() < top and j.max() >= right
    y[1, 1] = ((i >= top) & (i < bottom)).any() and ((j >= left) & (j < right)).any()
    y[2, 0] = ((i >= bottom) & (j < left)).any()
    y[2, 2] = ((i >= bottom) & (j >= right)).any()
    return y


def shift_between_borders(x, **_):
    """Center the red shape horizontally between the fixed marker rows."""
    rows = np.unique(np.where(x == 3)[0])
    red = np.argwhere(x == 2)
    if (
        red[:, 0].min() + red[:, 0].max() != rows.sum()
        or np.isin(red[:, 0], rows).any()
    ):
        raise ValueError("Vertical displacement is unspecified")
    shift = (x.shape[1] - 1 - red[:, 1].max() - red[:, 1].min()) // 2
    y = np.where(x == 2, 0, x)
    y[red[:, 0], red[:, 1] + shift] = 2
    return y


def stated_example_features(name, x):
    """Predictions that remain defined without a complete output grid."""
    if name == "shift_between_borders":
        for r in np.unique(np.where(x == 3)[0]):
            for c in range(x.shape[1]):
                yield int(r), c, int(x[r, c])
    if name == "majority_position_blocks":
        for c in (0, 3, 6):
            try:
                value = majority_position_value(x[:, c : c + 3], c)
            except ValueError:
                continue
            for r, j in np.ndindex(3, 3):
                yield r, c + j, value


def move_two(x, **_):
    red = np.argwhere(x == 2)
    green = np.argwhere(x == 3)
    options = []
    for delta in ((2, 0), (-2, 0), (0, 2), (0, -2)):
        cells = red + delta
        if np.any(cells <= 0) or np.any(cells >= np.array(x.shape) - 1):
            continue
        if np.any(np.abs(cells[:, None, :] - green).sum(2) <= 1):
            continue
        options.append(cells)
    if len(options) != 1:
        raise ValueError(
            "No unique two-cell move clears the boundary and green markers"
        )
    result = np.where(x == 2, 0, x)
    result[tuple(options[0].T)] = 2
    return result


R1_RULES = dict(
    corner_bands=corner_bands,
    shift_between_borders=shift_between_borders,
    pixel_repeat=pixel_repeat,
    stencil=stencil,
    rotate_arm=rotate_arm,
    horizontal_fill=horizontal_fill,
    overlay=overlay,
    half_turn=half_turn,
    sorted_reversed_rows=sorted_reversed_rows,
    block_summary=block_summary,
    band_nonzero_order=band_nonzero_order,
    crop=crop,
    gravity=gravity,
    border_recolor=border_recolor,
    connect_eights=connect_eights,
    frame_seed=frame_seed,
    reflected_tiles=reflected_tiles,
    rank_zero_columns=rank_zero_columns,
    recolor_fives=recolor_fives,
    mirror_recolor=mirror_recolor,
    move_terminal_threes=move_terminal_threes,
    flood_colour=flood_colour,
    shift_blocks=shift_blocks,
    upward_stripes=upward_stripes,
    bottom_seed_stripes=bottom_seed_stripes,
    expanding_prefix=expanding_prefix,
    nine_tiles=nine_tiles,
    digit_template=digit_template,
    shift_markers=shift_markers,
    blank_rows=blank_rows,
    palette_rings=palette_rings,
    central_symmetry=central_symmetry,
    isolated_block=isolated_block,
    block_position_bins=block_position_bins,
    trim_runs=trim_runs,
    row_template_repair=row_template_repair,
    stepped_fill=stepped_fill,
    pillar_sections=pillar_sections,
    median_row_extract=median_row_extract,
    numeric_row_recipe=numeric_row_recipe,
    centered_rows=centered_rows,
    five_to_ten_recipe=five_to_ten_recipe,
    symmetric_zero_repair=symmetric_zero_repair,
    common_aligned_runs=common_aligned_runs,
    count_marker_row=count_marker_row,
    adjacent_context=adjacent_context,
    odd_seed_stripes=odd_seed_stripes,
)

MODEL_RULES = dict(
    R1_RULES,
    prefix_from_example=prefix_from_example,
    frequency_crop=frequency_crop,
    self_tiles=self_tiles,
    fixed_twos_template=fixed_twos_template,
    column_summary=column_summary,
    edge_centre=edge_centre,
    zero_parity=zero_parity,
    grouped_columns=grouped_columns,
    triplet_tiles=triplet_tiles,
    half_equality=half_equality,
    manhattan_path=manhattan_path,
    run_positions=run_positions,
    retain_long_runs=retain_long_runs,
    crop_reflect=crop_reflect,
    subtract_first=subtract_first,
    colour_frequency_list=colour_frequency_list,
    fixed_columns=fixed_columns,
    alternating_row_tiles=alternating_row_tiles,
    central_frequency=central_frequency,
    classify_column_blocks=classify_column_blocks,
    middle_row_plus_five=middle_row_plus_five,
    uniform_section_zero_union=uniform_section_zero_union,
    context_template=context_template,
    prefix_row_cycle=prefix_row_cycle,
    rightward_carry=rightward_carry,
    diagonal_string=diagonal_string,
    shifted_path_columns=shifted_path_columns,
    majority_position_blocks=majority_position_blocks,
    majority_blocks=majority_blocks,
    marked_row_cycle=marked_row_cycle,
    shape_lookup=shape_lookup,
    centre_lookup=centre_lookup,
    perpendicular_bands=perpendicular_bands,
    mirrored_row_stack=mirrored_row_stack,
    neither_vertical_half=neither_vertical_half,
    ascending_colour_frequency_list=ascending_colour_frequency_list,
    flip_top_bottom=flip_top_bottom,
)

HUMAN_RULES = dict(
    MODEL_RULES,
    repeat_colored_rows=repeat_colored_rows,
    nearest_bar=nearest_bar,
    move_two=move_two,
    cross_color=cross_color,
    fixed_tile_positions=fixed_tile_positions,
    unmarked_stripes=unmarked_stripes,
    center_between_markers=center_between_markers,
    block_corners=block_corners,
    fixed_regions=fixed_regions,
    red_rays=red_rays,
    unchanged=lambda x, **_: x.copy(),
    four_copies=lambda x, **_: np.tile(x, (2, 2)),
    nearest_colour=nearest_colour,
    minimum_neighbours=minimum_neighbours,
    retain_components=retain_components,
    alternating_columns=alternating_columns,
    block_colour_count=block_colour_count,
    translate_twos=translate_twos,
    enclosed_fill=enclosed_fill,
    count_blocks_to_x=count_blocks_to_x,
    remove_grey=lambda x, **_: np.where(x == 5, 0, x),
    black_to_grey=lambda x, **_: np.where(x == 0, 5, x),
    translate_all_left=lambda x, **_: np.concatenate(
        [x[:, 1:], np.zeros((len(x), 1), dtype=int)], axis=1
    ),
    rank_zero_rows=lambda x, **_: rank_zero_columns(x.T).T,
    interior_extensions=interior_extensions,
    nearest_side_colour=nearest_side_colour,
    compartment_colours=compartment_colours,
    height_steps=height_steps,
    rectangle_cores=rectangle_cores,
    largest_solid_rectangle=largest_solid_rectangle,
    concentric_rings=concentric_rings,
    repair_yellow_symmetry=repair_yellow_symmetry,
    blue_cross=blue_cross,
    crop_zoom=lambda x, **_: crop(x, zoom=True),
)
