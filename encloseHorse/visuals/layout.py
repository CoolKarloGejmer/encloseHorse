"""Grid layout optimiser: fit N boards into a window as large as possible.

Pure python, no pygame. Works for any board shape, so changing DIMENSION
(or using rectangular boards) needs no changes here.
"""
from dataclasses import dataclass
from math import ceil

MAX_COLS = 10
MAX_ROWS = 7
MAX_BOARDS = MAX_COLS * MAX_ROWS


def frame_width(tile: int) -> int:
    """Thickness of the dark frame around a board, scaled with tile size."""
    return max(2, min(6, round(tile * 0.25)))


def default_gap(width: int, height: int) -> int:
    """Spacing between boards and around the window edge."""
    return max(6, min(width, height) // 80)


@dataclass(frozen=True)
class Layout:
    cols: int
    rows: int
    tile: int            # pixel size of one board cell
    frame: int           # frame thickness around each board
    board_w: int         # outer board width in pixels (frame included)
    board_h: int         # outer board height in pixels (frame included)
    positions: tuple     # top-left (x, y) of each board's outer rect, in env order

    @property
    def inner_offset(self) -> int:
        return self.frame


def _largest_tile(avail_w: float, avail_h: float, bw: int, bh: int) -> int:
    t = int(min(avail_w / bw, avail_h / bh))
    while t > 1 and (bw * t + 2 * frame_width(t) > avail_w or bh * t + 2 * frame_width(t) > avail_h):
        t -= 1
    return max(t, 1)


def compute_layout(n: int, board_shape: tuple, size: tuple, gap: int | None = None,
                   max_cols: int = MAX_COLS, max_rows: int = MAX_ROWS) -> Layout:
    """Pick the column count that gives the biggest tiles for `n` boards.

    n           number of boards to draw (callers clip it to max_cols * max_rows)
    board_shape (rows, cols) of one board, in cells
    size        (width, height) of the drawing area in pixels
    """
    width, height = size
    bh, bw = board_shape
    if gap is None:
        gap = default_gap(width, height)
    n = min(n, max_cols * max_rows)
    if n <= 0:
        return Layout(0, 0, 1, frame_width(1), 0, 0, ())

    best = None
    for cols in range(ceil(n / max_rows), min(n, max_cols) + 1):
        rows = ceil(n / cols)
        avail_w = (width - (cols + 1) * gap) / cols
        avail_h = (height - (rows + 1) * gap) / rows
        tile = _largest_tile(avail_w, avail_h, bw, bh)
        empty = cols * rows - n
        fits = bw * tile + 2 * frame_width(tile) <= avail_w and bh * tile + 2 * frame_width(tile) <= avail_h
        # biggest tile wins; then one that fits (only matters in tiny windows);
        # then fewest empty slots; then fewer columns
        score = (tile, fits, -empty, -cols)
        if best is None or score > best[0]:
            best = (score, cols, rows, tile)

    _, cols, rows, tile = best
    frame = frame_width(tile)
    board_w = bw * tile + 2 * frame
    board_h = bh * tile + 2 * frame

    grid_h = rows * board_h + (rows - 1) * gap
    y0 = (height - grid_h) // 2
    positions = []
    for r in range(rows):
        in_row = min(cols, n - r * cols)
        row_w = in_row * board_w + (in_row - 1) * gap
        x0 = (width - row_w) // 2          # partial last row is centred too
        y = y0 + r * (board_h + gap)
        for c in range(in_row):
            positions.append((x0 + c * (board_w + gap), y))

    return Layout(cols, rows, tile, frame, board_w, board_h, tuple(positions))
