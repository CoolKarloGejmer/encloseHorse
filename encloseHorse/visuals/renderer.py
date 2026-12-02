"""BoardVisualizer: draw up to 70 encloseHorse boards in one window.

    from encloseHorse.visuals import BoardVisualizer

    vis = BoardVisualizer()
    vis.render(env.boards)       # non-blocking, call it every step if you like
    vis.show(env.boards)         # blocks until the window is closed (Esc / X)
    frame = vis.to_array(env.boards, size=(1280, 720))   # headless RGB ndarray
    vis.save(env.boards, "boards.png")
    vis.close()

`boards` is a (k, rows, cols) integer array of TILES codes, a single
(rows, cols) board, or any object with a `.boards` attribute (e.g. Env).
Board size is read from the array on every call, so changing DIMENSION
just works. Only the first 70 boards are drawn.
"""
import os
import time
import warnings

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
try:
    import pygame
except ImportError as e:  # pragma: no cover
    raise ImportError("encloseHorse.visuals needs pygame-ce: pip install pygame-ce") from e

import numpy as np

from encloseHorse.conf.config import TILES
from encloseHorse.visuals.layout import MAX_BOARDS, compute_layout
from encloseHorse.visuals.textures import TextureSet, board_image, build_lut

FRAME_COLOR = (34, 42, 28)
FRAME_INNER = (74, 86, 58)
SHADOW = (0, 0, 0, 70)


class _Compositor:
    """Draws a set of boards onto a surface of a given size, with caching."""

    def __init__(self, textures: TextureSet, lut: np.ndarray, labels: bool):
        self.textures = textures
        self.lut = lut
        self.labels = labels
        self._layout_key = None
        self._layout = None
        self._static = None
        self._label_surfs = []
        self._boards = {}          # slot -> (bytes, surface)

    def _rebuild(self, n, shape, size):
        layout = compute_layout(n, shape, size)
        if self._layout is None or layout.tile != self._layout.tile:
            self._boards.clear()
        self._layout = layout

        w, h = size
        bg = self.textures.background(w, h)
        static = pygame.surfarray.make_surface(np.ascontiguousarray(bg.transpose(1, 0, 2)))
        f = layout.frame
        shadow = pygame.Surface((layout.board_w, layout.board_h), pygame.SRCALPHA)
        shadow.fill(SHADOW)
        off = max(2, f)
        for x, y in layout.positions:
            static.blit(shadow, (x + off, y + off))
            rect = pygame.Rect(x, y, layout.board_w, layout.board_h)
            pygame.draw.rect(static, FRAME_COLOR, rect)
            if f >= 3:
                pygame.draw.rect(static, FRAME_INNER, rect.inflate(-2 * (f - 1), -2 * (f - 1)), 1)
        self._static = static

        self._label_surfs = []
        if self.labels and n:
            if not pygame.font.get_init():
                pygame.font.init()
            fsize = max(11, min(22, int(layout.tile * 1.1)))
            font = pygame.font.Font(None, fsize)
            for i in range(n):
                text = font.render(str(i), True, (255, 255, 255))
                pad = 2
                pill = pygame.Surface((text.get_width() + 2 * pad + 1, text.get_height() + pad), pygame.SRCALPHA)
                pygame.draw.rect(pill, (0, 0, 0, 150), pill.get_rect(), border_radius=3)
                pill.blit(text, (pad + 1, pad // 2 + 1))
                self._label_surfs.append(pill)

    def draw(self, boards: np.ndarray, target: pygame.Surface):
        size = target.get_size()
        key = (len(boards), boards.shape[1:], size)
        if key != self._layout_key:
            self._rebuild(len(boards), boards.shape[1:], size)
            self._layout_key = key

        layout = self._layout
        target.blit(self._static, (0, 0))
        f = layout.frame
        for i, (x, y) in enumerate(layout.positions):
            target.blit(self._board_surface(i, boards[i], layout.tile), (x + f, y + f))
            if self._label_surfs:
                target.blit(self._label_surfs[i], (x + f, y + f))

    def _board_surface(self, slot, board, tile):
        raw = board.tobytes()
        hit = self._boards.get(slot)
        if hit is not None and hit[0] == raw:
            return hit[1]
        img = board_image(board, self.lut, self.textures, tile)
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(img.transpose(1, 0, 2)))
        if pygame.display.get_surface() is not None:
            surf = surf.convert()
        self._boards[slot] = (raw, surf)
        return surf


class BoardVisualizer:
    def __init__(self, size=(1280, 720), title="encloseHorse", labels=True, max_fps=None,
                 tiles=None, seed=7):
        """
        size     initial window size (the window is resizable)
        labels   draw the env index in each board's corner
        max_fps  if set, render() skips redraws that come faster than this
                 (window events are still handled, so it never freezes)
        tiles    tile-name -> code mapping, defaults to conf.config.TILES
        """
        self.size = tuple(size)
        self.title = title
        self.max_fps = max_fps
        self._lut = build_lut(TILES if tiles is None else tiles)
        self._textures = TextureSet(seed)
        self._win = _Compositor(self._textures, self._lut, labels)
        self._off = _Compositor(self._textures, self._lut, labels)
        self._screen = None
        self._user_closed = False
        self._last_draw = 0.0
        self._warned = False
        self._caption = None

    # ---------- input ----------

    def _prepare(self, boards):
        boards = getattr(boards, "boards", boards)
        boards = np.asarray(boards)
        if boards.ndim == 2:
            boards = boards[None]
        if boards.ndim != 3:
            raise ValueError(f"expected boards of shape (k, rows, cols), got {boards.shape}")
        total = len(boards)
        if total > MAX_BOARDS:
            if not self._warned:
                warnings.warn(f"{total} boards given, only the first {MAX_BOARDS} are drawn", stacklevel=3)
                self._warned = True
            boards = boards[:MAX_BOARDS]
        return boards, total

    # ---------- window ----------

    def _ensure_window(self):
        if self._screen is None:
            pygame.display.init()
            pygame.font.init()
            self._screen = pygame.display.set_mode(self.size, pygame.RESIZABLE)
            self._caption = None

    def _pump(self) -> bool:
        """Handle pending window events. False once the user closed the window."""
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                self._user_closed = True
                self.close()
                return False
        return True

    def _set_caption(self, shown, total):
        cap = f"{self.title} - {shown} envs" if shown == total else \
            f"{self.title} - {shown}/{total} envs ({total - shown} not drawn)"
        if cap != self._caption:
            pygame.display.set_caption(cap)
            self._caption = cap

    def _draw_window(self, boards, total):
        self._set_caption(len(boards), total)
        self._win.draw(boards, self._screen)
        pygame.display.flip()
        self._last_draw = time.perf_counter()

    # ---------- public ----------

    @property
    def is_open(self) -> bool:
        return self._screen is not None

    def render(self, boards) -> bool:
        """Draw boards without blocking. Returns False if the user closed the window
        (later calls then do nothing, so a training loop is never interrupted)."""
        if self._user_closed:
            return False
        self._ensure_window()
        if not self._pump():
            return False
        if self.max_fps and time.perf_counter() - self._last_draw < 1.0 / self.max_fps:
            return True
        boards, total = self._prepare(boards)
        self._draw_window(boards, total)
        return True

    def show(self, boards, fps=30):
        """Draw boards and block until the window is closed (Esc or the X button)."""
        boards, total = self._prepare(boards)
        self._user_closed = False
        self._ensure_window()
        clock = pygame.time.Clock()
        last_size = None
        while self._pump():
            size = self._screen.get_size()
            if size != last_size:
                self._draw_window(boards, total)
                last_size = size
            clock.tick(fps)

    def to_array(self, boards, size=None) -> np.ndarray:
        """Render without a window. Returns a uint8 (height, width, 3) RGB array."""
        return pygame.surfarray.array3d(self._render_surface(boards, size)).transpose(1, 0, 2).copy()

    def save(self, boards, path, size=None):
        """Render without a window and write an image file (png, jpg, bmp)."""
        pygame.image.save(self._render_surface(boards, size), str(path))

    def _render_surface(self, boards, size):
        boards, _ = self._prepare(boards)
        surf = pygame.Surface(tuple(size or self.size))
        self._off.draw(boards, surf)
        return surf

    def close(self):
        if self._screen is not None:
            pygame.display.quit()
            self._screen = None
            # boards cached with convert() belong to the old display
            self._win = _Compositor(self._textures, self._lut, self._win.labels)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
