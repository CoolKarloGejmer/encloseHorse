"""Procedural pixel-art textures for board tiles, plus the board compositor.

Every texture is generated with numpy at BASE x BASE pixels from a fixed seed
(same look every run, no asset files) and resampled to the requested tile
size on demand. Results are cached per (tile key, size).

Water and obstacle tiles join with same-type neighbours (the rim is only
drawn on sides facing a different tile). Walls never join: every wall is
its own stone block.
"""
import numpy as np

BASE = 16
N_VARIANTS = 4

KIND_EMPTY, KIND_WALL, KIND_OBSTACLE, KIND_WATER, KIND_HORSE, KIND_UNKNOWN = range(6)
JOINABLE = (KIND_OBSTACLE, KIND_WATER)
GRASS_LIKE = (KIND_EMPTY, KIND_HORSE)

_NAME_TO_KIND = {
    'empty': KIND_EMPTY,
    'wall': KIND_WALL,
    'obstacle': KIND_OBSTACLE,
    'water': KIND_WATER,
    'horse': KIND_HORSE,
}

# neighbour bits: orthogonal, then diagonal (diagonals only kept when both
# adjacent orthogonals are the same kind, i.e. when they matter for corners)
N, E, S, W, NE, SE, SW, NW = (1 << i for i in range(8))

# horse sprite, facing right. B body, D mane/tail, L muzzle, K eye, H hoof
_HORSE = [
    "................",
    "............D...",
    "...........DBB..",
    "..........DBKBB.",
    "..........DBBBBL",
    ".........DDBB.LL",
    ".........DBB....",
    "..DBBBBBBBBB....",
    ".DDBBBBBBBBB....",
    ".D.BBBBBBBBB....",
    "D..BBBBBBBBB....",
    "...BB.B...BB.B..",
    "...B..B...B..B..",
    "...B..B...B..B..",
    "...H..H...H..H..",
    "................",
]
_HORSE_COLORS = {
    'B': (150, 94, 48),
    'D': (70, 40, 22),
    'L': (205, 170, 130),
    'K': (20, 12, 8),
    'H': (45, 35, 30),
}
_HORSE_OUTLINE = (38, 24, 14)


def build_lut(tiles: dict) -> np.ndarray:
    """Map tile codes (0..255) to texture kinds. Unknown codes -> KIND_UNKNOWN."""
    lut = np.full(256, KIND_UNKNOWN, dtype=np.uint8)
    for name, code in tiles.items():
        if 0 <= int(code) <= 255:
            lut[int(code)] = _NAME_TO_KIND.get(name, KIND_UNKNOWN)
    return lut


def neighbour_masks(kinds: np.ndarray) -> np.ndarray:
    """8-neighbour same-kind mask for joinable tiles, 0 for everything else."""
    h, w = kinds.shape
    pad = np.full((h + 2, w + 2), -1, dtype=np.int16)
    pad[1:-1, 1:-1] = kinds

    def same(dr, dc):
        return pad[1 + dr:1 + dr + h, 1 + dc:1 + dc + w] == kinds

    n, e, s, w_ = same(-1, 0), same(0, 1), same(1, 0), same(0, -1)
    ne = same(-1, 1) & n & e
    se = same(1, 1) & s & e
    sw = same(1, -1) & s & w_
    nw = same(-1, -1) & n & w_
    m = (n * N) | (e * E) | (s * S) | (w_ * W) | (ne * NE) | (se * SE) | (sw * SW) | (nw * NW)
    return np.where(np.isin(kinds, JOINABLE), m, 0).astype(np.int32)


def _resample(img: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbour when enlarging (crisp pixels), area-average when shrinking."""
    src = img.shape[0]
    if size == src:
        return img
    if size > src:
        idx = (np.arange(size) * src) // size
        return img[idx][:, idx]
    edges = np.arange(size + 1) * (src / size)
    j = np.arange(src)
    lo = np.maximum(edges[:-1, None], j[None, :])
    hi = np.minimum(edges[1:, None], j[None, :] + 1)
    a = np.clip(hi - lo, 0, None)
    a /= a.sum(axis=1, keepdims=True)
    return np.einsum('ij,jkc,lk->ilc', a, img, a)


class TextureSet:
    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        self._base = {
            KIND_EMPTY: [self._grass_light() for _ in range(N_VARIANTS)],
            KIND_WALL: [self._wall() for _ in range(N_VARIANTS)],
            KIND_OBSTACLE: [self._dirt() for _ in range(N_VARIANTS)],
            KIND_WATER: [self._water() for _ in range(N_VARIANTS)],
            KIND_UNKNOWN: [self._unknown()] * N_VARIANTS,
        }
        self._base[KIND_HORSE] = [self._horse_on(g) for g in self._base[KIND_EMPTY]]
        self._bg_tile = self._grass_dark()
        self._cache = {}
        self._cache_size = None
        self._bg_cache = {}

    # ---------- base textures (float32, BASE x BASE x 3) ----------

    def _noise_fill(self, color, amp, size=BASE):
        img = np.empty((size, size, 3), np.float32)
        img[:] = color
        img += self.rng.normal(0, amp, (size, size, 1))
        img += self.rng.normal(0, amp * 0.3, (size, size, 3))
        return img

    def _speckle(self, img, color, density, size=1):
        n = img.shape[0]
        hits = self.rng.random((n, n)) < density
        for r, c in np.argwhere(hits):
            img[r:r + size, c:c + 1] = color

    def _grass_light(self):
        img = self._noise_fill((118, 182, 74), 5)
        self._speckle(img, (140, 202, 92), 0.07, size=2)
        self._speckle(img, (96, 158, 60), 0.05, size=2)
        return img

    def _grass_dark(self, size=48):
        img = self._noise_fill((62, 112, 44), 7, size)
        self._speckle(img, (48, 92, 36), 0.10, size=2)
        self._speckle(img, (82, 138, 56), 0.06, size=2)
        self._speckle(img, (150, 170, 80), 0.004)
        return img

    def _dirt(self):
        img = self._noise_fill((132, 94, 58), 8)
        self._speckle(img, (168, 134, 98), 0.05)
        self._speckle(img, (98, 68, 42), 0.06)
        self._speckle(img, (104, 150, 62), 0.025, size=2)   # a few grass tufts
        return img

    def _water(self):
        img = self._noise_fill((54, 122, 202), 4)
        for _ in range(self.rng.integers(2, 4)):
            r = self.rng.integers(3, BASE - 3)
            c = self.rng.integers(2, BASE - 6)
            ln = self.rng.integers(3, 5)
            img[r, c:c + ln] = (140, 195, 240)
            img[r + 1, c + 1:c + ln + 1] = (40, 100, 175)
        return img

    def _wall(self):
        img = self._noise_fill((142, 142, 148), 6)
        mortar = (104, 104, 110)
        img[7, 1:-1] = mortar
        v1, v2 = self.rng.integers(4, 7), self.rng.integers(9, 12)
        img[1:7, v1] = mortar
        img[8:-1, v2] = mortar
        img[0:2, :] = (188, 188, 194)       # bevel: light top/left
        img[:, 0:2] = (176, 176, 182)
        img[-2:, :] = (86, 86, 92)          # dark bottom/right
        img[:, -2:] = (96, 96, 102)
        img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = (48, 48, 54)   # outline
        return img

    def _unknown(self):
        img = np.zeros((BASE, BASE, 3), np.float32)
        img[:] = (255, 0, 255)
        d = np.arange(BASE)
        img[d, d] = img[d, BASE - 1 - d] = (0, 0, 0)
        return img

    def _horse_on(self, grass):
        img = grass.copy()
        mask = np.array([[ch != '.' for ch in row] for row in _HORSE])
        grown = mask.copy()
        grown[1:] |= mask[:-1]
        grown[:-1] |= mask[1:]
        grown[:, 1:] |= mask[:, :-1]
        grown[:, :-1] |= mask[:, 1:]
        img[grown & ~mask] = _HORSE_OUTLINE
        img[np.roll(grown, 1, 0) & ~grown] *= 0.8           # small shadow under the sprite
        for r, row in enumerate(_HORSE):
            for c, ch in enumerate(row):
                if ch != '.':
                    img[r, c] = _HORSE_COLORS[ch]
        return img

    @staticmethod
    def _horse_marker(grass):
        """The sprite is unreadable below ~12px, so small tiles get a bold dot instead."""
        img = grass.copy()
        yy, xx = np.mgrid[0:BASE, 0:BASE] + 0.5
        d = np.hypot(yy - BASE / 2, xx - BASE / 2)
        img[d < BASE * 0.47] = _HORSE_OUTLINE
        img[d < BASE * 0.30] = (226, 128, 40)
        return img

    # ---------- edges for joined tiles ----------

    @staticmethod
    def _apply_rim(img, kind, mask):
        if kind == KIND_WATER:
            outer, inner = (30, 72, 130), (150, 202, 240)
        else:
            outer, inner = (78, 52, 30), (112, 78, 48)
        img = img.copy()
        sides = ((N, (slice(0, 1), slice(None)), (slice(1, 2), slice(None))),
                 (S, (slice(-1, None), slice(None)), (slice(-2, -1), slice(None))),
                 (W, (slice(None), slice(0, 1)), (slice(None), slice(1, 2))),
                 (E, (slice(None), slice(-1, None)), (slice(None), slice(-2, -1))))
        for bit, _, inner_sl in sides:
            if not mask & bit:
                img[inner_sl] = inner
        for bit, outer_sl, _ in sides:
            if not mask & bit:
                img[outer_sl] = outer
        # concave corners: both sides joined but the diagonal is not
        corners = ((N | E, NE, 0, -1), (S | E, SE, -1, -1), (S | W, SW, -1, 0), (N | W, NW, 0, 0))
        for both, diag, r, c in corners:
            if mask & both == both and not mask & diag:
                img[r, c] = outer
        return img

    # ---------- public ----------

    def tile(self, kind: int, variant: int, mask: int, size: int) -> np.ndarray:
        """uint8 (size, size, 3) texture for one cell."""
        if size != self._cache_size:
            self._cache.clear()
            self._cache_size = size
        key = (kind, variant, mask)
        out = self._cache.get(key)
        if out is None:
            img = self._base[kind][variant]
            if kind == KIND_HORSE and size < 12:
                img = self._horse_marker(self._base[KIND_EMPTY][variant])
            if kind in JOINABLE:
                img = self._apply_rim(img, kind, mask)
            img = _resample(img, size)
            if kind in GRASS_LIKE and size >= 10:     # faint cell grid on grass
                img = img.copy()
                img[-1, :] *= 0.9
                img[:, -1] *= 0.9
            out = np.clip(img, 0, 255).astype(np.uint8)
            self._cache[key] = out
        return out

    def background(self, width: int, height: int, scale: int = 3) -> np.ndarray:
        """uint8 (height, width, 3) dark grass that fills the window."""
        key = (width, height)
        bg = self._bg_cache.get(key)
        if bg is None:
            t = np.clip(self._bg_tile, 0, 255).astype(np.uint8)
            t = t.repeat(scale, 0).repeat(scale, 1)
            reps = (height // t.shape[0] + 1, width // t.shape[1] + 1, 1)
            bg = np.tile(t, reps)[:height, :width]
            self._bg_cache = {key: bg}
        return bg


def board_image(board: np.ndarray, lut: np.ndarray, textures: TextureSet, tile: int) -> np.ndarray:
    """Compose one (rows, cols) board of tile codes into a uint8 RGB image."""
    board = np.asarray(board)
    h, w = board.shape
    codes = np.clip(board, 0, 255).astype(np.intp)
    kinds = lut[codes].astype(np.int16)
    kinds[(board < 0) | (board > 255)] = KIND_UNKNOWN
    masks = neighbour_masks(kinds)
    rr, cc = np.indices((h, w))
    variants = (rr * 7 + cc * 13 + rr * cc) % N_VARIANTS

    keys = (kinds.astype(np.int64) * N_VARIANTS + variants) * 256 + masks
    uniq, inv = np.unique(keys, return_inverse=True)
    atlas = np.stack([
        textures.tile(int(k // 256 // N_VARIANTS), int(k // 256 % N_VARIANTS), int(k % 256), tile)
        for k in uniq
    ])
    img = atlas[inv.reshape(h, w)]                       # (h, w, t, t, 3)
    return img.transpose(0, 2, 1, 3, 4).reshape(h * tile, w * tile, 3)
