"""ChArUco board: construction, and print files at exact physical scale (SPEC section 9).

``make_board`` builds the OpenCV ``CharucoBoard`` for a :class:`BoardConfig` (always the current,
non-legacy pattern; use an odd row count so that boards made with either pattern are identical).

``write_png`` renders a full landscape page (A4..A0) at a given DPI: the board is drawn with an
integer number of pixels per square (no resampling), centred on the page, with a parameter line
and a 100 mm scale bar in the bottom margin. The PNG carries a ``pHYs`` chunk so that printing it
"at 100 % / actual size" reproduces the paper size.

``write_pdf`` writes a minimal, self-contained one-page PDF (written by hand, no PDF library):
the page MediaBox is the paper size in points; the board bitmap is embedded as a 1-bit (or 8-bit)
Flate-compressed image XObject and placed with a ``cm`` matrix whose scale makes every square
exactly ``square_m`` wide on paper, independent of the bitmap resolution; the text line uses the
standard Helvetica font; the scale bar is vector graphics.

Board frame (OpenCV): origin at the outer top-left corner of the printed board, +X to the right
along the ``cols`` squares, +Y down along the ``rows`` squares, +Z into the board.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .cvcompat import get_dictionary
from .store import BoardConfig

__all__ = [
    "PAPER_SIZES_MM",
    "BOARD_PRESETS",
    "BoardPrintInfo",
    "make_board",
    "board_preset",
    "board_image",
    "board_description",
    "render_page",
    "write_png",
    "write_pdf",
    "cli_main",
    "validate_board",
]

log = logging.getLogger(__name__)

MM_PER_INCH = 25.4
PT_PER_INCH = 72.0

#: ISO 216 paper sizes in millimetres, **landscape** (width > height).
PAPER_SIZES_MM: dict[str, tuple[float, float]] = {
    "A4": (297.0, 210.0),
    "A3": (420.0, 297.0),
    "A2": (594.0, 420.0),
    "A1": (841.0, 594.0),
    "A0": (1189.0, 841.0),
}

#: Default 7 x 5 board per paper size (square / marker in metres). A1 is the SPEC default for
#: room-scale extrinsics; A2/A3 are the SPEC's close-range presets; A4 is for intrinsics only.
BOARD_PRESETS: dict[str, tuple[float, float]] = {
    "A0": (0.160, 0.120),
    "A1": (0.110, 0.082),
    "A2": (0.080, 0.060),
    "A3": (0.055, 0.041),
    "A4": (0.035, 0.026),
}


def board_preset(paper: str, cols: int = 7, rows: int = 5, dictionary: str = "DICT_4X4_50") -> BoardConfig:
    """The preset board for a paper size (``"A1"`` = SPEC default 110/82 mm)."""
    key = paper.upper()
    if key not in BOARD_PRESETS:
        raise ValueError(f"no board preset for paper {paper!r} (known: {', '.join(BOARD_PRESETS)})")
    sq, mk = BOARD_PRESETS[key]
    return BoardConfig(cols=cols, rows=rows, square_m=sq, marker_m=mk, dictionary=dictionary)


def validate_board(cfg: BoardConfig) -> None:
    """Raise ``ValueError`` for a board OpenCV cannot build or detect reliably."""
    if cfg.cols < 3 or cfg.rows < 3:
        raise ValueError("a ChArUco board needs at least 3 x 3 squares")
    if not (cfg.square_m > 0 and 0 < cfg.marker_m < cfg.square_m):
        raise ValueError("need 0 < marker_m < square_m")
    d = get_dictionary(cfg.dictionary)
    n_markers = (cfg.cols * cfg.rows) // 2
    n_dict = int(np.asarray(d.bytesList).shape[0])
    if n_markers > n_dict:
        raise ValueError(f"{cfg.cols}x{cfg.rows} board needs {n_markers} markers, {cfg.dictionary} has {n_dict}")


def make_board(cfg: BoardConfig) -> "cv2.aruco.CharucoBoard":
    """OpenCV ``CharucoBoard`` for ``cfg`` with the current (non-legacy) pattern.

    With an even row count the legacy and current patterns differ, and a board printed with the
    other pattern detects all markers but **zero** ChArUco corners (silent failure, see the
    research notes); a warning is logged in that case.
    """
    validate_board(cfg)
    if cfg.rows % 2 == 0:
        log.warning("ChArUco board with an even row count (%d): legacy/non-legacy patterns differ; "
                    "kifive uses the non-legacy pattern", cfg.rows)
    board = cv2.aruco.CharucoBoard((int(cfg.cols), int(cfg.rows)), float(cfg.square_m), float(cfg.marker_m),
                                   get_dictionary(cfg.dictionary))
    board.setLegacyPattern(False)
    return board


def board_image(cfg: BoardConfig, px_per_square: int, margin_px: int = 0) -> np.ndarray:
    """Board bitmap ``uint8 (rows*px + 2m, cols*px + 2m)``: exactly ``px_per_square`` pixels per square."""
    px = int(px_per_square)
    if px < 8:
        raise ValueError("px_per_square must be >= 8")
    board = make_board(cfg)
    # Generate without margin (exact size, no resampling) and pad: generateImage's own margin
    # handling asserts for some sizes.
    try:
        img = board.generateImage((cfg.cols * px, cfg.rows * px), marginSize=0, borderBits=1)
    except cv2.error:
        # OpenCV 5.1 asserts for some square sizes (e.g. 37, 92, 147 px with the 110/82 mm board,
        # a marker ROI rounding bug); draw the same layout ourselves.
        img = _draw_board(board, cfg, px)
    m = int(margin_px)
    if m > 0:
        img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    return np.ascontiguousarray(img, dtype=np.uint8)


def _draw_board(board, cfg: BoardConfig, px: int) -> np.ndarray:
    """Board bitmap drawn from OpenCV's own layout (marker ids and corner positions of ``board``).

    Squares that carry a marker are white, the others black; each marker is
    ``generateImageMarker`` at its object-point position. Square edges are pixel-exact; marker
    edges are rounded to whole pixels (as in ``generateImage``).
    """
    ppm = px / cfg.square_m
    img = np.zeros((cfg.rows * px, cfg.cols * px), np.uint8)
    dictionary = board.getDictionary()
    for mid, corners in zip(np.asarray(board.getIds()).reshape(-1), board.getObjPoints()):
        c = np.asarray(corners, np.float64).reshape(4, 3)
        col, row = int(c[:, 0].mean() / cfg.square_m), int(c[:, 1].mean() / cfg.square_m)
        img[row * px:(row + 1) * px, col * px:(col + 1) * px] = 255
        x0, y0 = int(round(c[:, 0].min() * ppm)), int(round(c[:, 1].min() * ppm))
        side = int(round(cfg.marker_m * ppm))
        marker = cv2.aruco.generateImageMarker(dictionary, int(mid), side, borderBits=1)
        img[y0:y0 + side, x0:x0 + side] = marker
    return img


def board_description(cfg: BoardConfig, square_mm: float | None = None, marker_mm: float | None = None) -> str:
    """One-line description printed on the board (so the hub configuration can be checked against it)."""
    sq = cfg.square_m * 1000.0 if square_mm is None else square_mm
    mk = cfg.marker_m * 1000.0 if marker_mm is None else marker_mm
    return (f"kifive ChArUco {cfg.cols}x{cfg.rows} squares | square {sq:.2f} mm | marker {mk:.2f} mm | "
            f"{cfg.dictionary} | legacy=False | print at 100% (actual size), measure the 100 mm bar")


@dataclass
class BoardPrintInfo:
    """Geometry of a rendered print file."""

    path: Path | None
    kind: str                               # "png" | "pdf"
    paper: str
    paper_mm: tuple[float, float]           # landscape (w, h)
    dpi: float
    page_px: tuple[int, int] | None         # (w, h) for PNG
    square_px: int                          # bitmap pixels per square
    square_mm_printed: float                # physical square size of the print at 100 %
    marker_mm_printed: float
    board_origin_mm: tuple[float, float]    # top-left board corner from the top-left paper corner
    board_size_mm: tuple[float, float]
    extra: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "path": None if self.path is None else str(self.path), "kind": self.kind, "paper": self.paper,
            "paper_mm": list(self.paper_mm), "dpi": self.dpi,
            "page_px": None if self.page_px is None else list(self.page_px), "square_px": self.square_px,
            "square_mm_printed": self.square_mm_printed, "marker_mm_printed": self.marker_mm_printed,
            "board_origin_mm": list(self.board_origin_mm), "board_size_mm": list(self.board_size_mm),
            **self.extra,
        }


def _paper_mm(paper: str | tuple[float, float]) -> tuple[str, tuple[float, float]]:
    if isinstance(paper, str):
        key = paper.upper()
        if key not in PAPER_SIZES_MM:
            raise ValueError(f"unknown paper {paper!r} (known: {', '.join(PAPER_SIZES_MM)})")
        return key, PAPER_SIZES_MM[key]
    w, h = float(paper[0]), float(paper[1])
    return f"{w:g}x{h:g}mm", (max(w, h), min(w, h))


def _check_fits(cfg: BoardConfig, paper_mm: tuple[float, float], min_margin_mm: float = 5.0) -> None:
    bw, bh = cfg.cols * cfg.square_m * 1000.0, cfg.rows * cfg.square_m * 1000.0
    if bw + 2 * min_margin_mm > paper_mm[0] + 1e-9 or bh + 2 * min_margin_mm > paper_mm[1] + 1e-9:
        raise ValueError(f"board {bw:.0f} x {bh:.0f} mm does not fit on {paper_mm[0]:.0f} x {paper_mm[1]:.0f} mm "
                         f"paper with {min_margin_mm:.0f} mm margins")


# ------------------------------------------------------------------------------------- PNG
def render_page(cfg: BoardConfig, paper: str | tuple[float, float] = "A1", dpi: float = 300.0
                ) -> tuple[np.ndarray, BoardPrintInfo]:
    """Full landscape page bitmap ``uint8 (H, W)`` at ``dpi`` with the board centred.

    The square size in pixels is rounded to an integer (``square_mm_printed`` in the returned
    info is the exact printed value, within 0.5 px = 0.04 mm at 300 dpi of the configured size).
    """
    paper_name, pmm = _paper_mm(paper)
    _check_fits(cfg, pmm)
    px_per_mm = float(dpi) / MM_PER_INCH
    page_w, page_h = int(round(pmm[0] * px_per_mm)), int(round(pmm[1] * px_per_mm))
    sq_px = int(round(cfg.square_m * 1000.0 * px_per_mm))
    img = board_image(cfg, sq_px)
    bh, bw = img.shape
    page = np.full((page_h, page_w), 255, np.uint8)
    x0, y0 = (page_w - bw) // 2, (page_h - bh) // 2
    page[y0:y0 + bh, x0:x0 + bw] = img
    sq_mm = sq_px / px_per_mm
    mk_mm = sq_mm * cfg.marker_m / cfg.square_m

    # Bottom margin: 100 mm scale bar + description line (binary pixels, no anti-aliasing).
    margin_mm = (page_h - (y0 + bh)) / px_per_mm
    bar_mm = 100.0 if bw / px_per_mm >= 160.0 else 50.0
    if margin_mm >= 6.0:
        bar_h = max(2, int(round(1.0 * px_per_mm)))
        cy = int(round(y0 + bh + 0.5 * margin_mm * px_per_mm))
        bar_w = int(round(bar_mm * px_per_mm))
        page[cy - bar_h // 2: cy - bar_h // 2 + bar_h, x0:x0 + bar_w] = 0
        tick = max(2, int(round(0.3 * px_per_mm)))
        tick_h = int(round(min(3.0, 0.4 * margin_mm) * px_per_mm))
        for k in range(int(bar_mm // 10) + 1):
            xx = x0 + int(round(k * 10.0 * px_per_mm))
            xx = min(xx, x0 + bar_w - tick)
            page[cy - tick_h // 2: cy + tick_h // 2, xx:xx + tick] = 0
        text = f"{bar_mm:.0f} mm   " + board_description(cfg, sq_mm, mk_mm)
        text_h = min(2.6, 0.35 * margin_mm) * px_per_mm     # cap height in pixels
        scale = text_h / 22.0                               # HERSHEY_SIMPLEX cap height ~22 px at scale 1
        thick = max(1, int(round(scale * 1.6)))
        tx = x0 + bar_w + int(round(5 * px_per_mm))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        avail = page_w - tx - int(round(5 * px_per_mm))
        if tw > avail > 0:
            scale *= avail / tw
            thick = max(1, int(round(scale * 1.6)))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(page, text, (tx, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, thick, cv2.LINE_8)
    info = BoardPrintInfo(
        path=None, kind="png", paper=paper_name, paper_mm=pmm, dpi=float(dpi), page_px=(page_w, page_h),
        square_px=sq_px, square_mm_printed=sq_mm, marker_mm_printed=mk_mm,
        board_origin_mm=(x0 / px_per_mm, y0 / px_per_mm), board_size_mm=(bw / px_per_mm, bh / px_per_mm),
        extra={"board_origin_px": [x0, y0]},
    )
    return page, info


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_png(gray: np.ndarray, dpi: float | None = None, text: dict[str, str] | None = None) -> bytes:
    """Grayscale PNG bytes with an optional ``pHYs`` (physical pixel size) chunk and ``tEXt`` chunks.

    OpenCV's PNG encoder does not write ``pHYs``, so the chunks are spliced in right after IHDR.
    """
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(gray, dtype=np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    png = buf.tobytes()
    ihdr_end = 8 + 4 + 4 + 13 + 4                          # signature + IHDR (length, type, 13 data bytes, crc)
    if png[12:16] != b"IHDR":
        raise RuntimeError("unexpected PNG layout")
    extra = b""
    if dpi:
        ppm = int(round(float(dpi) / 0.0254))
        extra += _png_chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
    for k, v in (text or {}).items():
        extra += _png_chunk(b"tEXt", k.encode("latin-1")[:79] + b"\x00" + v.encode("latin-1", "replace"))
    return png[:ihdr_end] + extra + png[ihdr_end:]


def write_png(path: str | Path, cfg: BoardConfig, paper: str | tuple[float, float] = "A1",
              dpi: float = 300.0) -> BoardPrintInfo:
    """Write the page PNG (with ``pHYs`` = ``dpi``) and return its geometry."""
    page, info = render_page(cfg, paper, dpi)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"Title": "kifive ChArUco board", "Description": board_description(cfg),
            "kifive-board": json.dumps(cfg.to_json())}
    path.write_bytes(encode_png(page, dpi, meta))
    info.path = path
    return info


# ------------------------------------------------------------------------------------- PDF
def _pdf_escape(text: str) -> bytes:
    raw = text.encode("cp1252", "replace")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _fmt(v: float) -> str:
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def build_pdf(cfg: BoardConfig, paper: str | tuple[float, float] = "A1", dpi: float = 300.0,
              creation: _dt.datetime | None = None) -> tuple[bytes, BoardPrintInfo]:
    """One-page PDF bytes with the board at exact physical scale (see module docstring)."""
    paper_name, pmm = _paper_mm(paper)
    _check_fits(cfg, pmm)
    pt_per_mm = PT_PER_INCH / MM_PER_INCH
    page_w_pt, page_h_pt = pmm[0] * pt_per_mm, pmm[1] * pt_per_mm
    sq_px = int(round(cfg.square_m * 1000.0 * float(dpi) / MM_PER_INCH))
    img = board_image(cfg, sq_px)
    ih, iw = img.shape

    board_w_mm, board_h_mm = cfg.cols * cfg.square_m * 1000.0, cfg.rows * cfg.square_m * 1000.0
    x0_mm, y0_mm = (pmm[0] - board_w_mm) / 2.0, (pmm[1] - board_h_mm) / 2.0     # from the top-left paper corner
    bw_pt, bh_pt = board_w_mm * pt_per_mm, board_h_mm * pt_per_mm
    bx_pt = x0_mm * pt_per_mm
    by_pt = page_h_pt - (y0_mm + board_h_mm) * pt_per_mm                         # PDF origin is bottom-left

    if np.all((img == 0) | (img == 255)):
        bits = 1
        data = np.packbits(img > 127, axis=1).tobytes()                          # rows padded to whole bytes
    else:
        bits = 8
        data = img.tobytes()
    image_stream = zlib.compress(data, 9)

    content = [f"q {_fmt(bw_pt)} 0 0 {_fmt(bh_pt)} {_fmt(bx_pt)} {_fmt(by_pt)} cm /Im0 Do Q"]
    margin_mm = y0_mm
    extra: dict = {}
    if margin_mm >= 6.0:
        bar_mm = 100.0 if board_w_mm >= 160.0 else 50.0
        cy_pt = by_pt - 0.5 * margin_mm * pt_per_mm                                # centre line of the margin
        bar_h = 1.0 * pt_per_mm
        content.append("0 g")
        content.append(f"{_fmt(bx_pt)} {_fmt(cy_pt - bar_h / 2)} {_fmt(bar_mm * pt_per_mm)} {_fmt(bar_h)} re f")
        tick_w, tick_h = 0.3 * pt_per_mm, min(3.0, 0.4 * margin_mm) * pt_per_mm
        for k in range(int(bar_mm // 10) + 1):
            tx = min(bx_pt + k * 10.0 * pt_per_mm, bx_pt + bar_mm * pt_per_mm - tick_w)
            content.append(f"{_fmt(tx)} {_fmt(cy_pt - tick_h / 2)} {_fmt(tick_w)} {_fmt(tick_h)} re f")
        text = f"{bar_mm:.0f} mm   " + board_description(cfg)
        font_pt = min(9.0, 0.35 * margin_mm * pt_per_mm / 0.72)                    # cap height ~0.72 em
        text_x = bx_pt + (bar_mm + 5.0) * pt_per_mm
        # Helvetica averages ~0.5 em per character: shrink the font if the line would overrun the page.
        avail = page_w_pt - text_x - 5.0 * pt_per_mm
        font_pt = max(3.0, min(font_pt, avail / (0.52 * max(1, len(text)))))
        content.append(f"BT /F1 {_fmt(font_pt)} Tf {_fmt(text_x)} {_fmt(cy_pt - 0.36 * font_pt)} Td "
                       f"({_pdf_escape(text).decode('latin-1')}) Tj ET")
        extra = {"scale_bar_mm": bar_mm, "font_pt": font_pt}
    content_stream = ("\n".join(content) + "\n").encode("latin-1")

    now = (creation or _dt.datetime.now(_dt.timezone.utc)).strftime("D:%Y%m%d%H%M%SZ")
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_fmt(page_w_pt)} {_fmt(page_h_pt)}] "
         f"/Resources << /XObject << /Im0 4 0 R >> /Font << /F1 5 0 R >> /ProcSet [/PDF /Text /ImageB] >> "
         f"/Contents 6 0 R >>").encode("latin-1"),
        (f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} /ColorSpace /DeviceGray "
         f"/BitsPerComponent {bits} /Interpolate false /Filter /FlateDecode /Length {len(image_stream)} >>\n"
         f"stream\n").encode("latin-1") + image_stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Length {len(content_stream)} >>\nstream\n".encode("latin-1") + content_stream + b"\nendstream",
        (b"<< /Title (kifive ChArUco board) /Producer (kifive-hub) /Subject (" + _pdf_escape(board_description(cfg))
         + f") /CreationDate ({now}) >>".encode("latin-1")),
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode("latin-1") + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("latin-1")
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {len(objects)} 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n").encode("latin-1")
    info = BoardPrintInfo(
        path=None, kind="pdf", paper=paper_name, paper_mm=pmm, dpi=float(dpi), page_px=None, square_px=sq_px,
        square_mm_printed=cfg.square_m * 1000.0, marker_mm_printed=cfg.marker_m * 1000.0,
        board_origin_mm=(x0_mm, y0_mm), board_size_mm=(board_w_mm, board_h_mm),
        extra={"image_px": [iw, ih], "bits_per_component": bits, "mediabox_pt": [page_w_pt, page_h_pt],
               "board_rect_pt": [bx_pt, by_pt, bw_pt, bh_pt], **extra},
    )
    return bytes(out), info


def write_pdf(path: str | Path, cfg: BoardConfig, paper: str | tuple[float, float] = "A1",
              dpi: float = 300.0) -> BoardPrintInfo:
    """Write the one-page PDF and return its geometry."""
    data, info = build_pdf(cfg, paper, dpi)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    info.path = path
    return info


# ------------------------------------------------------------------------------------- CLI
def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Arguments of ``kifive-hub board`` (can extend an existing sub-parser)."""
    p = parser or argparse.ArgumentParser(prog="kifive-hub board",
                                          description="Write a printable ChArUco board (PNG + PDF at exact scale).")
    p.add_argument("--paper", default="A1", type=str.upper, choices=sorted(PAPER_SIZES_MM),
                   help="paper size, landscape (default A1)")
    p.add_argument("--cols", type=int, default=7, help="squares along X (default 7)")
    p.add_argument("--rows", type=int, default=5, help="squares along Y, odd (default 5)")
    p.add_argument("--square-mm", type=float, default=None, help="square size in mm (default: paper preset)")
    p.add_argument("--marker-mm", type=float, default=None, help="marker size in mm (default: preset / 0.745 x square)")
    p.add_argument("--dict", dest="dictionary", default="DICT_4X4_50", help="ArUco dictionary (default DICT_4X4_50)")
    p.add_argument("--dpi", type=float, default=300.0, help="bitmap resolution (default 300)")
    p.add_argument("--out", default=None,
                   help="output path prefix (default kifive_charuco_<paper>_<cols>x<rows>_<square>mm, e.g. "
                        "kifive_charuco_A1_7x5_110mm)")
    p.add_argument("--no-png", action="store_true", help="skip the PNG")
    p.add_argument("--no-pdf", action="store_true", help="skip the PDF")
    return p


def config_from_args(args: argparse.Namespace) -> BoardConfig:
    """BoardConfig from parsed ``board`` arguments (paper preset unless sizes are given)."""
    preset = board_preset(args.paper) if args.paper in BOARD_PRESETS else BoardConfig()
    sq = preset.square_m if args.square_mm is None else args.square_mm / 1000.0
    if args.marker_mm is not None:
        mk = args.marker_mm / 1000.0
    elif args.square_mm is None:
        mk = preset.marker_m
    else:
        mk = round(sq * 0.745, 4)
    return BoardConfig(cols=args.cols, rows=args.rows, square_m=sq, marker_m=mk, dictionary=args.dictionary)


def cli_main(argv: list[str] | None = None) -> int:
    """``kifive-hub board``: write PNG + PDF, print the matching ``[calibration.board]`` config."""
    args = build_arg_parser().parse_args(argv)
    try:
        cfg = config_from_args(args)
        validate_board(cfg)
        _check_fits(cfg, PAPER_SIZES_MM[args.paper])
    except ValueError as e:
        print(f"kifive-hub board: {e}", file=sys.stderr)
        return 2
    prefix = args.out or f"kifive_charuco_{args.paper}_{cfg.cols}x{cfg.rows}_{cfg.square_m * 1000:g}mm"
    for ext in (".png", ".pdf"):
        if prefix.lower().endswith(ext):
            prefix = prefix[: -len(ext)]
    infos = []
    if not args.no_png:
        infos.append(write_png(Path(prefix + ".png"), cfg, args.paper, args.dpi))
    if not args.no_pdf:
        infos.append(write_pdf(Path(prefix + ".pdf"), cfg, args.paper, args.dpi))
    for info in infos:
        print(f"wrote {info.path}  ({info.paper} landscape {info.paper_mm[0]:g} x {info.paper_mm[1]:g} mm, "
              f"square {info.square_mm_printed:.3f} mm)")
    print("Print at 100 % ('actual size'), check the 100 mm bar, glue onto a rigid flat panel, then measure a "
          "square with calipers and put the measured size into hub.toml:")
    print("[calibration.board]")
    print(f"cols = {cfg.cols}\nrows = {cfg.rows}\nsquare_m = {cfg.square_m:.4f}\nmarker_m = {cfg.marker_m:.4f}\n"
          f"dictionary = \"{cfg.dictionary}\"")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(cli_main())
