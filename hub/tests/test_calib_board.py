"""Board construction and print files (PNG / PDF at exact physical scale)."""

from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from kifive_hub.calibration import board as B
from kifive_hub.calibration.detect import board_object_points, detect_board
from kifive_hub.calibration.store import BoardConfig

PT_PER_MM = 72.0 / 25.4


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    out, pos = [], 8
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        (crc,) = struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF, kind
        out.append((kind, body))
        pos += 12 + n
    return out


def _pdf_objects(pdf: bytes) -> dict[int, bytes]:
    """Parse the classic xref table and return {object number: raw object bytes}."""
    assert pdf.startswith(b"%PDF-1.")
    assert pdf.rstrip().endswith(b"%%EOF")
    startxref = int(re.search(rb"startxref\s+(\d+)\s+%%EOF", pdf).group(1))
    assert pdf[startxref:startxref + 4] == b"xref"
    m = re.match(rb"xref\s+0\s+(\d+)\s+", pdf[startxref:])
    n = int(m.group(1))
    entries = pdf[startxref + m.end():startxref + m.end() + 20 * n]
    objs = {}
    for i in range(1, n):
        e = entries[20 * i:20 * i + 20]
        assert len(e) == 20 and e[17:18] == b"n", e
        off = int(e[:10])
        assert pdf[off:].startswith(f"{i} 0 obj".encode()), (i, pdf[off:off + 20])
        end = pdf.index(b"endobj", off)
        objs[i] = pdf[off:end]
    return objs


def test_make_board_is_non_legacy_and_matches_object_points():
    cfg = BoardConfig()
    b = B.make_board(cfg)
    assert b.getLegacyPattern() is False
    assert tuple(b.getChessboardSize()) == (7, 5)
    assert len(b.getIds()) == 17
    np.testing.assert_allclose(board_object_points(cfg), b.getChessboardCorners(), atol=1e-6)


def test_board_validation():
    with pytest.raises(ValueError):
        B.validate_board(BoardConfig(marker_m=0.2, square_m=0.1))
    with pytest.raises(ValueError):
        B.validate_board(BoardConfig(cols=15, rows=15, dictionary="DICT_4X4_50"))   # 112 markers > 50
    with pytest.raises(ValueError):
        B.validate_board(BoardConfig(dictionary="DICT_NOPE"))
    assert B.board_preset("A2").square_m == pytest.approx(0.080)
    assert B.board_preset("a3").marker_m == pytest.approx(0.041)


def test_board_image_exact_size_including_opencv_size_bug():
    cfg = BoardConfig()
    for px in (37, 92, 100):            # 37 and 92 trip an OpenCV 5.1 generateImage assertion -> own drawing
        img = B.board_image(cfg, px, margin_px=5)
        assert img.shape == (5 * px + 10, 7 * px + 10)
        assert set(np.unique(img)) <= {0, 255}
        det = detect_board(cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255), cfg)
        assert det is not None and len(det) == 24
        # corners at exact multiples of the square size (+ margin): pixel-centre convention
        exp = board_object_points(cfg, det.ids)[:, :2] / cfg.square_m * px + 25 - 0.5
        assert np.abs(det.corners - exp).max() < 0.25


@pytest.mark.parametrize("paper", ["A4", "A3", "A2", "A1"])
def test_pdf_is_physically_exact(tmp_path: Path, paper: str):
    cfg = B.board_preset(paper)
    info = B.write_pdf(tmp_path / "b.pdf", cfg, paper, dpi=150)
    pdf = (tmp_path / "b.pdf").read_bytes()
    objs = _pdf_objects(pdf)
    w_mm, h_mm = B.PAPER_SIZES_MM[paper]
    assert w_mm > h_mm                                                  # landscape
    mb = [float(v) for v in re.search(rb"/MediaBox \[([^\]]*)\]", objs[3]).group(1).split()]
    assert mb[:2] == [0.0, 0.0]
    assert mb[2] == pytest.approx(w_mm * PT_PER_MM, abs=1e-3)
    assert mb[3] == pytest.approx(h_mm * PT_PER_MM, abs=1e-3)
    # content stream: image placed with a cm matrix of exactly cols x square by rows x square
    content = zlib.decompress(objs[6].split(b"stream\n", 1)[1]) if b"/Filter" in objs[6] else objs[6].split(b"stream\n", 1)[1]
    m = re.search(rb"q ([\d.]+) 0 0 ([\d.]+) ([\d.]+) ([\d.]+) cm /Im0 Do Q", content)
    bw, bh, bx, by = (float(v) for v in m.groups())
    assert bw == pytest.approx(cfg.cols * cfg.square_m * 1000 * PT_PER_MM, abs=1e-3)
    assert bh == pytest.approx(cfg.rows * cfg.square_m * 1000 * PT_PER_MM, abs=1e-3)
    assert bx == pytest.approx((mb[2] - bw) / 2, abs=1e-3) and by == pytest.approx((mb[3] - bh) / 2, abs=1e-3)
    assert b"BT /F1" in content and b"DICT_4X4_50" in content and b"legacy=False" in content
    assert re.search(rb"re f", content)                                  # scale bar
    # the image XObject decodes to the board bitmap and is detectable
    hdr, rest = objs[4].split(b"stream\n", 1)
    W = int(re.search(rb"/Width (\d+)", hdr).group(1))
    H = int(re.search(rb"/Height (\d+)", hdr).group(1))
    bpc = int(re.search(rb"/BitsPerComponent (\d+)", hdr).group(1))
    n = int(re.search(rb"/Length (\d+)", hdr).group(1))
    raw = zlib.decompress(rest[:n])
    if bpc == 1:
        img = (np.unpackbits(np.frombuffer(raw, np.uint8).reshape(H, -1), axis=1)[:, :W] * 255).astype(np.uint8)
    else:
        img = np.frombuffer(raw, np.uint8).reshape(H, W)
    assert (W, H) == (cfg.cols * info.square_px, cfg.rows * info.square_px)
    np.testing.assert_array_equal(img, B.board_image(cfg, info.square_px))
    small = cv2.resize(cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255), None, fx=0.5, fy=0.5,
                       interpolation=cv2.INTER_AREA)
    det = detect_board(small, cfg)
    assert det is not None and len(det) == 24


def test_png_has_dpi_and_correct_square_size(tmp_path: Path):
    cfg = B.board_preset("A3")
    dpi = 150.0
    info = B.write_png(tmp_path / "b.png", cfg, "A3", dpi=dpi)
    data = (tmp_path / "b.png").read_bytes()
    chunks = dict(_png_chunks(data))
    w, h = struct.unpack(">II", chunks[b"IHDR"][:8])
    assert (w, h) == (round(420 / 25.4 * dpi), round(297 / 25.4 * dpi)) == info.page_px
    ppx, ppy, unit = struct.unpack(">IIB", chunks[b"pHYs"])
    assert unit == 1 and ppx == ppy == round(dpi / 0.0254)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (h, w)
    det = detect_board(img, cfg)
    assert det is not None and len(det) == 24
    # square size from the detected corner grid, in millimetres on paper
    obj = board_object_points(cfg, det.ids)[:, :2]
    A = np.hstack([obj, np.ones((len(obj), 1))])
    coef, *_ = np.linalg.lstsq(A, det.corners, rcond=None)          # pixels per metre along x and y
    px_per_m = np.array([coef[0, 0], coef[1, 1]])
    sq_mm = cfg.square_m * px_per_m / dpi * 25.4
    np.testing.assert_allclose(sq_mm, info.square_mm_printed, atol=0.01)
    assert abs(info.square_mm_printed - cfg.square_m * 1000) <= 0.5 * 25.4 / dpi + 1e-9
    # board centred on the page
    x0, y0 = info.extra["board_origin_px"]
    assert abs((w - 7 * info.square_px) / 2 - x0) <= 1 and abs((h - 5 * info.square_px) / 2 - y0) <= 1
    np.testing.assert_allclose(coef[2], [x0 - 0.5, y0 - 0.5], atol=0.3)


def test_board_does_not_fit():
    with pytest.raises(ValueError):
        B.write_pdf("unused.pdf", BoardConfig(square_m=0.110), "A3")


def test_board_cli(tmp_path: Path, capsys):
    rc = B.cli_main(["--paper", "A4", "--dpi", "100", "--out", str(tmp_path / "board")])
    assert rc == 0
    assert (tmp_path / "board.png").stat().st_size > 1000
    assert (tmp_path / "board.pdf").read_bytes().startswith(b"%PDF-1.4")
    out = capsys.readouterr().out
    assert "square_m = 0.0350" in out and "[calibration.board]" in out
    assert B.cli_main(["--paper", "A4", "--square-mm", "120", "--out", str(tmp_path / "x")]) == 2
