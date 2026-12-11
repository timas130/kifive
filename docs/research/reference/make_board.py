"""Generate a print-exact ChArUco board PNG + PDF.  python make_board.py"""
import cv2, numpy as np
from PIL import Image
def make_charuco_print(cols=5, rows=7, square_mm=115.0, marker_ratio=0.75, dict_id=cv2.aruco.DICT_4X4_50,
                       paper_mm=(594, 841), dpi=300, out="charuco"):
    px_per_mm = dpi / 25.4
    sq_px = int(round(square_mm * px_per_mm))                 # integer pixels per square -> exact geometry
    square_mm_true = sq_px / px_per_mm                        # what will actually be printed at 100% scale
    page_w, page_h = int(round(paper_mm[0] * px_per_mm)), int(round(paper_mm[1] * px_per_mm))
    bw, bh = cols * sq_px, rows * sq_px
    assert bw <= page_w and bh <= page_h, "board does not fit on paper"
    board = cv2.aruco.CharucoBoard((cols, rows), square_mm_true / 1000.0, marker_ratio * square_mm_true / 1000.0,
                                   cv2.aruco.getPredefinedDictionary(dict_id))
    img = board.generateImage((bw, bh), marginSize=0, borderBits=1)  # exact size -> no resampling
    page = np.full((page_h, page_w), 255, np.uint8)
    y0, x0 = (page_h - bh) // 2, (page_w - bw) // 2
    page[y0:y0 + bh, x0:x0 + bw] = img
    txt = f"ChArUco {cols}x{rows} sq={square_mm_true:.2f}mm mk={marker_ratio*square_mm_true:.2f}mm DICT_4X4_50 legacy=False"
    cv2.putText(page, txt, (x0, min(page_h - 10, y0 + bh + int(8 * px_per_mm))), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    pil = Image.fromarray(page)
    pil.save(out + ".png", dpi=(dpi, dpi))
    pil.save(out + ".pdf", resolution=dpi)                    # PDF page size = pixels / dpi inches
    return board, square_mm_true, (page_w, page_h)
if __name__ == "__main__":
    for name, kw in [("A1_5x7_115mm", dict(square_mm=115, paper_mm=(594, 841))),
                     ("A0_5x7_160mm", dict(square_mm=160, paper_mm=(841, 1189), dpi=200)),
                     ("A3_5x7_55mm",  dict(square_mm=55, paper_mm=(297, 420)))]:
        b, sq, page = make_charuco_print(out="boards/" + name, **kw)
        pdf = open("boards/" + name + ".pdf", "rb").read()
        import re
        mb = re.search(rb"/MediaBox \[([^\]]*)\]", pdf).group(1).split()
        w_mm, h_mm = float(mb[2]) / 72 * 25.4, float(mb[3]) / 72 * 25.4
        # re-detect on the page image to prove it is valid
        page_img = cv2.imread("boards/" + name + ".png", 0)
        small = cv2.resize(page_img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        cc, ci, mc, mi = cv2.aruco.CharucoDetector(b).detectBoard(small)
        print(f"{name}: true square {sq:.3f} mm, page px {page}, PDF MediaBox {w_mm:.1f} x {h_mm:.1f} mm, detected corners {0 if ci is None else len(ci)}/24")
