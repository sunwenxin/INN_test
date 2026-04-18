import argparse
from pathlib import Path

from pdfrw import PdfReader
from pdfrw.buildxobj import pagexobj
from pdfrw.toreportlab import makerl
from reportlab.pdfgen import canvas
from reportlab.pdfbase.pdfmetrics import stringWidth


# 固定模型顺序：nice\realnvp\revnet\ac\glow\iaf\iresnet
MODEL_ORDER = ["nice", "realnvp", "revnet", "ac", "glow", "iaf", "iresnet"]

# 顶部标题名称
MODEL_TITLES = {
    "nice": "NICE",
    "realnvp": "RealNVP",
    "revnet": "RevNet",
    "ac": "AC",
    "glow": "Glow",
    "iaf": "IAF",
    "iresnet": "i-ResNet",
}

# 两行内容严格固定：
# 第一行：outlier_detection
# 第二行：density_estimation
ROWS = [
    ("outlier_detection.pdf", "Outlier Detection"),
    ("density_estimation.pdf", "Density Estimation"),
]


def _to_float(x):
    """把 pdfrw 的数值对象安全转成 float。"""
    return float(str(x).strip("()"))


def get_pdf_page_xobj(pdf_path: Path):
    """
    读取 PDF 的第一页，并转为可嵌入 reportlab 的 XObject。
    返回:
        xobj, bbox, width, height
    """
    pdf = PdfReader(str(pdf_path))
    if not pdf.pages:
        raise ValueError(f"Empty PDF: {pdf_path}")

    page = pdf.pages[0]
    xobj = pagexobj(page)

    bbox = [_to_float(v) for v in xobj.BBox]
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid page size in: {pdf_path}")

    return xobj, bbox, width, height


def draw_pdf_page_in_box(c, xobj, bbox, box_x, box_y, box_w, box_h):
    """
    将一个 PDF 页面按比例缩放后嵌入到指定区域中。
    这里不会先栅格化，而是直接嵌入 PDF 对象。
    """
    rl_obj = makerl(c, xobj)

    x0, y0, x1, y1 = bbox
    src_w = x1 - x0
    src_h = y1 - y0

    scale = min(box_w / src_w, box_h / src_h)
    draw_w = src_w * scale
    draw_h = src_h * scale

    # 居中放置
    dx = box_x + (box_w - draw_w) / 2.0
    dy = box_y + (box_h - draw_h) / 2.0

    c.saveState()
    # 先平移到目标位置，再考虑源页 bbox 可能不是从 (0,0) 开始
    c.translate(dx - x0 * scale, dy - y0 * scale)
    c.scale(scale, scale)
    c.doForm(rl_obj)
    c.restoreState()


def stitch_vector_pdf(
    root_dir: Path,
    dataset: str,
    output_pdf: Path,
    title_font="Helvetica-Bold",
    row_font="Helvetica-Bold",
    title_font_size=15,
    row_font_size=15,
    title_height=28,
    left_label_width=42,
    gap_x=10,
    gap_y=10,
    outer_margin=14,
):
    """
    按要求拼接 PDF：
    - 第一行：各模型的 outlier_detection.pdf
    - 第二行：各模型的 density_estimation.pdf
    - 列顺序：nice, realnvp, revnet, ac, glow, iaf, iresnet
    - 顶部标题：NICE, RealNVP, RevNet, AC, Glow, IAF, i-ResNet
    - 左侧竖排标签：
        第一行：Outlier Detection
        第二行：Density Estimation
    """

    # 读取所有 PDF 页面
    page_map = {}
    cell_widths = []
    cell_heights = []

    for model in MODEL_ORDER:
        for pdf_name, _ in ROWS:
            pdf_path = root_dir / model / dataset / pdf_name
            if not pdf_path.exists():
                raise FileNotFoundError(f"Missing file: {pdf_path}")

            xobj, bbox, w, h = get_pdf_page_xobj(pdf_path)
            page_map[(model, pdf_name)] = (xobj, bbox, w, h)
            cell_widths.append(w)
            cell_heights.append(h)

    # 为避免裁剪，单元格尺寸取所有源页中的最大宽高
    cell_w = max(cell_widths)
    cell_h = max(cell_heights)

    ncols = len(MODEL_ORDER)
    nrows = len(ROWS)

    total_w = (
        outer_margin
        + left_label_width
        + ncols * cell_w
        + (ncols - 1) * gap_x
        + outer_margin
    )

    total_h = (
        outer_margin
        + title_height
        + nrows * cell_h
        + (nrows - 1) * gap_y
        + outer_margin
    )

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_pdf), pagesize=(total_w, total_h))

    # 白底
    c.setFillColorRGB(1, 1, 1)
    c.rect(0, 0, total_w, total_h, stroke=0, fill=1)

    # ---------- 顶部标题 ----------
    # reportlab 原点在左下角
    top_y = total_h - outer_margin
    title_band_bottom = top_y - title_height

    c.setFillColorRGB(0, 0, 0)
    c.setFont(title_font, title_font_size)

    for col_idx, model in enumerate(MODEL_ORDER):
        title = MODEL_TITLES[model]

        cell_x = outer_margin + left_label_width + col_idx * (cell_w + gap_x)
        text_w = stringWidth(title, title_font, title_font_size)

        tx = cell_x + (cell_w - text_w) / 2.0
        ty = title_band_bottom + (title_height - title_font_size) / 2.0 + 1.5

        c.drawString(tx, ty, title)

    # ---------- 两行内容 ----------
    c.setFont(row_font, row_font_size)

    for row_idx, (pdf_name, row_label) in enumerate(ROWS):
        # 该行顶部 y
        row_top = title_band_bottom - row_idx * (cell_h + gap_y)
        row_bottom = row_top - cell_h

        # 左侧竖排标签（90度）
        c.saveState()
        label_center_x = outer_margin + left_label_width / 2.0
        label_center_y = row_bottom + cell_h / 2.0
        c.translate(label_center_x, label_center_y)
        c.rotate(90)

        label_w = stringWidth(row_label, row_font, row_font_size)
        c.drawString(-label_w / 2.0, -row_font_size / 3.0, row_label)
        c.restoreState()

        # 该行 7 列 PDF
        for col_idx, model in enumerate(MODEL_ORDER):
            cell_x = outer_margin + left_label_width + col_idx * (cell_w + gap_x)
            xobj, bbox, _, _ = page_map[(model, pdf_name)]
            draw_pdf_page_in_box(
                c=c,
                xobj=xobj,
                bbox=bbox,
                box_x=cell_x,
                box_y=row_bottom,
                box_w=cell_w,
                box_h=cell_h,
            )

    c.showPage()
    c.save()
    print(f"Saved vector PDF to: {output_pdf}")


def main():
    parser = argparse.ArgumentParser(
        description="Stitch PDF pages into a 2x7 vector PDF panel."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="根目录，下面应有 ac/glow/iaf/iresnet/nice/realnvp/revnet 等文件夹",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="数据集名称，如 8gaussians_2d、circles_2d、moons_2d",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 PDF 路径；若不填，则默认输出到 root 下的 <dataset>_panel_vector.pdf",
    )

    # 下面这些参数可调
    parser.add_argument("--title-font-size", type=float, default=15)
    parser.add_argument("--row-font-size", type=float, default=15)
    parser.add_argument("--title-height", type=float, default=28)
    parser.add_argument("--left-label-width", type=float, default=42)
    parser.add_argument("--gap-x", type=float, default=10)
    parser.add_argument("--gap-y", type=float, default=10)
    parser.add_argument("--outer-margin", type=float, default=14)

    args = parser.parse_args()

    root_dir = Path(args.root).resolve()

    if args.output is None:
        output_pdf = root_dir / f"{args.dataset}_panel_vector.pdf"
    else:
        output_pdf = Path(args.output).resolve()

    stitch_vector_pdf(
        root_dir=root_dir,
        dataset=args.dataset,
        output_pdf=output_pdf,
        title_font_size=args.title_font_size,
        row_font_size=args.row_font_size,
        title_height=args.title_height,
        left_label_width=args.left_label_width,
        gap_x=args.gap_x,
        gap_y=args.gap_y,
        outer_margin=args.outer_margin,
    )


if __name__ == "__main__":
    main()
