"""Build the final, 16:9 PDF presentation and an honest synthetic tracker demo.

Run from the repository root with Python 3.10+:
    python tools/make_final_presentation.py

Dependencies: reportlab, pillow, numpy, scipy, filterpy, pyyaml; ffmpeg for MP4.
Benchmark numbers are read from report/REPORT.md, never from the older first-run CSV.
The demo runs the project's actual tracker with scripted boxes and features; it
does not run the learned YOLOX detector or OSNet encoder. Pinned upstream tracker
files are fetched into a temporary directory only when demo assets are missing.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report" / "presentation_assets"
OUT = ROOT / "final_project_presentation.pdf"
W, H = 1152, 648
INK = "#142838"
MUTED = "#526675"
TEAL = "#007F7B"
BLUE = "#426BBD"
ORANGE = "#B46B17"
BG = "#F7F9FB"
LINE = "#D8E2E9"
PALE = "#E5F3F1"
WHITE = "#FFFFFF"
FONTS = Path("/usr/share/fonts/noto")


def registered_fonts():
    for name, file in [("Sans", "NotoSans-Regular.ttf"), ("Bold", "NotoSans-Bold.ttf")]:
        path = FONTS / file
        if not path.exists():
            raise FileNotFoundError(f"Presentation font is missing: {path}")
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFont(TTFont("Symbols", "/usr/share/fonts/TTF/DejaVuSans.ttf"))


def font_runs(text, font):
    """Noto Sans omits several math/arrows; retain their actual Unicode glyphs."""
    primary = pdfmetrics.getFont(font).face.charToGlyph
    fallback = pdfmetrics.getFont("Symbols").face.charToGlyph
    runs = []
    for char in str(text):
        chosen = font if ord(char) in primary else "Symbols"
        if chosen == "Symbols" and ord(char) not in fallback:
            raise ValueError(f"No embedded font supports {char!r}")
        if runs and runs[-1][0] == chosen:
            runs[-1] = (chosen, runs[-1][1] + char)
        else:
            runs.append((chosen, char))
    return runs


def text_width(text, font, size):
    return sum(pdfmetrics.stringWidth(run, face, size) for face, run in font_runs(text, font))


def report_table(section: str, wanted: list[str], columns: list[str]):
    """Extract the first Markdown results table under an exact report heading."""
    report = (ROOT / "report" / "REPORT.md").read_text()
    body = report.split(section, 1)[1].split("\n## ", 1)[0]
    rows = {}
    header = None
    for line in body.splitlines():
        if not line.startswith("|"):
            if header is not None and rows:
                break
            continue
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif not all(set(s) <= set("-: ") for s in cells):
            rows[cells[0]] = dict(zip(header, cells))
    return [[name] + [rows[name][col] for col in columns] for name in wanted]


def make_demo():
    ASSETS.mkdir(parents=True, exist_ok=True)
    manifest = ASSETS / "tracker_demo.json"
    if manifest.exists() and all((ASSETS / f).exists() for f in
                                   ["tracker_demo.mp4", "before.png", "overlap.png", "after.png"]):
        return json.loads(manifest.read_text())

    # Keep external dependencies out of the user's checkout.
    runtime = Path(tempfile.gettempdir()) / "person-tracking-presentation-runtime"
    base = runtime / "third_party" / "OC_SORT" / "trackers" / "ocsort_tracker"
    base.mkdir(parents=True, exist_ok=True)
    pin = next(line.split("=", 1)[1] for line in (ROOT / "scripts" / "pins.env").read_text().splitlines()
               if line.startswith("OC_SORT_SHA="))
    upstream = f"https://raw.githubusercontent.com/noahcao/OC_SORT/{pin}/trackers/ocsort_tracker/"
    for name in ["ocsort.py", "association.py", "kalmanfilter.py"]:
        path = base / name
        if not path.exists():
            path.write_bytes(urlopen(upstream + name, timeout=30).read())
    os.environ["PT_ROOT"] = str(runtime)
    sys.path.insert(0, str(ROOT / "src"))
    import yaml
    from pt.track import build_tracker
    from pt.reliability import iou_matrix, reliability

    cfg_path = ROOT / "configs" / "frozen" / "v3_full_shared.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    tracker = build_tracker(cfg, frame_rate=30)
    rng = np.random.default_rng(7)
    small = ImageFont.truetype(str(FONTS / "NotoSans-Regular.ttf"), 18)
    bold = ImageFont.truetype(str(FONTS / "NotoSans-Bold.ttf"), 24)
    title_font = ImageFont.truetype(str(FONTS / "NotoSans-Bold.ttf"), 28)
    frames, tracks, id_sets = [], [], {"A": set(), "B": set()}
    captures = {70: "before.png", 128: "overlap.png", 185: "after.png"}
    for f in range(240):
        image = Image.new("RGB", (800, 450), "#EDF2F6")
        d = ImageDraw.Draw(image)
        d.rectangle((0, 342, 800, 450), fill="#DCE5EB")
        for x in range(-100, 901, 150):
            d.line((x, 342, 400 + (x - 400) * 2, 450), fill="#C8D5DF", width=2)
        for y in [367, 405]:
            d.line((0, y, 800, y), fill="#C8D5DF", width=2)
        d.text((28, 18), "Occlusion-aware tracker", fill=INK, font=title_font)
        d.text((28, 58), "SYNTHETIC INPUTS  /  actual project tracker", fill=MUTED, font=small)
        d.text((636, 25), f"{f / 30:04.1f} s", fill=MUTED, font=bold)
        boxes = np.array([[130 + 2 * f - 33, 159, 130 + 2 * f + 33, 352],
                          [650 - 2 * f - 33, 169, 650 - 2 * f + 33, 362]], dtype=float)

        def person(box, col, phase):
            x = (box[0] + box[2]) / 2
            y = box[1]
            swing = 10 * math.sin(f * .22 + phase)
            d.ellipse((x - 12, y + 10, x + 12, y + 34), fill="#D0A47F")
            d.rounded_rectangle((x - 20, y + 39, x + 20, y + 111), radius=10, fill=col)
            d.line((x - 16, y + 56, x - 27, y + 97 + swing), fill=col, width=10)
            d.line((x + 16, y + 56, x + 27, y + 97 - swing), fill=col, width=10)
            d.line((x - 10, y + 109, x - 13 + swing, y + 179), fill=INK, width=12)
            d.line((x + 10, y + 109, x + 13 - swing, y + 179), fill=INK, width=12)

        person(boxes[0], TEAL, 0)
        person(boxes[1], BLUE, 1.4)
        visible = [1] if 124 <= f < 136 else [0, 1]
        if f % 2:
            visible.reverse()
        dets = np.column_stack([boxes[visible], np.full(len(visible), .92)])
        embs = np.zeros((len(visible), 512), dtype=np.float32)
        for j, identity in enumerate(visible):
            embs[j, identity] = 1
            embs[j] += rng.normal(0, .001, 512)
            embs[j] /= np.linalg.norm(embs[j])
        result = tracker.update(dets, (450, 800), (450, 800), embs=embs)
        if len(result):
            assignment = np.argmax(iou_matrix(result[:, :4], boxes), axis=1)
            for row, identity in zip(result, assignment):
                name = "AB"[int(identity)]
                tid = int(row[4])
                id_sets[name].add(tid)
                col = TEAL if identity == 0 else BLUE
                x1, y1, x2, y2 = [int(x) for x in row[:4]]
                d.rectangle((x1, y1, x2, y2), outline=col, width=3)
                d.rounded_rectangle((x1, y1 - 32, x1 + 74, y1), radius=4, fill=col)
                d.text((x1 + 8, y1 - 31), f"ID {tid}", fill=WHITE, font=bold)
                tracks.append([f + 1, tid] + [round(float(x), 3) for x in row[:4]])
        phase = "Before overlap" if f < 105 else ("Partial overlap" if f < 150 else "After overlap")
        d.rounded_rectangle((24, 395, 776, 434), radius=8, fill=WHITE)
        desc = "12-frame missed detection" if 124 <= f < 136 else "IDs from tracker output"
        d.text((36, 402), phase + "  |  " + desc, fill=INK, font=small)
        if f in captures:
            image.save(ASSETS / captures[f])
        frames.append(image)

    if not all(len(ids) == 1 for ids in id_sets.values()):
        raise RuntimeError(f"The synthetic demonstration did not preserve IDs: {id_sets}")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", "800x450",
                           "-r", "30", "-i", "-", "-an", "-c:v", "libx264", "-crf", "20",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           str(ASSETS / "tracker_demo.mp4")], stdin=subprocess.PIPE)
    for frame in frames:
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg did not encode the demonstration")
    evidence = dict(kind="Synthetic tracker demonstration; not a learned-model or benchmark run",
                    tracker_config=str(cfg_path.relative_to(ROOT)), upstream_ocsort_sha=pin,
                    inputs="Scripted boxes, confidence 0.92, and synthetic 512-D features",
                    frames=240, fps=30, seconds=8, missed_detection_frames=list(range(125, 137)),
                    ids={name: sorted(ids) for name, ids in id_sets.items()},
                    all_identities_preserved=True, track_output_rows=len(tracks))
    (ASSETS / "tracker_demo_tracks.json").write_text(json.dumps(tracks))
    manifest.write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


class Deck:
    def __init__(self):
        registered_fonts()
        self.c = canvas.Canvas(str(OUT), pagesize=(W, H), pageCompression=1)
        self.c.setTitle("Final Project Presentation — Occlusion-Aware Person Detection and Tracking")
        self.c.setAuthor("Alisher Kalabayev, Aruzhan Suleimenova, Ernar Sakenov")
        self.c.setSubject("CSCI 585 Computer Vision | Nazarbayev University | Final project")
        self.page = 0
        self.bounds = []

    def rect(self, x, y, w, h, fill=WHITE, stroke=None, radius=12):
        c = self.c
        c.setFillColor(colors.HexColor(fill))
        c.setStrokeColor(colors.HexColor(stroke or fill))
        c.setLineWidth(1)
        c.roundRect(x, H - y - h, w, h, radius, stroke=int(stroke is not None), fill=1)

    def text(self, text, x, y, size=20, font="Sans", color=INK):
        self.c.setFillColor(colors.HexColor(color))
        off = x
        for face, run in font_runs(text, font):
            self.c.setFont(face, size)
            self.c.drawString(off, H - y - size, run)
            off += pdfmetrics.stringWidth(run, face, size)
        width = off - x
        self.bounds.append((self.page, x, y, width, size, str(text)))

    def para(self, text, x, y, width, size=20, color=INK, font="Sans", leading=None):
        leading = leading or size * 1.36
        start = y
        for paragraph in str(text).split("\n"):
            words = paragraph.split()
            line = ""
            for word in words:
                candidate = (line + " " + word).strip()
                if text_width(candidate, font, size) > width and line:
                    self.text(line, x, y, size, font, color)
                    y += leading
                    line = word
                else:
                    line = candidate
            if line:
                self.text(line, x, y, size, font, color)
                y += leading
            else:
                y += leading * .5
        return y - start

    def line(self, x1, y1, x2, y2, color=LINE, width=1):
        self.c.setStrokeColor(colors.HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x1, H - y1, x2, H - y2)

    def arrow(self, x1, y, x2, color=TEAL):
        self.line(x1, y, x2, y, color, 2)
        self.line(x2 - 7, y - 5, x2, y, color, 2)
        self.line(x2 - 7, y + 5, x2, y, color, 2)

    def start(self, section, title, subtitle=None, source=None, dark=False):
        if self.page:
            self.c.showPage()
        self.page += 1
        self.c.bookmarkPage(f"slide-{self.page}")
        self.c.addOutlineEntry(title, f"slide-{self.page}", 0, False)
        self.rect(0, 0, W, H, INK if dark else BG, radius=0)
        self.rect(56, 32, 32, 4, "#4CD5BB" if dark else TEAL, radius=2)
        self.text(section.upper(), 100, 24, 12, "Bold", "#9CD6CD" if dark else TEAL)
        if title:
            self.text(title, 56, 64, 34, "Bold", WHITE if dark else INK)
        if subtitle:
            self.text(subtitle, 56, 116, 18, color="#C6D7E1" if dark else MUTED)
        self.line(56, 604, W - 56, 604, "#365160" if dark else LINE)
        self.text("CSCI 585  /  FINAL PROJECT", 56, 615, 10, "Bold", "#B9CED8" if dark else MUTED)
        if source:
            self.text(source, 286, 615, 10, color="#B9CED8" if dark else MUTED)
        self.text(f"{self.page:02d} / 13", W - 105, 614, 11, "Bold", "#B9CED8" if dark else MUTED)

    def banner(self, text, y=532, color=PALE, size=20):
        self.rect(56, y, 1040, 55, color)
        self.para(text, 76, y + 13, 998, size, font="Bold", color=TEAL)

    def image(self, name, x, y, width, height):
        self.c.drawImage(str(ASSETS / name), x, H - y - height, width=width, height=height,
                         mask="auto", preserveAspectRatio=True, anchor="c")

    def table(self, headers, rows, x, y, widths, row_h=55, header_h=46,
              highlight=None, font_size=19, best=None):
        self.rect(x, y, sum(widths), header_h, INK, radius=8)
        off = x
        for head, width in zip(headers, widths):
            self.text(head, off + 16, y + 11, 15, "Bold", WHITE)
            off += width
        y += header_h
        for r, row in enumerate(rows):
            special = r == highlight
            self.rect(x, y, sum(widths), row_h, PALE if special else (WHITE if r % 2 == 0 else "#EFF3F6"), radius=0)
            off = x
            for col, (val, width) in enumerate(zip(row, widths)):
                bold = special or (best and (r, col) in best)
                self.text(val, off + 16, y + (row_h - font_size) / 2 - 2, font_size,
                          "Bold" if bold else "Sans", TEAL if special else INK)
                off += width
            y += row_h
        return y

    def link(self, label, url, x, y, size=17, color=TEAL):
        self.text(label, x, y, size, "Bold", color)
        width = text_width(label, "Bold", size)
        self.c.linkURL(url, (x, H - y - size - 4, x + width, H - y + 3), relative=0)

    def save(self):
        for page, x, y, width, size, text in self.bounds:
            if x < 0 or x + width > W - 20 or y < 0 or y + size > H - 12:
                raise ValueError(f"Text outside slide {page}: {text}")
        self.c.save()


def build():
    demo = make_demo()
    held = report_table("## 4. Held-out MOT17", ["OC-SORT", "ByteTrack", "V3 full"],
                        ["HOTA", "AssA", "IDF1", "IDSW"])
    mot20 = report_table("## 5. MOT20", ["OC-SORT", "ByteTrack", "V3 full"], ["HOTA", "IDSW"])
    for row in mot20:
        row[-1] = f"{int(row[-1]):,}"
    held[-1][0] = "Our method (V3)"
    mot20[-1][0] = "Our method (V3)"
    d = Deck()

    # 01 — Title.
    d.start("Final project presentation", "", dark=True)
    d.text("Occlusion-Aware", 56, 111, 47, "Bold", WHITE)
    d.text("Person Detection", 56, 171, 47, "Bold", WHITE)
    d.text("and Tracking", 56, 231, 47, "Bold", WHITE)
    d.para("Keeping the same identity when people overlap", 59, 315, 620,
           24, "#BDE7DF")
    d.text("Alisher Kalabayev  ·  Aruzhan Suleimenova  ·  Ernar Sakenov", 59, 437, 18, color=WHITE)
    d.text("CSCI 585 Computer Vision", 59, 478, 18, color="#C6D7E1")
    d.text("Nazarbayev University", 59, 508, 18, color="#C6D7E1")
    d.rect(787, 121, 309, 304, "#213F4D")
    d.text("OUR QUESTION", 811, 147, 13, "Bold", "#8CD4C7")
    d.para("When should a tracker trust a person's appearance?", 811, 187, 260, 27,
           WHITE, "Bold", 38)
    d.text("Motion + appearance + reliability", 811, 366, 13, color="#BDE7DF")

    # 02 — Introduction.
    d.start("1  /  Introduction", "The goal: keep the same ID through a crowd",
            "Detecting a person in each frame is only part of the problem.")
    for i, (name, caption) in enumerate([("before.png", "Before overlap"), ("overlap.png", "During overlap"),
                                        ("after.png", "After overlap")]):
        x = 56 + i * 354
        d.image(name, x, 164, 332, 187)
        d.text(caption, x, 361, 18, "Bold")
    d.text("Illustration from the synthetic tracker demo", 56, 393, 12, color=MUTED)
    for x, label, text in [(56, "PROBLEM", "Overlapping people can receive new or swapped IDs."),
                           (410, "MOTIVATION", "Stable IDs support pedestrian-flow analysis."),
                           (764, "INPUT → OUTPUT", "RGB video → person boxes and persistent anonymous IDs.")]:
        d.text(label, x, 435, 13, "Bold", TEAL)
        d.para(text, x, 463, 319, 21)

    # 03 — Challenges.
    d.start("2  /  Challenges", "Four obstacles shaped the implementation")
    challenges = [
        ("Overlapping crops", "Appearance features may describe two people.",
         "Reduce appearance weight; test selective memory updates."),
        ("Fair evaluation", "Pretrained detectors can have seen evaluation videos.",
         "Swap detector checkpoints; share cached detections."),
        ("Video boundaries", "The first tuner reused tracker state across videos.",
         "Reset each video, use its FPS, and repeat tuning."),
        ("Processing speed", "Appearance extraction adds work to every frame.",
         "Cache features for experiments; measure the full pipeline.")]
    d.text("CHALLENGE", 77, 145, 13, "Bold", TEAL)
    d.text("HOW WE ADDRESSED IT", 615, 145, 13, "Bold", TEAL)
    for i, (title, issue, fix) in enumerate(challenges):
        y = 178 + i * 99
        d.rect(56, y, 1040, 89, WHITE)
        d.text(title, 76, y + 11, 21, "Bold")
        d.para(issue, 76, y + 43, 493, 17)
        d.para(fix, 615, y + 20, 453, 19)

    # 04 — Prior work.
    d.start("3  /  Related works", "Existing trackers provide a strong starting point",
            "Our project tests an overlap-based reliability signal within an existing tracking family.",
            source="Papers and official repositories [1–3]")
    related = [
        ("ByteTrack [1]", "ECCV 2022", "Use high- and low-confidence detections to recover tracks.",
         "Finding: low-score boxes can preserve trajectories."),
        ("OC-SORT [2]", "CVPR 2023", "Use observed motion to correct drift during missing observations.",
         "Finding: motion alone can handle many occlusions."),
        ("Deep OC-SORT [3]", "ICIP 2023", "Adapt appearance matching when feature quality changes.",
         "Finding: appearance improves strong motion-based tracking.")]
    for i, (name, year, idea, finding) in enumerate(related):
        x = 56 + i * 354
        d.rect(x, 171, 332, 294, WHITE)
        d.text(name, x + 22, 194, 23, "Bold", TEAL)
        d.text(year, x + 22, 233, 15, color=MUTED)
        d.para(idea, x + 22, 271, 288, 21)
        d.para(finding, x + 22, 381, 288, 16, color=MUTED)
    d.banner("Closest prior work: Deep OC-SORT. A direct benchmark comparison is still missing.", size=19)

    # 05 — Technical approach and formats.
    d.start("4  /  Methodology", "From a video frame to a persistent identity",
            "The tracker is online: each decision uses current and past frames.",
            source="Implementation: src/pt/  ·  Models and tools [1–6]")
    nodes = [("RGB frame", "H × W × 3"), ("YOLOX", "Boxes + confidence"),
             ("OSNet", "Appearance features"), ("Modified OC-SORT", "Match and update"),
             ("Track output", "Boxes + stable IDs")]
    for i, (title, desc) in enumerate(nodes):
        x = 56 + i * 213
        d.rect(x, 188, 188, 124, INK if i == 3 else WHITE, stroke=None)
        d.para(title, x + 16, 210, 159, 21, WHITE if i == 3 else INK, "Bold")
        d.text(desc, x + 16, 271, 13, color="#C8E9E1" if i == 3 else MUTED)
        if i < 4:
            d.arrow(x + 194, 250, x + 207)
    details = [(56, "DETECTION", "Input tensor: 1 × 3 × 800 × 1440.\nCached boxes: N × 6."),
               (410, "APPEARANCE", "Frozen OSNet-AIN x1.0.\n256 × 128 crops → 512-D features."),
               (764, "OUTPUT", "Annotated MP4 for the demo.\nMOT text: frame, ID, box, score.")]
    for x, label, text in details:
        d.text(label, x, 352, 13, "Bold", TEAL)
        d.para(text, x, 380, 325, 19)
    d.rect(56, 489, 1040, 94, WHITE)
    d.text("Built on", 76, 504, 16, "Bold", TEAL)
    d.para("ByteTrack / YOLOX · OC_SORT · deep-person-reid · TrackEval", 192, 502, 875, 20)
    d.text("Added: reliability scoring, motion–appearance fusion, memory control, evaluation and video bot.",
           76, 546, 17)

    # 06 — Explain the novel part, with an explicit illustrative example.
    d.start("4  /  Methodology", "Trust appearance less when boxes overlap",
            "Reliability combines detector confidence with overlap between current person boxes.",
            source="src/pt/reliability.py  ·  Frozen shared V3 configuration")
    d.rect(56, 162, 1040, 78, INK)
    d.text("reliability = confidence × (1 − maximum overlap)", 88, 183, 27, "Bold", WHITE)
    for x, title, overlap, value, desc, col in [
        (56, "Clear observation", "0.10", "0.81", "More appearance weight; update memory.", TEAL),
        (586, "Overlapping observation", "0.70", "0.27", "Less appearance weight; keep old memory.", BLUE)]:
        d.rect(x, 267, 510, 183, WHITE)
        d.text(title, x + 22, 284, 23, "Bold", col)
        d.text(f"0.90 × (1 − {overlap}) = {value}", x + 22, 331, 29, "Bold")
        d.para(desc, x + 22, 388, 465, 18)
    d.text("Illustrative values; overlap is measured as intersection over union (IoU).", 56, 465, 14, color=MUTED)
    d.para("Match cost = (1 − λr) × motion cost + λr × appearance cost", 56, 501, 1040, 22, font="Bold")
    d.text("r: reliability; λ: appearance strength. V3 updates memory only when r ≥ 0.50.",
           56, 548, 18, color=MUTED)

    # 07 — Data, metrics, fair protocol.
    d.start("4  /  Evaluation setup", "Tune on development videos, then freeze the method",
            "Local evaluation on labeled training sequences; each MOT17 video is counted once.",
            source="report/REPORT.md §§1–2  ·  Splits/  ·  Datasets [7]")
    d.table(["Split", "Videos", "Frames", "Purpose"],
            [["MOT17 development", "02 / 04 / 05 / 09", "3,012", "Parameter tuning"],
             ["MOT17 held-out", "10 / 11 / 13", "2,304", "Unseen-video evaluation"],
             ["MOT20 dense crowds", "01 / 02 / 03 / 05", "8,931", "Transfer evaluation"]],
            56, 159, [299, 239, 132, 370], row_h=50, font_size=18)
    metrics = [(56, "HOTA ↑", "Detection + identity association"),
               (410, "IDF1 ↑", "Correct identity assignments"),
               (764, "ID switches ↓", "How often a track changes identity")]
    for x, title, desc in metrics:
        d.text(title, x, 381, 23, "Bold", TEAL)
        d.para(desc, x, 421, 324, 18)
    d.para("40 trials per method; same cached detections; shared lifecycle settings for controlled variants.",
           56, 493, 1040, 18)
    d.para("Checkpoint swap: MOT20-trained detector for MOT17; MOT17-trained detector for MOT20. No interpolation.",
           56, 546, 1040, 16, color=MUTED)

    # 08 — Main held-out results.
    d.start("4  /  Results", "MOT17: stronger association than OC-SORT",
            "Held-out MOT17-10 / 11 / 13 · higher HOTA, AssA and IDF1 is better; fewer switches is better.",
            source="report/REPORT.md §4  ·  All scores shown on a 0–100 scale")
    d.table(["Method", "HOTA ↑", "AssA ↑", "IDF1 ↑", "ID switches ↓"], held,
            56, 169, [340, 165, 165, 165, 205], row_h=66, highlight=2, font_size=23,
            best={(1, 4)})
    d.rect(56, 449, 508, 125, WHITE)
    d.text("+1.7 HOTA", 78, 464, 34, "Bold", TEAL)
    d.text("Our method versus OC-SORT", 79, 518, 18, color=MUTED)
    d.rect(586, 449, 510, 125, WHITE)
    d.text("364 → 292 switches", 608, 464, 30, "Bold", TEAL)
    d.text("20% fewer; ByteTrack still has the fewest", 608, 518, 17, color=MUTED)

    # 09 — Transfer and actual measured runtime.
    d.start("4  /  Results", "Dense crowds: a smaller gain, with a speed cost",
            "Parameters transfer to MOT20 without dataset-specific tuning.",
            source="report/REPORT.md §§5, 8  ·  Timing includes detection + embedding + tracking")
    d.text("MOT20 DENSE-CROWD RESULTS", 56, 164, 13, "Bold", TEAL)
    d.table(["Method", "HOTA ↑", "ID switches ↓"], mot20, 56, 196,
            [268, 115, 190], row_h=60, highlight=2, font_size=20, best={(1, 1), (1, 2)})
    d.para("V3 gains +0.4 HOTA over OC-SORT. ByteTrack leads on this dataset.",
           56, 454, 565, 22)
    d.rect(664, 164, 432, 383, WHITE)
    d.text("FULL-PIPELINE SPEED", 690, 187, 13, "Bold", TEAL)
    d.text("8.2–10.1 FPS", 690, 225, 38, "Bold")
    d.text("99–122 ms per frame", 690, 288, 21, color=MUTED)
    d.para("RTX 4070 Ti, 12 GB\n800 × 1440 input, batch size 1", 690, 341, 380, 19)
    d.para("120 timed frames on each of two MOT17 development videos; warm-up excluded.",
           690, 436, 374, 17, color=MUTED)
    d.text("Appearance extraction takes 28–44 ms/frame in the V3 timing runs.", 56, 560, 17, color=MUTED)

    # 10 — Fixed-configuration component evidence.
    d.start("4  /  Component study", "Which parts of the method actually help?",
            "An ablation changes one component while keeping the V3 configuration fixed.",
            source="report/REPORT.md §6  ·  HOTA on a 0–100 scale")
    d.table(["Configuration", "MOT17 held-out", "MOT20"],
            [["Motion only", "48.3", "57.6"], ["Confidence only", "50.8", "58.7"],
             ["Full method (V3)", "51.4", "59.8"], ["Always update memory", "51.5", "59.6"]],
            56, 164, [342, 197, 124], row_h=64, highlight=2, font_size=21)
    findings = [("Appearance helps most", "+3.1 HOTA on MOT17; +2.2 on MOT20."),
                ("Overlap adds a small gain", "+0.6 on MOT17; +1.1 on MOT20 versus confidence only."),
                ("Selective memory is inconclusive", "No consistent HOTA gain over always updating.")]
    for i, (title, body) in enumerate(findings):
        y = 173 + i * 126
        d.text(title, 754, y, 19, "Bold", TEAL)
        d.para(body, 754, y + 37, 342, 18)
    d.text("Every stated gain compares against the full method with only that component changed.",
           56, 554, 16, color=MUTED)

    # 11 — Demonstration, offline fallback, and real product entry point.
    d.start("5  /  Demonstration", "Watch identities persist through a short overlap",
            "Synthetic tracker demo: actual project tracker, scripted detections and appearance features.",
            source="report/presentation_assets/tracker_demo.json  ·  Telegram workflow: README.md")
    for i, (name, title, caption) in enumerate([
        ("before.png", "1  Before", "Two people have stable track IDs."),
        ("overlap.png", "2  Overlap", "One detection is missing for 12 frames."),
        ("after.png", "3  After", "Both original IDs are recovered.")]):
        x = 56 + 354 * i
        d.text(title, x, 160, 21, "Bold", TEAL)
        d.image(name, x, 202, 332, 187)
        d.para(caption, x, 406, 326, 17)
    d.rect(56, 485, 508, 98, WHITE)
    d.link("Play the 8-second tracker demo ↗", "report/presentation_assets/tracker_demo.mp4", 77, 500, 20)
    d.text("The three frames above also work without video playback.", 77, 544, 14, color=MUTED)
    d.rect(586, 485, 510, 98, PALE)
    d.link("Telegram: @cv_person_track_bot ↗", "https://t.me/cv_person_track_bot", 608, 500, 20)
    d.text("Upload a short video → receive MP4 with boxes and IDs.", 608, 544, 15)

    # 12 — Findings, limitations, future work.
    d.start("Conclusion", "A useful gain, with clear limits",
            "The strongest evidence is improved association over OC-SORT on these local splits.",
            source="report/REPORT.md §§6, 10  ·  Future steps are proposed, not completed")
    d.rect(56, 169, 504, 347, WHITE)
    d.text("WHAT WE LEARNED", 80, 192, 13, "Bold", TEAL)
    for y, text in [(239, "Appearance is the largest source of improvement."),
                    (329, "Overlap-based reliability adds a small gain on both datasets."),
                    (425, "Selective memory updates need stronger evidence.")]:
        d.para(text, 80, y, 454, 23, font="Bold")
    d.text("LIMITS", 610, 185, 13, "Bold", TEAL)
    d.para("Only 3 held-out MOT17 and 4 MOT20 videos; no statistical significance claim.",
           610, 219, 477, 20)
    d.para("Box overlap is a heuristic: missed occluders and similar clothing remain difficult.",
           610, 302, 477, 20)
    d.para("Deep OC-SORT was not evaluated; measured throughput remains below 25–30 FPS video.",
           610, 385, 477, 20)
    d.banner("Next: compare Deep OC-SORT, add independent videos, and optimize appearance extraction.", size=18)

    # 13 — Clickable primary sources and local evidence.
    d.start("References and project evidence", "Sources behind the methods and results",
            "Primary sources are linked; project measurements come from the final local report.")
    refs = [
        ("[1] ByteTrack", "Zhang et al. · ECCV 2022", "Low-confidence detection association", "Paper / official repository ↗", "https://github.com/ifzhang/ByteTrack"),
        ("[2] OC-SORT", "Cao et al. · CVPR 2023", "Observation-based motion correction", "Paper ↗", "https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html"),
        ("[3] Deep OC-SORT", "Maggiolino et al. · ICIP 2023", "Adaptive appearance association", "Paper ↗", "https://arxiv.org/abs/2302.11813"),
        ("[4] YOLOX", "Megvii BaseDetection", "Pretrained person detection", "Official repository ↗", "https://github.com/Megvii-BaseDetection/YOLOX"),
        ("[5] OSNet / Torchreid", "Kaiyang Zhou et al.", "Frozen person appearance encoder", "Official repository ↗", "https://github.com/KaiyangZhou/deep-person-reid"),
        ("[6] TrackEval", "Jonathon Luiten et al.", "HOTA, identity and tracking metrics", "Official repository ↗", "https://github.com/JonathonLuiten/TrackEval"),
    ]
    for i, (title, author, desc, label, url) in enumerate(refs):
        x = 56 + (i // 3) * 536
        y = 162 + (i % 3) * 116
        d.text(title, x, y, 21, "Bold")
        d.text(author, x, y + 34, 15, color=MUTED)
        d.text(desc, x, y + 59, 16)
        d.link(label, url, x + 276, y + 34, 13)
    d.line(56, 521, 1096, 521)
    d.text("[7] Datasets:", 56, 539, 16, "Bold")
    d.link("MOT17 ↗", "https://motchallenge.net/data/MOT17/", 175, 539, 16)
    d.link("MOT20 ↗", "https://motchallenge.net/data/MOT20/", 285, 539, 16)
    d.text("Local evidence:", 591, 539, 16, "Bold")
    d.link("report/REPORT.md ↗", "report/REPORT.md", 730, 539, 16)
    d.text("Frozen settings: configs/frozen/*_shared.yaml · Pinned code: scripts/pins.env", 56, 572, 14, color=MUTED)
    d.save()
    print(f"Created {OUT} ({d.page} slides, {OUT.stat().st_size:,} bytes)")
    print(f"Demo: {ASSETS / 'tracker_demo.mp4'}; identity preservation verified: {demo['ids']}")


if __name__ == "__main__":
    build()
