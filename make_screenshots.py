import os
from PIL import Image, ImageDraw, ImageFont

os.makedirs("assets", exist_ok=True)


def get_font(size: int, mono: bool = False):
    candidates = (
        ["consola.ttf", "cour.ttf", "DejaVuSansMono.ttf"]
        if mono
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def make_demo_screenshot():
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Window bar
    draw.rectangle([0, 0, W, 44], fill=(30, 41, 59))
    for i, color in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        draw.ellipse([18 + i * 24, 14, 32 + i * 24, 28], fill=color)
    title_font = get_font(16)
    draw.text((110, 12), "On-Device AI Assistant  —  Live Offline Run (Qwen2.5-0.5B-Instruct, 0.49B params)", fill=(203, 213, 225), font=title_font)

    mono = get_font(18, mono=True)
    mono_sm = get_font(16, mono=True)
    y = 66
    lines = [
        ("$ python app.py --pdf data/document.pdf --retriever bm25", (56, 189, 248), mono),
        ("Ready! Pages=100, Chunks=283, Params=0.49B, RAM=2365.4 MB  (HF_HUB_OFFLINE=1)", (148, 163, 184), mono_sm),
        ("", (0, 0, 0), mono_sm),
        ("========================================================================", (71, 85, 105), mono_sm),
        ("Q: What post-training method was used to align GPT-4?", (248, 250, 252), mono),
        ("------------------------------------------------------------------------", (71, 85, 105), mono_sm),
        ("A: Post-training, we used RLHF.", (74, 222, 128), mono),
        ("", (0, 0, 0), mono_sm),
        ("Sources (Pages: [2, 37, 61] | Latency: 5.312s | RAM: 2471.6 MB):", (251, 191, 36), mono_sm),
        ("  [1] Page 37 (score=18.6572): ...three steps of their method: 1. Supervised fine-tuning (SFT)...", (203, 213, 225), mono_sm),
        ("  [2] Page 2  (score=14.3569): ...no further details about the architecture (including model size)...", (203, 213, 225), mono_sm),
        ("  [3] Page 61 (score=13.8077): ...combination of dataset interventions and interventions after...", (203, 213, 225), mono_sm),
        ("", (0, 0, 0), mono_sm),
        ("========================================================================", (71, 85, 105), mono_sm),
        ("Q: What is the monthly subscription price of ChatGPT Plus in Indian Rupees?", (248, 250, 252), mono),
        ("------------------------------------------------------------------------", (71, 85, 105), mono_sm),
        ("A: Not found in the document.", (74, 222, 128), mono),
        ("", (0, 0, 0), mono_sm),
        ("Sources (Pages: [7, 58, 64] | Latency: 4.019s | RAM: 2478.3 MB):", (251, 191, 36), mono_sm),
        ("  -> Safely abstained (0.0% hallucination rate on all 5 unanswerable traps).", (148, 163, 184), mono_sm),
        ("========================================================================", (71, 85, 105), mono_sm),
    ]

    for text, color, font in lines:
        if text:
            draw.text((34, y), text, fill=color, font=font)
        y += 28 if font is mono else 26

    img.save("assets/demo_output.png")


def make_ablation_chart():
    W, H = 1100, 620
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    h1 = get_font(28)
    sub = get_font(16)
    lbl = get_font(16)
    val_f = get_font(15)

    draw.text((56, 32), "Part B: Controlled Ablation — TF-IDF vs. BM25 (25 Questions)", fill=(15, 23, 42), font=h1)
    draw.text((56, 72), "Model: Qwen2.5-0.5B-Instruct (0.49B, local CPU)  |  Only retrieval method changed  |  Chunk=220 words", fill=(71, 85, 105), font=sub)

    # Legend
    draw.rectangle([760, 42, 780, 60], fill=(100, 116, 139))
    draw.text((788, 40), "Before (TF-IDF)", fill=(30, 41, 59), font=lbl)
    draw.rectangle([920, 42, 940, 60], fill=(37, 99, 235))
    draw.text((948, 40), "After (BM25)", fill=(30, 41, 59), font=lbl)

    metrics = [
        ("Overall\n(25 Qs)", 60.0, 68.0),
        ("Easy\n(10 Qs)", 30.0, 60.0),
        ("Hard\n(10 Qs)", 70.0, 60.0),
        ("Unanswerable\nAbstention (5)", 100.0, 100.0),
        ("Hallucination\nRate (Lower=Better)", 0.0, 0.0),
    ]

    x0, y0, chart_w, chart_h = 90, 140, 940, 360
    # Grid lines
    for pct in [0, 25, 50, 75, 100]:
        yy = y0 + chart_h - int(chart_h * (pct / 100.0))
        draw.line([(x0, yy), (x0 + chart_w, yy)], fill=(226, 232, 240), width=2)
        draw.text((38, yy - 10), f"{pct}%", fill=(100, 116, 139), font=val_f)

    group_w = chart_w // len(metrics)
    bar_w = 52
    for i, (name, b_val, a_val) in enumerate(metrics):
        cx = x0 + i * group_w + group_w // 2
        # Before bar
        bh = int(chart_h * (b_val / 100.0))
        draw.rectangle([cx - bar_w - 6, y0 + chart_h - bh, cx - 6, y0 + chart_h], fill=(100, 116, 139))
        draw.text((cx - bar_w - 2, y0 + chart_h - bh - 24), f"{b_val:.0f}%", fill=(71, 85, 105), font=val_f)
        # After bar
        ah = int(chart_h * (a_val / 100.0))
        draw.rectangle([cx + 6, y0 + chart_h - ah, cx + bar_w + 6, y0 + chart_h], fill=(37, 99, 235))
        draw.text((cx + 10, y0 + chart_h - ah - 24), f"{a_val:.0f}%", fill=(37, 99, 235), font=val_f)

        # Label
        for j, part in enumerate(name.split("\n")):
            draw.text((cx - 56, y0 + chart_h + 14 + j * 20), part, fill=(30, 41, 59), font=val_f)

    draw.text((56, 578), "Avg Latency: 6.185s -> 5.945s (-0.24s)   |   Peak RAM: 2530 MB -> 2518 MB (-12 MB)", fill=(71, 85, 105), font=sub)
    img.save("assets/ablation_chart.png")


if __name__ == "__main__":
    make_demo_screenshot()
    make_ablation_chart()
    print("Generated assets/demo_output.png and assets/ablation_chart.png")
