"""Helpers of the recognition judge (eval_recognition.py): read videos and masks, crop the subject,
load Qwen3-VL and ask it about one crop, and draw a per-case contact sheet."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------- video / mask / crop helpers ----------------------

def read_video(path):
    cap = cv2.VideoCapture(str(path))
    fs = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fs.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return fs

def read_mask(path):
    cap = cv2.VideoCapture(str(path))
    ms = []
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        ms.append((g > 127).astype(np.uint8))
    cap.release()
    return ms

def bbox_of(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0: return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

def build_crop(rgb, mask, mode="bbox", pad=0.10):
    """Return HxWx3 uint8 RGB — exactly what the VLM will see.

    mode:
      "bbox"         = full bbox with natural background (mask only used for localisation)
      "masked_black" = bbox, but all pixels outside mask set to 0,0,0
      "masked_gray"  = bbox, but all pixels outside mask set to 128,128,128
      "masked_white" = bbox, but all pixels outside mask set to 255,255,255
                       (best for dark objects; won't blend like masked_black)
    """
    bb = bbox_of(mask)
    if bb is None: return None
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = bb
    bw, bh = x1 - x0, y1 - y0
    px, py = int(bw * pad), int(bh * pad)
    x0 = max(0, x0 - px); y0 = max(0, y0 - py)
    x1 = min(W, x1 + px); y1 = min(H, y1 + py)
    rgb_crop = rgb[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1]
    if m.shape != rgb_crop.shape[:2]:
        m = cv2.resize(m, (rgb_crop.shape[1], rgb_crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    if mode == "bbox":
        return rgb_crop
    if mode == "masked_black":
        rgb_crop[m == 0] = (0, 0, 0)
        return rgb_crop
    if mode == "masked_gray":
        rgb_crop[m == 0] = (128, 128, 128)
        return rgb_crop
    if mode == "masked_white":
        rgb_crop[m == 0] = (255, 255, 255)
        return rgb_crop
    raise ValueError(f"unknown mode {mode!r}")


# ---------------------- prompt + parser ----------------------


# ---------------------- class name from track ----------------------


# ---------------------- VLM ----------------------

def load_vlm(model_id="Qwen/Qwen3-VL-32B-Instruct", device="cuda", load_in_4bit=False):
    import torch
    from transformers import AutoProcessor
    print(f"[vlm] loading {model_id}  4bit={load_in_4bit}...", flush=True)
    try:
        from transformers import AutoModelForImageTextToText
        ModelCls = AutoModelForImageTextToText
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
    device_map = "auto" if device == "auto" else device
    kwargs = {"device_map": device_map}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["dtype"] = torch.bfloat16
    model = ModelCls.from_pretrained(model_id, **kwargs)
    model.eval()
    proc = AutoProcessor.from_pretrained(model_id)
    return model, proc


def ask(model, proc, pil_img: Image.Image, prompt: str, max_new=96, fewshot=None):
    """Supports optional few-shot (list of (pil, answer_str))."""
    import torch
    msgs = []
    imgs = []
    if fewshot:
        for ex_pil, ex_ans in fewshot:
            msgs.append({"role": "user",
                         "content": [{"type": "image", "image": ex_pil},
                                     {"type": "text", "text": prompt}]})
            msgs.append({"role": "assistant",
                         "content": [{"type": "text", "text": ex_ans}]})
            imgs.append(ex_pil)
    msgs.append({"role": "user",
                 "content": [{"type": "image", "image": pil_img},
                             {"type": "text", "text": prompt}]})
    imgs.append(pil_img)
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=imgs, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    new = out[:, inputs.input_ids.shape[1]:]
    return proc.batch_decode(new, skip_special_tokens=True)[0]


# ---------------------- main ----------------------


def get_font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(p).exists(): return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def fit_onto(img_bgr, size, pad=(28, 28, 32)):
    h, w = img_bgr.shape[:2]
    s = min(size / w, size / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    r = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    c = np.full((size, size, 3), pad, np.uint8)
    y0 = (size - nh) // 2; x0 = (size - nw) // 2
    c[y0:y0 + nh, x0:x0 + nw] = r
    return c


def build_grid(case_result, out_path: Path, cell=240):
    """Render a 6 x N grid: rows = methods, cols = frames. Each cell = crop + score + reason."""
    key = case_result["case"]
    mres = case_result["methods"]
    if not mres: return
    frames_present = sorted({r["frame"] for mr in mres.values() for r in mr["frames"]})
    cols = len(frames_present)
    methods = list(mres.keys())
    rows = len(methods)

    label_w = 210
    header_h = 44
    score_h = 60
    gap = 4
    W = label_w + cols * (cell + gap) + gap
    H = header_h + rows * (cell + score_h + gap) + 20

    img = Image.new("RGB", (W, H), (20, 20, 22))
    dr = ImageDraw.Draw(img)
    f_hdr = get_font(15)
    f_sc  = get_font(11)
    f_title = get_font(16)
    model_name = case_result.get("model", "Qwen-VL")
    dr.text((10, 6),  f"VLM binary verdict ({model_name}) · case: {key}  class: {case_result['class']}", fill=(220, 220, 230), font=f_title)
    dr.text((10, 26), "cell: crop + OK (green) / DEFECT (red) + <=8-word reason.  Per-method: plausible_rate = #OK / #sampled.",
            fill=(150, 155, 165), font=f_sc)

    for j, fi in enumerate(frames_present):
        x = label_w + j * (cell + gap) + gap
        dr.text((x + cell // 2 - 24, header_h - 18), f"frame {fi}", fill=(180, 185, 195), font=f_hdr)

    for i, m in enumerate(methods):
        y = header_h + i * (cell + score_h + gap)
        dr.text((8, y + cell // 2 - 18), m, fill=(230, 230, 240), font=f_hdr)
        mr = mres.get(m)
        if not mr:
            dr.text((8, y + cell // 2 + 2), "(missing)", fill=(200, 100, 100), font=f_sc)
            continue
        rate = mr["plausible_rate"]
        rate_s = f"{rate*100:.0f}%" if rate is not None else "NA"
        rate_col = (134, 200, 155) if rate is not None and rate >= 0.9 else \
                   (244, 105, 94) if rate is not None and rate < 0.5 else (210, 215, 225)
        dr.text((8, y + cell // 2 + 0), f"plausible: {rate_s}", fill=rate_col, font=f_sc)
        dr.text((8, y + cell // 2 + 14), f"{mr['n_ok']}/{mr['n_sampled']} OK",
                fill=(160, 165, 175), font=f_sc)
        dr.text((8, y + cell // 2 + 28), f"{mr['n_defect']} defect",
                fill=(200, 150, 120) if mr['n_defect'] > 0 else (160, 165, 175), font=f_sc)

        by_frame = {r["frame"]: r for r in mr["frames"]}
        for j, fi in enumerate(frames_present):
            x = label_w + j * (cell + gap) + gap
            r = by_frame.get(fi)
            if r is None: continue
            # paste crop
            rgba = cv2.imread(r["crop"], cv2.IMREAD_UNCHANGED)
            if rgba is not None:
                if rgba.shape[2] == 4:
                    bgr = cv2.cvtColor(rgba, cv2.COLOR_BGRA2BGR)
                else:
                    bgr = rgba
                cell_img = fit_onto(bgr, cell)
                pil_c = Image.fromarray(cv2.cvtColor(cell_img, cv2.COLOR_BGR2RGB))
                img.paste(pil_c, (x, y))
            d = r.get("defect")
            if d is True:
                verdict, vc = "DEFECT", (244, 105, 94)
            elif d is False:
                verdict, vc = "OK", (134, 200, 155)
            else:
                verdict, vc = "NA", (200, 200, 200)
            dr.text((x + 4, y + cell + 2), verdict, fill=vc, font=f_sc)
            # wrap the "what"
            what = (r.get("what") or "")[:80]
            def wrap(s, n):
                words = s.split()
                lines = [""]
                for w in words:
                    if len(lines[-1]) + len(w) + 1 <= n:
                        lines[-1] = (lines[-1] + " " + w).strip()
                    else:
                        lines.append(w)
                return lines[:3]
            wc = (244, 170, 100) if d is True else (150, 155, 165)
            for k, line in enumerate(wrap(what, 30)[:3]):
                dr.text((x + 4, y + cell + 18 + k * 14), line, fill=wc, font=f_sc)

    img.save(out_path)
    print(f"[grid] {out_path}  ({W}x{H})")


