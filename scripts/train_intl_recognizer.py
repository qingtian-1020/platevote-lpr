"""训练非中国大陆（香港/澳门/外国）车牌字符识别模型。

思路：
- 保持现有大陆 LPRNet 完全不动，单独训练一个国际字符集 CTC 模型；
- 字符集为 10 数字 + 26 大写字母（含 I/O），共 36 类 + blank；
- 用已有标注（P3/P4/C7 的 dev 划分）做真实样本微调，同时生成带透视/模糊/光照/
  噪声/底色的合成车牌，弥补非大陆真实样本量不足；
- 预训练权重只加载与大陆 LPRNet 形状兼容的骨干层，分类头重新初始化。

运行示例：
    .venv\\Scripts\\python.exe scripts\\train_intl_recognizer.py --epochs 30
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognizer import LPRNet  # noqa: E402
from src.visualize import imread_bgr  # noqa: E402

INTL_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK_IDX = len(INTL_CHARS)
NUM_CLASSES = len(INTL_CHARS) + 1
LPR_INPUT_SIZE = (94, 24)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\ariblk.ttf",
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
    r"C:\Windows\Fonts\verdanab.ttf",
]
FONTS = [p for p in FONT_CANDIDATES if Path(p).is_file()]


def normalize_text(text: str) -> str:
    return "".join(ch for ch in (text or "").upper() if ch in INTL_CHARS)


def encode_text(text: str) -> list[int]:
    return [INTL_CHARS.index(ch) for ch in normalize_text(text)]


def decode_logits(logits: torch.Tensor | np.ndarray) -> tuple[list[str], list[float]]:
    if isinstance(logits, torch.Tensor):
        arr = logits.detach().float().cpu().numpy()
    else:
        arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"logits 形状应为 (T,C) 或 (B,T,C)，实际 {arr.shape}")
    probs = arr - arr.max(axis=2, keepdims=True)
    probs = np.exp(probs)
    probs = probs / probs.sum(axis=2, keepdims=True)
    pred = arr.argmax(axis=2)
    texts: list[str] = []
    confs: list[float] = []
    for b in range(arr.shape[0]):
        last = -1
        chars: list[str] = []
        cs: list[float] = []
        for t in range(arr.shape[1]):
            idx = int(pred[b, t])
            if idx != last and idx != BLANK_IDX:
                chars.append(INTL_CHARS[idx])
                cs.append(float(probs[b, t, idx]))
            last = idx
        texts.append("".join(chars))
        confs.append(float(np.mean(cs)) if cs else 0.0)
    return texts, confs


def random_plate_text(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    digits = "0123456789"
    mode = rng.random()
    if mode < 0.24:  # 香港常见：1-2 字母 + 1-4 数字
        return "".join(rng.choice(letters) for _ in range(rng.randint(1, 2))) + "".join(
            rng.choice(digits) for _ in range(rng.randint(1, 4))
        )
    if mode < 0.42:  # 澳门常见：M + 字母 + 4 数字
        return "M" + rng.choice(letters) + "".join(rng.choice(digits) for _ in range(4))
    if mode < 0.72:  # 欧美常见分组：2字母 + 2数字 + 2-3字母
        return (
            "".join(rng.choice(letters) for _ in range(2))
            + "".join(rng.choice(digits) for _ in range(2))
            + "".join(rng.choice(letters) for _ in range(rng.randint(2, 3)))
        )
    if mode < 0.86:  # 两组或三组
        parts = []
        for _ in range(rng.randint(2, 3)):
            chars = letters + digits if rng.random() < 0.5 else (letters if rng.random() < 0.5 else digits)
            parts.append("".join(rng.choice(chars) for _ in range(rng.randint(1, 3))))
        return "".join(parts)[:11]
    # 随机字母数字混合
    charset = letters + digits
    return "".join(rng.choice(charset) for _ in range(rng.randint(4, 10)))


def _font(size: int) -> ImageFont.FreeTypeFont:
    path = rng_font_choice()
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


_rng = random.Random(20261223)


def rng_font_choice() -> str:
    return _rng.choice(FONTS) if FONTS else r"C:\Windows\Fonts\arialbd.ttf"


def _render_text_on_plate(rgb: np.ndarray, text: str, fg: tuple[int, int, int],
                          font: ImageFont.FreeTypeFont, spacing: int) -> np.ndarray:
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    # 字符逐个绘制，模拟真实车牌的字符间距
    widths = []
    bboxes = []
    for ch in text:
        bb = draw.textbbox((0, 0), ch, font=font)
        w = bb[2] - bb[0]
        widths.append(w)
        bboxes.append(bb)
    total = sum(widths) + spacing * max(0, len(text) - 1)
    h, w = rgb.shape[:2]
    x = max(0, (w - total) // 2)
    max_h = max((bb[3] - bb[1]) for bb in bboxes) if bboxes else 1
    y = max(0, (h - max_h) // 2 - 2)
    for ch, bb in zip(text, bboxes):
        draw.text((x - bb[0], y - bb[1]), ch, font=font, fill=fg)
        x += (bb[2] - bb[0]) + spacing
    return np.array(pil)


def make_synthetic_plate(rng: random.Random, text: str | None = None) -> np.ndarray:
    text = text or random_plate_text(rng)
    W, H = 200, 64
    style = rng.choice(["white", "yellow", "black", "blue"])
    if style == "white":
        bg, fg = (235, 238, 236), (18, 18, 20)
    elif style == "yellow":
        bg, fg = (242, 188, 28), (15, 15, 18)
    elif style == "black":
        bg, fg = (22, 24, 28), (245, 195, 35)
        if rng.random() < 0.25:
            fg = (235, 238, 235)
    else:
        bg, fg = (20, 70, 155), (240, 240, 240)
    rgb = np.full((H, W, 3), bg, dtype=np.uint8)
    # 光照渐变
    grad = np.linspace(rng.uniform(0.82, 1.0), rng.uniform(0.9, 1.1), W, dtype=np.float32)
    rgb = np.clip(rgb.astype(np.float32) * grad[None, :, None], 0, 255).astype(np.uint8)
    # 边框（用与底色接近的暗色，避免被模型误读成“I/1”等字符）
    border = rng.choice([0, 1, 1, 2])
    if border:
        edge = tuple(int(c * 0.62) for c in bg)
        rgb[:border, :, :] = edge
        rgb[-border:, :, :] = edge
        rgb[:, :border, :] = edge
        rgb[:, -border:, :] = edge
    # 欧洲蓝条（少量样本，且画得很窄，避免被模型误读为字符）
    if rng.random() < 0.12:
        bw = rng.randint(4, 8)
        strip = np.full((H, bw, 3), (24, 62, 150), dtype=np.uint8)
        rgb[:, :bw] = strip
        for yy in range(10, H - 8, 12):
            x0 = max(1, bw // 2 - 1)
            rgb[yy:yy + 2, x0:x0 + 2] = (235, 205, 55)
    # 绘制文本
    font_size = int(H * rng.uniform(0.58, 0.78))
    font = _font(font_size)
    spacing = rng.randint(0, max(2, 8 - len(text) // 2))
    rgb = _render_text_on_plate(rgb, text, fg, font, spacing)
    # 随机螺丝/小污点
    if rng.random() < 0.5:
        for _ in range(rng.randint(1, 3)):
            cx, cy = rng.randint(4, W - 5), rng.randint(4, H - 5)
            cv2.circle(rgb, (cx, cy), rng.randint(1, 3), tuple(int(v) for v in fg), -1)
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # 几何与成像域随机化
    img = random_affine_plate(rng, img)
    img = random_photometric(rng, img)
    return img


def random_affine_plate(rng: random.Random, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    pad = rng.uniform(0.0, 0.18)
    x0, x1 = -w * pad, w * (1 + pad)
    y0, y1 = -h * pad, h * (1 + pad)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [rng.uniform(x0, x1 * 0.12), rng.uniform(y0, y1 * 0.15)],
        [rng.uniform(w - w * 0.12, x1), rng.uniform(y0, y1 * 0.15)],
        [rng.uniform(w - w * 0.12, x1), rng.uniform(h - h * 0.15, y1)],
        [rng.uniform(x0, x1 * 0.12), rng.uniform(h - h * 0.15, y1)],
    ])
    mat = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        angle = rng.uniform(-7, 7)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, rng.uniform(0.85, 1.12))
        out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return out


def random_photometric(rng: random.Random, img: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    out *= rng.uniform(0.62, 1.28)
    out += rng.uniform(-28, 28)
    # 对比度
    mean = out.mean()
    out = (out - mean) * rng.uniform(0.72, 1.35) + mean
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.2, 1.3))
    if rng.random() < 0.35:
        # 低分辨率再放大
        scale = rng.uniform(0.45, 0.85)
        small = cv2.resize(out, (max(8, int(out.shape[1] * scale)), max(4, int(out.shape[0] * scale))))
        out = cv2.resize(small, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.45:
        noise = np.random.normal(0, rng.uniform(3, 16), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.22:
        # 运动模糊
        k = rng.randint(3, 7)
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)
    if rng.random() < 0.25:
        # 雨滴/反光遮挡
        overlay = out.copy()
        x1, y1 = rng.randint(0, out.shape[1] - 1), rng.randint(0, out.shape[0] - 1)
        cv2.line(overlay, (x1, y1), (x1 + rng.randint(-30, 30), y1 + rng.randint(-20, 20)),
                 (230, 230, 230), rng.randint(1, 3))
        out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    return out


def random_augment_real(rng: random.Random, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.copy()
    if rng.random() < 0.7:
        angle = rng.uniform(-4, 4)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, rng.uniform(0.9, 1.1))
        out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.6:
        out = random_photometric(rng, out)
    return out


def prepare_real_samples(csv_path: Path, split: str) -> list[tuple[np.ndarray, str, str]]:
    """返回 (BGR图像, 文本, 来源id)。split='dev' 用于训练，test/blind 用于评估。"""
    samples = []
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r.get("cat_code") not in ("C7", "P3", "P4"):
            continue
        if r.get("eval_split") != split:
            continue
        text = normalize_text(r.get("plate_text_norm") or r.get("plate_text") or "")
        if len(text) < 3:
            continue
        rel = r.get("rel_path", "")
        path = ROOT / "dataset" / rel
        if not path.is_file():
            continue
        if r.get("cat_code") == "C7" and r.get("has_bbox") == "1":
            img = imread_bgr(str(path))
            if img is None:
                continue
            x1, y1, x2, y2 = [int(float(r.get(k, 0))) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img.shape[1], x2), min(img.shape[0], y2)
            if x2 - x1 < 8 or y2 - y1 < 4:
                continue
            samples.append((img[y1:y2, x1:x2].copy(), text, r.get("id", "")))
        elif r.get("cat_code") in ("P3", "P4"):
            img = imread_bgr(str(path))
            if img is None:
                continue
            samples.append((img, text, r.get("id", "")))
    return samples


class IntlDataset(Dataset):
    def __init__(self, real: list[tuple[np.ndarray, str, str]], synthetic_n: int,
                 augment: bool = True, seed: int = 42, real_repeat: int = 80):
        self.real = real * max(1, int(real_repeat)) if augment else list(real)
        self.synthetic_n = int(synthetic_n) if augment else 0
        self.augment = augment
        self.seed = seed
        self.synthetic_texts: list[str] = []
        self.synthetic_images: list[np.ndarray] = []
        if self.synthetic_n:
            rng = random.Random(seed)
            for _ in range(self.synthetic_n):
                txt = random_plate_text(rng)
                self.synthetic_texts.append(txt)
                self.synthetic_images.append(make_synthetic_plate(rng, txt))

    def __len__(self):
        return len(self.real) + len(self.synthetic_images)

    def __getitem__(self, idx):
        rng = random.Random(self.seed + idx * 9973 + random.randint(0, 10 ** 6))
        if idx < len(self.real):
            img, text, _ = self.real[idx]
            if self.augment:
                img = random_augment_real(rng, img)
        else:
            img = self.synthetic_images[idx - len(self.real)]
            if self.augment and rng.random() < 0.6:
                img = random_augment_real(rng, img)
            text = self.synthetic_texts[idx - len(self.real)]
        # BGR -> RGB, resize, /255
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, LPR_INPUT_SIZE)
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
        y = torch.tensor(encode_text(text), dtype=torch.long)
        return x, y, text


def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch])
    labels = torch.cat([b[1] for b in batch])
    lengths = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    texts = [b[2] for b in batch]
    return xs, labels, lengths, texts


def load_partial_pretrain(model: nn.Module, path: Path) -> tuple[int, int]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    state = {str(k).replace("_orig_mod.", ""): v for k, v in state.items()}
    target = model.state_dict()
    matched = {k: v for k, v in state.items() if k in target and tuple(v.shape) == tuple(target[k].shape)}
    target.update(matched)
    model.load_state_dict(target)
    return len(matched), len(state)


def evaluate(model: nn.Module, samples: list[tuple[np.ndarray, str, str]]) -> dict:
    model.eval()
    results = []
    exact = chars_ok = chars_total = 0
    with torch.no_grad():
        for img, text, sid in samples:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, LPR_INPUT_SIZE)
            x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
            logits = model(x.to(DEVICE))
            preds, confs = decode_logits(logits)
            pred = preds[0]
            ok = pred == text
            exact += int(ok)
            # 编辑距离字符正确率（位置匹配近似，不用于正式指标；另存逐条）
            pos_ok = sum(1 for a, b in zip(pred, text) if a == b)
            chars_ok += pos_ok
            chars_total += max(len(pred), len(text))
            results.append({"id": sid, "truth": text, "pred": pred, "confidence": round(confs[0], 4),
                            "exact": ok})
    n = len(samples)
    return {
        "n": n,
        "exact_match": exact / n if n else 0.0,
        "char_accuracy": chars_ok / max(1, chars_total),
        "details": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--synthetic", type=int, default=20000)
    parser.add_argument("--real-repeat", type=int, default=80)
    parser.add_argument("--init", type=str, default=None, help="从已有国际模型继续训练")
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--out", type=str, default=str(ROOT / "models" / "LPRnet_intl.pt"))
    parser.add_argument("--metrics", type=str, default=str(ROOT / "experiments" / "intl_recognizer" / "metrics.json"))
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    csv_path = ROOT / "dataset" / "annotations" / "ground_truth.csv"
    train_real = prepare_real_samples(csv_path, "dev")
    val_real = prepare_real_samples(csv_path, "blind") + prepare_real_samples(csv_path, "test")
    print(f"训练真实样本 {len(train_real)}，验证样本 {len(val_real)}（blind+test）")

    train_ds = IntlDataset(train_real, args.synthetic, augment=True, seed=args.seed,
                           real_repeat=args.real_repeat)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              collate_fn=collate_fn, drop_last=False)

    model = LPRNet(class_num=NUM_CLASSES).to(DEVICE)
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {str(k).replace("_orig_mod.", ""): v for k, v in state.items()}
        model.load_state_dict(state)
        print(f"继续训练初始化: {args.init}")
    else:
        matched, total = load_partial_pretrain(model, ROOT / "models" / "LPRnet.pt")
        print(f"加载预训练兼容层 {matched}/{total}")

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.15, anneal_strategy="cos", div_factor=10, final_div_factor=100,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        steps = 0
        for imgs, labels, lengths, _ in train_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            lengths = lengths.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                logits = model(imgs)
                log_probs = torch.log_softmax(logits, dim=2).permute(1, 0, 2)
                input_lengths = torch.full((imgs.size(0),), logits.size(1), dtype=torch.long, device=DEVICE)
                loss = criterion(log_probs, labels, input_lengths, lengths)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.item())
            steps += 1
        val = evaluate(model, val_real)
        score = 0.7 * val["char_accuracy"] + 0.3 * val["exact_match"]
        row = {"epoch": epoch, "loss": round(loss_sum / max(1, steps), 4),
               "val_exact": round(val["exact_match"], 4), "val_char": round(val["char_accuracy"], 4),
               "time_s": round(time.time() - t0, 1)}
        history.append(row)
        print(f"Epoch {epoch:3d} | loss {row['loss']:.4f} | val exact {val['exact_match']:.3f} "
              f"char {val['char_accuracy']:.3f} | {row['time_s']:.1f}s")
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "chars": INTL_CHARS, "blank_idx": BLANK_IDX,
                        "epoch": epoch, "val_exact": val["exact_match"], "val_char": val["char_accuracy"]},
                       output_path)
            metrics = {"best_epoch": epoch, "best_score": best_score, "val": val,
                       "history": history, "synthetic": args.synthetic, "train_real": len(train_real)}
            metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：最佳模型 {output_path}，最佳分数 {best_score:.4f}")
    print(json.dumps(evaluate(model, val_real), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()