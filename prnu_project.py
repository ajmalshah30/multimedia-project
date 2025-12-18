import os
import glob
import numpy as np
import cv2 as cv
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

# --- import Lab4 utilities ---
from src.extraUtils import getImagesFrom
from src.getFingerprint import getFingerprint
from src.Filter import NoiseExtractFromImage


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"D:\M2 Cybersecurity\MultiMedia Project\LAB4"
DATASET_DIR = os.path.join(BASE_DIR, "dataset_cheapfakes")

PRISTINE_DIRS = [
    os.path.join(DATASET_DIR, "flat-camera-1"),
    os.path.join(DATASET_DIR, "flat-camera-2"),
    os.path.join(DATASET_DIR, "flat-camera-3"),
    os.path.join(DATASET_DIR, "flat-camera-4"),
]

FORGED_DIR = os.path.join(DATASET_DIR, "dev-dataset-forged")
GT_MAPS_DIR = os.path.join(DATASET_DIR, "dev-dataset-maps")

FINGERPRINTS_DIR = os.path.join(BASE_DIR, "fingerprints")
PAPER_MODELS_DIR = os.path.join(BASE_DIR, "paper_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(FINGERPRINTS_DIR, exist_ok=True)
os.makedirs(PAPER_MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def list_forged_images():
    tif_paths = getImagesFrom(FORGED_DIR, extension=".tif")
    jpg_paths = getImagesFrom(FORGED_DIR, extension=".jpg")
    png_paths = getImagesFrom(FORGED_DIR, extension=".png")
    return sorted(list(set(tif_paths + jpg_paths + png_paths)))


def safe_imread_any(path):
    img = cv.imread(path, cv.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    # handle grayscale / BGRA
    if img.ndim == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = cv.cvtColor(img, cv.COLOR_BGRA2BGR)
    return img


def bgr_to_rgb(img_bgr):
    return cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)


def rgb_to_bgr(img_rgb):
    return cv.cvtColor(img_rgb, cv.COLOR_RGB2BGR)


def normalize01(x):
    x = x.astype(np.float32)
    mn, mx = float(np.min(x)), float(np.max(x))
    return (x - mn) / (mx - mn + 1e-8)


def resize_max_side(img_rgb, max_side=512):
    h, w = img_rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        img_small = cv.resize(img_rgb, (new_w, new_h), interpolation=cv.INTER_AREA)
        return img_small, scale
    return img_rgb.copy(), 1.0


def load_gt_mask_if_exists_from_filename(filename_no_ext):
    gt_path = os.path.join(GT_MAPS_DIR, filename_no_ext + ".bmp")
    if not os.path.exists(gt_path):
        return None
    gt = cv.imread(gt_path, cv.IMREAD_GRAYSCALE)
    if gt is None:
        return None
    gt = (gt > 0).astype(np.uint8) * 255
    return gt


def compute_f1(gt_mask_u8, pred_mask_u8):
    gt = (gt_mask_u8 > 0).astype(np.uint8)
    pr = (pred_mask_u8 > 0).astype(np.uint8)

    tp = np.logical_and(gt == 1, pr == 1).sum()
    fp = np.logical_and(gt == 0, pr == 1).sum()
    fn = np.logical_and(gt == 1, pr == 0).sum()

    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall + 1e-12))


def make_result_panel(img_rgb, gt_mask_u8, heat_map_01, pred_mask_u8, title=""):
    """
    Produces a single RGB image (panel) like your results folder:
    Forged | GT mask | Heatmap | Predicted
    """
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    axes[0].imshow(img_rgb)
    axes[0].set_title("Forged image")
    axes[0].axis("off")

    if gt_mask_u8 is None:
        axes[1].imshow(np.zeros(img_rgb.shape[:2], dtype=np.uint8), cmap="gray")
        axes[1].set_title("GT mask (N/A)")
    else:
        axes[1].imshow(gt_mask_u8, cmap="gray")
        axes[1].set_title("GT mask")
    axes[1].axis("off")

    axes[2].imshow(heat_map_01, cmap="jet")
    axes[2].set_title("Correlation / Score")
    axes[2].axis("off")

    axes[3].imshow(pred_mask_u8, cmap="gray")
    axes[3].set_title("Predicted")
    axes[3].axis("off")

    if title:
        fig.suptitle(title, fontsize=12)

    fig.tight_layout()
    fig.canvas.draw()

    # --- robust across matplotlib versions ---
    rgba = np.asarray(fig.canvas.buffer_rgba())  # (H,W,4) uint8
    panel_rgb = rgba[..., :3].copy()             # drop alpha

    plt.close(fig)
    return panel_rgb


# ============================================================
# PART A) PRNU METHOD (Lab4 residual) — per-camera fingerprints
# ============================================================

def estimate_and_save_camera_fingerprints(max_images_per_cam=50, sigma=3.0):
    """
    Estimate one PRNU fingerprint per camera folder.
    Saves: fingerprints/flat-camera-X_fingerprint.npy
    """
    out_paths = []
    for cam_dir in PRISTINE_DIRS:
        cam_name = os.path.basename(cam_dir.rstrip("/\\"))
        print(f"\n=== Estimating PRNU fingerprint for {cam_name} ===")

        img_list = getImagesFrom(cam_dir, extension=".tif")
        if not img_list:
            print(f"[WARN] No .tif images found in {cam_dir}")
            continue

        if max_images_per_cam > 0:
            img_list = img_list[:max_images_per_cam]

        RP, LP, used = getFingerprint(img_list, sigma=sigma)
        print(f"  Used {len(used)} images. RP shape = {RP.shape}")

        fp = RP.mean(axis=2).astype(np.float32)  # RGB -> gray
        out_path = os.path.join(FINGERPRINTS_DIR, f"{cam_name}_fingerprint.npy")
        np.save(out_path, fp)
        out_paths.append(out_path)
        print(f"  Saved {out_path}")

    if not out_paths:
        raise RuntimeError("No camera fingerprints saved. Check PRISTINE_DIRS and extensions.")
    return out_paths


def get_prnu_fingerprint_paths():
    paths = sorted(glob.glob(os.path.join(FINGERPRINTS_DIR, "flat-camera-*_fingerprint.npy")))
    return paths


def sliding_ncc(residual, fingerprint, win_size=64, stride=16):
    """
    Sliding-window NCC map. residual and fingerprint are single-channel float32.
    """
    H, W = residual.shape
    fingerprint = cv.resize(fingerprint, (W, H), interpolation=cv.INTER_LINEAR)

    corr_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    win_size = int(win_size)
    stride = int(stride)

    for y in range(0, H - win_size + 1, stride):
        for x in range(0, W - win_size + 1, stride):
            r_patch = residual[y:y+win_size, x:x+win_size]
            f_patch = fingerprint[y:y+win_size, x:x+win_size]

            r_vec = r_patch.reshape(-1).astype(np.float32)
            f_vec = f_patch.reshape(-1).astype(np.float32)

            r_vec -= r_vec.mean()
            f_vec -= f_vec.mean()

            denom = (np.linalg.norm(r_vec) * np.linalg.norm(f_vec)) + 1e-12
            ncc = float(np.dot(r_vec, f_vec) / denom)

            cy0 = y + win_size // 4
            cy1 = y + 3 * win_size // 4
            cx0 = x + win_size // 4
            cx1 = x + 3 * win_size // 4

            corr_map[cy0:cy1, cx0:cx1] += ncc
            count_map[cy0:cy1, cx0:cx1] += 1.0

    valid = count_map > 0
    corr_map[valid] /= (count_map[valid] + 1e-12)
    return corr_map


def prnu_localize_best_camera(img_bgr, fp_paths, win_size=64, stride=16):
    """
    Compute residual once, then pick the camera fingerprint that gives highest mean NCC.
    Returns: best_fp_path, corr_map
    """
    noise = NoiseExtractFromImage(img_bgr, sigma=3.0, color=False, noZM=False).astype(np.float32)

    best_fp = None
    best_corr = None
    best_score = -1e9

    for fp_path in fp_paths:
        fp = np.load(fp_path).astype(np.float32)
        corr = sliding_ncc(noise, fp, win_size=win_size, stride=stride)
        score = float(np.mean(corr))
        if score > best_score:
            best_score = score
            best_fp = fp_path
            best_corr = corr

    return best_fp, best_corr, best_score


def prnu_predict_mask(corr_map, thr_factor=0.5):
    """
    Lower correlation => suspicious.
    thresh = mean - thr_factor * std
    """
    mu, s = float(np.mean(corr_map)), float(np.std(corr_map))
    thresh = mu - float(thr_factor) * s
    pred = (corr_map < thresh).astype(np.uint8) * 255
    return pred


# ============================================================
# PART B) PAPER METHOD (Feature-based) — second method
# ============================================================

def paper_residual_third_order(x_gray_float):
    """
    r_ij = x_{i,j-1} - 3 x_{i,j} + 3 x_{i,j+1} - x_{i,j+2}
    """
    x = x_gray_float
    r = np.zeros_like(x, dtype=np.float32)
    if x.shape[1] >= 4:
        r[:, 1:-2] = x[:, 0:-3] - 3*x[:, 1:-2] + 3*x[:, 2:-1] - x[:, 3:]
    return r


def quantize_trunc(r, q=1, T=2):
    rq = np.round(r / float(q))
    rq = np.clip(rq, -T, T)
    return rq.astype(np.int8)


def cooc_4_horizontal(rq, T=2):
    """
    4th-order horizontal co-occurrence.
    For T=2: values in {-2,-1,0,1,2} => 5 states => 5^4 = 625 bins
    """
    states = 2*T + 1  # 5

    if rq.shape[1] < 4:
        hist = np.zeros((states**4,), dtype=np.float32)
        hist[0] = 1.0
        return hist

    a = (rq[:, 0:-3] + T).astype(np.int32)
    b = (rq[:, 1:-2] + T).astype(np.int32)
    c = (rq[:, 2:-1] + T).astype(np.int32)
    d = (rq[:, 3:  ] + T).astype(np.int32)

    idx = ((a * states + b) * states + c) * states + d  # [0..624]
    hist = np.bincount(idx.ravel(), minlength=states**4).astype(np.float32)

    # normalize to probability
    hist /= (hist.sum() + 1e-12)

    # sqrt nonlinearity
    hist = np.sqrt(hist)

    # L2 normalize
    hist /= (np.linalg.norm(hist) + 1e-12)
    return hist


def paper_feature_block(block_rgb_u8, q=1, T=2):
    gray = cv.cvtColor(block_rgb_u8, cv.COLOR_RGB2GRAY).astype(np.float32)
    r = paper_residual_third_order(gray)
    rq = quantize_trunc(r, q=q, T=T)
    h = cooc_4_horizontal(rq, T=T)
    return h  # (625,)


def fit_gaussian(features):
    X = np.asarray(features, dtype=np.float32)
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / float(X.shape[0] + 1e-12)

    # regularize
    cov += 1e-3 * np.eye(cov.shape[0], dtype=np.float32)
    cov_inv = np.linalg.inv(cov).astype(np.float32)
    return mu.astype(np.float32), cov_inv


def mahalanobis_L(h, mu, cov_inv):
    d = (h - mu).astype(np.float32)
    return float(d.T @ cov_inv @ d)


def train_paper_models_per_camera(
    max_images_per_cam=30,
    blocks_per_image=20,
    block_size=128,
    stride=64,
    q=1,
    T=2,
):
    """
    For each camera folder:
      - sample blocks from pristine images
      - compute paper features
      - fit Gaussian (mu, cov_inv)
      - save npz to paper_models/<cam_name>_paper_model.npz
    """
    saved = []
    for cam_dir in PRISTINE_DIRS:
        cam_name = os.path.basename(cam_dir.rstrip("/\\"))
        print(f"\n=== Training PAPER model for {cam_name} ===")

        img_list = getImagesFrom(cam_dir, extension=".tif")
        if not img_list:
            print(f"[WARN] No .tif images found in {cam_dir}")
            continue

        if max_images_per_cam > 0:
            img_list = img_list[:max_images_per_cam]

        feats = []
        for p in img_list:
            bgr = safe_imread_any(p)
            rgb = bgr_to_rgb(bgr)
            H, W = rgb.shape[:2]

            bs = int(block_size)
            st = int(stride)
            if H < bs or W < bs:
                continue

            coords = []
            for y in range(0, H - bs + 1, st):
                for x in range(0, W - bs + 1, st):
                    coords.append((x, y))

            if not coords:
                continue

            # random subset of blocks for speed
            np.random.shuffle(coords)
            coords = coords[:int(blocks_per_image)]

            for (x, y) in coords:
                block = rgb[y:y+bs, x:x+bs]
                h = paper_feature_block(block, q=q, T=T)
                feats.append(h)

        if len(feats) < 50:
            print(f"[WARN] Not enough features for {cam_name} (got {len(feats)}). Try more images/blocks.")
            continue

        mu, cov_inv = fit_gaussian(np.stack(feats, axis=0))
        out_path = os.path.join(PAPER_MODELS_DIR, f"{cam_name}_paper_model.npz")
        np.savez(out_path, mu=mu, cov_inv=cov_inv, q=np.int32(q), T=np.int32(T),
                 block_size=np.int32(block_size), stride=np.int32(stride))
        print(f"  Saved {out_path} with N={len(feats)} blocks")
        saved.append(out_path)

    if not saved:
        raise RuntimeError("No paper models saved. Increase max_images_per_cam/blocks_per_image.")
    return saved


def load_paper_models():
    models = {}
    paths = sorted(glob.glob(os.path.join(PAPER_MODELS_DIR, "flat-camera-*_paper_model.npz")))
    for p in paths:
        cam_name = os.path.basename(p).replace("_paper_model.npz", "")
        data = np.load(p)
        mu = data["mu"].astype(np.float32)
        cov_inv = data["cov_inv"].astype(np.float32)
        models[cam_name] = (mu, cov_inv)
    return models


def paper_localization_map(img_rgb_u8, mu, cov_inv, block_size=128, stride=64, q=1, T=2):
    H, W = img_rgb_u8.shape[:2]
    bs = int(block_size)
    st = int(stride)

    score = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)

    if H < bs or W < bs:
        # fallback: single block on resized
        small = cv.resize(img_rgb_u8, (max(bs, W), max(bs, H)), interpolation=cv.INTER_AREA)
        h = paper_feature_block(small[:bs, :bs], q=q, T=T)
        L = mahalanobis_L(h, mu, cov_inv)
        score[:, :] = L
        count[:, :] = 1.0
        return score

    for y in range(0, H - bs + 1, st):
        for x in range(0, W - bs + 1, st):
            block = img_rgb_u8[y:y+bs, x:x+bs]
            h = paper_feature_block(block, q=q, T=T)
            L = mahalanobis_L(h, mu, cov_inv)

            score[y:y+bs, x:x+bs] += L
            count[y:y+bs, x:x+bs] += 1.0

    valid = count > 0
    score[valid] /= (count[valid] + 1e-12)
    return score


def paper_pick_best_camera(img_rgb_u8, models, block_size=128, stride=64, q=1, T=2):
    best_cam = None
    best_map = None
    best_mean = 1e18

    for cam_name, (mu, cov_inv) in models.items():
        m = paper_localization_map(img_rgb_u8, mu, cov_inv, block_size=block_size, stride=stride, q=q, T=T)
        meanL = float(np.mean(m))
        if meanL < best_mean:
            best_mean = meanL
            best_cam = cam_name
            best_map = m

    return best_cam, best_map, best_mean


def paper_predict_mask(score_map, thr_factor=0.5):
    """
    Higher score (L) => more anomalous/suspicious.
    thresh = mean + thr_factor * std
    """
    mu, s = float(np.mean(score_map)), float(np.std(score_map))
    thresh = mu + float(thr_factor) * s
    pred = (score_map > thresh).astype(np.uint8) * 255
    return pred


# ============================================================
# EVALUATION: save panels like results folder + optional F1
# ============================================================

def evaluate_dataset(
    method="PRNU",
    max_images=20,
    prnu_win=64,
    prnu_stride=16,
    paper_block=128,
    paper_stride=64,
    thr_factor=0.5,
):
    forged_paths = list_forged_images()
    if max_images is not None:
        forged_paths = forged_paths[:int(max_images)]

    fp_paths = get_prnu_fingerprint_paths()
    if method in ("PRNU", "BOTH") and not fp_paths:
        raise RuntimeError("No PRNU fingerprints found. Run estimation first (RUN_PRNU_ESTIMATE=True).")

    paper_models = load_paper_models()
    if method in ("PAPER", "BOTH") and not paper_models:
        raise RuntimeError("No PAPER models found. Run training first (RUN_PAPER_TRAIN=True).")

    f1s_prnu = []
    f1s_paper = []

    for img_path in forged_paths:
        fname = os.path.basename(img_path)
        base, _ = os.path.splitext(fname)
        print(f"\nProcessing {fname} ...")

        bgr = safe_imread_any(img_path)
        rgb = bgr_to_rgb(bgr)

        gt = load_gt_mask_if_exists_from_filename(base)

        if method in ("PRNU", "BOTH"):
            best_fp, corr_map, score = prnu_localize_best_camera(bgr, fp_paths, win_size=prnu_win, stride=prnu_stride)
            corr01 = normalize01(corr_map)
            pred = prnu_predict_mask(corr_map, thr_factor=thr_factor)

            # resize pred to gt if needed
            if gt is not None and pred.shape != gt.shape:
                pred = cv.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv.INTER_NEAREST)

            if gt is not None:
                f1 = compute_f1(gt, pred)
                f1s_prnu.append(f1)
                print(f"  PRNU best={os.path.basename(best_fp)} meanNCC={score:.4f} F1={f1:.3f}")
            else:
                print(f"  PRNU best={os.path.basename(best_fp)} meanNCC={score:.4f} (GT N/A)")

            panel = make_result_panel(rgb, gt, corr01, pred, title=f"PRNU ({os.path.basename(best_fp)})")
            out_path = os.path.join(RESULTS_DIR, f"{base}_PRNU_result.png")
            cv.imwrite(out_path, cv.cvtColor(panel, cv.COLOR_RGB2BGR))
            print(f"  Saved {out_path}")

        if method in ("PAPER", "BOTH"):
            best_cam, score_map, meanL = paper_pick_best_camera(
                rgb, paper_models, block_size=paper_block, stride=paper_stride
            )
            score01 = normalize01(score_map)
            pred = paper_predict_mask(score_map, thr_factor=thr_factor)

            if gt is not None and pred.shape != gt.shape:
                pred = cv.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv.INTER_NEAREST)

            if gt is not None:
                f1 = compute_f1(gt, pred)
                f1s_paper.append(f1)
                print(f"  PAPER best={best_cam} meanL={meanL:.3f} F1={f1:.3f}")
            else:
                print(f"  PAPER best={best_cam} meanL={meanL:.3f} (GT N/A)")

            panel = make_result_panel(rgb, gt, score01, pred, title=f"PAPER ({best_cam})")
            out_path = os.path.join(RESULTS_DIR, f"{base}_PAPER_result.png")
            cv.imwrite(out_path, cv.cvtColor(panel, cv.COLOR_RGB2BGR))
            print(f"  Saved {out_path}")

    if f1s_prnu:
        print(f"\nAverage PRNU F1 over {len(f1s_prnu)} images: {np.mean(f1s_prnu):.3f}")
    if f1s_paper:
        print(f"\nAverage PAPER F1 over {len(f1s_paper)} images: {np.mean(f1s_paper):.3f}")


# ============================================================
# GRADIO DEMO — upload ANY image; auto-load GT if basename matches
# ============================================================

def build_gradio_app():
    import gradio as gr

    fp_paths = get_prnu_fingerprint_paths()
    paper_models = load_paper_models()

    def run_demo(
        file_path,
        method,
        max_side,
        prnu_win,
        prnu_stride,
        paper_block,
        paper_stride,
        thr_factor,
    ):
        if file_path is None:
            return None, None, None, "No file provided."

        # Read as BGR (for PRNU residual)
        bgr_full = safe_imread_any(file_path)
        rgb_full = bgr_to_rgb(bgr_full)

        # Derive basename for GT lookup
        fname = os.path.basename(file_path)
        base, _ = os.path.splitext(fname)
        gt_full = load_gt_mask_if_exists_from_filename(base)

        # Fast mode: downscale for processing only
        rgb_small, scale = resize_max_side(rgb_full, max_side=int(max_side))
        bgr_small = rgb_to_bgr(rgb_small)

        status_lines = []
        panels = []

        # PRNU
        if method in ("PRNU", "BOTH"):
            if not fp_paths:
                status_lines.append("PRNU: fingerprints missing. Run RUN_PRNU_ESTIMATE first.")
            else:
                best_fp, corr_map_small, score = prnu_localize_best_camera(
                    bgr_small, fp_paths, win_size=int(prnu_win), stride=int(prnu_stride)
                )
                pred_small = prnu_predict_mask(corr_map_small, thr_factor=float(thr_factor))

                # Upsample maps to full image size for display
                corr01_small = normalize01(corr_map_small)
                corr01_full = cv.resize(corr01_small, (rgb_full.shape[1], rgb_full.shape[0]), interpolation=cv.INTER_NEAREST)
                pred_full = cv.resize(pred_small, (rgb_full.shape[1], rgb_full.shape[0]), interpolation=cv.INTER_NEAREST)

                # Panel like results folder
                panel = make_result_panel(
                    rgb_full,
                    gt_full,
                    corr01_full,
                    pred_full,
                    title=f"PRNU best={os.path.basename(best_fp)} meanNCC={score:.4f}"
                )
                panels.append(panel)

                if gt_full is not None:
                    f1 = compute_f1(gt_full, pred_full)
                    status_lines.append(f"PRNU: best={os.path.basename(best_fp)} meanNCC={score:.4f} F1={f1:.3f}")
                else:
                    status_lines.append(f"PRNU: best={os.path.basename(best_fp)} meanNCC={score:.4f} (GT N/A)")

        # PAPER
        if method in ("PAPER", "BOTH"):
            if not paper_models:
                status_lines.append("PAPER: models missing. Run RUN_PAPER_TRAIN first.")
            else:
                best_cam, score_map_small, meanL = paper_pick_best_camera(
                    rgb_small, paper_models, block_size=int(paper_block), stride=int(paper_stride)
                )
                pred_small = paper_predict_mask(score_map_small, thr_factor=float(thr_factor))

                score01_small = normalize01(score_map_small)
                score01_full = cv.resize(score01_small, (rgb_full.shape[1], rgb_full.shape[0]), interpolation=cv.INTER_NEAREST)
                pred_full = cv.resize(pred_small, (rgb_full.shape[1], rgb_full.shape[0]), interpolation=cv.INTER_NEAREST)

                panel = make_result_panel(
                    rgb_full,
                    gt_full,
                    score01_full,
                    pred_full,
                    title=f"PAPER best={best_cam} meanL={meanL:.3f}"
                )
                panels.append(panel)

                if gt_full is not None:
                    f1 = compute_f1(gt_full, pred_full)
                    status_lines.append(f"PAPER: best={best_cam} meanL={meanL:.3f} F1={f1:.3f}")
                else:
                    status_lines.append(f"PAPER: best={best_cam} meanL={meanL:.3f} (GT N/A)")

        status = "\n".join(status_lines) if status_lines else "No method executed."
        # Return: input preview, panel1, panel2, status
        in_preview = rgb_full
        out1 = panels[0] if len(panels) >= 1 else None
        out2 = panels[1] if len(panels) >= 2 else None
        return in_preview, out1, out2, status

    with gr.Blocks() as demo:
        gr.Markdown(
            "# PRNU + Paper Feature-Based Tampering Localization\n"
            "Upload **any image**. If its filename matches `dev_XXXX` from the dataset, the GT mask will be shown.\n"
            "You can run **PRNU (Lab4 residual)**, **Paper method**, or **Both**.\n"
        )

        with gr.Row():
            with gr.Column(scale=1):
                file_in = gr.File(label="Upload image file (jpg/tif/png)")
                method = gr.Radio(["PRNU", "PAPER", "BOTH"], value="PRNU", label="Method")

                gr.Markdown("### Speed / Quality")
                max_side = gr.Slider(256, 1600, value=512, step=64, label="Max side for processing (lower = faster)")

                gr.Markdown("### PRNU parameters")
                prnu_win = gr.Slider(32, 128, value=64, step=8, label="PRNU window size")
                prnu_stride = gr.Slider(8, 64, value=16, step=4, label="PRNU stride")

                gr.Markdown("### Paper parameters")
                paper_block = gr.Slider(64, 256, value=128, step=16, label="Paper block size")
                paper_stride = gr.Slider(16, 128, value=64, step=16, label="Paper stride")

                gr.Markdown("### Thresholding")
                thr_factor = gr.Slider(0.1, 2.0, value=0.5, step=0.1, label="Threshold factor (std multiplier)")

                btn = gr.Button("Run localization")

            with gr.Column(scale=2):
                in_preview = gr.Image(label="Input preview", type="numpy")
                out_panel_1 = gr.Image(label="Output panel 1 (results-style)", type="numpy")
                out_panel_2 = gr.Image(label="Output panel 2 (if BOTH)", type="numpy")
                status = gr.Textbox(label="Status / Best-camera / F1", lines=6)

        btn.click(
            run_demo,
            inputs=[file_in, method, max_side, prnu_win, prnu_stride, paper_block, paper_stride, thr_factor],
            outputs=[in_preview, out_panel_1, out_panel_2, status],
        )

    return demo


# ============================================================
# MAIN SWITCHES
# ============================================================

if __name__ == "__main__":
    # ----------------------------
    # Choose what to run
    # ----------------------------
    RUN_PRNU_ESTIMATE = True # builds per-camera PRNU fingerprints
    RUN_PAPER_TRAIN   = False  # builds per-camera paper Gaussian models
    RUN_EVAL          = False  # saves panels in results/
    RUN_GRADIO        = False   # launches demo

    # ----------------------------
    # Training parameters
    # ----------------------------
    PRNU_MAX_IMAGES_PER_CAM = 50
    PRNU_SIGMA = 3.0

    PAPER_MAX_IMAGES_PER_CAM = 30
    PAPER_BLOCKS_PER_IMAGE   = 20
    PAPER_BLOCK_SIZE         = 128
    PAPER_STRIDE             = 64
    PAPER_Q = 1
    PAPER_T = 2

    # ----------------------------
    # Evaluation parameters
    # ----------------------------
    EVAL_METHOD = "BOTH"   # "PRNU" or "PAPER" or "BOTH"
    EVAL_MAX_IMAGES = 20
    PRNU_WIN = 64
    PRNU_STRIDE = 16
    THR_FACTOR = 0.5

    if RUN_PRNU_ESTIMATE:
        estimate_and_save_camera_fingerprints(
            max_images_per_cam=PRNU_MAX_IMAGES_PER_CAM,
            sigma=PRNU_SIGMA
        )

    if RUN_PAPER_TRAIN:
        train_paper_models_per_camera(
            max_images_per_cam=PAPER_MAX_IMAGES_PER_CAM,
            blocks_per_image=PAPER_BLOCKS_PER_IMAGE,
            block_size=PAPER_BLOCK_SIZE,
            stride=PAPER_STRIDE,
            q=PAPER_Q,
            T=PAPER_T,
        )

    if RUN_EVAL:
        evaluate_dataset(
            method=EVAL_METHOD,
            max_images=EVAL_MAX_IMAGES,
            prnu_win=PRNU_WIN,
            prnu_stride=PRNU_STRIDE,
            paper_block=PAPER_BLOCK_SIZE,
            paper_stride=PAPER_STRIDE,
            thr_factor=THR_FACTOR,
        )

    if RUN_GRADIO:
        demo = build_gradio_app()

        # Avoid version-specific queue args. Keep simple and stable.
        try:
            demo.queue()  # works on most gradio versions
        except Exception:
            pass

        demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
