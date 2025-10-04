# test_capture_screen.py
# -*- coding: utf-8 -*-
import time
import cv2
import numpy as np
import mss
import win32gui

# =========================
# 可直接改這裡的參數
# =========================
TEMPLATE_PATH     = "template/f_key_template.png"  # 你的模板圖
GAME_TITLE_KEY    = "TL"       # 視窗標題包含此字串；找不到則抓全螢幕
SCORE_THRESH      = 0.80       # 顯示綠框的分數門檻
ROI_CENTER_RATIO  = 0.50       # 先掃中央 ROI 比例(0~1)
SCALE_START       = 0.60       # 多尺度最小倍率
SCALE_END         = 1.60       # 多尺度最大倍率
SCALE_STEPS       = 40         # 多尺度步數
FULLSCAN_IF_LOW   = True       # ROI 分數低時是否再掃整張
CAPTURE_FALLBACK  = (1920, 1080)

WIN_MAIN  = "Match Viewer"
WIN_HEAT  = "Response Heatmap (best scale)"


def get_game_monitor(game_title: str):
    """取得指定視窗的位置；找不到回傳 None。"""
    def callback(hwnd, windows):
        try:
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if game_title in title:
                    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
                    windows.append((left, top, right, bottom))
        except Exception:
            pass
        return True

    wins = []
    win32gui.EnumWindows(callback, wins)
    if wins:
        l, t, r, b = wins[0]
        return {"left": l, "top": t, "width": r - l, "height": b - t}
    return None


def prep_gray(img_bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    return g


def central_roi(gray_img: np.ndarray, roi_center_ratio: float):
    """擷取中央 ROI 以提速，回傳 roi 與偏移 (ox, oy)。"""
    H, W = gray_img.shape[:2]
    r = max(0.0, min(1.0, roi_center_ratio))
    cx, cy = W // 2, H // 2
    rw, rh = int(W * r / 2), int(H * r / 2)
    x1, y1 = max(0, cx - rw), max(0, cy - rh)
    x2, y2 = min(W, cx + rw), min(H, cy + rh)
    return gray_img[y1:y2, x1:x2].copy(), (x1, y1)


def multiscale_search(
    gray_img: np.ndarray,
    tmpl_gray: np.ndarray,
    scales: np.ndarray,
    offset_xy=(0, 0),
    method=cv2.TM_CCOEFF_NORMED,
):
    """
    多尺度模板匹配，回傳 (best, best_map)
    best: {val, loc(x,y), size(w,h), scale}
    best_map: 該最佳尺度的 response map (float32)
    """
    H, W = gray_img.shape[:2]
    tH, tW = tmpl_gray.shape[:2]
    best = {"val": -1.0}
    best_map = None

    for s in scales:
        tw, th = int(tW * s), int(tH * s)
        if tw < 6 or th < 6 or tw >= W or th >= H:
            continue

        tmpl_s = cv2.resize(
            tmpl_gray, (tw, th),
            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        )
        res = cv2.matchTemplate(gray_img, tmpl_s, method)
        _, maxVal, _, maxLoc = cv2.minMaxLoc(res)

        if maxVal > best["val"]:
            best = {
                "val": float(maxVal),
                "loc": (maxLoc[0] + offset_xy[0], maxLoc[1] + offset_xy[1]),
                "size": (tw, th),
                "scale": float(s),
            }
            best_map = res
    return best, best_map


def draw_overlay(frame_bgr: np.ndarray, match: dict, thresh: float, fps: float):
    """畫出分數、矩形、FPS 等資訊。"""
    out = frame_bgr.copy()
    H, W = out.shape[:2]

    # 頂部資訊條（半透明）
    bar_h = 36
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (W, bar_h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.4, out, 0.6, 0)

    info = "score={:.3f}  scale={:.2f}  thresh={:.2f}  FPS={:.1f}".format(
        match.get("val", -1.0), match.get("scale", 0.0), thresh, fps
    )
    cv2.putText(out, info, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    if match.get("val", -1.0) >= 0 and "loc" in match and "size" in match:
        x, y = match["loc"]
        w, h = match["size"]
        color = (0, 255, 0) if match["val"] >= thresh else (0, 200, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(out, "{:.3f}".format(match["val"]), (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out


def heatmap_from_response(res: np.ndarray):
    """把 response map 視覺化成彩色熱力圖。"""
    norm = cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    # 放大兩倍便於觀察
    heat = cv2.resize(heat, (heat.shape[1] * 2, heat.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    return heat


def main():
    tmpl_bgr = cv2.imread(TEMPLATE_PATH)
    if tmpl_bgr is None:
        raise FileNotFoundError("Template not found: {}".format(TEMPLATE_PATH))
    tmpl_gray = prep_gray(tmpl_bgr)

    scales = np.linspace(SCALE_START, SCALE_END, SCALE_STEPS).astype(np.float32)

    mon = get_game_monitor(GAME_TITLE_KEY)
    if not mon:
        print("[Info] 找不到視窗 '{}', 使用全螢幕 {}x{}".format(GAME_TITLE_KEY, *CAPTURE_FALLBACK))
        mon = {"left": 0, "top": 0, "width": CAPTURE_FALLBACK[0], "height": CAPTURE_FALLBACK[1]}

    sct = mss.mss()
    cv2.namedWindow(WIN_MAIN, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN_HEAT, cv2.WINDOW_NORMAL)

    prev_t = time.time()
    fps = 0.0

    try:
        while True:
            raw = sct.grab(mon)
            frame = np.array(raw)[:, :, :3]  # BGRA->BGR
            gray  = prep_gray(frame)

            # 1) 中央 ROI
            roi, (ox, oy) = central_roi(gray, ROI_CENTER_RATIO)
            best, best_map = multiscale_search(roi, tmpl_gray, scales, offset_xy=(ox, oy))

            # 2) 分數低時可選擇掃整張
            if FULLSCAN_IF_LOW and best["val"] < max(SCORE_THRESH, 0.75):
                best2, best_map2 = multiscale_search(gray, tmpl_gray, scales, offset_xy=(0, 0))
                if best2["val"] > best["val"]:
                    best, best_map = best2, best_map2

            # FPS 平滑
            now = time.time()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            disp = draw_overlay(frame, best, SCORE_THRESH, fps)
            cv2.imshow(WIN_MAIN, disp)

            if best_map is not None and best_map.size > 0:
                heat = heatmap_from_response(best_map)
                cv2.imshow(WIN_HEAT, heat)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):  # Esc 或 q
                break

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
