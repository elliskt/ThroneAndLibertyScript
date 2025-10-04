import cv2
import numpy as np

screenshot_path = "ori.png"                  # 全螢幕
template_path   = "f_key_template.png"           # 你的 F 鍵圖（我實測用的是你上傳的小圖）

# ---- 預處理：灰階 + 高斯 ----
def to_gray_blur(x):
    g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (3,3), 0)

img  = cv2.imread(screenshot_path)
tmpl = cv2.imread(template_path)
assert img is not None and tmpl is not None

img_g  = to_gray_blur(img)
tmpl_g = to_gray_blur(tmpl)
th, tw = tmpl_g.shape[:2]
H, W   = img_g.shape[:2]

# ---- 先掃中央 ROI 提速 ----
roi_scale = 0.4               # 中央 40% 區域
cx, cy   = W // 2, H // 2
rw, rh   = int(W*roi_scale/2), int(H*roi_scale/2)
x1, y1   = max(0, cx - rw), max(0, cy - rh)
x2, y2   = min(W, cx + rw), min(H, cy + rh)
roi      = img_g[y1:y2, x1:x2].copy()

scales = np.linspace(0.6, 1.6, 40)  # 覆蓋尺寸差異；可視情況縮小範圍提速
best   = {"val": -1}

def search(search_img, offset=(0,0), best_so_far=None):
    if best_so_far is None: best_so_far = {"val": -1}
    best_local = best_so_far.copy()
    for s in scales:
        tw_s, th_s = int(tw*s), int(th*s)
        if tw_s < 6 or th_s < 6:                        # 太小沒意義
            continue
        if tw_s >= search_img.shape[1] or th_s >= search_img.shape[0]:
            continue
        tmpl_s = cv2.resize(
            tmpl_g, (tw_s, th_s),
            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        )
        res = cv2.matchTemplate(search_img, tmpl_s, cv2.TM_CCOEFF_NORMED)
        _, maxVal, _, maxLoc = cv2.minMaxLoc(res)
        if maxVal > best_local["val"]:
            best_local = {
                "val": float(maxVal),
                "loc": (maxLoc[0] + offset[0], maxLoc[1] + offset[1]),
                "size": (tw_s, th_s),
                "scale": s,
            }
            # 若非常高分，可視情況提早停（例如 > 0.95）
    return best_local

# 1) 中央 ROI
best = search(roi, (x1, y1))
# 2) 低於門檻再掃全圖
if best["val"] < 0.75:
    best = search(img_g, (0, 0), best)

# ---- 繪製結果 ----
out = img.copy()
THRESH = 0.60  # 命中門檻
if best["val"] >= THRESH:
    bx, by   = best["loc"]
    bw, bh   = best["size"]
    cv2.rectangle(out, (bx, by), (bx+bw, by+bh), (0,255,0), 3)
    cv2.putText(out, f"F match {best['val']:.3f}",
                (bx, max(0, by-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    print("MATCH:", best)
else:
    cv2.putText(out, f"No strong match; best={best['val']:.3f}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
    print("NO MATCH. best:", best)

cv2.imwrite("match_result.png", out)
