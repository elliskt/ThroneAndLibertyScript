import time
import cv2
import numpy as np
import mss
import win32gui
import press_button

class FKeyTemplateDetector:
    def __init__(
        self,
        template_path: str,
        game_title: str = "TL",
        score_thresh: float = 0.60,
        roi_center_ratio: float = 0.50,         # 先掃螢幕中央 40% 區域
        scales=np.linspace(0.6, 1.6, 40),       # 多尺度搜尋範圍
        show_debug: bool = False,
    ):
        self.game_title = game_title
        self.score_thresh = score_thresh
        self.roi_center_ratio = roi_center_ratio
        self.scales = np.array(list(scales), dtype=np.float32)
        self.show_debug = show_debug

        # 狀態
        self.running = False
        self.last_confidence = 0.0

        # 載入模板並預處理
        tmpl_bgr = cv2.imread(template_path)
        if tmpl_bgr is None:
            raise FileNotFoundError(f"Template not found: {template_path}")
        self.tmpl_gray = self._prep_gray(tmpl_bgr)
        self.t_h, self.t_w = self.tmpl_gray.shape[:2]
        self.press_cooldown = 1.5  # 兩次按鍵間至少間隔(秒)
        self.detect_pause_after_press = 0.12  # 按鍵後暫停偵測的時間(秒)
        self.next_press_ready_at = 0.0  # 下次允許按鍵的時間戳
        self.next_detect_ready_at = 0.0  # 下次允許偵測的時間戳

    # -------------------- 視窗偵測 --------------------
    def get_game_monitor(self):
        """取得遊戲視窗位置（找不到就回傳 None）"""
        def callback(hwnd, windows):
            try:
                if win32gui.IsWindowVisible(hwnd):
                    title = win32gui.GetWindowText(hwnd)
                    print(title)
                    if self.game_title in title:
                        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
                        windows.append((left, top, right, bottom))
            except Exception as e:
                print(f'[get_game_monitor] error as {e}')
                pass
            return True

        windows = []
        win32gui.EnumWindows(callback, windows)
        if windows:
            left, top, right, bottom = windows[0]
            print({"top": top, "left": left, "width": right - left, "height": bottom - top})
            return {"top": top, "left": left, "width": right - left, "height": bottom - top}
        return None

    # -------------------- 影像預處理 --------------------
    @staticmethod
    def _prep_gray(img_bgr):
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        return g

    # -------------------- 多尺度模板匹配 --------------------
    def _search(self, gray_img, offset=(0, 0), best=None):
        """在 gray_img 中以多尺度搜尋模板，回傳最佳結果"""
        if best is None:
            best = {"val": -1}
        best_local = dict(best)
        H, W = gray_img.shape[:2]

        for s in self.scales:
            tw, th = int(self.t_w * s), int(self.t_h * s)
            if tw < 6 or th < 6 or tw >= W or th >= H:
                continue
            tmpl_s = cv2.resize(
                self.tmpl_gray, (tw, th),
                interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
            )
            res = cv2.matchTemplate(gray_img, tmpl_s, cv2.TM_CCOEFF_NORMED)
            _, maxVal, _, maxLoc = cv2.minMaxLoc(res)
            if maxVal > best_local["val"]:
                best_local = {
                    "val": float(maxVal),
                    "loc": (maxLoc[0] + offset[0], maxLoc[1] + offset[1]),
                    "size": (tw, th),
                    "scale": float(s),
                }
                # 若你想「極高分就提前停止」，可在此加 if maxVal>0.96: break
        return best_local

    def _central_roi(self, gray_img):
        """擷取中央 ROI 以提速"""
        H, W = gray_img.shape[:2]
        r = self.roi_center_ratio
        cx, cy = W // 2, H // 2
        rw, rh = int(W * r / 2), int(H * r / 2)
        x1, y1 = max(0, cx - rw), max(0, cy - rh)
        x2, y2 = min(W, cx + rw), min(H, cy + rh)
        return gray_img[y1:y2, x1:x2].copy(), (x1, y1)

    # -------------------- 對單張畫面做檢測 --------------------
    def detect_frame(self, bgr_frame):
        """
        對一個 BGR 畫面做匹配檢測
        return: dict(found, score, bbox(x,y,w,h), scale)
        """

        start_prcess_time = time.time()
        gray = self._prep_gray(bgr_frame)

        # 1) 先掃中央 ROI
        roi, (ox, oy) = self._central_roi(gray)
        best = self._search(roi, offset=(ox, oy))

        # 2) 分數太低再掃整張
        # if best["val"] < max(self.score_thresh, 0.75):
        #     best = self._search(gray, (0, 0), best)

        self.last_confidence = best["val"]
        found = best["val"] >= self.score_thresh

        result = {
            "found": found,
            "score": best["val"],
            "scale": best.get("scale", 0.0),
            "bbox": None
        }
        if found and "loc" in best and "size" in best:
            x, y = best["loc"]
            w, h = best["size"]
            result["bbox"] = (int(x), int(y), int(w), int(h))
        print(f'[Result] {result['score']} [Time] time consumed {time.time()-start_prcess_time}s')
        return result

    # -------------------- 即時檢測主迴圈 --------------------
    def run(self):
        """
        開始用 MSS 擷取並即時檢測。
        - 按 'q' 離開（僅在 show_debug=True 才會開窗）
        - 你也可以自行把 self.running 設成 False 來停止
   ff     """
        game_window_position = self.get_game_monitor()
        if not game_window_position:
            print("找不到遊戲視窗，使用全螢幕 (1920x1080)")
            game_window_position = {"top": 0, "left": 0, "width": 1920, "height": 1080}

        self.running = True
        self.last_confidence = 0.0

        with mss.mss() as sct:
            while self.running:
                try:
                    time.sleep(0.25)  # 降 CPU
                    now = time.time()

                    # 1) 按鍵後的短暫「偵測暫停」


                    raw = sct.grab(game_window_position)
                    frame = np.array(raw)[:, :, :3]

                    result = self.detect_frame(frame)

                    if self.show_debug:
                        # ...（原本 debug 繪圖邏輯不變）
                        last_frame = frame.copy()  # 更新最後一幀
                        cv2.imwrite("debug_last_frame.png", last_frame)


                    # 2) 動作：先看是否找到，再決定按 F 或右鍵
                    if result["found"] and result["score"] > 0.8:
                        if now >= self.next_press_ready_at:
                            press_button.press_f(0.1)
                            # 設定冷卻與偵測暫停
                            self.next_press_ready_at = now + self.press_cooldown
                            self.next_detect_ready_at = now + self.detect_pause_after_press
                    else:
                        if now >= self.next_press_ready_at:
                            press_button.press_arrow_right(0.2)
                            # 設定冷卻與偵測暫停
                            self.next_press_ready_at = now + self.press_cooldown
                            self.next_detect_ready_at = now + self.detect_pause_after_press

                except KeyboardInterrupt:
                    self.running = False
                except Exception as e:
                    print("Loop error:", e)
                    cv2.waitKey(1)

        if self.show_debug:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = FKeyTemplateDetector(
        template_path="template/f_key_template.png",   # 你的 F 鍵小圖
        game_title="TL",
        score_thresh=0.8,
        show_debug=True,                  # 想看視窗就 True
    )

    time.sleep(5)
    detector.run()
