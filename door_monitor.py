#!/usr/bin/env python3
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


class DoorMonitor:
    def __init__(
        self,
        camera_index=0,
        method="frame_diff",
        threshold=0.12,
        rearm_threshold=None,
        min_trigger_frames=3,
        cooldown_sec=5.0,
        switch_cmd=None,
        diff_pixel_threshold=25,
        debug=False,
        show_preview=False,
        roi=None,
    ):
        self.camera_index = camera_index
        self.method = method
        self.threshold = threshold
        self.rearm_threshold = (
            rearm_threshold if rearm_threshold is not None else max(0.005, threshold * 0.5)
        )
        self.min_trigger_frames = min_trigger_frames
        self.cooldown_sec = cooldown_sec
        self.switch_cmd = switch_cmd
        self.diff_pixel_threshold = diff_pixel_threshold
        self.debug = debug
        self.show_preview = show_preview
        self.roi = roi

        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {self.camera_index}")

        self.prev_gray_roi = None
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=32,
            detectShadows=False,
        )

        self.last_trigger_time = 0.0
        self.hot_count = 0
        self.baseline_gray_roi = None
        self.frame_idx = 0
        self.trigger_armed = True
        self.gui_used = False

    @staticmethod
    def normalize_rect(pt1, pt2):
        x1, y1 = pt1
        x2, y2 = pt2
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        return x, y, w, h

    def pick_roi(self):
        # Warm up camera auto exposure/white balance to avoid dark first frame.
        frame = None
        for _ in range(30):
            ok, frame = self.cap.read()
            if not ok:
                continue
        if frame is None:
            raise RuntimeError("Failed to read frames from camera")

        print("请在画面里拖拽框选门区域，按 Enter/Space 确认（q 取消）")
        self.gui_used = True
        window_name = "Select Door ROI (Live)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        state = {
            "dragging": False,
            "start": None,
            "current": None,
            "roi": None,
        }

        def on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["dragging"] = True
                state["start"] = (x, y)
                state["current"] = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
                state["current"] = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
                state["dragging"] = False
                state["current"] = (x, y)
                x0, y0, w, h = self.normalize_rect(state["start"], state["current"])
                if w > 0 and h > 0:
                    state["roi"] = (x0, y0, w, h)

        cv2.setMouseCallback(window_name, on_mouse)

        while True:
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("Failed to read camera frame during ROI selection")

            canvas = frame.copy()
            draw_roi = None
            if (
                state["dragging"]
                and state["start"] is not None
                and state["current"] is not None
            ):
                draw_roi = self.normalize_rect(state["start"], state["current"])
            elif state["roi"] is not None:
                draw_roi = state["roi"]

            if draw_roi is not None:
                x, y, w, h = draw_roi
                overlay = canvas.copy()
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), -1)
                cv2.addWeighted(overlay, 0.15, canvas, 0.85, 0, canvas)
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.putText(
                canvas,
                "Drag ROI | Enter/Space confirm | c clear | q/ESC cancel",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            if state["roi"] is not None:
                x, y, w, h = state["roi"]
                cv2.putText(
                    canvas,
                    f"ROI=({x},{y},{w},{h})",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (13, 32):
                if state["roi"] is not None:
                    break
            elif key == ord("c"):
                state["dragging"] = False
                state["start"] = None
                state["current"] = None
                state["roi"] = None
            elif key in (ord("q"), 27):
                raise RuntimeError("ROI selection canceled")

        cv2.destroyWindow(window_name)
        for _ in range(3):
            cv2.waitKey(1)

        self.roi = tuple(map(int, state["roi"]))

    @staticmethod
    def preprocess(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def compute_change_ratio(self, gray_roi):
        if self.method == "frame_diff":
            if self.prev_gray_roi is None:
                self.prev_gray_roi = gray_roi.copy()
                return 0.0, np.zeros_like(gray_roi)

            diff = cv2.absdiff(gray_roi, self.prev_gray_roi)
            _, mask = cv2.threshold(
                diff, self.diff_pixel_threshold, 255, cv2.THRESH_BINARY
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.dilate(mask, None, iterations=1)
            self.prev_gray_roi = gray_roi.copy()
        elif self.method == "baseline_diff":
            if self.baseline_gray_roi is None:
                self.baseline_gray_roi = gray_roi.copy()
                return 0.0, np.zeros_like(gray_roi)

            diff = cv2.absdiff(gray_roi, self.baseline_gray_roi)
            _, mask = cv2.threshold(
                diff, self.diff_pixel_threshold, 255, cv2.THRESH_BINARY
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.dilate(mask, None, iterations=1)
        else:
            fg = self.bg_subtractor.apply(gray_roi)
            _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        changed = np.count_nonzero(mask)
        total = mask.shape[0] * mask.shape[1]
        ratio = changed / float(total)
        return ratio, mask

    def switch_screen(self):
        if self.switch_cmd:
            if self.debug:
                print(f"[DEBUG] switch-cmd: {self.switch_cmd}")
            result = subprocess.run(self.switch_cmd, shell=True, check=False)
            if result.returncode != 0:
                print(f"[WARN] switch-cmd exited with code {result.returncode}")
            elif self.debug:
                print("[DEBUG] switch-cmd executed")
            return

        system = platform.system().lower()
        try:
            if "darwin" in system:
                # macOS: Ctrl + Right (切到右侧桌面)
                script = (
                    'tell application "System Events" '
                    "to key code 124 using {control down}"
                )
                if self.debug:
                    print(f"[DEBUG] osascript: {script}")
                result = subprocess.run(
                    [
                        "osascript",
                        "-e",
                        script,
                    ],
                    check=False,
                )
                if result.returncode != 0:
                    print(
                        "[WARN] osascript failed. 请在 macOS 设置里允许终端/IDE 的辅助功能权限，"
                        "并确认 Mission Control 的“切换到右侧空间”快捷键仍是 Ctrl+Right。"
                    )
                elif self.debug:
                    print("[DEBUG] osascript executed")
            elif "windows" in system:
                import pyautogui

                pyautogui.hotkey("win", "ctrl", "right")
            else:
                # Linux (GNOME/KDE 常见)：Ctrl + Alt + Right
                result = subprocess.run(["xdotool", "key", "ctrl+alt+Right"], check=False)
                if result.returncode != 0:
                    print("[WARN] xdotool failed. 请先安装 xdotool。")
        except Exception as e:
            print(f"[WARN] Switch screen failed: {e}")

    def run(self):
        if self.roi is None:
            self.pick_roi()
        x, y, w, h = self.roi

        print(
            f"开始监测 ROI={self.roi}, method={self.method}, threshold={self.threshold:.3f}, "
            f"min_frames={self.min_trigger_frames}"
        )
        if self.show_preview:
            print("按 q 退出，按 t 手动触发")
        else:
            print("后台监测中（不显示预览窗口），按 Ctrl+C 退出")

        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    print("[WARN] Camera frame read failed")
                    break

                gray = self.preprocess(frame)
                gray_roi = gray[y : y + h, x : x + w]
                ratio, mask = self.compute_change_ratio(gray_roi)
                self.frame_idx += 1

                if ratio >= self.threshold:
                    self.hot_count += 1
                else:
                    self.hot_count = 0

                if ratio <= self.rearm_threshold:
                    self.trigger_armed = True

                if self.debug and self.frame_idx % 15 == 0:
                    print(
                        f"[DEBUG] ratio={ratio:.4f} hot={self.hot_count} armed={self.trigger_armed}"
                    )

                now = time.time()
                if (
                    self.trigger_armed
                    and self.hot_count >= self.min_trigger_frames
                    and (now - self.last_trigger_time) > self.cooldown_sec
                ):
                    print(f"[TRIGGER] Door likely opened (change ratio={ratio:.3f})")
                    self.switch_screen()
                    self.last_trigger_time = now
                    self.hot_count = 0
                    self.trigger_armed = False

                if self.show_preview:
                    self.gui_used = True
                    vis = frame.copy()
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(
                        vis,
                        (
                            f"change={ratio:.3f} thr={self.threshold:.3f} "
                            f"rearm={self.rearm_threshold:.3f} hot={self.hot_count}"
                        ),
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )

                    mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    mask_canvas = np.zeros_like(frame)
                    mask_canvas[y : y + h, x : x + w] = mask_color
                    merged = np.hstack([vis, mask_canvas])
                    cv2.imshow("Door Monitor (left: camera, right: ROI mask)", merged)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("t"):
                        print("[DEBUG] Manual trigger")
                        self.switch_screen()
        except KeyboardInterrupt:
            print("\n收到 Ctrl+C，已停止监测")
        finally:
            self.cap.release()
            if self.gui_used:
                cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Door open monitor via OpenCV ROI motion detection"
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument(
        "--method",
        choices=["frame_diff", "bg_sub", "baseline_diff"],
        default="frame_diff",
        help="Detection method",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.12,
        help="Changed pixel ratio threshold",
    )
    parser.add_argument(
        "--rearm-threshold",
        type=float,
        default=None,
        help="Re-arm trigger only after ratio goes below this value (default: threshold * 0.5)",
    )
    parser.add_argument(
        "--min-trigger-frames",
        type=int,
        default=3,
        help="Consecutive hot frames to trigger",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=5.0,
        help="Seconds between triggers",
    )
    parser.add_argument(
        "--switch-cmd",
        type=str,
        default=None,
        help="Custom shell command to switch screen/window when triggered",
    )
    parser.add_argument(
        "--diff-pixel-threshold",
        type=int,
        default=25,
        help="Per-pixel gray diff threshold (10~25 usually)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print debug ratio log and enable 't' key for manual trigger test",
    )
    parser.add_argument(
        "--show-preview",
        action="store_true",
        help="Show live preview window after ROI selection (default: hidden)",
    )
    parser.add_argument(
        "--roi",
        type=str,
        default=None,
        help="Fixed ROI in x,y,w,h format; if set, skip ROI selection window",
    )
    parser.add_argument(
        "--roi-file",
        type=str,
        default=".door_roi.json",
        help="Path to save/load ROI JSON for headless runs (default: .door_roi.json)",
    )
    parser.add_argument(
        "--reselect-roi",
        action="store_true",
        help="Force showing ROI selector and overwrite ROI file",
    )
    return parser.parse_args()


def parse_roi(roi_text):
    if roi_text is None:
        return None
    parts = [p.strip() for p in roi_text.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must be in x,y,w,h format")
    x, y, w, h = map(int, parts)
    if w <= 0 or h <= 0:
        raise ValueError("--roi width/height must be > 0")
    return (x, y, w, h)


def load_roi_file(roi_file):
    if not roi_file:
        return None
    path = Path(roi_file)
    if not path.exists():
        return None

    data = json.loads(path.read_text(encoding="utf-8"))
    roi = data.get("roi")
    if not isinstance(roi, list) or len(roi) != 4:
        raise ValueError(f"Invalid ROI format in {path}")
    x, y, w, h = map(int, roi)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid ROI size in {path}")
    return (x, y, w, h)


def save_roi_file(roi_file, roi):
    if not roi_file or roi is None:
        return
    path = Path(roi_file)
    payload = {"roi": [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])]}
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    roi = parse_roi(args.roi)
    if roi is None and not args.reselect_roi:
        roi = load_roi_file(args.roi_file)
        if roi is not None:
            print(f"已加载 ROI: {roi} (from {args.roi_file})")
    monitor = DoorMonitor(
        camera_index=args.camera,
        method=args.method,
        threshold=args.threshold,
        rearm_threshold=args.rearm_threshold,
        min_trigger_frames=args.min_trigger_frames,
        cooldown_sec=args.cooldown,
        switch_cmd=args.switch_cmd,
        diff_pixel_threshold=args.diff_pixel_threshold,
        debug=args.debug,
        show_preview=args.show_preview,
        roi=roi,
    )
    monitor.run()
    save_roi_file(args.roi_file, monitor.roi)


if __name__ == "__main__":
    main()
