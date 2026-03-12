# -*- coding: utf-8 -*-
"""
多线程高性能版本 - YOLO + PaddleOCR V5 (GPU加速)

改进点（不改变输入/输出参数与用法，直接替换原脚本即可）：
1) 推流改为“异步写入线程 + 仅保留最新帧”，避免 pipe.stdin.write() 阻塞导致延迟不断累积
2) OCR 中文绘制改为“结果变化时才渲染一次 overlay”，每帧仅做快速叠加（避免每帧 PIL 往返 + 字体重复加载）
3) RTSP 输入尝试将缓冲区调小，降低输入侧累计延迟（不同平台/后端可能不生效）
"""
import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR
import time
from collections import deque
from threading import Thread, Lock
import queue
from PIL import Image, ImageDraw, ImageFont
import subprocess


class HighPerformanceDetectorPaddle:
    def __init__(self, stream_source=0, yolo_model='best_1.pt', use_gpu=True, rtsp_url=None):
        print("=" * 60)
        print("🚀 高性能检测系统 (PaddleOCR V5)")
        print("=" * 60)
        self.rtsp_url = rtsp_url
        self.pipe = None

        self.use_gpu = use_gpu
        print(f"🎮 GPU模式: {'✅ 启用' if use_gpu else '❌ 禁用'}")

        # 摄像头/流
        try:
            self.source = int(stream_source)
            source_type = "USB Camera"
        except ValueError:
            self.source = stream_source
            source_type = "RTSP/Video Stream"

        print(f"📹 打开视频源: {self.source} [{source_type}]")

        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise Exception(f"无法打开:{self.source}")

        if source_type == "USB Camera":
            # 只有 USB 摄像头才需要手动设置分辨率
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            print("✅ USB摄像头参数已配置")
        else:
            # RTSP 流：尽量降低缓冲（不同平台/后端可能不生效）
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"✅ RTSP流已连接 (分辨率: {w}x{h})")

        print("✅ 视频源初始化完成")

        # 采集线程：持续读取并仅保留“最新帧”，避免 RTSP 内部缓冲导致的“延迟垒高并保持”
        # 关键思想：处理线程即使短暂卡顿（例如触发 OCR），采集线程仍持续“抽干”解码器缓冲，
        # 处理恢复后会立刻拿到最新画面，而不是从旧帧队列里慢慢追赶。
        self._frame_lock = Lock()
        self._latest_frame = None
        self._latest_frame_id = 0
        self._last_consumed_frame_id = 0
        self._grabber_thread = None
        # 采集状态：用于判断是否长时间无新帧（RTSP 抖动时不要立刻退出）
        self._last_frame_ts = 0.0
        self._grab_fail_count = 0
        self._reconnect_cooldown_ts = 0.0



        # YOLO模型
        print(f"📦 加载YOLO模型: {yolo_model}")
        self.yolo = YOLO(yolo_model)
        self.yolo.fuse()
        print("✅ YOLO模型已加载")

        # PaddleOCR - 延迟初始化
        self.ocr = None

        # 线程控制
        self.running = False
        self.yolo_queue = queue.Queue(maxsize=2)
        self.ocr_queue = queue.Queue(maxsize=2)

        # 推流：异步写入（避免主线程阻塞导致延迟累积）
        self.push_queue = queue.Queue(maxsize=1)  # 只保留最新帧
        self.push_thread = None
        self.push_lock = Lock()

        # 结果存储
        self.latest_detections = []
        self.latest_ocr = []
        self.detections_lock = Lock()
        self.ocr_lock = Lock()

        # OCR overlay 缓存：OCR结果变化时才重渲染
        self._ocr_version = 0
        self._ocr_overlay_version = -1
        self._ocr_overlay_shape = None  # (h, w)
        self._ocr_overlay_bgr = None    # float32 (h, w, 3)
        self._ocr_overlay_alpha = None  # float32 (h, w, 1)
        self._ocr_font = self._load_font()

        # 性能统计
        self.fps_deque = deque(maxlen=30)
        self.frame_count = 0
        self.yolo_fps = 0
        self.ocr_fps = 0
        self.ocr_processing = False
        self.last_ocr_time = 0

        # 显示设置
        self.show_detections = True
        self.show_ocr = True
        self.show_info = True

        # 颜色
        self.colors = {}
        self.color_palette = [
            (0, 212, 255), (74, 222, 128), (251, 191, 36), (239, 68, 68),
            (168, 85, 247), (236, 72, 153), (20, 184, 166), (249, 115, 22)
        ]

        print("\n⌨️  控制键:")
        print("   q - 退出")
        print("   s - 截图")
        print("   o - 触发OCR识别")
        print("   c - 清除OCR结果")
        print("   d - 切换检测框显示")
        print("   i - 切换信息面板")
        print("=" * 60)
        print()

    def _load_font(self):
        """
        只加载一次字体，避免 draw_ocr 每帧重复加载导致卡顿。
        优先：脚本同目录 simhei.ttf；其次：Windows 常见中文字体；最后：默认字体（可能中文方块）。
        """
        import os
        font_size = 20
        # 1) 同目录字体
        local_font = "simhei.ttf"
        try:
            if os.path.exists(local_font):
                return ImageFont.truetype(local_font, font_size, encoding="utf-8")
        except Exception:
            pass

        # 2) Windows 常见字体
        windir = os.environ.get("WINDIR", r"C:\Windows")
        candidates = [
            os.path.join(windir, "Fonts", "msyh.ttc"),   # 微软雅黑
            os.path.join(windir, "Fonts", "simhei.ttf"), # 黑体
            os.path.join(windir, "Fonts", "simsun.ttc"), # 宋体
        ]
        for p in candidates:
            try:
                if os.path.exists(p):
                    return ImageFont.truetype(p, font_size, encoding="utf-8")
            except Exception:
                continue

        print("⚠️ 未找到中文字体，已回退默认字体（中文可能显示为方块）")
        try:
            return ImageFont.load_default()
        except Exception:
            return None

    def _invalidate_ocr_overlay(self):
        """OCR结果发生变化（或清空）时，标记 overlay 需要重建（线程安全）。"""
        with self.ocr_lock:
            self._ocr_overlay_version = -1
            self._ocr_overlay_shape = None
            self._ocr_overlay_bgr = None
            self._ocr_overlay_alpha = None

    def _init_paddle_ocr(self):
        if self.ocr is None:
            print("📦 初始化 PaddleOCR (新Pipeline版)...")

            try:
                self.ocr = PaddleOCR(
                    lang='ch',
                    use_textline_orientation=True
                )
                print("✅ PaddleOCR 初始化成功")

                dummy = np.zeros((100, 100, 3), dtype=np.uint8)
                self.ocr.ocr(dummy)
                print("🔥 模型预热完成")

            except Exception as e:
                print("❌ PaddleOCR 初始化失败:", e)
                raise

    def get_color(self, class_name):
        """获取类别颜色"""
        if class_name not in self.colors:
            idx = len(self.colors) % len(self.color_palette)
            self.colors[class_name] = self.color_palette[idx]
        return self.colors[class_name]

    def _reopen_capture(self):
        """尝试重连视频源（仅在采集线程里调用）。"""
        now = time.time()
        # 避免频繁重连
        if now - self._reconnect_cooldown_ts < 2.0:
            return False
        self._reconnect_cooldown_ts = now
        try:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                return False
            # RTSP 尝试降低缓冲
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return True
        except Exception:
            return False

    def frame_grabber(self):
        """采集线程：持续读取并只保留最新帧，抽干 RTSP 缓冲，避免延迟累加。"""
        print("🧵 采集线程已启动")
        self._last_frame_ts = time.time()
        self._grab_fail_count = 0
        while self.running:
            try:
                ret, frame = self.cap.read()
            except Exception:
                ret, frame = False, None

            if not ret or frame is None:
                self._grab_fail_count += 1
                # 若长时间拿不到新帧，尝试重连（不会频繁重连）
                if (time.time() - self._last_frame_ts) > 3.0:
                    if self._reopen_capture():
                        # 重连成功后重置计数并继续
                        self._grab_fail_count = 0
                        self._last_frame_ts = time.time()
                time.sleep(0.01)
                continue

            # 成功读到帧
            self._grab_fail_count = 0
            self._last_frame_ts = time.time()
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_frame_id += 1
        print("🛑 采集线程已停止")

    def get_latest_frame(self, wait_timeout=0.5):
        """
        从采集线程拿到“未消费过的最新帧”。
        - 永远只取最新（中间帧会被自然丢弃），保证低延迟
        - wait_timeout 超时返回 (False, None)
        """
        start = time.time()
        while self.running:
            with self._frame_lock:
                if self._latest_frame is not None and self._latest_frame_id != self._last_consumed_frame_id:
                    self._last_consumed_frame_id = self._latest_frame_id
                    return True, self._latest_frame
            if (time.time() - start) >= wait_timeout:
                return False, None
            time.sleep(0.001)
        return False, None


    def yolo_worker(self):
        """YOLO检测线程"""
        print("🧵 YOLO线程已启动")
        yolo_frame_count = 0
        last_time = time.time()

        while self.running:
            try:
                frame = self.yolo_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # YOLO检测
            results = self.yolo(frame, verbose=False, conf=0.25, imgsz=640)

            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    detections.append({
                        'class': result.names[int(box.cls[0])],
                        'confidence': float(box.conf[0]),
                        'bbox': [int(x1), int(y1), int(x2), int(y2)]
                    })

            # 更新检测结果
            with self.detections_lock:
                self.latest_detections = detections

            # 计算YOLO FPS
            yolo_frame_count += 1
            if time.time() - last_time >= 1.0:
                self.yolo_fps = yolo_frame_count
                yolo_frame_count = 0
                last_time = time.time()

        print("🛑 YOLO线程已停止")

    def ocr_worker(self):
        """PaddleOCR识别线程"""
        print("🧵 OCR线程已启动")
        self._init_paddle_ocr()

        ocr_count = 0
        last_time = time.time()

        while self.running:
            try:
                frame = self.ocr_queue.get(timeout=0.5)
                self.ocr_processing = True
            except queue.Empty:
                self.ocr_processing = False
                continue

            start_time = time.time()

            try:
                # PaddleOCR调用（新版本不需要cls参数）
                result = self.ocr.ocr(frame)

                print("🔍 OCR原始结果:", result)

                ocr_results = []
                if result and isinstance(result, list) and len(result) > 0:
                    res = result[0]
                    texts = res.get("rec_texts", [])
                    scores = res.get("rec_scores", [])
                    polys = res.get("rec_polys", [])

                    for text, score, poly in zip(texts, scores, polys):
                        if score > 0.5:
                            ocr_results.append({
                                'text': text,
                                'confidence': float(score),
                                'bbox': [[int(p[0]), int(p[1])] for p in poly]
                            })

                elapsed = (time.time() - start_time) * 1000

                # 更新OCR结果 + 版本号（用于 overlay 缓存）
                with self.ocr_lock:
                    self.latest_ocr = ocr_results
                    self.last_ocr_time = time.time()
                    self._ocr_version += 1
                # OCR结果变化，overlay 需要重建
                self._invalidate_ocr_overlay()

                # 计算OCR FPS
                ocr_count += 1
                if time.time() - last_time >= 1.0:
                    self.ocr_fps = ocr_count
                    ocr_count = 0
                    last_time = time.time()

                print(f"✅ OCR完成: {len(ocr_results)} 个文字, 耗时 {elapsed:.0f}ms")
                for ocr in ocr_results:
                    print(f"   - {ocr['text']} ({ocr['confidence']:.2f})")

            except Exception as e:
                print(f"❌ OCR错误: {e}")
                import traceback
                traceback.print_exc()

            finally:
                self.ocr_processing = False

        print("🛑 OCR线程已停止")

    def push_worker(self):
        """
        推流写入线程：从 push_queue 拿到最新帧写入 FFmpeg stdin。
        关键：不会阻塞主线程；队列满会丢旧帧，避免延迟累积。
        """
        print("🧵 推流线程已启动")
        while self.running:
            # pipe 可能会在运行中断开
            if not self.pipe or not self.pipe.stdin:
                time.sleep(0.05)
                continue

            try:
                frame = self.push_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if frame is None:
                break

            try:
                # 写入原始 bgr24
                self.pipe.stdin.write(frame.tobytes())
            except Exception as e:
                print(f"⚠️ 推流中断: {e}")
                # 关闭并标记，避免主线程重复报错
                try:
                    self.pipe.stdin.close()
                except Exception:
                    pass
                try:
                    self.pipe.wait(timeout=1)
                except Exception:
                    pass
                self.pipe = None

        print("🛑 推流线程已停止")

    def _start_push_pipeline(self, width, height):
        """初始化 FFmpeg 推流管道（保持原来的输入/输出用法不变）"""
        if not self.rtsp_url:
            return

        print(f"📺 正在连接推流服务器: {self.rtsp_url}")
        command = [
            'ffmpeg',
            '-y', '-an',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-s', f"{width}x{height}",
            '-r', '25',
            '-i', '-',
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-preset', 'ultrafast',
            '-tune', 'zerolatency',
            '-profile:v', 'baseline',
            '-bf', '0',
            '-rtsp_transport', 'tcp',
            '-f', 'rtsp',
            self.rtsp_url
        ]

        try:
            self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
            print("✅ 推流管道建立成功")
        except Exception as e:
            print(f"❌ FFmpeg启动失败: {e}")
            self.pipe = None
            return

        # 启动推流线程（只启动一次）
        if self.push_thread is None or not self.push_thread.is_alive():
            self.push_thread = Thread(target=self.push_worker, daemon=True, name="RTSPPush")
            self.push_thread.start()

    def draw_detections(self, frame, detections):
        """绘制检测框"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            color = self.get_color(det['class'])

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"{det['class']} {det['confidence']:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + w + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        return frame

    def _build_ocr_overlay(self, frame_shape, ocr_results):
        """
        仅在 OCR 结果变化时构建 overlay（RGBA），每帧只做快速 alpha 叠加。
        """
        h, w = frame_shape[:2]
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        green = (74, 222, 128)
        fill = (green[0], green[1], green[2], 50)      # 半透明填充
        outline = (green[0], green[1], green[2], 255)  # 边框
        label_bg = (green[0], green[1], green[2], 235) # 标签底色
        text_color = (0, 0, 0, 255)

        font = self._ocr_font

        for ocr in ocr_results:
            bbox = ocr['bbox']  # [[x,y],...]
            pts = [(int(p[0]), int(p[1])) for p in bbox]

            # 多边形填充
            try:
                draw.polygon(pts, fill=fill)
            except Exception:
                # 防御性：异常点位不画
                continue

            # 边框（用 line 画带宽度）
            if len(pts) >= 2:
                draw.line(pts + [pts[0]], fill=outline, width=2)

            # 文本标签
            x, y = pts[0]
            text = ocr.get('text', '')
            conf = float(ocr.get('confidence', 0.0))
            label = f"{text} ({conf:.2f})"

            # 文字尺寸
            left, top, right, bottom = font.getbbox(label)
            tw = max(0, right - left)
            th = max(0, bottom - top)

            # 标签放在 bbox 左上角上方；如果越界就贴边
            pad = 5
            lx = max(0, min(w - (tw + pad * 2), x))
            ly = y - (th + pad * 2)
            ly = max(0, ly)

            draw.rectangle((lx, ly, lx + tw + pad * 2, ly + th + pad * 2), fill=label_bg)
            draw.text((lx + pad, ly + pad), label, fill=text_color, font=font)

        rgba = np.asarray(img, dtype=np.uint8)  # (h, w, 4)
        alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0  # (h, w, 1)
        bgr = rgba[:, :, :3][:, :, ::-1].astype(np.float32)    # (h, w, 3) BGR float
        self._ocr_overlay_alpha = alpha
        self._ocr_overlay_bgr = bgr
        self._ocr_overlay_shape = (h, w)

    def draw_ocr(self, frame, ocr_results, ocr_version=None):
        """
        绘制OCR结果（支持中文）
        - OCR结果变化时：构建一次 overlay（PIL）
        - 每帧：仅做 alpha 叠加（非常快）
        """
        if not ocr_results:
            return frame

        if ocr_version is None:
            with self.ocr_lock:
                ocr_version = self._ocr_version

        h, w = frame.shape[:2]
        if (self._ocr_overlay_bgr is None or
                self._ocr_overlay_alpha is None or
                self._ocr_overlay_version != ocr_version or
                self._ocr_overlay_shape != (h, w)):
            self._build_ocr_overlay(frame.shape, ocr_results)
            self._ocr_overlay_version = ocr_version

        # alpha 叠加
        alpha = self._ocr_overlay_alpha
        overlay_bgr = self._ocr_overlay_bgr
        if alpha is None or overlay_bgr is None:
            return frame

        # 这里用 float32 叠加，避免 PIL 往返开销；整体比原实现稳定很多
        frame_f = frame.astype(np.float32)
        frame_f = frame_f * (1.0 - alpha) + overlay_bgr * alpha
        return frame_f.astype(np.uint8)

    def draw_info(self, frame, detections, fps):
        """绘制信息面板"""
        h, w = frame.shape[:2]

        fs = 0.35       # 字体大小
        lh = 14         # 行高
        pad = 4         # 内边距
        lines = 5       # 行数
        box_w = min(160, w - 4)
        box_h = pad * 2 + lines * lh

        overlay = frame.copy()
        cv2.rectangle(overlay, (2, 2), (2 + box_w, 2 + box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        x0 = 6
        y = 2 + pad + lh - 2
        cv2.putText(frame, f"FPS:{fps:.1f} YOLO:{self.yolo_fps}", (x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 212, 255), 1)
        y += lh
        cv2.putText(frame, f"Det:{len(detections)}", (x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (74, 222, 128), 1)
        y += lh

        # OCR状态
        if self.ocr_processing:
            ocr_text = "OCR:Running"
            color = (239, 68, 68)
        elif self.latest_ocr:
            ocr_text = f"OCR:{len(self.latest_ocr)}txt"
            color = (74, 222, 128)
        else:
            ocr_text = "OCR:Press o"
            color = (168, 85, 247)
        cv2.putText(frame, ocr_text, (x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1)

        y += lh
        gpu_text = "GPU" if self.use_gpu else "CPU"
        cv2.putText(frame, f"Mode:{gpu_text}", (x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (236, 72, 153), 1)

        y += lh
        cv2.putText(frame, f"F:{self.frame_count}", (x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (200, 200, 200), 1)

        # 类别统计
        class_counts = {}
        for det in detections:
            cls = det['class']
            class_counts[cls] = class_counts.get(cls, 0) + 1

        if class_counts:
            y = h - 4 - len(class_counts) * 13
            for cls, count in class_counts.items():
                color = self.get_color(cls)
                cv2.putText(frame, f"{cls}:{count}", (4, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
                y += 13

        return frame

    def request_ocr(self, frame):
        """请求OCR处理"""
        if self.ocr_processing:
            print("⚠️ OCR正在处理中，请稍后...")
            return

        # 清空队列，只保留最新请求
        while not self.ocr_queue.empty():
            try:
                self.ocr_queue.get_nowait()
            except Exception:
                break

        try:
            self.ocr_queue.put_nowait(frame.copy())
            print("📝 OCR请求已提交")
        except queue.Full:
            print("⚠️ OCR队列已满")

    def run(self):
        """主循环"""
        print("🚀 启动检测系统...")

        # 启动工作线程
        self.running = True
        yolo_thread = Thread(target=self.yolo_worker, daemon=True, name="YOLO")
        ocr_thread = Thread(target=self.ocr_worker, daemon=True, name="PaddleOCR")
        yolo_thread.start()
        ocr_thread.start()

        print("✅ 所有线程已启动")
        print("🎬 开始检测...\n")

        # 启动采集线程：持续读取，抽干 RTSP 缓冲
        if self._grabber_thread is None or not self._grabber_thread.is_alive():
            self._grabber_thread = Thread(target=self.frame_grabber, daemon=True, name="Grabber")
            self._grabber_thread.start()

        # 等待第一帧（用于推流初始化）
        ok, first_frame = self.get_latest_frame(wait_timeout=5.0)
        if not ok or first_frame is None:
            print("❌ 无法读取第一帧，退出")
            self.running = False
            return

        height, width = first_frame.shape[:2]

        # 初始化推流管道（如果有 RTSP 地址）
        if self.rtsp_url:
            self._start_push_pipeline(width, height)


        try:
            while True:
                start_time = time.time()

                # 读取最新帧（中间帧会被丢弃以保证低延迟）
                ok, frame = self.get_latest_frame(wait_timeout=0.8)
                if not ok or frame is None:
                    # RTSP 可能会短暂抖动/丢包；不要立刻退出，给它一点恢复时间
                    if (time.time() - self._last_frame_ts) < 5.0:
                        continue
                    print("❌ 长时间无新帧，视频流可能已断开")
                    break

                self.frame_count += 1

                # 提交YOLO处理（队列满则丢旧帧，保证低延迟）
                try:
                    if self.yolo_queue.full():
                        self.yolo_queue.get_nowait()
                    self.yolo_queue.put_nowait(frame.copy())
                except Exception:
                    pass

                # 获取最新结果
                with self.detections_lock:
                    detections = self.latest_detections.copy()

                with self.ocr_lock:
                    ocr_results = self.latest_ocr.copy()
                    ocr_version = self._ocr_version

                # 绘制
                display_frame = frame.copy()

                if self.show_detections and detections:
                    display_frame = self.draw_detections(display_frame, detections)

                if self.show_ocr and ocr_results:
                    display_frame = self.draw_ocr(display_frame, ocr_results, ocr_version=ocr_version)

                # 计算FPS
                elapsed = time.time() - start_time
                self.fps_deque.append(elapsed)
                avg_elapsed = sum(self.fps_deque) / len(self.fps_deque) if self.fps_deque else 1.0
                fps = 1.0 / max(avg_elapsed, 1e-6)

                if self.show_info:
                    display_frame = self.draw_info(display_frame, detections, fps)

                # 推流：主线程只做“入队”，不会阻塞
                if self.pipe:
                    try:
                        if self.push_queue.full():
                            self.push_queue.get_nowait()
                        self.push_queue.put_nowait(display_frame)
                    except Exception:
                        pass

                # 显示
                cv2.imshow('YOLO + PaddleOCR V5', display_frame)

                # 键盘控制
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print("\n👋 退出程序")
                    break
                elif key == ord('s'):
                    filename = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, display_frame)
                    print(f"📸 截图已保存: {filename}")
                elif key == ord('o'):
                    self.request_ocr(frame)
                elif key == ord('c'):
                    with self.ocr_lock:
                        self.latest_ocr = []
                        self._ocr_version += 1
                    self._invalidate_ocr_overlay()
                    print("🗑️  OCR结果已清除")
                elif key == ord('d'):
                    self.show_detections = not self.show_detections
                    print(f"{'✅' if self.show_detections else '❌'} 检测框显示")
                elif key == ord('i'):
                    self.show_info = not self.show_info
                    print(f"{'✅' if self.show_info else '❌'} 信息面板显示")

        except KeyboardInterrupt:
            print("\n⚠️ 程序被中断")

        finally:
            # 清理
            self.running = False

            # 通知推流线程退出
            try:
                if self.push_queue:
                    self.push_queue.put_nowait(None)
            except Exception:
                pass

            # 关闭 FFmpeg
            if self.pipe:
                try:
                    self.pipe.stdin.close()
                except Exception:
                    pass
                try:
                    self.pipe.wait(timeout=2)
                except Exception:
                    pass

            # 等待线程结束：先停采集线程再释放 cap，避免 Grabber 线程在 release 后报错
            time.sleep(0.1)
            try:
                if self._grabber_thread is not None and self._grabber_thread.is_alive():
                    self._grabber_thread.join(timeout=1.0)
            except Exception:
                pass
            try:
                if self.push_thread is not None and self.push_thread.is_alive():
                    self.push_thread.join(timeout=1.0)
            except Exception:
                pass
            try:
                if 'yolo_thread' in locals() and yolo_thread.is_alive():
                    yolo_thread.join(timeout=1.0)
            except Exception:
                pass
            try:
                if 'ocr_thread' in locals() and ocr_thread.is_alive():
                    ocr_thread.join(timeout=1.0)
            except Exception:
                pass

            try:
                self.cap.release()
            except Exception:
                pass
            cv2.destroyAllWindows()
            print("✅ 程序已退出")


    def start(self):

        """兼容入口：等同于 run()"""

        return self.run()


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='YOLO + PaddleOCR V5 实时检测')
    parser.add_argument('--camera', type=str, default="0", help='视频源: 传入摄像头ID (如 0) 或 RTSP流地址/视频文件路径')
    parser.add_argument('--push', type=str, default="", help='推流地址, 例如: rtsp://IP:8554/mystream')
    parser.add_argument('--yolo', type=str, default='best_1.pt',
                        help='YOLO模型 (默认: best_1.pt)')
    parser.add_argument('--cpu', action='store_true', help='强制使用CPU')

    args = parser.parse_args()

    use_gpu = not args.cpu

    try:
        detector = HighPerformanceDetectorPaddle(
            stream_source=args.camera,
            yolo_model=args.yolo,
            rtsp_url=args.push if args.push else None,
            use_gpu=use_gpu
        )
        getattr(detector, 'run', detector.start)()
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()