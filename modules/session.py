from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from threading import Event, RLock, Thread
from time import monotonic
from urllib.parse import urlparse

import cv2

from .detection import MonitorDetector
from .faces import Faces
from .journal import Journal


@dataclass(frozen=True)
class Settings:
    confidence: float
    buffer: int
    skip: int
    classes: tuple
    minimum: float
    similarity: float
    phone_confidence: float = 0.20


class Session:
    def __init__(self):
        self.lock = RLock()
        self.stop_requested = Event()
        self.thread = None
        self.detector = self.journal = self.settings = self.preview = None
        self.state = 'Готово к запуску'
        self.running = False
        self.last_seen = monotonic()

    def start(self, settings):
        with self.lock:
            if self.running:
                return
            self.detector = MonitorDetector()
            try:
                self.journal = Journal(Faces(),settings.buffer,settings.minimum,settings.similarity)
            except Exception:
                self.detector.resources.close()
                raise
            self.settings = settings
            self.stop_requested.clear()
            self.preview = None
            self.count = 0
            self.fps_start = monotonic()
            self.processed_frames = 0
            self.live_fps = None
            self.origin = None
            self.last_seen = monotonic()
            self.running = True
            self.state = 'Идёт мониторинг'

    def process(self, frame, timestamp):
        with self.lock:
            if not self.running or self.stop_requested.is_set():
                return frame
            if self.origin is None:
                self.origin = timestamp
            self.count += 1
            if (self.count-1) % self.settings.skip and self.preview is not None:
                return self.preview
            view,boxes = self.detector.detect(frame, self.settings.confidence, self.settings.classes,
                                               self.settings.phone_confidence)
            self.processed_frames += 1
            now = monotonic()
            elapsed = now - self.fps_start
            if elapsed >= 1:
                self.live_fps = self.processed_frames / elapsed
                self.fps_start, self.processed_frames = now, 0
            if self.live_fps is not None:
                cv2.putText(view, f'{self.live_fps:.1f} FPS', (12, 57), 0, .65, (100,225,230), 2)
            self.journal.update(frame, view, boxes, max(0,timestamp-self.origin))
            self.preview = view
            return view

    def close(self, message='Мониторинг завершён'):
        with self.lock:
            if not self.running:
                return
            self.running = False
            try:
                self.journal.finish()
            finally:
                self.detector.resources.close()
                self.detector = None
                self.state = message

    def start_file(self, settings, source, remote=False):
        if remote:
            url = urlparse(source)
            if url.scheme not in ('http','https','rtsp') or not url.hostname:
                raise ValueError('Введите прямую ссылку HTTP, HTTPS или RTSP.')
        self.start(settings)
        self.thread = Thread(target=self._read,args=(source,remote),daemon=True)
        self.thread.start()

    def _read(self, source, remote):
        cap = None
        download = None
        message = 'Обработка завершена'
        try:
            def connect():
                if remote:
                    return cv2.VideoCapture(source,cv2.CAP_FFMPEG,[
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,4000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,4000])
                return cv2.VideoCapture(source)
            cap = connect()
            parts = urlparse(source) if remote else None
            http_file = bool(parts and parts.scheme in ('http','https') and
                             Path(parts.path).suffix.lower() in {'.mp4','.mov','.avi','.mkv','.webm','.m4v'})
            if not cap.isOpened() and not http_file:
                raise ValueError('Не удалось открыть видео. Проверьте файл или адрес источника.')
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            live = remote and not (count>0 and isfinite(count))
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if isfinite(fps) and fps>0 else 25.
            index = 0
            retries = 0
            while not self.stop_requested.is_set() and monotonic()-self.last_seen < 90:
                ok,frame = cap.read()
                if not ok:
                    # MP4 metadata may be at the end of a file hosted without HTTP Range support.
                    if remote and not index and download is None and (http_file or not live) and parts.scheme in ('http','https'):
                        cap.release()
                        with urlopen(source,timeout=10) as response, NamedTemporaryFile(
                                suffix=Path(parts.path).suffix or '.mp4',delete=False) as tmp:
                            download = Path(tmp.name)
                            while not self.stop_requested.is_set() and monotonic()-self.last_seen < 90:
                                block = response.read(1024*1024)
                                if not block:
                                    break
                                tmp.write(block)
                        if self.stop_requested.is_set():
                            break
                        cap = cv2.VideoCapture(str(download))
                        live = False
                        file_fps = cap.get(cv2.CAP_PROP_FPS)
                        if isfinite(file_fps) and file_fps > 0:
                            fps = file_fps
                        continue
                    if not live:
                        if not index:
                            raise ValueError('В источнике нет читаемых кадров.')
                        break
                    if retries >= 3:
                        raise ValueError('Связь с видеопотоком потеряна.')
                    retries += 1
                    cap.release()
                    if self.stop_requested.wait(1):
                        break
                    cap = connect()
                    continue
                retries = 0
                t = monotonic() if live else index/fps
                self.process(frame,t)
                index += 1
        except Exception as exc:
            message = 'Ошибка: '+str(exc)
        finally:
            if cap is not None:
                cap.release()
            if download is not None:
                download.unlink(missing_ok=True)
            if not remote:
                Path(source).unlink(missing_ok=True)
            self.close(message)
