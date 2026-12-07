from uuid import uuid4

import cv2
import numpy as np

from .detection import MODELS, ROOT

DATABASE = ROOT / 'База лиц'
PREVIOUS = ROOT.parent / 'практическая 12' / 'База лиц'


def valid_name(name):
    name = name.strip()
    if not name or len(name)>80 or name.startswith('.') or any(c in name for c in '/\\\n\r\0'):
        raise ValueError('Введите имя без точек в начале и разделителей пути.')
    return name


def unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-10)


class Faces:
    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(str(MODELS/'yunet.onnx'), '', (320,320), 0.8)
        self.rec = cv2.FaceRecognizerSF.create(str(MODELS/'sface.onnx'), '')
        DATABASE.mkdir(exist_ok=True)
        self.known = {}
        for folder in DATABASE.iterdir():
            if folder.is_dir():
                vectors = [np.load(p, allow_pickle=False) for p in folder.glob('*.npy')]
                if vectors:
                    self.known[folder.name] = unit(np.mean(vectors,axis=0))

    def detect(self, frame):
        h,w = frame.shape[:2]
        ratio = min(1.,640/max(w,h))
        small = cv2.resize(frame,(max(1,round(w*ratio)),max(1,round(h*ratio))))
        self.det.setInputSize((small.shape[1],small.shape[0]))
        _, faces = self.det.detect(small)
        if faces is None:
            return []
        faces[:,:14] /= ratio
        return faces

    def feature(self, frame, face):
        return unit(self.rec.feature(self.rec.alignCrop(frame,face)).flatten())

    def register(self, name, frame):
        name = valid_name(name)
        faces = self.detect(frame)
        if len(faces) != 1:
            raise ValueError('На снимке должно быть ровно одно лицо.')
        vector = self.feature(frame, faces[0])
        folder = DATABASE/name
        folder.mkdir(exist_ok=True)
        stem = uuid4().hex
        if not cv2.imwrite(str(folder/(stem+'.jpg')),frame):
            raise OSError('Не удалось записать фото.')
        np.save(folder/(stem+'.npy'), vector)

    def match(self, frame, faces, bounds, threshold):
        if not len(faces) or not self.known:
            return 'Неизвестный'
        centers = np.array([f[:2]+f[2:4]/2 for f in faces])
        center = (bounds[:2]+bounds[2:])/2
        face = faces[np.linalg.norm(centers-center,axis=1).argmin()]
        vector = self.feature(frame,face)
        score,name = max((float(v@vector),name) for name,v in self.known.items())
        return name if score >= threshold else 'Неизвестный'
