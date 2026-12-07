import ast
from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
LABELS = {'sleeping': 'Признаки сна', 'phone_usage': 'Телефон',
          'bottle': 'Бутылка', 'food': 'Еда'}


class Detector:
    def __init__(self, path):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 3
        self.net = ort.InferenceSession(str(path), opt, providers=['CPUExecutionProvider'])
        self.size = self.net.get_inputs()[0].shape[-1]
        self.input = self.net.get_inputs()[0].name
        self.names = ast.literal_eval(self.net.get_modelmeta().custom_metadata_map['names'])

    def boxes(self, frame, threshold, classes):
        h, w = frame.shape[:2]
        ratio = self.size / max(h, w)
        rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
        left, top = (self.size-rw)//2, (self.size-rh)//2
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[top:top+rh, left:left+rw] = cv2.resize(frame, (rw, rh))
        tensor = cv2.dnn.blobFromImage(pad, 1/255, swapRB=True)
        predictions = self.net.run(None, {self.input: tensor})[0][0]
        boxes = []
        for x1,y1,x2,y2,score,k in predictions[predictions[:, 4] >= threshold]:
            label = self.names[int(k)]
            if label in classes:
                bounds = np.clip((np.array([x1,y1,x2,y2]) - [left,top,left,top])/ratio,
                                 [0,0,0,0], [w-1,h-1,w-1,h-1]).astype(int)
                boxes.append((label, float(score), bounds))
        return boxes


FOODS = {'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
         'hot dog', 'pizza', 'donut', 'cake'}


def overlaps(bounds, other):
    left, top = np.maximum(bounds[:2], other[:2])
    right, bottom = np.minimum(bounds[2:], other[2:])
    smaller = min(np.prod(bounds[2:] - bounds[:2]), np.prod(other[2:] - other[:2]))
    return max(0, right-left) * max(0, bottom-top) > 0.45 * smaller


def eye_ratio(points, indices):
    a,b,c,d,e,f = points[indices]
    return (np.linalg.norm(b-f) + np.linalg.norm(c-e)) / max(2*np.linalg.norm(a-d), 1)


class MonitorDetector:
    def __init__(self):
        self.main = Detector(MODELS/'best.onnx')
        self.objects = Detector(MODELS/'yolo26n.onnx')
        self.bottle_detector = Detector(MODELS/'yolo26s.onnx')
        self.resources = ExitStack()
        def asset(name):
            return mp.tasks.BaseOptions(model_asset_buffer=(MODELS/name).read_bytes())
        try:
            self.eyes = self.resources.enter_context(vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(base_options=asset('face_landmarker.task'),
                                             output_face_blendshapes=True)))
            self.hands = self.resources.enter_context(vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(base_options=asset('hand_landmarker.task'), num_hands=2)))
        except Exception:
            self.resources.close()
            raise

    def detect(self, frame, threshold, classes, phone_threshold=0.20):
        check_items = bool({'bottle', 'food'}.intersection(classes))
        main_classes = set(classes)
        aux_classes = set()
        if check_items:
            main_classes.add('bottle')
            aux_classes.add('bottle')
        if 'food' in classes:
            aux_classes.update(FOODS)
        if 'phone_usage' in classes:
            aux_classes.add('cell phone')
        boxes = self.main.boxes(frame, threshold, main_classes)
        aux = self.objects.boxes(frame, min(phone_threshold, 0.25), aux_classes) if aux_classes else []
        if check_items:
            bottles = [b for b in boxes if b[0] == 'bottle']
            for b in aux:
                if b[0] == 'bottle' and b[1] >= 0.25 and not any(overlaps(b[2], a[2]) for a in bottles):
                    bottles.append(b)
            if not bottles:
                bottles = self.bottle_detector.boxes(frame, 0.20, {'bottle'})
            foods = [b for b in aux if b[0] in FOODS and b[1] >= 0.45]
            boxes = [b for b in boxes if b[0] != 'bottle' and
                     (b[0] != 'food' or
                      (not any(overlaps(b[2], a[2]) for a in bottles) and
                       (b[1] >= 0.85 or any(overlaps(b[2], a[2]) for a in foods))))]
            if 'bottle' in classes:
                boxes.extend(bottles)
        height, width = frame.shape[:2]
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        status = ''
        if 'sleeping' in classes:
            eyes = self.eyes.detect(rgb)
            if eyes.face_landmarks:
                points = np.array([(p.x*width,p.y*height) for p in eyes.face_landmarks[0]])
                ratios = [eye_ratio(points, ids) for ids in
                          [[33,160,158,133,153,144], [362,385,387,263,373,380]]]
                scores = {v.category_name: v.score for v in eyes.face_blendshapes[0]}
                closed = max(ratios) < 0.2 or min(scores['eyeBlinkLeft'], scores['eyeBlinkRight']) >= 0.5
                status = 'Eyes: CLOSED' if closed else 'Eyes: open'
                bounds = np.concatenate((points.min(axis=0), points.max(axis=0))).astype(int)
                # Refine the eye state only for the face measured by MediaPipe.
                cx,cy = points.mean(axis=0)
                boxes = [b for b in boxes if b[0] != 'sleeping' or
                         not (b[2][0] <= cx <= b[2][2] and b[2][1] <= cy <= b[2][3])]
                if closed:
                    boxes.append(('sleeping', None, bounds))
        primary_marks = boxes.copy()
        phone_marks = []
        if 'phone_usage' in classes:
            phones = [b for b in aux if b[0] == 'cell phone' and b[1] >= phone_threshold]
            if phones:
                fingers = [(p.x*width,p.y*height) for hand in self.hands.detect(rgb).hand_landmarks for p in hand]
                for _,score,bounds in phones:
                    x1,y1,x2,y2 = bounds
                    pad = .15 * max(x2-x1, y2-y1)
                    held = any(x1-pad <= x <= x2+pad and y1-pad <= y <= y2+pad for x,y in fingers)
                    phone_marks.append(('phone_usage' if held else 'phone', score, bounds))
                    if not any(k == 'phone_usage' and a <= (x1+x2)/2 <= c and
                                        b <= (y1+y2)/2 <= d for k,_,(a,b,c,d) in boxes):
                        boxes.append(('phone_usage', score, bounds))
        view = frame.copy()
        for kind,score,(x1,y1,x2,y2) in primary_marks + phone_marks:
            color = (0,200,255) if kind in ('phone','phone_usage') else (75,215,100)
            cv2.rectangle(view,(x1,y1),(x2,y2),color,2)
            label = kind if score is None else f'{kind} {score:.2f}'
            pos = (x1,max(20,y1-5))
            cv2.putText(view,label,pos,0,.6,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(view,label,pos,0,.6,color,2,cv2.LINE_AA)
        if status:
            cv2.putText(view,status,(12,28),0,.65,(100,225,230),2,cv2.LINE_AA)
        return view, boxes
