import csv
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import cv2
from docx import Document

from .detection import ROOT, LABELS

FIELDS = ['Тип','Начало','Конец','Длительность, с','Имя','Видео']


class Journal:
    def __init__(self, faces, buffer, minimum, similarity):
        self.origin = datetime.now()
        self.folder = ROOT/'Результаты'/self.origin.strftime('%Y-%m-%d_%H-%M-%S_%f')
        self.folder.mkdir(parents=True)
        self.faces = faces
        self.buffer = buffer
        self.minimum = minimum
        self.similarity = similarity
        self.active = {}
        self.rows = []
        self.save()

    def save(self):
        csvpath = self.folder/'Журнал.csv'
        with csvpath.with_suffix('.tmp').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        csvpath.with_suffix('.tmp').replace(csvpath)
        doc = Document()
        doc.add_heading('Отчёт по мониторингу',0)
        doc.add_paragraph('Начало сеанса '+ self.origin.strftime('%d.%m.%Y %H:%M:%S'))
        counts = Counter(r['Тип'] for r in self.rows)
        doc.add_paragraph('Всего событий '+ str(len(self.rows)))
        for label in LABELS.values():
            doc.add_paragraph(f'{label} — {counts[label]}')
        table = doc.add_table(rows=0, cols=len(FIELDS))
        table.style = 'Table Grid'
        for values in [FIELDS, *([r[key] for key in FIELDS] for r in self.rows)]:
            for cell, value in zip(table.add_row().cells, values):
                cell.text = str(value)
        path = self.folder/'Отчёт.docx'
        doc.save(path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)

    def stamp(self,t):
        return (self.origin+timedelta(seconds=t)).isoformat(' ', timespec='milliseconds')

    def end(self,kind):
        item = self.active.pop(kind)
        item['writer'].release()
        if not item['confirmed']:
            item['clip'].unlink(missing_ok=True)
            return
        identity = item['votes'].most_common(1)
        self.rows.append(dict(zip(FIELDS,[LABELS[kind], self.stamp(item['start']), self.stamp(item['last']),
                        round(item['last']-item['start'],2),identity[0][0] if identity else 'Неизвестный',
                        item['clip'].name])))
        self.save()

    def update(self, frame, view, boxes, t):
        objects = {}
        for kind,_,bounds in boxes:
            objects.setdefault(kind,bounds)
        faces = None
        for kind in LABELS:
            present = kind in objects
            item = self.active.get(kind)
            if item and ((not present and not item['confirmed']) or
                         (not present and t-item['last'] >= self.buffer) or
                         (present and t-item['last'] > self.buffer and item['gap'])):
                self.end(kind)
                item = None
            if present and item is None:
                clip = self.folder/(kind+'_'+uuid4().hex[:8]+'.mp4')
                size = view.shape[1::-1]
                writer = cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*'mp4v'),10,size)
                if not writer.isOpened():
                    raise OSError('Не удалось начать запись видео.')
                item = dict(start=t,last=t,confirmed=False,writer=writer,clip=clip,size=size,
                            tick=-1,face_time=-10.,votes=Counter(),gap=False)
                self.active[kind] = item
            if item is None:
                continue
            item['gap'] = not present
            if present:
                item['last'] = t
                item['confirmed'] |= t-item['start'] >= self.minimum
                if self.faces.known and t-item['face_time']>=0.5:
                    if faces is None:
                        faces = self.faces.detect(frame)
                    if len(faces):
                        item['votes'][self.faces.match(frame,faces,objects[kind],self.similarity)] += 1
                    item['face_time'] = t
            tick = int((t-item['start'])*10)
            # Resample by source timestamps so the clip plays at the original speed.
            if tick > item['tick']:
                image = view if view.shape[1::-1]==item['size'] else cv2.resize(view,item['size'])
                for _ in range(item['tick'],tick):
                    item['writer'].write(image)
                item['tick'] = tick

    def finish(self):
        for kind in list(self.active):
            self.end(kind)
