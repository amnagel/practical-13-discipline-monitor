import hashlib
import io
import pickle
import shutil

import cv2
import numpy as np
import streamlit as st

from .faces import DATABASE, PREVIOUS, Faces, unit, valid_name


class VectorReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct':
            return np._core.multiarray._reconstruct
        if module == 'numpy' and name in ('ndarray','dtype'):
            return getattr(np, name)
        if module in ('numpy.core.numeric','numpy._core.numeric') and name == '_frombuffer':
            return np._core.numeric._frombuffer
        raise pickle.UnpicklingError('Неизвестный формат базы.')


def add_vectors(data):
    records = VectorReader(io.BytesIO(data)).load()
    if not isinstance(records,dict):
        raise ValueError('Ожидается словарь имён и векторов SFace.')
    vectors = []
    for name,value in records.items():
        name = valid_name(name)
        samples = np.atleast_2d(np.asarray(value))
        if samples.ndim != 2 or samples.shape[1]!=128 or samples.dtype.kind not in 'if':
            raise ValueError('Нужны векторы SFace длины 128. Для другой модели загрузите фотографии.')
        for v in samples:
            if not np.isfinite(v).all() or np.linalg.norm(v)<1e-8:
                raise ValueError('Некорректный вектор лица.')
            vectors.append((name,unit(v.astype(np.float32))))
    for name,v in vectors:
        folder = DATABASE/name
        folder.mkdir(exist_ok=True)
        np.save(folder/(hashlib.sha256(v.tobytes()).hexdigest()+'.npy'),v)
    return len(vectors)


def render():
    DATABASE.mkdir(exist_ok=True)
    st.header('База лиц')
    name = st.text_input('Имя студента')
    photos = st.file_uploader('Фотографии с одним лицом',type=['jpg','jpeg','png'],accept_multiple_files=True)
    shot = st.camera_input('Снимок') if st.toggle('Сделать снимок с камеры') else None
    if st.button('Зарегистрировать',disabled=not (name.strip() and (photos or shot))):
        faces = Faces()
        for source in [*photos,*([shot] if shot else [])]:
            try:
                frame = cv2.imdecode(np.frombuffer(source.getvalue(),np.uint8),cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError('Не удалось прочитать изображение.')
                faces.register(name, frame)
                st.success(f'Сохранено — {source.name}')
            except ValueError as exc:
                st.error(f'{source.name} — {exc}')
    if PREVIOUS.is_dir() and st.button('Импортировать фотографии из практической 12'):
        faces = Faces()
        added = 0
        for path in sorted(PREVIOUS.glob('*/*')):
            if path.suffix.lower() not in {'.jpeg','.jpg','.png'}:
                continue
            folder = DATABASE/valid_name(path.parent.name)
            marker = folder/('.import-'+hashlib.sha256(path.read_bytes()).hexdigest())
            if not marker.exists():
                frame = cv2.imread(str(path))
                if frame is not None:
                    try:
                        faces.register(path.parent.name,frame)
                        marker.touch()
                        added += 1
                    except ValueError as exc:
                        st.warning(f'{path.name} — {exc}')
        st.success(f'Добавлено фотографий — {added}')
    with st.expander('Импорт базы SFace из файла'):
        base = st.file_uploader('faces_db.pkl',type='pkl',max_upload_size=5)
        if base and st.button('Загрузить векторы'):
            try:
                st.success(f'Прочитано векторов — {add_vectors(base.getvalue())}')
            except Exception as exc:
                st.error(str(exc))
    st.subheader('Зарегистрированные студенты')
    directories = sorted(p for p in DATABASE.iterdir() if p.is_dir())
    if not directories:
        st.caption('База пока пуста.')
    for folder in directories:
        cols = st.columns([1,4,1])
        photo = next(folder.glob('*.jpg'),None)
        if photo:
            cols[0].image(str(photo),width=72)
        cols[1].write(folder.name)
        if cols[2].button('Удалить',key='del-'+folder.name):
            shutil.rmtree(folder)
            st.rerun()
