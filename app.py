from collections import Counter
from pathlib import Path
import tempfile
from time import monotonic

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from modules import face_ui
from modules.detection import LABELS
from modules.journal import FIELDS
from modules.session import Session, Settings

st.set_page_config(page_title='Мониторинг занятия',layout='wide',initial_sidebar_state='expanded')
if 'monitor' not in st.session_state:
    st.session_state.monitor = Session()
session = st.session_state.monitor
locked = session.running

with st.sidebar:
    st.header('Настройки')
    page = st.radio('Раздел',['Мониторинг','База лиц'],disabled=locked)
    if page == 'Мониторинг':
        source = st.selectbox('Источник видео',['Веб-камера','Видеофайл','Ссылка'],disabled=locked)
        confidence = st.slider('Порог уверенности YOLO',0.10,1.0,0.25,0.05,disabled=locked)
        phone_confidence = st.slider('Порог детектора телефона',0.10,1.0,0.20,0.05,disabled=locked)
        kinds = st.multiselect('Типы событий',list(LABELS),default=list(LABELS),
                               format_func=LABELS.get,disabled=locked)
        with st.expander('Параметры записи'):
            buffer = st.slider('Буфер после события, с',1,30,2,disabled=locked)
            minimum = st.slider('Минимальная длительность, с',0.,5.,1.,0.25,disabled=locked)
            skip = st.slider('Обрабатывать каждый N-й кадр',1,5,1,disabled=locked)
            similarity = st.slider('Порог сходства лиц',0.,1.,0.45,0.05,disabled=locked)
        settings = Settings(confidence,buffer,skip,tuple(kinds),minimum,similarity,phone_confidence)
        if st.button('Очистить журнал на экране',disabled=locked):
            session.journal = session.preview = None
            session.state = 'Готово к запуску'
        st.caption('Записи каждого запуска сохраняются в папке «Результаты».')
if page == 'База лиц':
    face_ui.render()
    st.stop()

st.title('Мониторинг занятия')
video_panel, journal_panel = st.columns([1.3,1])
with video_panel:
    st.subheader(source)
    if source == 'Веб-камера':
        st.caption('Нажмите «Старт» и разрешите браузеру доступ к камере.')
        def process_camera(frame):
            try:
                if not session.running:
                    session.start(settings)
                image = session.process(frame.to_ndarray(format='bgr24'),monotonic())
                out = av.VideoFrame.from_ndarray(image,format='bgr24')
                out.pts, out.time_base = frame.pts, frame.time_base
                return out
            except Exception as exc:
                session.close('Ошибка камеры: '+str(exc))
                session.state = 'Ошибка камеры: '+str(exc)
                raise

        if kinds:
            webrtc_streamer(key='camera-feed',mode=WebRtcMode.SENDRECV,
                            rtc_configuration={'iceServers':[]},
                            media_stream_constraints={'video':{'width':{'ideal':1280},'height':{'ideal':720},
                                                               'frameRate':{'ideal':12,'max':15}},'audio':False},
                            media_toggle_controls=False, video_frame_callback=process_camera,
                            on_video_ended=session.close,async_processing=True,
                            translations={'start':'Старт','stop':'Стоп','select_device':'Выбрать камеру'})
        else:
            st.info('Выберите хотя бы один тип события.')
    else:
        uploaded = None
        address = ''
        if source == 'Видеофайл':
            uploaded = st.file_uploader('Выберите видео',type=['mp4','mov','avi','mkv'],disabled=locked)
        else:
            address = st.text_input('Прямая ссылка HTTP, HTTPS или RTSP',disabled=locked)
        start,stop = st.columns(2)
        if start.button('Начать обработку',type='primary',disabled=locked or not kinds or not (uploaded or address)):
            path = None
            try:
                if uploaded:
                    with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix,delete=False) as f:
                        f.write(uploaded.getbuffer())
                        path = f.name
                session.start_file(settings,path or address,remote=path is None)
            except Exception as exc:
                if path:
                    Path(path).unlink(missing_ok=True)
                st.error(str(exc))
            else:
                st.rerun()
        if stop.button('Остановить',disabled=not locked):
            session.stop_requested.set()
        @st.fragment(run_every=0.5)
        def preview():
            with session.lock:
                view = session.preview
            if view is not None:
                st.image(view,channels='BGR',width='stretch')
        preview()

with journal_panel:
    @st.fragment(run_every=1)
    def results():
        session.last_seen = monotonic()
        with session.lock:
            status = session.state
            journal = session.journal
            folder = journal.folder if journal else None
            rows = list(journal.rows) if journal else []
            active = [LABELS[k] for k,v in journal.active.items() if v['confirmed']] if journal else []
            running = session.running
        if running != locked:
            st.rerun()
        st.subheader('Журнал событий')
        if status.startswith('Ошибка'):
            st.error(status)
        else:
            st.caption(status)
        if active:
            st.write('В кадре · '+', '.join(active))
        st.metric('Завершено событий',len(rows))
        if rows:
            st.dataframe(pd.DataFrame(rows)[FIELDS[:5]],hide_index=True)
            freq = Counter(r['Тип'] for r in rows)
            st.bar_chart(pd.Series({k:freq[k] for k in LABELS.values()},name='События'),horizontal=True)
        if folder:
            st.caption(f'Результаты/{folder.name}')
            c1,c2 = st.columns(2)
            for column,name,label in [(c1,'Отчёт.docx','Скачать Word'),(c2,'Журнал.csv','Скачать CSV')]:
                column.download_button(label,(folder/name).read_bytes(),file_name=name,on_click='ignore')
            if rows:
                clip = st.selectbox('Видеофрагмент',[r['Видео'] for r in rows])
                st.download_button('Скачать видео',(folder/clip).read_bytes(),file_name=clip,on_click='ignore')
    results()
