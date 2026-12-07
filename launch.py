from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:8513'


def ready():
    try:
        with urlopen(URL+'/_stcore/health',timeout=.5) as response:
            return response.read().strip() == b'ok'
    except (OSError,URLError):
        return False


def launch():
    if not ready():
        python = ROOT/'.venv'/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
        if not python.is_file():
            raise RuntimeError('Создайте окружение .venv по инструкции в README.md.')
        log = ROOT/'streamlit.log'
        with log.open('ab') as stream:
            proc = subprocess.Popen([str(python),'-m','streamlit','run',str(ROOT/'app.py'),
                                     '--server.port','8513'],cwd=ROOT,stdout=stream,
                                    stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(120):
            if ready():
                break
            if proc.poll() is not None:
                raise RuntimeError(f'Ошибка запуска. Подробности в {log}')
            time.sleep(.25)
        else:
            raise TimeoutError(f'Сервер ещё запускается. Подробности в {log}')
    # macOS opens the camera page in Chrome even if Jupyter uses an embedded browser.
    if sys.platform == 'darwin' and Path('/Applications/Google Chrome.app').exists():
        subprocess.run(['open','-a','Google Chrome',URL],check=True)
    else:
        webbrowser.open_new_tab(URL)
    print('Приложение открыто в браузере.',URL)


if __name__ == '__main__':
    launch()
