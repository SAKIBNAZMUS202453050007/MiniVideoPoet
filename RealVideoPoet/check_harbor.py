from pathlib import Path
import json
from threading import Thread
from urllib.request import urlopen
from studio import HTTPServer, Handler
from urllib.error import HTTPError
from html.parser import HTMLParser
class Assets(HTMLParser):
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        for attr in ('src','poster','href'):
            path=d.get(attr,'')
            if path.startswith(('examples/','samples/','Kaggle_output/')):
                assert Path(path).is_file(),path
if __name__=='__main__':
    gallery=Path('Gallery.html').read_text(encoding='utf8')
    Assets().feed(gallery)
    srv=HTTPServer(('127.0.0.1',0),Handler)
    Thread(target=srv.serve_forever,daemon=True).start()
    base='http://127.0.0.1:'+str(srv.server_port)+'/'
    try:
        page=urlopen(base).read().decode()
        for name in list(json.loads(Path('harbor_metrics.json').read_text()))+['Colab_Lake_2s.mp4','MiniVideoPoet_Long_6sec.mp4','MiniVideoPoet_First_Video.mp4','Restored.mp4','Foley.mp4','Extended.mp4','Repair.jpg','Forecast.jpg']:
            path='Kaggle_output/'+name
            assert path in page and path in gallery
            assert urlopen(base+path).read()==Path(path).read_bytes()
        try:urlopen(base+'Kaggle_output/../README.md')
        except HTTPError as e:assert e.code==404
        else:raise AssertionError('unexpected route')
        print('All harbor previews and gallery references verified')
    finally:srv.shutdown();srv.server_close()

