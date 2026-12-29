from studio import Handler,HTTPServer,Path,preview
from extensions import audio,notes
from threading import Thread
import urllib.request as u
import numpy as np
if __name__=='__main__':
    server=HTTPServer(('127.0.0.1',0),Handler)
    Thread(target=server.serve_forever,daemon=True).start()
    url='http://127.0.0.1:'+str(server.server_port)
    for m in 'text image continue inpaint free style outpaint a2v v2a av'.split():
        src=Path('examples/'+('tones.mp4' if m in ['a2v','v2a','av'] else 'input.png' if m=='image' else 'input.mp4'))
        req=u.Request(url+'/generate?model=videopoet&action=Walking&seed=37&mode='+m+'&ext='+src.suffix[1:],data=src.read_bytes(),headers={'X-VideoPoet':'local'})
        result=u.urlopen(req).read().decode()+'.mp4'
        assert len(u.urlopen(url+'/'+result).read())>100
        print(m,preview(Path(result)),flush=True)
        if m in ['a2v','v2a','av']:
            a=audio(result,12)
            print(notes(a))
            assert np.std(a)>.01
    server.shutdown()
