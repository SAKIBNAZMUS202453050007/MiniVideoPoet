"""Local-only browser interface for the six models and the existing reference."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs,urlsplit
from tempfile import TemporaryDirectory
from uuid import uuid4
from PIL import Image
from generate import *
import cv2,re
from extensions import render,modes

def preview(path):
    cap=cv2.VideoCapture(str(path))
    frames=[]
    while True:
        ok,bgr=cap.read()
        if not ok:break
        frames.append(Image.fromarray(bgr[:,:,::-1]))
    cap.release()
    assert 1<=len(frames)<=16 and frames[0].size==(128,128)
    frames[0].save(path.with_suffix('.gif'),save_all=True,append_images=frames[1:],duration=170,loop=0)
    return len(frames)

class Handler(BaseHTTPRequestHandler):
    def reply(self,data,kind='text/html',code=200):
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path=='/':
            page=Path('studio.html').read_text(encoding='utf8')
            from city_gallery import city_section
            page=page.replace('<!--harbor-->',city_section())
            self.reply(page.replace('ACTIONS',json.dumps(names)).encode())
        elif self.path=='/Kaggle_output/HarborInput.png' and Path(self.path[1:]).is_file():
            self.reply(Path(self.path[1:]).read_bytes(),'image/png')
        elif re.fullmatch(r'/Kaggle_output/(Colab_Lake_2s|MiniVideoPoet_Long_6sec|MiniVideoPoet_First_Video|Restored|Extended|Foley|Repair|Forecast|Alpine(_Watercolor|_compare)?|KobeWalk|NightWalk_HD|Harbor(Night|Motion))(_RealESRGAN_1080p)?\.(mp4|jpg)',self.path) and Path(self.path[1:]).is_file():
            self.reply(Path(self.path[1:]).read_bytes(),'video/mp4' if self.path.endswith('mp4') else 'image/jpeg')
        elif re.fullmatch(r'/samples/[a-zA-Z0-9_]+\.(gif|mp4)',self.path) and Path(self.path[1:]).is_file():
            self.reply(Path(self.path[1:]).read_bytes(),'video/mp4' if self.path.endswith('mp4') else 'image/gif')
        else: self.send_error(404)

    def do_POST(self):
        try:
            if self.headers.get('X-VideoPoet')!='local':return self.send_error(403)
            q=parse_qs(urlsplit(self.path).query)
            if urlsplit(self.path).path=='/suggest':
                root=str(Path(__file__).resolve().parent.parent)
                if root not in sys.path: sys.path.insert(0,root)
                from prompts import action
                return self.reply(json.dumps(action(q.get('prompt',[''])[0])).encode(),'application/json')
            model=q['model'][0]
            mode=q['mode'][0]
            if model not in KINDS+['gru','lstm','reference']:raise ValueError('Invalid model')
            length=int(self.headers.get('Content-Length',0))
            if not 0<=length<=32*1024**2:raise ValueError('Maximum upload is 32 MB')
            with TemporaryDirectory() as folder:
                src=None
                if mode not in ('text','free'):
                    ext=q.get('ext',[''])[0].lower()
                    if ext not in ('jpg','png','jpeg','webp','mp4','avi','webm','mov','wav','mp3','m4a'):raise ValueError('Choose a source file')
                    src=Path(folder)/('input.'+ext)
                    src.write_bytes(self.rfile.read(length))
                path=Path('samples')/(uuid4().hex+'.mp4')
                high=q.get('clear')==['1'] and mode in ('image','continue','style','inpaint')
                if high:
                    from clear import clear
                    if mode=='continue':
                        from predict_motion import extend
                        extend(src,path)
                    elif mode in ('image','inpaint'):
                        from detail import apply_detail
                        apply_detail(src,path,mode)
                    else:clear(src,mode,path)
                elif mode in modes:
                    render(mode,src,path,int(q['seed'][0]),q.get('prompt',[''])[0][:240])
                else:
                    video=generate(model,[names.index(q['action'][0])],mode,src,int(q['seed'][0]),prompt=q.get('prompt',[''])[0][:240])[0]
                    write(video,path)
                if not high:preview(path)
                self.reply(str(path.with_suffix('').as_posix()).encode(),'text/plain')
        except Exception as e:self.reply(str(e).encode(),'text/plain',400)

if __name__=='__main__':
    if '--check' in sys.argv:
        for path in Path('samples').glob('*.mp4'):
            if not path.stem.startswith('clear_') and len(path.stem)!=32:print(path,preview(path))
    else:
        print('Open http://127.0.0.1:8765',flush=True)
        HTTPServer(('127.0.0.1',8765),Handler).serve_forever()



