from studio import HTTPServer,Handler
from threading import Thread
import json,cv2,subprocess
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode
with HTTPServer(('127.0.0.1',0),Handler) as server:
 Thread(target=server.serve_forever,daemon=True).start()
 base='http://127.0.0.1:'+str(server.server_port)
 page=urlopen(base).read().decode()
 js=page.split('<script>')[-1].split('</script>')[0]
 assert 'Suggest actions' in page
 subprocess.run(['node','--check'],input=js.encode(),check=True)
 def post(path,**args):
  req=Request(base+path+'?'+urlencode(args),data=b'',headers={'X-VideoPoet':'local'})
  return urlopen(req).read().decode()
 result=json.loads(post('/suggest',prompt='An orchestra musician draws a bow across the strings of a cello'))
 print(result,flush=True)
 assert result['action']=='PlayingCello'
 p=post('/generate',action=result['action'],model='videopoet',mode='text',seed=37)+'.mp4'
 v=cv2.VideoCapture(p);count=0
 while v.read()[0]:count+=1
 assert count==12
 result.update(video=p,frames=count,seed=37,model='videopoet')
 Path('../runs/prompt_pipeline.json').write_text(json.dumps(result,indent=2))
 print(p,count)
 server.shutdown()
