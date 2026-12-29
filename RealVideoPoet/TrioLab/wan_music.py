from pathlib import Path
import sys,subprocess
sys.path.insert(0,'../vendor')
import imageio_ffmpeg as ff
exec(Path('jade_score.py').read_text().split("play(notes,'JadeLake.wav')")[0])
events=[(1,57),(5,62),(9,66),(17,59),(20,62),(22,64),(24,66),(26,69),(28,71),(30,74),(34,71),(38,69),(41,66),(47,62),(48,50)]
play([(i/16,p) for i,p in events],'Jade_Wan_score.wav')
exe=ff.get_ffmpeg_exe()
subprocess.run([exe,'-y','-loglevel','error','-i','Jade_Wan14B.mp4','-i','Jade_Wan_score.wav','-map','0:v','-map','1:a','-vf','scale=1248:720:flags=lanczos,unsharp=5:5:0.34:3:3:0,pad=1280:720:16:0','-af','afade=t=out:st=3.14:d=0.42','-t','3.5625','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart','Jade_Wan_Music.mp4'],check=True)
r=subprocess.run([exe,'-i','Jade_Wan_Music.mp4','-f','null','-'],capture_output=True,check=True)
print([x[:130] for x in r.stderr.decode().splitlines() if 'Duration:' in x or 'Stream #0:' in x][:3])
