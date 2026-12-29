from prompts import *

tests={'A musician plays the cello with a bow':'PlayingCello','Two skaters dance together on ice':'IceDancing','A man is kayaking on a river':'Kayaking','A player dribbles a basketball':'Basketball','A musician plays a flute':'PlayingFlute','A group of people walking along a road':'Walking','An athlete dives out of an airplane with a parachute':'SkyDiving','A woman brushes her teeth':'BrushingTeeth'}
rows=[]
for request,ref in tests.items():
 r=action(request);r.update(expected=ref,correct=r['action']==ref);rows.append(r);print(ref,r['top3'],flush=True)
Path('runs/action_review.json').write_text(json.dumps(dict(model=MODEL,rows=rows),indent=2))

