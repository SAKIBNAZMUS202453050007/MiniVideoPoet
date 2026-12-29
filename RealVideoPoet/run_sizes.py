from pathlib import Path
src=Path('action_train.py').read_text(encoding='utf-8-sig')
for pct in (25,50):
 code=src.replace("o=Path('ActionHoldout')",f"o=Path('ActionHoldout/{pct}');o.mkdir(exist_ok=True)").replace("val=~a['split']",f"""val=~a['split']
rng=np.random.default_rng(47)
for k in range(54):
 ids=rng.permutation(np.where(tr&(labels==k))[0]);tr[ids[round(len(ids)*{pct}/100):]]=False""")
 exec(code,{'__name__':'__main__'})
