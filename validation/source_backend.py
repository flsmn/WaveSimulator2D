from dataclasses import replace
from pathlib import Path
import hashlib,json,platform,sys
import numpy as np
import torch
from wave_sim2d.config import Grid,Source,SourceTime
from wave_sim2d.geometry import prepare_scene
from wave_sim2d.wave_simulation import WaveSimulator2D
import wave_sim2d

def main(output):
 torch.set_num_threads(1);rows=[];g=Grid(192,192,.25,.125,0)
 if not torch.backends.mps.is_available():raise RuntimeError('Native MPS comparison requires MPS.')
 for profile in ['point','line','uniform','gaussian']:
  for mode in ['continuous','pulse']:
   source=Source((24,24),end=(24,28) if profile=='line' else None,profile=profile,aperture=20,angle=np.pi/6,time=SourceTime(mode,8,4),phase=.3)
   scene=prepare_scene(g,sources=[source]);a=WaveSimulator2D.from_scene(scene,device='cpu');b=WaveSimulator2D.from_scene(scene,device='mps')
   largest=0.;previous=0
   for count in [1,64,65,80,96,160,256]:
    a.step(count-previous);b.step(count-previous);previous=count
    av=a.snapshot();bv=b.snapshot();den=np.linalg.norm(av);err=float(np.linalg.norm(av-bv)/den) if den else float(np.linalg.norm(bv))
    largest=max(largest,err);assert a.steps==b.steps and a.t==b.t and a.source_statuses()==b.source_statuses()
   expected=a.snapshot();a.reset();b.reset();assert a.t==b.t==0 and a.source_statuses()==b.source_statuses()==('Waiting',)
   a.step(256);b.step(256);assert np.array_equal(a.snapshot(),expected)
   err=float(np.linalg.norm(expected-b.snapshot())/np.linalg.norm(expected));largest=max(largest,err)
   rows.append({'profile':profile,'mode':mode,'largest_relative_l2':largest,'steps':256,'source_buffer_bytes':scene.source_buffer_bytes,'passed':largest<=1e-3})
   print(rows[-1],flush=True)
 root=Path(wave_sim2d.__file__).parent
 result={'engine_version':wave_sim2d.__version__,'platform':platform.platform(),'mps_available':True,'cases':rows,'passed':all(r['passed'] for r in rows),
         'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))}}
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n')
 assert result['passed']
if __name__=='__main__':main(Path(sys.argv[1]))
