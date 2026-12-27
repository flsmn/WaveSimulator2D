"""Prove numerical equivalence across the final allocation-admission hardening.

Pass --before-directory containing the exact pre-hardening geometry.py/sources.py.
The selected reconstruction patch preserves these two import-time source hashes.
"""
import argparse,dataclasses,hashlib,importlib,importlib.util,json,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--before-directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(1);cases=[]
 with tempfile.TemporaryDirectory() as temporary:
  package=Path(temporary)/'wave_sim2d_before';shutil.copytree(ROOT/'wave_sim2d',package,ignore=shutil.ignore_patterns('__pycache__'))
  for name in ['geometry.py','sources.py']:shutil.copyfile(a.before_directory/name,package/name)
  spec=importlib.util.spec_from_file_location('wave_sim2d_before',package/'__init__.py',submodule_search_locations=[str(package)])
  module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
  pairs=[]
  for prefix in ['wave_sim2d_before','wave_sim2d']:
   pairs.append([importlib.import_module(prefix+'.'+name) for name in ['config','geometry','wave_simulation']])
  def compare(profile,mode,dx,angle,duration,phase,domain,center,aperture=40,courant=.5):
   scenes=[]
   for config,geometry,solver in pairs:
    source=config.Source(center,end=(center[0],center[1]+4) if profile=='line' else None,
                         profile=profile,time=config.SourceTime(mode,8,duration),angle=angle,phase=phase,aperture=aperture)
    g=config.Grid(round(domain/dx),round(domain/dx),dx,dx*courant,0)
    scenes.append(geometry.prepare_scene(g,sources=[source]))
   before,after=scenes
   for name in ['refractive_index','material_damping','border_damping','walls']:
    assert np.array_equal(getattr(before,name),getattr(after,name)),name
   for field in dataclasses.fields(before.sources[0]):
    x,y=getattr(before.sources[0],field.name),getattr(after.sources[0],field.name)
    if isinstance(x,np.ndarray):assert np.array_equal(x,y),(profile,field.name)
    elif dataclasses.is_dataclass(x):assert dataclasses.asdict(x)==dataclasses.asdict(y)
    else:assert x==y,(profile,field.name)
   assert before.warnings==after.warnings and before.source_buffer_bytes==after.source_buffer_bytes
   cases.append({'profile':profile,'mode':mode,'dx':dx,'angle':angle,'duration':duration,'phase':phase,'domain':domain,'courant':courant,'identical':True})
  for profile in ['uniform','gaussian']:
   for dx in [1/12,1/24]:
    for angle in [0.,np.pi/6]:compare(profile,'continuous',dx,angle,8,.3,64 if profile=='uniform' else 80,(24,32) if profile=='uniform' else (24,40))
  for profile in ['point','line','uniform','gaussian']:
   for duration,spacings in [(8,[1/12,1/24]),(4,[1/18,1/36])]:
    for phase in [.3,.3+np.pi/2]:
     for dx in spacings:
      domain=32 if profile in ['point','line'] else 64 if profile=='uniform' else 80
      center=(12,16) if profile in ['point','line'] else (24,32) if profile=='uniform' else (24,40)
      compare(profile,'pulse',dx,0. if profile in ['point','line'] else np.pi/6,duration,phase,domain,center)
  for profile in ['point','line','uniform','gaussian']:
   for mode in ['continuous','pulse']:compare(profile,mode,.25,np.pi/6,4,.3,48,(24,24),aperture=20)
  for profile in ['uniform','gaussian']:
   for angle in [0.,np.pi/6]:compare(profile,'continuous',1/12,angle,8,.3,64 if profile=='uniform' else 80,(24,32) if profile=='uniform' else (24,40),courant=.25)
  for angle in [0.,np.pi/6]:compare('uniform','continuous',1/12,angle,8,.3,96,(48,48),aperture=80)
 before_hash={f'wave_sim2d/{name}':hashlib.sha256((a.before_directory/name).read_bytes()).hexdigest() for name in ['geometry.py','sources.py']}
 result={'scope':'Preallocation admission, line sample streaming and cardinal-axis normalization were hardened. Every prepared array/scalar is exactly identical for the 40 field/pulse, eight backend and six sensitivity configurations; solver/config/temporal code is unchanged.',
         'before_sha256':before_hash,'final_runtime_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'wave_sim2d').glob('*.py'))},'cases':cases,'passed':True}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print('54 configurations: bitwise prepared-data equivalence passed.')
if __name__=='__main__':main()
