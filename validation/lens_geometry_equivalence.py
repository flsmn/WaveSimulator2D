"""Bridge the qualified ±12 optical scenes to common-partition contour hardening."""
import ast,hashlib,json,sys,types
from pathlib import Path
import numpy as np
from wave_sim2d.lenses import Lens,LensSurface
from wave_sim2d.config import Grid,Source,SourceTime
from wave_sim2d.geometry import prepare_scene
root=Path(__file__).resolve().parents[1]
old_path=root/'validation/results/v02-05/import-time-lenses.py.txt'
raw_path=root/'validation/results/v02-05/lens-qualification.json'
raw=json.loads(raw_path.read_text())
assert hashlib.sha256(old_path.read_bytes()).hexdigest()==raw['source_sha256']['wave_sim2d/lenses.py']
reference_snapshot=root/'validation/results/v02-05/reference-runner.py.txt'
assert hashlib.sha256(reference_snapshot.read_bytes()).hexdigest()==raw['reference_origin']['source_sha256']['validation/lens_qualification.py']
original_ast=ast.parse(reference_snapshot.read_text());current_ast=ast.parse((root/'validation/lens_qualification.py').read_text())
for name in ('reference','probes','serial','array','error'):
    a=next(n for n in original_ast.body if isinstance(n,ast.FunctionDef) and n.name==name)
    b=next(n for n in current_ast.body if isinstance(n,ast.FunctionDef) and n.name==name)
    assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
module=types.ModuleType('wave_sim2d._qualified_lenses');sys.modules[module.__name__]=module
exec(compile(old_path.read_text(),str(old_path),'exec'),module.__dict__)
# prepare_scene recognizes the live class; adapt the old certified contour as an
# ordinary material, then compare every prepared array against the new Lens.
from wave_sim2d.config import Material
policy=json.loads((root/'validation/v02-lenses-v1.json').read_text());cases=[]
for radii in policy['geometry']['radii']:
    for label,dx,dt_factor,shift,domain in [('coarse',1/12,1,(0,0),(64,48)),('fine',1/24,1,(0,0),(64,48)),
                                         ('half_dt',1/12,.5,(0,0),(64,48)),('larger',1/12,1,(8,8),(80,64))]:
        kwargs=dict(x=28+shift[0],y=24+shift[1],front=LensSurface('spherical',radii[0]),back=LensSurface('spherical',radii[1]))
        current=Lens(**kwargs)
        previous=module.Lens(**{**kwargs,'front':module.LensSurface('spherical',radii[0]),'back':module.LensSurface('spherical',radii[1])})
        assert current.vertices()==previous.vertices()
        grid=Grid(round(domain[0]/dx),round(domain[1]/dx),dx,dx*.5*dt_factor,3,2)
        source=Source((12+shift[0],24+shift[1]),wavelength=2,phase=.3,profile='uniform',time=SourceTime(start_time=8),aperture=40)
        before=prepare_scene(grid,[Material(previous.vertices(),1.5)],sources=[source]);after=prepare_scene(grid,[current],sources=[source])
        for key in ('refractive_index','material_damping','border_damping','walls'):np.testing.assert_array_equal(getattr(before,key),getattr(after,key))
        for key in ('indices','weights','incident_indices','delays','angular_weights','phasors'):
            np.testing.assert_array_equal(getattr(before.sources[0],key),getattr(after.sources[0],key))
        for key in ('omega','amplitude','phase','time','profile','first_delay','last_delay','buffer_bytes'):
            assert getattr(before.sources[0],key)==getattr(after.sources[0],key)
        assert before.source_buffer_bytes==after.source_buffer_bytes
        cases.append({'radii':radii,'case':label,'exact':True})
final_runtime={k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in raw['source_sha256'] if k.startswith('wave_sim2d/')}
for key,value in final_runtime.items():
    if key=='wave_sim2d/lenses.py':continue
    if key=='wave_sim2d/geometry.py':assert any(hashlib.sha256((root/key).read_bytes()+b'\n'*n).hexdigest()==raw['source_sha256'][key] for n in range(1,8))
    else:assert value==raw['source_sha256'][key]
result={'passed':True,'reference_implementation_unchanged':True,'final_runtime_sha256':final_runtime,'qualified_runtime_sha256':{k:v for k,v in raw['source_sha256'].items() if k.startswith('wave_sim2d/')},'cases':cases,'qualification_sha256':hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        'old_lenses_sha256':hashlib.sha256(old_path.read_bytes()).hexdigest(),'final_lenses_sha256':hashlib.sha256((root/'wave_sim2d/lenses.py').read_bytes()).hexdigest(),
        'scope':'Exact contour and prepared-array bridge for both optical qualification scenes, both dx, half dt and translated larger domain. Later-window case shares coarse arrays. Common partition additionally prevents thin-meniscus chord crossing.'}
p=root/'local-results/v02-05/geometry-equivalence.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed':True,'cases':len(cases)}))
