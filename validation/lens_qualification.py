"""Frozen A02-04 lens reference and matched scalar wave qualification.

Reference contains/area fractions do not call the production lens contour.
"""
import argparse,hashlib,json,math,platform,time
from pathlib import Path
import numpy as np
import torch
from helmholtz_volume import VolumePotential,grid_cells,area_fraction,evaluate_scattered,disk_plane_reference

ROOT=Path(__file__).resolve().parent


def serial(field):return {'real':np.asarray(field).real.tolist(),'imag':np.asarray(field).imag.tolist()}
def array(field):return np.asarray(field['real'])+1j*np.asarray(field['imag'])
def error(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def probes(policy):
    return np.array([(x,y) for x in policy['probes_x'] for y in np.linspace(*policy['probes_y'],policy['profile_samples'])])


def reference(policy):
    c=policy;ref=c['reference'];k=2*np.pi/c['wavelength'];cx,cy=c['geometry']['centre'];h=c['geometry']['aperture']/2;t=c['geometry']['thickness'];n=c['geometry']['index']
    result={'cylinder':[],'lenses':[]};cal=ref['cylinder']
    for dx in ref['spacings']:
        r=cal['radius'];xx,yy=grid_cells((-r,r,-r,r),dx)
        frac=area_fraction(xx,yy,dx,lambda x,y:x*x+y*y<r*r,ref['subcells'])
        contrast=k*k*(cal['index']**2-1)*frac;v=VolumePotential(xx.shape,dx,k)
        u,solve=v.solve(contrast,np.exp(-1j*k*xx),rtol=ref['gmres_rtol'],maxiter=ref['maxiter'])
        angles=np.arange(cal['angles'])*2*np.pi/cal['angles']
        p=np.concatenate([np.column_stack((r*np.cos(angles),r*np.sin(angles))) for r in cal['probe_radii']])
        actual=np.exp(-1j*k*p[:,0])+evaluate_scattered(p,xx,yy,contrast*u,dx,k)
        exact=[disk_plane_reference(p,cal['radius'],cal['index'],k,m) for m in cal['modes']]
        result['cylinder'].append({'spacing':dx,**solve,'relative_l2':error(actual,exact[-1]),'series_refinement':error(exact[0],exact[1])})
        print('Cylinder',dx,result['cylinder'][-1]['relative_l2'],flush=True)
    p=probes(c);phase=-1j*np.exp(1j*(c['phase']-k*c['start_time']))
    for radii in c['geometry']['radii']:
        rows=[]
        for dx,sub in [(d,ref['subcells']) for d in ref['spacings']]+[(ref['spacings'][-1],ref['subcell_refinement'])]:
            r1,r2=radii
            # Independent analytic branches, used only by this frequency-domain reference.
            def sag(r,b):return b*b/(r+np.copysign(np.sqrt(r*r-b*b),r))
            e1,e2=-t/2+sag(r1,h),t/2+sag(r2,h)
            xx,yy=grid_cells((cx+min(-t/2,e1),cx+max(t/2,e2),cy-h,cy+h),dx)
            if xx.size>ref['max_cells']:raise ValueError('Reference cell budget exceeded')
            def contains(x,y):
                b=y-cy;safe=np.clip(b,-h,h)
                return (abs(b)<=h)&(x-cx>=-t/2+sag(r1,safe))&(x-cx<=t/2+sag(r2,safe))
            frac=area_fraction(xx,yy,dx,contains,sub);contrast=k*k*(n*n-1)*frac
            incident=phase*np.exp(-1j*k*(xx-c['source_centre'][0]))
            v=VolumePotential(xx.shape,dx,k);u,solve=v.solve(contrast,incident,rtol=ref['gmres_rtol'],maxiter=ref['maxiter'])
            actual=phase*np.exp(-1j*k*(p[:,0]-c['source_centre'][0]))+evaluate_scattered(p,xx,yy,contrast*u,dx,k)
            rows.append({'spacing':dx,'subcells':sub,'shape':list(xx.shape),**solve,'field':serial(actual)})
            print('Lens reference',radii,dx,sub,solve,flush=True)
        result['lenses'].append({'radii':radii,'rows':rows,'grid_change_l2':error(array(rows[1]['field']),array(rows[2]['field'])),
                                 'subcell_change_l2':error(array(rows[2]['field']),array(rows[3]['field']))})
    limits=c['limits'];result['passed']=bool(result['cylinder'][-1]['relative_l2']<=limits['cylinder_l2'] and
        all(l['grid_change_l2']<=limits['reference_grid_l2'] and l['subcell_change_l2']<=limits['reference_geometry_l2'] and
            all(r['relative_residual']<=limits['reference_residual'] for r in l['rows']) for l in result['lenses']))
    return result


def production_case(c,radii,dx,*,half_dt=False,larger=False,late=False):
    from wave_sim2d.config import Grid,Source,SourceTime
    from wave_sim2d.geometry import prepare_scene
    from wave_sim2d.lenses import Lens,LensSurface
    from wave_sim2d.wave_simulation import WaveSimulator2D
    domain=c['larger_domain'] if larger else c['domain'];shift=np.array(c['larger_shift'] if larger else [0,0])
    centre=np.array(c['geometry']['centre'])+shift;start=np.array(c['source_centre'])+shift
    grid=Grid(round(domain[0]/dx),round(domain[1]/dx),dx,dx*c['courant']/(2 if half_dt else 1),c['border_width'],c['border_rate'])
    lens=Lens(*map(float,centre),aperture=c['geometry']['aperture'],thickness=c['geometry']['thickness'],
              front=LensSurface('spherical',radii[0]),back=LensSurface('spherical',radii[1]),refractive_index=c['geometry']['index'])
    source=Source(tuple(map(float,start)),wavelength=c['wavelength'],amplitude=c['amplitude'],phase=c['phase'],profile='uniform',
                  time=SourceTime(start_time=c['start_time']),aperture=c['source_aperture'])
    scene=prepare_scene(grid,[lens],sources=[source]);sim=WaveSimulator2D.from_scene(scene,device='cpu')
    p=probes(c)+shift;ij=p/dx-.5;base=np.floor(ij).astype(int);frac=ij-base
    indices=[];weights=[]
    for y in (0,1):
        for x in (0,1):
            indices.append(torch.as_tensor((base[:,1]+y)*grid.nx+base[:,0]+x))
            weights.append(torch.as_tensor((frac[:,0] if x else 1-frac[:,0])*(frac[:,1] if y else 1-frac[:,1]),dtype=torch.float32))
    begin,end=c['window_sensitivity'] if late else c['window'];total=np.zeros(len(p),complex);weight=0.
    for step in range(1,round(end/grid.dt)+1):
        sim.step()
        overlap=max(0.,min(sim.t,end)-max(sim.t-grid.dt,begin))
        if overlap:
            flat=sim.u.flatten();u=sum(flat[i]*w for i,w in zip(indices,weights)).numpy()
            total+=2*overlap/(end-begin)*u*np.exp(-2j*np.pi/c['wavelength']*sim.t);weight+=overlap
    return {'spacing':dx,'dt':grid.dt,'domain':domain,'shift':shift.tolist(),'window':[begin,end],
            'integrated_time':weight,'source_buffer_bytes':scene.source_buffer_bytes,'field':serial(total)}


def production(c,ref):
    if not ref['passed']:return {'passed':False,'blocked':'Independent volume reference has not passed its prerequisite gates.'}
    result={'lenses':[]};limits=c['limits']
    for lens in ref['lenses']:
        radii=lens['radii'];reference_field=array(lens['rows'][-1]['field']);rows=[]
        cases=[('coarse',c['spacings'][0],{}),('fine',c['spacings'][1],{}),('half_dt',c['spacings'][0],{'half_dt':True}),
               ('larger_domain',c['spacings'][0],{'larger':True}),('later_window',c['spacings'][0],{'late':True})]
        for name,dx,kw in cases:
            print('Production',radii,name,flush=True);row=production_case(c,radii,dx,**kw)
            row.update(name=name,reference_l2=error(array(row['field']),reference_field));rows.append(row)
        fields=[array(r['field']) for r in rows]
        metrics={'coarse_reference_l2':rows[0]['reference_l2'],'fine_reference_l2':rows[1]['reference_l2'],
                 'grid_l2':error(fields[0],fields[1]),'dt_l2':error(fields[2],fields[0]),
                 'domain_l2':error(fields[3],fields[0]),'window_l2':error(fields[4],fields[0])}
        gates={k:v<=limits['fdtd_reference_l2' if 'reference' in k else 'fdtd_grid_l2' if k=='grid_l2' else k] for k,v in metrics.items()}
        result['lenses'].append({'radii':radii,'rows':rows,'metrics':metrics,'gates':gates,'passed':all(gates.values())})
    result['passed']=all(l['passed'] for l in result['lenses']);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--reference',type=Path)
    args=parser.parse_args();policy_path=ROOT/'v02-lenses-v1.json';c=json.loads(policy_path.read_text());torch.set_num_threads(1)
    files=list((ROOT.parent/'wave_sim2d').glob('*.py'))+[Path(__file__),policy_path,ROOT/'helmholtz_volume.py']
    hashes={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files};started=time.monotonic()
    ref=json.loads(args.reference.read_text())['reference'] if args.reference else reference(c)
    output={'policy':c['id'],'policy_sha256':hashlib.sha256(policy_path.read_bytes()).hexdigest(),'reference':ref,
            'source_sha256':hashes,'platform':platform.platform(),'engine_version':__import__('wave_sim2d').__version__}
    # Save the independent prerequisite before any time-domain comparisons.
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(output,indent=2)+'\n')
    if args.reference:
        origin=json.loads(args.reference.read_text());output['reference_origin']={'path':str(args.reference),'sha256':hashlib.sha256(args.reference.read_bytes()).hexdigest(),'source_sha256':origin['source_sha256']}
    output['production']=production(c,ref);output['elapsed_seconds']=time.monotonic()-started
    output['sources_unchanged_during_run']=all(hashlib.sha256((ROOT.parent/k).read_bytes()).hexdigest()==v for k,v in hashes.items())
    output['passed']=ref['passed'] and output['production']['passed'] and output['sources_unchanged_during_run']
    args.output.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps({'reference_passed':ref['passed'],'production_passed':output['production']['passed']}))
    return 0 if output['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
