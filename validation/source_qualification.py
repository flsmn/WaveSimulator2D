"""Product source qualification, independent scalar angular reference and provenance."""
import argparse
from dataclasses import replace
import hashlib,json,math,platform,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from scipy.integrate import simpson
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wave_sim2d import __version__
from wave_sim2d.config import Grid,Source,SourceTime
from wave_sim2d.geometry import prepare_scene
from wave_sim2d.wave_simulation import WaveSimulator2D


def angular_reference(r,s,wavelength,waist,intervals=1024):
    """Independent full propagating ky spectrum, not the runtime's Gauss nodes."""
    k=2*np.pi/wavelength
    q=np.linspace(-k,k,intervals+1)
    # Simpson weights integrated explicitly so the same reference can evaluate
    # different analytic functions without constructing a time×space history.
    weights=np.ones(intervals+1);weights[1:-1:2]=4;weights[2:-1:2]=2
    weights*=2*k/(3*intervals)*waist/(2*np.sqrt(np.pi))*np.exp(-(q*waist/2)**2)
    delay=np.asarray(r)[...,None]*np.sqrt(np.maximum(0,1-(q/k)**2))+np.asarray(s)[...,None]*(q/k)
    return delay,weights


def complex_reference(r,s,source,window,intervals):
    delay,weights=angular_reference(r,s,source.wavelength,source.waist_radius,intervals)
    omega=source.omega;start=source.time.start_time
    lo=np.maximum(window[0]-start,delay);hi=window[1]-start
    span=np.maximum(hi-lo,0.)
    # Exact temporal projection of Im(exp(i*(omega*(t-start-delay)+phase))).
    integral=np.where(hi>lo,(np.exp(-2j*omega*hi)-np.exp(-2j*omega*lo))/(-2j*omega),0.)
    value=(np.exp(-1j*omega*delay)*span-np.exp(1j*omega*delay-2j*source.phase)*integral)/(window[1]-window[0])
    return value@weights


def waveform_reference(r,s,source,times,intervals=1024):
    if source.profile=='gaussian':delay,weights=angular_reference(np.asarray(r),np.asarray(s),source.wavelength,source.waist_radius,intervals)
    else:delay=np.asarray(r)[...,None];weights=np.ones(1)
    result=[]
    for t in times:
        tau=t-source.time.start_time-delay
        active=tau>=0 if source.time.mode=='continuous' else (tau>0)&(tau<source.time.duration)
        signal=np.sin(source.omega*tau+source.phase)
        if source.time.mode=='pulse':signal*=np.sin(np.pi*tau/source.time.duration)**2
        result.append(source.amplitude*(np.where(active,signal,0.)@weights))
    return np.array(result)


def coordinates(grid,source):
    y,x=np.indices(grid.shape,dtype=np.float32)
    x=(x+.5)*grid.dx-source.start[0];y=(y+.5)*grid.dx-source.start[1]
    c,s=math.cos(source.angle),math.sin(source.angle)
    return c*x+s*y,-s*x+c*y


def sampler(grid,source,r,s):
    c,ss=math.cos(source.angle),math.sin(source.angle)
    x=source.start[0]+c*r-ss*s;y=source.start[1]+ss*r+c*s
    gx=x/grid.dx-.5;gy=y/grid.dx-.5;ix=np.floor(gx).astype(int);iy=np.floor(gy).astype(int)
    fx=gx-ix;fy=gy-iy
    indices=np.stack([iy*grid.nx+ix,iy*grid.nx+ix+1,(iy+1)*grid.nx+ix,(iy+1)*grid.nx+ix+1])
    weights=np.stack([(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy])
    return lambda field:(field.ravel()[indices]*weights).sum(axis=0)


def radius(profile,axis):
    magnitude=np.abs(profile);peak=np.argmax(magnitude);level=magnitude[peak]/math.e
    left=np.where(magnitude[:peak]<level)[0];right=np.where(magnitude[peak+1:]<level)[0]
    if not len(left) or not len(right):raise ValueError('Profile does not contain both 1/e crossings.')
    a=left[-1];b=peak+1+right[0]
    xleft=np.interp(level,magnitude[a:a+2],axis[a:a+2])
    xright=np.interp(level,magnitude[b-1:b+1][::-1],axis[b-1:b+1][::-1])
    return (xright-xleft)/2


def field_case(policy,profile,dx,degrees,*,courant=None,domain=None,aperture=None):
    case=policy[profile];size=domain or case['domain'];center=case['center'] if domain is None else [size/2,size/2]
    g=Grid(round(size/dx),round(size/dx),dx,dx*(courant or policy['courant']),0)
    source=Source(tuple(center),profile=profile,angle=math.radians(degrees),phase=policy['phase'],
                  time=SourceTime('continuous',policy['start_time']),aperture=aperture or case.get('aperture',12),waist_radius=case.get('waist_radius',4))
    sim=WaveSimulator2D.from_scene(prepare_scene(g,sources=[source]),device='cpu')
    r,s=coordinates(g,source);lo,hi=policy['probe_normal'];a,b=policy['probe_transverse']
    forward=(r>=lo)&(r<=hi)&(s>=a)&(s<=b);backward=(r<=-lo)&(r>=-hi)&(s>=a)&(s<=b)
    gyroi=forward[1:-1,1:-1]
    roi=np.flatnonzero(gyroi);del gyroi
    error=norm=fwd=back=gxx=gxy=gyy=0.
    if profile=='gaussian':
        axis=np.linspace(*case['profile_transverse'],case['profile_samples'])
        pr,ps=np.meshgrid(case['profile_normal'],axis,indexing='ij')
        sample=sampler(g,source,pr,ps);accum=np.zeros(pr.shape,dtype=np.complex128)
        window=case['profile_window']
    begin=time.perf_counter()
    for step in range(round(case['end_time']/g.dt)+1):
        field=sim.u.numpy();t=sim.t
        vals=field[forward];fwd+=float(np.sum(vals*vals));back+=float(np.sum(field[backward]**2))
        if profile=='uniform':
            tau=t-source.time.start_time-r[forward]
            ref=np.where(tau>=0,np.sin(source.omega*tau+source.phase),0)
            error+=float(np.sum((vals-ref)**2));norm+=float(np.sum(ref*ref))
        # Use only the small ROI for orientation, without full gradient grids.
        iy,ix=np.unravel_index(roi,(g.ny-2,g.nx-2));iy=iy+1;ix=ix+1
        gx=field[iy,ix+1]-field[iy,ix-1];gy=field[iy+1,ix]-field[iy-1,ix]
        gxx+=float(gx@gx);gxy+=float(gx@gy);gyy+=float(gy@gy)
        if profile=='gaussian' and window[0]-1e-9<=t<=window[1]+1e-9:
            endpoint=abs(t-window[0])<1e-9 or abs(t-window[1])<1e-9
            accum+=sample(field)*np.exp(-1j*(source.omega*(t-source.time.start_time)+source.phase))*g.dt*(.5 if endpoint else 1.)
        if step<round(case['end_time']/g.dt):sim.step()
    measured=.5*math.degrees(math.atan2(2*gxy,gxx-gyy))
    result={'profile':profile,'dx':dx,'courant':g.dt/dx,'angle_degrees':degrees,'domain':size,'aperture':source.aperture,
            'steps':sim.steps,'backward_to_forward_rms':math.sqrt(back/fwd),'angle_error_degrees':abs(measured-degrees),
            'source_buffer_bytes':sim._source_specs[0].buffer_bytes,'elapsed_seconds':time.perf_counter()-begin}
    limits=policy['limits'];checks=[result['backward_to_forward_rms']<=limits['backward_to_forward_rms'],result['angle_error_degrees']<=limits['angle_error_degrees']]
    if profile=='uniform':
        result['field_relative_l2']=math.sqrt(error/norm);checks.append(result['field_relative_l2']<=limits['uniform_field_l2'])
    else:
        actual=accum*(2j/(window[1]-window[0]))
        coarse=complex_reference(pr,ps,source,window,policy['reference']['intervals'][0])
        ref=complex_reference(pr,ps,source,window,policy['reference']['intervals'][1])
        result['reference_refinement_l2']=float(np.linalg.norm(ref-coarse)/np.linalg.norm(ref))
        result['complex_profile_l2']=float(np.linalg.norm(actual-ref)/np.linalg.norm(ref))
        result['peak_absolute_error']=float(np.max(np.abs(np.max(abs(actual),axis=1)-np.max(abs(ref),axis=1))))
        result['radius_relative_error']=float(max(abs(radius(x,axis)/radius(y,axis)-1) for x,y in zip(actual,ref)))
        result['radii_actual']=[radius(x,axis) for x in actual];result['radii_reference']=[radius(x,axis) for x in ref]
        checks.extend([result['reference_refinement_l2']<=policy['reference']['relative_refinement_limit'],result['complex_profile_l2']<=limits['gaussian_complex_l2'],
                       result['peak_absolute_error']<=limits['gaussian_peak_absolute_error'],result['radius_relative_error']<=limits['gaussian_radius_relative_error']])
    result['passed']=bool(all(checks));return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--profile',choices=['uniform','gaussian'],default='uniform');parser.add_argument('--spacing',type=float)
    parser.add_argument('--angle',type=float);parser.add_argument('--courant',type=float);parser.add_argument('--domain',type=float);parser.add_argument('--aperture',type=float)
    args=parser.parse_args();policy_path=ROOT/'validation/v02-sources-v1.json';policy=json.loads(policy_path.read_text())
    torch.set_num_threads(1)
    paths=[policy_path,Path(__file__)]+sorted((ROOT/'wave_sim2d').glob('*.py'))
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    cases=[]
    for degrees in [args.angle] if args.angle is not None else policy['angles_degrees']:
        for dx in [args.spacing] if args.spacing else policy['spacings']:
            result=field_case(policy,args.profile,dx,degrees,courant=args.courant,domain=args.domain,aperture=args.aperture)
            cases.append(result);print(json.dumps(result),flush=True)
            report={'policy':policy,'engine_version':__version__,'device':'cpu','platform':platform.platform(),'source_sha256':hashes,'cases':cases,'passed':all(c['passed'] for c in cases)}
            report['sources_unchanged_during_run']=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
            args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
