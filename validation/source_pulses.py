"""Pulse fields against independent retarded 2D Green and angular references."""
import argparse,hashlib,json,math,platform,time
from pathlib import Path
import numpy as np
import torch
from source_qualification import ROOT,angular_reference,sampler,waveform_reference
from wave_sim2d import __version__
from wave_sim2d.config import Grid,Source,SourceTime
from wave_sim2d.geometry import prepare_scene
from wave_sim2d.wave_simulation import WaveSimulator2D


def green_reference(radii,source,times,order):
    """G_2D=H(t-r)/(2*pi*sqrt(t²-r²)); t-r*cosh(v) substitution removes its singularity."""
    nodes,weights=np.polynomial.legendre.leggauss(order)
    output=np.zeros((len(times),len(radii)))
    for i,t in enumerate(times):
        elapsed=t-source.time.start_time
        for j,r in enumerate(radii):
            if elapsed<=r:continue
            maximum=np.arccosh(elapsed/r)
            v=(nodes+1)*maximum/2
            tau=elapsed-r*np.cosh(v)
            active=(tau>0)&(tau<source.time.duration)
            value=np.where(active,np.sin(source.omega*tau+source.phase)*np.sin(np.pi*tau/source.time.duration)**2,0)
            output[i,j]=source.amplitude*maximum/(4*np.pi)*(value@weights)
    return output


def local_reference(r,s,source,times,order):
    if source.profile=='point':return green_reference(np.sqrt(r*r+s*s),source,times,order)
    nodes,weights=np.polynomial.legendre.leggauss(order//2)
    length=math.dist(source.start,source.end)
    positions=(nodes+1)*length/2-length/2
    distances=np.sqrt(r[:,None]**2+(s[:,None]-positions)**2)
    values=green_reference(distances.ravel(),source,times,order).reshape(len(times),len(r),len(nodes))
    return (values*weights).sum(axis=-1)*length/2


def run(policy,profile,dx,duration,phase,degrees):
    if profile in ('uniform','gaussian'):
        case=policy[profile];size=case['domain'];center=tuple(case['center'])
    else:size=32.;center=(12.,16.)
    g=Grid(round(size/dx),round(size/dx),dx,dx*.5,0)
    source=Source(center,end=(center[0],center[1]+4) if profile=='line' else None,profile=profile,
                  time=SourceTime('pulse',8,duration),phase=phase,aperture=40,waist_radius=4,angle=math.radians(degrees))
    # Local line references use its midpoint as the physical origin.
    origin=source if profile!='line' else Source((center[0],center[1]+2))
    rr=np.array([3.,5.,7.]);ss=np.zeros(3)
    sample=sampler(g,origin,rr,ss)
    sim=WaveSimulator2D.from_scene(prepare_scene(g,sources=[source]),device='cpu')
    count=round(24/g.dt);times=np.arange(count+1)*g.dt;actual=[]
    begin=time.perf_counter()
    for step in range(count+1):
        actual.append(sample(sim.u.numpy()))
        if step<count:sim.step()
    actual=np.asarray(actual)
    if profile in ('point','line'):
        ref=local_reference(rr,ss,source,times,256);coarse=local_reference(rr,ss,source,times,128)
    else:
        ref=waveform_reference(rr,ss,source,times,1024);coarse=waveform_reference(rr,ss,source,times,512)
    refinement=float(np.linalg.norm(ref-coarse)/np.linalg.norm(ref))
    error=float(np.linalg.norm(actual-ref)/np.linalg.norm(ref))
    def centroids(values):
        squares=values**2
        return (squares*times[:,None]).sum(axis=0)/squares.sum(axis=0)
    centroid=float(np.max(abs(centroids(actual)-centroids(ref))))
    result={'profile':profile,'angle_degrees':degrees,'dx':dx,'duration':duration,'phase':phase,
            'waveform_relative_l2':error,'centroid_error':centroid,'reference_refinement_l2':refinement,
            'steps':sim.steps,'elapsed_seconds':time.perf_counter()-begin,
            'passed':error<=policy['limits']['pulse_waveform_l2'] and centroid<=policy['limits']['pulse_centroid_error'] and refinement<=policy['reference']['relative_refinement_limit']}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',choices=['point','line','uniform','gaussian'],required=True)
    p.add_argument('--spacing',type=float,required=True);p.add_argument('--duration',type=float,default=8);p.add_argument('--phase',type=float,default=.3)
    p.add_argument('--angle',type=float,default=0);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(1);policy_path=ROOT/'validation/v02-sources-v1.json';policy=json.loads(policy_path.read_text())
    paths=[policy_path,Path(__file__),ROOT/'validation/source_qualification.py']+sorted((ROOT/'wave_sim2d').glob('*.py'))
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    result=run(policy,args.profile,args.spacing,args.duration,args.phase,args.angle)
    report={'engine_version':__version__,'platform':platform.platform(),'policy':policy,'source_sha256':hashes,'case':result,'passed':result['passed'],
            'sources_unchanged_during_run':all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in hashes.items())}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(result),flush=True)
    return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
