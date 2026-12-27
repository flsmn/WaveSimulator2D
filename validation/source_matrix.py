"""Run the frozen production pulse matrix with incremental retained results."""
import argparse,hashlib,json,platform
from pathlib import Path
import torch
from source_pulses import ROOT,run
from wave_sim2d import __version__


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',choices=['local','uniform','gaussian'],required=True)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 pulse_path=ROOT/'validation/v02-pulses-v1.json';policy_path=ROOT/'validation/v02-sources-v1.json'
 pulse=json.loads(pulse_path.read_text());policy=json.loads(policy_path.read_text());torch.set_num_threads(1)
 paths=[pulse_path,policy_path,Path(__file__),ROOT/'validation/source_pulses.py',ROOT/'validation/source_qualification.py']+sorted((ROOT/'wave_sim2d').glob('*.py'))
 hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
 cases=[];profiles=['point','line'] if a.group=='local' else [a.group]
 for profile in profiles:
  for spec in pulse['cases']:
   for phase in pulse['phases']:
    for dx in spec['spacings']:
     result=run(policy,profile,dx,spec['duration'],phase,pulse['local_angle_degrees'] if profile in ['point','line'] else pulse['beam_angle_degrees'])
     cases.append(result);print(json.dumps(result),flush=True)
     report={'engine_version':__version__,'platform':platform.platform(),'policy':pulse,'source_policy':policy,'source_sha256':hashes,'cases':cases,'passed':all(c['passed'] for c in cases),
             'sources_unchanged_during_run':all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in hashes.items())}
     a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
 return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
