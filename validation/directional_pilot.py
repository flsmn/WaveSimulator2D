"""Validation-only scalar TF/SF commutator, using the unmodified production step.

No runtime source API or alternate solver is introduced. See docs/V02_SOURCE_PILOT.md.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wave_sim2d.wave_simulation import WaveSimulator2D

ROOT = Path(__file__).resolve().parents[1]


def signal(tau, wavelength, duration=None, phase=0.0):
    """Retarded carrier and envelope; force is exactly zero outside a pulse."""
    tau = np.asarray(tau)
    carrier = np.sin(2*np.pi*tau/wavelength + phase)
    if duration is None:
        return np.where(tau > 0, carrier, 0.)
    active = (tau > 0) & (tau < duration)
    return np.where(active, carrier*np.sin(np.pi*tau/duration)**2, 0.)


def crossing_links(shape, dx, center, angle, aperture):
    """Directed stencil links i->j crossing H; both sides and diagonals matter."""
    y, x = np.indices(shape)
    x, y = (x+.5)*dx-center[0], (y+.5)*dx-center[1]
    c, s = math.cos(angle), math.sin(angle)
    normal, tangent = c*x+s*y, -s*x+c*y
    h = normal >= 0
    targets, offsets, factors = [], [], []
    for oy, ox in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
        # No wraparound: only interior target and neighbour pairs.
        iy, ix = np.indices((shape[0]-2, shape[1]-2))
        iy, ix = iy+1, ix+1
        jy, jx = iy+oy, ix+ox
        jump = h[iy, ix].astype(int)-h[jy, jx].astype(int)
        keep = (jump != 0) & (np.abs((tangent[iy,ix]+tangent[jy,jx])/2) < aperture/2)
        weight = .066 if ox and oy else .184
        targets.append((iy[keep]*shape[1]+ix[keep]).ravel())
        offsets.append(normal[jy[keep],jx[keep]])
        factors.append(jump[keep]*weight/(.316*dx**2))
    return np.concatenate(targets), np.concatenate(offsets), np.concatenate(factors), normal, tangent


class PilotSolver(WaveSimulator2D):
    """Add prescribed strip increments after the production recurrence.

    Empty measurements only: the product must insert this before detector sampling.
    This hook never reads or replaces the propagating field.
    """
    def configure_incident(self, policy, angle, duration, amplitude=1.):
        index, self.delays, factors, self.normal, self.tangent = crossing_links(
            self.grid.shape, self.dx, policy['source_center'], angle, policy['aperture'])
        self.link_indices = torch.tensor(index, dtype=torch.int64)
        self.link_factors = torch.tensor(factors*self.dt**2, dtype=torch.float32)
        self.policy, self.duration, self.amplitude = policy, duration, amplitude

    @torch.no_grad()
    def update_field(self):
        incident = self.amplitude*signal(self.t-self.policy['start_time']-self.delays,
                                        self.policy['wavelength'], self.duration, self.policy['phase'])
        increment = self.link_factors*torch.tensor(incident, dtype=torch.float32)
        super().update_field()
        self.u.view(-1).index_add_(0, self.link_indices, increment)


def relative_l2(value, reference):
    denominator = np.linalg.norm(reference)
    if denominator == 0:
        raise ValueError('Empty/zero reference cannot qualify a field.')
    return float(np.linalg.norm(value-reference)/denominator)


def run_case(policy, dx, degrees, mode, *, linearity=False):
    angle = math.radians(degrees)
    size = round(policy['domain']/dx)
    duration = policy['duration'] if mode == 'pulse' else None
    sim = PilotSolver(size, size, device='cpu', dx=dx, dt=dx*policy['courant'])
    sim.configure_incident(policy, angle, duration)
    r, s = sim.normal, sim.tangent
    lo, hi = policy['probe_normal']
    slo, shi = policy['probe_transverse']
    forward = (r >= lo) & (r <= hi) & (s >= slo) & (s <= shi)
    backward = (r <= -lo) & (r >= -hi) & (s >= slo) & (s <= shi)
    # Interior derivative ROI for field-gradient orientation, with a one-cell guard.
    orientation = forward[1:-1,1:-1]
    count = round(policy['end_time']/sim.dt)
    errors, reference_norm, forward_norm, backward_norm = 0., 0., 0., 0.
    gradient_xx = gradient_xy = gradient_yy = 0.
    doubled = reverse = combined = None
    if linearity:
        doubled = PilotSolver(size,size,device='cpu',dx=dx,dt=sim.dt)
        doubled.configure_incident(policy,angle,duration,amplitude=2.)
        reverse = WaveSimulator2D(size,size,device='cpu',dx=dx,dt=sim.dt)
        # Counterpropagating packet starts ahead, crosses r=0 during this run.
        # Set BOTH time levels analytically; no zero-velocity initialization artefact.
        def incoming(t):
            coordinate = r+t-policy.get('counterwave_center',10.)
            return (.4*np.exp(-(coordinate/2)**2-(s/4)**2)*np.sin(2*np.pi*coordinate/2)).astype(np.float32)
        reverse.u.copy_(torch.tensor(incoming(0.)))
        reverse.u_prev.copy_(torch.tensor(incoming(-sim.dt)))
        reverse.u.masked_fill_(reverse.walls,0)
        reverse.u_prev.masked_fill_(reverse.walls,0)
        combined = PilotSolver(size,size,device='cpu',dx=dx,dt=sim.dt)
        combined.configure_incident(policy,angle,duration)
        combined.u.copy_(reverse.u)
        combined.u_prev.copy_(reverse.u_prev)
    scale_error = reverse_error = scale_norm = reverse_norm = 0.
    crossed_reverse_norm = 0.
    for _ in range(count):
        sim.step()
        field = sim.u.numpy()
        ref = signal(sim.t-policy['start_time']-r[forward],policy['wavelength'],duration,policy['phase'])
        errors += float(np.sum((field[forward]-ref)**2))
        reference_norm += float(np.sum(ref**2))
        forward_norm += float(np.sum(field[forward]**2))
        backward_norm += float(np.sum(field[backward]**2))
        gx = (field[1:-1,2:]-field[1:-1,:-2])[orientation]
        gy = (field[2:,1:-1]-field[:-2,1:-1])[orientation]
        gradient_xx += float(gx@gx)
        gradient_xy += float(gx@gy)
        gradient_yy += float(gy@gy)
        if linearity:
            doubled.step(); reverse.step(); combined.step()
            scale_error += float(torch.sum((doubled.u-2*sim.u)**2))
            scale_norm += float(torch.sum((2*sim.u)**2))
            reverse_error += float(torch.sum((combined.u-sim.u-reverse.u)**2))
            reverse_norm += float(torch.sum(reverse.u**2))
            crossed_reverse_norm += float(np.sum(reverse.u.numpy()[backward]**2))
    measured = .5*math.degrees(math.atan2(2*gradient_xy,gradient_xx-gradient_yy))
    result = {
        'dx': dx, 'angle_degrees': degrees, 'mode': mode, 'steps': count,
        'forward_relative_l2': math.sqrt(errors/reference_norm),
        'backward_to_forward_rms': math.sqrt(backward_norm/forward_norm),
        'measured_angle_degrees': measured, 'angle_error_degrees': abs(measured-degrees),
    }
    # Exact compact support on all retarded strip nodes, not a global stop time.
    if duration is not None:
        before = policy['start_time']+float(sim.delays.min())-sim.dt
        after = policy['start_time']+duration+float(sim.delays.max())+sim.dt
        result['inactive_force_max'] = float(max(np.max(np.abs(signal(t-policy['start_time']-sim.delays,
                                                    policy['wavelength'],duration))) for t in (before,after)))
    if linearity:
        result.update(amplitude_scaling_relative_l2=math.sqrt(scale_error/scale_norm),
                      counterwave_relative_l2=math.sqrt(reverse_error/reverse_norm),
                      counterwave_crossed_probe_norm=math.sqrt(crossed_reverse_norm))
        if crossed_reverse_norm <= 0:
            raise ValueError('Counterwave did not reach the backward probes.')
    result['passed'] = all(result[key] <= limit for key,limit in policy['limits'].items() if key in result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',type=Path,default=ROOT/'validation/v02-pilot-v2.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.policy = args.policy.resolve()
    paths = [args.policy,Path(__file__),ROOT/'wave_sim2d/wave_simulation.py',ROOT/'wave_sim2d/config.py']
    source_hashes = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    policy = json.loads(args.policy.read_text())
    torch.set_num_threads(1)
    started = time.perf_counter()
    cases = [run_case(policy,dx,angle,mode,linearity=(mode=='pulse'))
             for angle in policy['angles_degrees'] for mode in ('continuous','pulse') for dx in policy['spacings']]
    refinement = []
    for angle in policy['angles_degrees']:
        for mode in ('continuous','pulse'):
            selected = [c for c in cases if c['angle_degrees']==angle and c['mode']==mode]
            ratio = selected[1]['forward_relative_l2']/selected[0]['forward_relative_l2']
            refinement.append({'angle_degrees':angle,'mode':mode,'error_ratio':ratio,
                               'passed':ratio <= policy['limits']['refinement_error_ratio']})
    unchanged = source_hashes == {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report = {
        'policy':policy, 'platform':platform.platform(), 'machine':platform.machine(),
        'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
        'device':'cpu','dtype':'float32','threads':torch.get_num_threads(),
        'engine_git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_sha256':source_hashes, 'sources_unchanged_during_run':unchanged,
        'cases':cases,'refinement':refinement,'elapsed_seconds':time.perf_counter()-started,
        'passed':all(c['passed'] for c in cases+refinement) and unchanged,
        'limitations':['Central uniform-beam feasibility only; aperture diffraction and Gaussian profiles need V02-03.',
                       'No MPS, material, detector timing or native UI acceptance is implied.'],
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':report['passed'],'elapsed_seconds':report['elapsed_seconds'],'cases':cases,'refinement':refinement},indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
