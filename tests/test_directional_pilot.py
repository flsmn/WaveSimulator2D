"""Guard the physical failure modes of the validation-only injection prototype."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('directional_pilot',ROOT/'validation/directional_pilot.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_pulse_support_phase_and_retarded_envelope():
    tau = np.array([-1.,0.,.5,1.,2.,3.])
    actual = pilot.signal(tau,2.,2.,phase=.3)
    np.testing.assert_array_equal(actual[[0,1,4,5]],0.)
    assert actual[2] == pytest.approx(np.sin(np.pi/2+.3)*.5)
    assert actual[3] == pytest.approx(np.sin(np.pi+.3))
    # One oblique support node can still emit after the centre has finished.
    assert pilot.signal(2.1,2.,2.) == 0
    assert pilot.signal(2.1-.6,2.,2.) != 0


@pytest.mark.parametrize('angle',[0.,.5235987755982988])
def test_crossing_links_equal_independent_dense_commutator(angle):
    from wave_sim2d.wave_simulation import WaveSimulator2D
    sim = WaveSimulator2D(20,20,dx=.25,dt=.125,device='cpu')
    indices,delay,factors,r,s = pilot.crossing_links((20,20),.25,(2.5,2.5),angle,100.)
    h = torch.tensor(r>=0,dtype=torch.float32)
    # Independent application of the actual production stencil, not a second link sum.
    def lap(value):
        return torch.nn.functional.conv2d(value[None,None],sim.laplacian_kernel,padding=1)[0,0]/sim.dx**2
    actual = np.zeros((20,20),dtype=np.float64)
    # Evaluate the incident field independently at neighbour coordinates.
    y,x = np.indices((20,20))
    xx,yy = (x+.5)*.25-2.5,(y+.5)*.25-2.5
    normal = np.cos(angle)*xx+np.sin(angle)*yy
    vplane = torch.tensor(np.sin(normal*2.7),dtype=torch.float32)
    expected = (h*lap(vplane)-lap(h*vplane)).numpy()
    np.add.at(actual.ravel(),indices,factors*np.sin(delay*2.7))
    np.testing.assert_allclose(actual[1:-1,1:-1],expected[1:-1,1:-1],atol=2e-5)


def test_small_oblique_pulse_propagates_forward_without_erasing_counterwave():
    policy = {
        'domain':24.,'source_center':[12.,12.],'aperture':18.,'wavelength':2.,
        'start_time':2.,'duration':4.,'phase':0.,'probe_normal':[2.,3.],
        'probe_transverse':[-.5,.5],'end_time':9.,'courant':.5,'counterwave_center':5.,
        'limits':{'forward_relative_l2':.08,'backward_to_forward_rms':.02,
                  'angle_error_degrees':1.,'counterwave_relative_l2':.0002,
                  'amplitude_scaling_relative_l2':.00002,'inactive_force_max':0.},
    }
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = pilot.run_case(policy,1/12,30.,'pulse',linearity=True)
    finally:
        torch.set_num_threads(previous)
    assert result['passed'],result
    assert result['counterwave_crossed_probe_norm'] > 0
