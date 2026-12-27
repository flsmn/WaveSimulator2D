"""Production source support, temporal placement, normalization and additive physics."""
from dataclasses import replace
import math
import numpy as np
import pytest
import torch
from wave_sim2d.config import Grid,Source,SourceTime,Material,Wall,rectangle,ConfigurationError
from wave_sim2d.geometry import prepare_scene
from wave_sim2d.sources import PreparedBeam,DeviceBeam
from wave_sim2d.wave_simulation import WaveSimulator2D


@pytest.fixture(autouse=True)
def one_thread():
    previous=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def beam(profile='uniform',**kwargs):
    return Source((24.,24.),profile=profile,time=SourceTime('pulse',8,8),aperture=16,**kwargs)


def grid():return Grid(288,288,1/6,1/12,0)


@pytest.mark.parametrize('phase',[0.,.3,.3+math.pi/2])
def test_common_waveform_exact_endpoints_and_delayed_continuous(phase):
    pulse=SourceTime('pulse',8,4)
    for t in [0,8,12,13]:assert pulse.value(t,2,phase)==0
    assert pulse.value(9,2,phase)==pytest.approx(math.sin(math.pi+phase)*.5)
    assert [pulse.status(t) for t in [8,8.1,12]]==['Waiting','Emitting','Finished']
    cont=SourceTime('continuous',8)
    assert cont.value(7,2,phase)==0 and cont.value(8,2,phase)==pytest.approx(math.sin(phase))
    assert [cont.status(t) for t in [7,8,20]]==['Waiting','Emitting','Emitting']


@pytest.mark.parametrize('kwargs',[
    {'profile':'other'}, {'profile':'line'}, {'profile':'point','end':(1.,1.)},
    {'time':SourceTime('pulse',0,3.99)}, {'profile':'gaussian','waist_radius':3.99},
    {'angle':float('inf')}, {'aperture':0}, {'time':'pulse'},
])
def test_invalid_source_parameters(kwargs):
    with pytest.raises(ConfigurationError):Source((12.,12.),**kwargs)


@pytest.mark.parametrize('angle',[0.,math.pi/6,math.pi/2])
def test_production_links_equal_independent_dense_commutator(angle):
    g=grid();source=replace(beam(angle=angle),aperture=20)
    prepared=prepare_scene(g,sources=[source]).sources[0]
    y,x=np.indices(g.shape);r=((x+.5)*g.dx-24)*math.cos(angle)+((y+.5)*g.dx-24)*math.sin(angle)
    h=torch.tensor(r>=0,dtype=torch.float32)
    v=torch.tensor(np.sin(2.7*r),dtype=torch.float32)
    sim=WaveSimulator2D.from_scene(prepare_scene(g),device='cpu')
    def lap(value):return torch.nn.functional.conv2d(value[None,None],sim.laplacian_kernel,padding=1)[0,0]/g.dx**2
    expected=h*lap(v)-lap(h*v)
    actual=np.zeros(g.shape)
    incident=np.sin(2.7*prepared.delays[:,0])
    np.add.at(actual.ravel(),prepared.indices,prepared.weights*incident[prepared.incident_indices])
    # Central area excludes finite aperture endpoints and fixed domain boundaries.
    tangent=-(x+.5-24/g.dx)*g.dx*math.sin(angle)+(y+.5-24/g.dx)*g.dx*math.cos(angle)
    inside=(abs(tangent)<8)&(abs(r)<1)
    np.testing.assert_allclose(actual[inside],expected.numpy()[inside],atol=8e-5)
    assert not prepared.delays.flags.writeable and not prepared.weights.flags.writeable


@pytest.mark.parametrize('obstacle',[
    Material(rectangle(23.8,23.8,.4,.4),1.1),
    Material(rectangle(23.8,23.8,.4,.4),1.,.1),
    Wall(23.8,23.8,.4,.4),
])
def test_entire_strip_halo_rejects_medium_damping_and_walls(obstacle):
    args={'walls':[obstacle]} if isinstance(obstacle,Wall) else {'materials':[obstacle]}
    with pytest.raises(ConfigurationError,match='support'):
        prepare_scene(grid(),sources=[beam()],**args)
    # An optic downstream is allowed.
    prepare_scene(grid(),materials=[Material(rectangle(28,20,2,8),1.5)],sources=[beam()])


def test_beam_schedule_aperture_border_and_budget_admission():
    g=grid()
    with pytest.raises(ConfigurationError,match='start time'):prepare_scene(g,sources=[replace(beam(),time=SourceTime())])
    with pytest.raises(ConfigurationError,match='fit'):prepare_scene(g,sources=[replace(beam(),aperture=50)])
    with pytest.raises(ConfigurationError,match='border'):
        prepare_scene(replace(g,border_width=17),sources=[beam()])
    with pytest.raises(ConfigurationError,match='budget'):prepare_scene(g,sources=[beam('gaussian')],source_buffer_limit_bytes=4096)
    p=prepare_scene(g,sources=[beam('gaussian')]);assert p.source_buffer_bytes>0
    assert p.source_buffer_bytes==p.sources[0].buffer_bytes
    with pytest.raises(ConfigurationError,match='budget'):
        prepare_scene(g,sources=[beam('gaussian')]*2,source_buffer_limit_bytes=p.source_buffer_bytes+1)


@pytest.mark.parametrize('profile',['point','line','uniform','gaussian'])
@pytest.mark.parametrize('mode',['continuous','pulse'])
def test_all_profiles_step_resume_reset_status_and_measurement_placement(profile,mode):
    g=Grid(192,192,.25,.125,0)
    source=Source((24,24),end=(24,28) if profile=='line' else None,profile=profile,
                  aperture=16,waist_radius=4,time=SourceTime(mode,8,4),phase=.3)
    scene=prepare_scene(g,sources=[source]);sim=WaveSimulator2D.from_scene(scene,device='cpu')
    assert sim.source_statuses()==('Waiting',)
    sim.step(80);expected=sim.snapshot();states=sim.source_statuses()
    sim.reset();assert sim.t==0 and sim.steps==0 and sim.source_statuses()==('Waiting',)
    sim.step(30);paused=sim.snapshot();time=sim.t
    # No wall-clock operation/reinitialization is part of Resume: chunks equal one call.
    np.testing.assert_array_equal(sim.snapshot(),paused);assert sim.t==time
    sim.step();sim.step(49)
    np.testing.assert_array_equal(sim.snapshot(),expected);assert sim.source_statuses()==states
    zero=WaveSimulator2D.from_scene(prepare_scene(g,sources=[replace(source,amplitude=0)]),device='cpu')
    zero.step(80);assert zero.source_statuses()==states and not zero.snapshot().any()
    sim.step(160);assert sim.source_statuses()==(('Finished',) if mode=='pulse' else ('Emitting',))
    assert sim.snapshot().any()  # Finished forcing does not stop the wave field.


def test_local_forcing_preserves_legacy_weights_and_old_continuous_update():
    g=grid();old=Source((9,12),end=(9,15),phase=.3)
    scene=prepare_scene(g,sources=[old]);s=scene.sources[0]
    assert s.weights.sum()*g.dx**2==pytest.approx(3)
    assert Source((9,12)).amplitude_semantics=='integrated_forcing'
    sim=WaveSimulator2D.from_scene(scene,device='cpu');blank=WaveSimulator2D.from_scene(prepare_scene(g),device='cpu')
    for _ in range(20):
        t=blank.t;blank.step()
        blank.u.view(-1).index_add_(0,torch.tensor(s.indices.copy()),torch.tensor(s.weights.copy())*(old.amplitude*math.sin(old.omega*t+old.phase)*g.dt**2))
        sim.step();np.testing.assert_array_equal(sim.snapshot(),blank.snapshot())


def test_retarded_component_carrier_and_envelope_and_harmonic_fast_path():
    scene=prepare_scene(grid(),sources=[beam('gaussian',phase=.7,angle=math.pi/6)])
    s=scene.sources[0];device=DeviceBeam(s,'cpu')
    for t in [8+s.first_delay,8+s.first_delay-.1,16+s.last_delay,16+s.last_delay+.1]:
        assert device.incident(t) is None
    for t in [8+s.first_delay+.1,10.,12.,16+s.last_delay-.1]:
        tau=t-8-s.delays.astype(np.float64)
        reference=np.where((tau>0)&(tau<8),np.sin(s.omega*tau+.7)*np.sin(math.pi*tau/8)**2,0)
        reference=reference@s.angular_weights.astype(np.float64)
        np.testing.assert_allclose(device.incident(t).numpy(),reference,atol=4e-6)
    # Uniform pulse has a long interval where all support nodes are active.
    u=prepare_scene(grid(),sources=[beam(phase=.7)]).sources[0]
    d=DeviceBeam(u,'cpu');tau=12-8-u.delays.astype(float)
    exact=(np.sin(u.omega*tau+.7)*np.sin(math.pi*tau/8)**2)@u.angular_weights
    np.testing.assert_allclose(d.incident(12).numpy(),exact,atol=3e-7)


def test_pulse_bandwidth_uses_effective_wavelength_for_warning():
    g=Grid(288,288,1/12,1/24,0)
    assert not prepare_scene(g,sources=[Source((12,12))]).warnings
    pulse=Source((12,12),time=SourceTime('pulse',8,4))
    assert pulse.effective_wavelength==pytest.approx(2/3)
    assert any('bandwidth' in w for w in prepare_scene(g,sources=[pulse]).warnings)


@pytest.mark.parametrize('profile',['point','line','uniform','gaussian'])
@pytest.mark.parametrize('mode',['continuous','pulse'])
def test_scaling_superposition_and_reverse_packet_crossing(profile,mode):
    g=Grid(160,160,.3,.15,0)
    source=Source((24,24),end=(24,28) if profile=='line' else None,profile=profile,
                  aperture=20,time=SourceTime(mode,8,4),phase=.3,angle=math.pi/6)
    scene=prepare_scene(g,sources=[source]);sim=WaveSimulator2D.from_scene(scene,device='cpu')
    doubled=WaveSimulator2D.from_scene(prepare_scene(g,sources=[replace(source,amplitude=2)]),device='cpu')
    combined=WaveSimulator2D.from_scene(scene,device='cpu')
    reverse=WaveSimulator2D.from_scene(prepare_scene(g),device='cpu')
    yy,xx=np.indices(g.shape);x=(xx+.5)*g.dx-24;y=(yy+.5)*g.dx-24
    r=x*math.cos(source.angle)+y*math.sin(source.angle);s=-x*math.sin(source.angle)+y*math.cos(source.angle)
    def incoming(t):
        v=r+t-6
        return (.3*np.exp(-(v/1.5)**2-(s/4)**2)*np.sin(math.pi*v)).astype(np.float32)
    for solver in [combined,reverse]:
        solver.u.copy_(torch.tensor(incoming(0)));solver.u_prev.copy_(torch.tensor(incoming(-g.dt)))
        solver.u.masked_fill_(solver.walls,0);solver.u_prev.masked_fill_(solver.walls,0)
    scale_error=scale_norm=error=norm=crossed=0.
    backward=(r<-2)&(r>-4)&(abs(s)<2)
    for _ in range(128):
        sim.step();doubled.step();combined.step();reverse.step()
        scale_error+=float(torch.sum((doubled.u-2*sim.u)**2));scale_norm+=float(torch.sum((2*sim.u)**2))
        error+=float(torch.sum((combined.u-sim.u-reverse.u)**2));norm+=float(torch.sum(reverse.u**2))
        crossed+=float(np.sum(reverse.snapshot()[backward]**2))
    assert math.sqrt(scale_error/scale_norm)<=2e-5
    assert math.sqrt(error/norm)<=2e-4
    assert crossed>1


def test_source_contributions_precede_measurement_sampling():
    from wave_sim2d.measurements import Detector
    g=Grid(64,64,.5,.25,0);source=Source((16.25,16.25),phase=math.pi/2)
    sim=WaveSimulator2D.from_scene(prepare_scene(g,sources=[source]),device='cpu')
    sim.measurements.configure([Detector('test',(16.25,16.25),settling=0,window=.25)],0,field=sim.u)
    sim.step()
    result=sim.measurements.results()['test']
    assert result['status']=='complete'
    assert result['values'][0]==pytest.approx(float(sim.u[32,32]**2))


def test_line_admission_precedes_quadrature_allocation(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Quadrature allocation must not be reached')
    monkeypatch.setattr(np,'linspace',forbidden)
    with pytest.raises(ConfigurationError,match='interior'):
        prepare_scene(grid(),sources=[Source((12,12),(1e100,1e100))])
    with pytest.raises(ConfigurationError,match='budget'):
        prepare_scene(grid(),sources=[Source((12,12),(12,20))],source_buffer_limit_bytes=512)


def test_beam_workspace_is_reserved_before_a_spectral_allocation(monkeypatch):
    import wave_sim2d.sources as module
    def forbidden(*args,**kwargs):raise AssertionError('Spectral allocation must not be reached')
    monkeypatch.setattr(module,'angular_components',forbidden)
    with pytest.raises(ConfigurationError,match='budget'):
        prepare_scene(grid(),sources=[beam('gaussian',angle=math.pi/6)],source_buffer_limit_bytes=512)


@pytest.mark.parametrize('angle',[0.,math.pi/2,math.pi,3*math.pi/2])
def test_cardinal_angles_wrap_without_splitting_a_plane_through_cell_centres(angle):
    g=Grid(192,192,.25,.125,0)
    source=replace(beam(angle=angle),start=(24.125,24.125))
    a=prepare_scene(g,sources=[source]).sources[0]
    b=prepare_scene(g,sources=[replace(source,angle=angle+2*math.pi)]).sources[0]
    for name in ['indices','weights','incident_indices','delays','phasors']:
        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
