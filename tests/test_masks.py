"""Mask coordinates, material ordering, wall safety and shared solver admission."""
import math
import numpy as np
import pytest
from wave_sim2d.config import Grid,Material,Source,rectangle,ConfigurationError
from wave_sim2d.geometry import prepare_scene
from wave_sim2d.masks import RasterMask,rasterize_mask
from wave_sim2d.wave_simulation import WaveSimulator2D


@pytest.mark.parametrize('angle',[0,math.pi/2,math.pi,3*math.pi/2,.31])
def test_asymmetric_mask_matches_independent_cell_center_mapping(angle):
    pixels=np.array([[1,0,0],[0,1,1]],dtype=bool)
    grid=Grid(40,40,.25,.125,0)
    mask=RasterMask(pixels,5,5,3,2,angle)
    actual=rasterize_mask(grid,mask)
    expected=np.zeros(grid.shape,dtype=bool)
    for iy in range(grid.ny):
        for ix in range(grid.nx):
            x=(ix+.5)*grid.dx-5;y=(iy+.5)*grid.dx-5
            a=math.cos(angle)*x+math.sin(angle)*y;b=-math.sin(angle)*x+math.cos(angle)*y
            if -1.5<=a<1.5 and -1<b<=1:
                expected[iy,ix]=pixels[min(1,math.floor(1-b)),min(2,math.floor(a+1.5))]
    np.testing.assert_array_equal(actual,expected)


def test_half_open_top_left_edges_are_explicit():
    grid=Grid(8,8,1,.5,0)
    mask=RasterMask(np.array([[1,0],[0,1]],dtype=bool),3.5,3.5,2,2)
    result=rasterize_mask(grid,mask)
    assert result[4,2] and result[3,3]
    assert not result[2,:].any() and not result[:,4].any()


def test_material_order_replaces_both_coefficients_and_walls_win():
    grid=Grid(32,32,.25,.125,0)
    pixels=np.ones((2,2),dtype=bool)
    mask=RasterMask(pixels,4,4,2,2,mode='material',refractive_index=2,damping_rate=.7)
    vector=Material(rectangle(3,3,2,2),1.2,0)
    top_vector=prepare_scene(grid,[mask,vector]);top_mask=prepare_scene(grid,[vector,mask])
    assert top_vector.refractive_index[15,15]==pytest.approx(1.2) and top_vector.material_damping[15,15]==0
    assert top_mask.refractive_index[15,15]==2 and top_mask.material_damping[15,15]==pytest.approx(.7)
    wall=RasterMask(pixels,4,4,2,2)
    scene=prepare_scene(grid,[mask],walls=[wall])
    sim=WaveSimulator2D.from_scene(scene,device='cpu',initial_field=np.ones(grid.shape,dtype=np.float32))
    sim.step();assert not sim.u[sim.walls].any() and not sim.u_prev[sim.walls].any()
    with pytest.raises(ConfigurationError,match='overlaps'):prepare_scene(grid,walls=[wall],sources=[Source((4,4))])


def test_unresolved_wall_or_opening_blocks_solver_but_can_be_edited():
    grid=Grid(32,32,.25,.125,0)
    pixels=np.ones((16,16),dtype=bool);pixels[:,7]=False
    scene=prepare_scene(grid,walls=[RasterMask(pixels,4,4,2,2,name='Narrow opening')])
    assert scene.resolution_errors and 'Narrow opening' in scene.resolution_errors[0]
    with pytest.raises(ConfigurationError,match='Unresolved'):WaveSimulator2D.from_scene(scene,device='cpu')
    fine=Grid(128,128,.0625,.03125,0)
    assert not prepare_scene(fine,walls=[RasterMask(pixels,4,4,2,2)]).resolution_errors
    assert not prepare_scene(grid,walls=[RasterMask(np.zeros((16,16),dtype=bool),4,4,2,2)]).resolution_errors


def test_mask_cannot_escape_domain_or_follow_mutable_input():
    pixels=np.ones((2,2),dtype=bool);mask=RasterMask(pixels,2,2,2,2)
    pixels[:]=False
    assert mask.pixels.all() and not mask.pixels.flags.writeable
    with pytest.raises(ConfigurationError):rasterize_mask(Grid(8,8,1,.5,0),RasterMask(pixels,.5,.5,2,2))


def test_diagonal_only_pixel_contacts_remain_blocked_after_refinement():
    pixels=np.array([[1,0],[0,1]],dtype=bool)
    scene=prepare_scene(Grid(64,64,.125,.0625,0),walls=[RasterMask(pixels,4,4,2,2,name='Corner contact')])
    assert any('diagonal' in text.lower() for text in scene.resolution_errors)
    with pytest.raises(ConfigurationError):WaveSimulator2D.from_scene(scene,device='cpu')
