import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from mace_md_lab.portable.moving_neighbors import MovingNeighbors
from mace_md_lab.portable.deepmd_eval import deep_eval
from mace_md_lab.portable.moving_calculator import MovingCalculator


def build(atoms, cutoff):
    i, j, shifts = neighbor_list("ijS", atoms, cutoff, self_interaction=False)
    return np.array([i, j]), shifts


def test_current_edges_match_fresh_periodic_search():
    h = np.array([[5.6, .2, 0.], [0., 6.2, .1], [.3, 0., 7.]])
    atoms = Atoms("Cu3", scaled_positions=[[0,0,0], [.25,.4,.3], [.9,.8,.2]],
                  cell=h, pbc=True)
    radius=4.7
    search = MovingNeighbors(atoms,radius,.6,build)
    def canonical(index, displacement):
        physical = np.linalg.norm(displacement,axis=1)<radius
        return sorted(tuple(x) for x in np.c_[index[:,physical].T, np.round(displacement[physical],10)])
    counts=[]
    for scale,shear,image in [(1.,0.,0), (1.,.005,0),(.81,0.,0),(.81,0.,1),(1.,0.,0)]:
        a=atoms.copy()
        transform=np.diag([scale, 1., 1.]);transform[0,1]=shear
        a.set_cell(h@transform,scale_atoms=True)
        a.positions[0]+=image*a.cell.array[1]
        idx,delta,volume=search.edges(a.positions,a.cell.array)
        i,j,d=neighbor_list("ijD",a,radius,self_interaction=False)
        assert canonical(idx,delta)==canonical(np.array([i,j]),d)
        assert np.isclose(volume,a.get_volume())
        counts.append(search.builds)
    assert counts[1]==counts[0]
    assert counts[2]>counts[1] and counts[3]>counts[2]


def test_deep_pot_receives_cell_and_current_volume_on_cell_only_change():
    from types import SimpleNamespace
    class Probe:
        def eval(self,pos,cell,types):
            self.matrix=cell.copy()
            return np.zeros((1,1)), np.zeros((1,2,3)), np.arange(9.).reshape(1,9)
    initial=Atoms('Cu2',positions=[[0.,0.,0.],[1.,1.,1.]],cell=5*np.eye(3),pbc=True)
    probe=Probe()
    evaluate=deep_eval(initial,SimpleNamespace(type_dict={'Cu':0},dp=probe))
    frame=initial.copy()
    frame.calc=MovingCalculator(initial,evaluate)
    for side in (5.,6.,5.):
        frame.set_cell(side*np.eye(3),scale_atoms=False)
        assert np.allclose(frame.get_stress(),-np.array([0,4,8,6,4,2])/side**3)
        assert np.array_equal(probe.matrix.reshape(3,3),frame.cell.array)
