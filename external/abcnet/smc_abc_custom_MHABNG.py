# Routines to simplify the interaction with PyABC.
# The class allows for multiple realization with the same parameters and return averaged observables

from collections.abc import Callable
from graph_operations import *
import graph_tool.all as gt

def extract_ID(G: gt.Graph, d_max = None, r = 0.9): # extract_observables computes unnecessary statistics
    if d_max is None:
        d_max = int(max(gt.pseudo_diameter(G)[0], gt.pseudo_diameter(G, source = G.num_vertices() - 1)[0],
                        gt.pseudo_diameter(G, source = G.num_vertices()//2)[0]))
    I3D, _ = gt_to_ide(G, elems = None, d_max = d_max + 1)

    return I3D.return_id_scaling(
        np.arange(1, d_max + 1),
        plot = False,
        r = r
    )[0]

class Model:
    def __init__(self, generator: Callable, **fixed_args):
        self.generator = generator
        self.fixed_args = fixed_args

    def sample(self, varying_args):
        return self.generator(**self.fixed_args,
                              theta = list(varying_args.values()))

    def __call__(self, par):

        obs = extract_ID(self.sample(par))

        return {"ID": obs}
# %%
