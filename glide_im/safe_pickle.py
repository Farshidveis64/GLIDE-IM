"""Loading pickled graphs with a whitelist unpickler.

The prior pools in data/prior/ and the graph and parameter files of HIM's release are pickles. They are read here with
an unpickler that can rebuild only networkx graphs, numpy scalars and arrays, and plain Python containers; any other
object in a file stops the load with an error instead of running code from it."""
import pickle

ALLOWED = {
    ('networkx.classes.graph', 'Graph'), ('networkx.classes.digraph', 'DiGraph'),
    ('networkx.classes.coreviews', 'AdjacencyView'), ('networkx.classes.coreviews', 'AtlasView'),
    ('networkx.classes.reportviews', 'NodeView'), ('networkx.classes.reportviews', 'EdgeView'),
    ('networkx.classes.reportviews', 'DegreeView'),
    ('numpy', 'dtype'), ('numpy', 'ndarray'),
    ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
    ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
    ('builtins', 'set'), ('builtins', 'frozenset'), ('collections', 'OrderedDict'), ('collections', 'defaultdict'),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'{module}.{name} is not allowed in this file')


def load(path, count=1):
    """The first `count` pickles of a file, each read with a fresh unpickler (as `count` calls of pickle.load).
    Returns the object itself for count=1 and a list otherwise."""
    with open(path, 'rb') as fh:
        objs = [SafeUnpickler(fh).load() for _ in range(count)]
    return objs[0] if count == 1 else objs
