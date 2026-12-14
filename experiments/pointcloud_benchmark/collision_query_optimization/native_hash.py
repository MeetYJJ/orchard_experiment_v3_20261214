"""ctypes binding for the independent experimental hash."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def load():
    lib = ct.CDLL(str(Path(__file__).with_name('libspatial_hash.so')))
    lib.make_hash.argtypes = [ct.c_void_p,ct.c_int32,ct.c_double]
    lib.make_hash.restype = ct.c_void_p
    lib.delete_hash.argtypes = [ct.c_void_p]
    lib.delete_hash.restype = None
    lib.query_hash.argtypes = [ct.c_void_p]*5
    lib.query_hash.restype = ct.c_int32
    return lib


class NativeHash:
    def __init__(self, xyz, block_size):
        self.xyz = np.ascontiguousarray(xyz,dtype=np.float64)
        self.rows = np.empty(len(xyz),dtype=np.int32)
        self.stats = np.empty(4,dtype=np.int64)
        self.lib = load()
        self.handle = self.lib.make_hash(self.xyz.ctypes.data,len(self.xyz),block_size)
        if not self.handle:
            raise MemoryError('could not build experimental block hash')
        self.output = self.rows.ctypes.data
        self.statistics = self.stats.ctypes.data

    def __del__(self):
        if getattr(self,'handle',None):
            self.lib.delete_hash(self.handle)

    def query(self, low, high, instrument):
        result = self.lib.query_hash(self.handle,low.ctypes.data,high.ctypes.data,self.output,
                                     self.statistics if instrument else None)
        return self.rows[:result] if result>=0 else None
