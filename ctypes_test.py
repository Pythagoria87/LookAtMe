import ctypes,sys,time
L=ctypes.CDLL(sys.argv[1]); L.lxg_open.restype=ctypes.c_void_p; L.lxg_edges.restype=ctypes.c_int64
L.lxg_edges.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint8),ctypes.c_uint32]
L.lxg_count.argtypes=[ctypes.c_void_p]; L.lxg_open.argtypes=[ctypes.c_char_p]
import glob; t=time.time(); hs=[L.lxg_open(p.encode()) for p in sorted(glob.glob(sys.argv[2]+'/*.lxg'))]
n=ctypes.c_uint32*64; m=ctypes.c_uint8*64; a,b=n(),m()
tot=sum(L.lxg_count(h) for h in hs); fe=0
for h in hs:
    pass
hit=[L.lxg_edges(h,13660,0,a,b,64) for h in hs]; k=max(hit)
print('shards',len(hs),'nodes',tot,'open ms',round((time.time()-t)*1000,1),'num 13660 fwd',k,[a[i] for i in range(min(k,4))])
