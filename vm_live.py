"""Real failed GGUF load on Windows with commit exhausted by an untouched VirtualAlloc ballast."""
import ctypes, os, sys, time, traceback
from ctypes import wintypes

sys.path.insert(0, sys.argv[1])
MODEL = sys.argv[2]
from core.inference import llama_cpp as lc
from core.inference.diffusion_memory import _windows_commit_headroom_mib as free_mib

print("source", lc.__file__, "has fix:", hasattr(lc.LlamaCppBackend, "_windows_ran_out_of_commit"), flush=True)
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.VirtualAlloc.restype = ctypes.c_void_p
k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
MB = 1 << 20

def state(tag):
    print(f"[{tag}] free commit {free_mib()} MiB, page file {lc._windows_pagefile_state()}", flush=True)

def load(tag, n_ctx, **kw):
    b = lc.LlamaCppBackend()
    t = time.time()
    try:
        ok = b.load_model(lc.GgufLoadIntent(gguf_path=MODEL, model_identifier="local/qwen", n_ctx=n_ctx, **kw))
        print(f"[{tag}] RESULT loaded={ok} in {time.time()-t:.1f}s low={getattr(b,'_load_commit_low_mib','n/a')}", flush=True)
    except Exception as e:
        print(f"[{tag}] RESULT {type(e).__name__} low={getattr(b,'_load_commit_low_mib','n/a')}\n>>> {e}\n<<<", flush=True)
    finally:
        try: b.unload_model()
        except Exception: traceback.print_exc()

state("start")
if hasattr(lc.LlamaCppBackend, "_note_load_commit"):
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    ts = []
    for _ in range(200):
        t = time.perf_counter(); b._note_load_commit(); ts.append(time.perf_counter() - t)
    ts.sort(); print(f"_note_load_commit median {ts[100]*1e3:.3f} ms, max {ts[-1]*1e3:.3f} ms", flush=True)

load("control 4096", 4096)

for left in (1200, 600):
    chunks = []
    fails = 0
    while fails < 5:
        p = k.VirtualAlloc(None, 64 * MB, 0x3000, 4)
        if p: chunks.append(p); fails = 0
        else: fails += 1; time.sleep(1)
    held = len(chunks) * 64
    for _ in range(left // 64): k.VirtualFree(chunks.pop(), 0, 0x8000)
    print(f"ballast {held} MiB, then {left} MiB given back", flush=True)
    state(f"ballast left={left}")
    load(f"exhausted left={left}", 32768, extra_args=("--no-mmap",))
    for p in chunks: k.VirtualFree(p, 0, 0x8000)
    state("released")
load("control after", 4096)
