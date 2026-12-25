"""Offline CPU smoke tests using synthetic counts only."""
from pathlib import Path
import ast, sys, math
sys.dont_write_bytecode=True
from metrics import summarize,holm,paired,frontier
if not __debug__:
    raise RuntimeError("Run without -O")
root=Path(__file__).resolve().parents[1]
for path in root.rglob("*.py"):
    ast.parse(path.read_text(encoding="utf8"))
def pixel(a,b,c,d):
    return dict(tp=a,fp=b,fn=c,tn=d,native_hw=[2,2])
empty=pixel(0,0,0,4)
pos=pixel(1,0,0,3)
alarm=pixel(0,1,0,3)
miss=pixel(0,0,1,3)
assert summarize([pos,empty])['global_iou']==100
x=summarize([alarm,pos])
assert x['fpr']==100 and x['pixel']==25 and x['nz']==100 and abs(x['gain'])<1e-5
assert abs(summarize([miss,empty])['gain'])<1e-7
try:
    summarize([dict(pos,native_hw=[2,3]),empty])
except AssertionError:
    pass
else:
    raise AssertionError("Invalid native dimensions were accepted")
assert paired([1,1,1])['p']==.25
assert paired([1,0,-1])['p']==1
h=[{'p':.05},{'p':.01},{'p':.8}]
holm(h)
assert [x['holm'] for x in h]==[.1,.03,.8]
assert frontier([(2,1),(2,2),(3,2),(4,4),(2,2)])==[1,3,4]
print('PASS: Python syntax, count reductions, malformed input, paired signs, Holm, Pareto frontier')
