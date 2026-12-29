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
except ValueError:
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

sys.path.insert(0,str(root/"code"))
from select_checkpoints import choose
def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Invalid input accepted")
for bad in (dict(pos,native_hw=[-2,-2]),dict(pos,native_hw=[4]),dict(pos,tp=True),
            dict(pos,pred_fg_px=0),dict(empty,native_hw=[0,2],tn=0)):
    reject(lambda:summarize([bad,pos,empty]))
ref={"FB-IoU_percent":84.6,"n_images":500,"n_empty_gt":350}
row={"epoch":5,"n_eval":500,"empty_total":350,"empty_fired":7,"nz_count":150,
     "FB-IoU":85,"nz_FB-IoU":62,"empty_image_FPR":2}
for bad in (dict(row,empty_image_FPR=None),dict(row,empty_fired=0),dict(row,n_eval=499),
            dict(row,empty_image_FPR=float("nan")),
            dict(row,empty_total=400,empty_fired=18,empty_image_FPR=4.5,nz_count=100)):
    reject(lambda:choose([bad],ref,5))
reject(lambda:choose([row,dict(row)],ref,5))
assert choose([row,dict(row,epoch=6)],ref,5)["epoch"]==5
assert choose([row],ref,1)["fallback"]
assert not choose([dict(row,empty_image_FPR=None,empty_total=0,empty_fired=0,nz_count=500)],
                  dict(ref,n_empty_gt=0),5)["fallback"]
print("PASS: malformed dimensions, count metadata, missing FPR, feasibility, fallback, tie-breaking")
