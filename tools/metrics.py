"""CPU metric reduction and paired statistics. Run with ordinary Python assertions enabled."""
import argparse, json, statistics, math
from pathlib import Path

def holm(rows):
 v=0
 for i,row in enumerate(sorted(rows,key=lambda r:r['p'])):
  row['holm']=v=min(1,max(v,(len(rows)-i)*row['p']))
def check(r,n,k):
 if not 0<k<n: raise ValueError("Provide both positive and empty images")
 a=r['per_image'];assert len(a)==n and not r.get('skipped') and r.get('buffer_fingerprint_stable',True)
 j=[];b=[];rb=[];p=[];q=[];f=0;pix=0;den=0;eps=1.e-7
 for x in a:
  tp,fp,fn,tn=[x[i] for i in ['tp','fp','fn','tn']]
  gt=tp+fn; size=tp+fp+fn+tn
  assert gt==x['gt_fg_px'] and tp+fp==x['pred_fg_px'] and math.prod(x['native_hw'])==size
  iou=(tp+eps)/(tp+fp+fn+eps); bg=(tn+eps)/(tn+fp+fn+eps)
  j.append(iou);b.append((iou+bg)/2);rb.append((eps/(gt+eps)+(size-gt+eps)/(size+eps))/2)
  if gt:p.append(iou);q.append(b[-1])
  else:f+=int(fp>0);pix+=fp;den+=size
 assert len(p)==k
 d=dict(global_iou=100*sum(j)/n,fb=100*sum(b)/n,nz=100*sum(p)/k,nzfb=100*sum(q)/k,fpr=100*f/(n-k),pixel=100*pix/den)
 ref={'FB-IoU_percent':100*sum(rb)/n, 'mIoU_percent':100*sum(eps/(x['gt_fg_px']+eps) for x in a)/n}
 d.update(false_images=f,gain=d['global_iou']-ref['mIoU_percent'],gainfb=d['fb']-ref['FB-IoU_percent'])
 d.update(win=int(min(d['gain'],d['gainfb'])>1.e-6),utility=(k*d['nz']-(n-k)*d['fpr'])/n)
 assert abs(d['utility']-d['gain'])<1.1e-5
 return d

def summarize(rows):
    """Supply rows with integer tp, fp, fn, tn and native_hw. Empty masks use the same smoothing as other masks."""
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    if any(any(type(x[k]) is not int or x[k]<0 for k in ('tp','fp','fn','tn')) for x in rows):
        raise ValueError("Counts must be nonnegative integers")
    a=[dict(x,gt_fg_px=x['tp']+x['fn'],pred_fg_px=x['tp']+x['fp']) for x in rows]
    k=sum(x['gt_fg_px']>0 for x in a)
    return check(dict(per_image=a),len(a),k)

def paired(differences):
    """Pointwise mean interval and exact two-sided sign probability. Ties are omitted from the sign test."""
    from scipy.stats import t,binomtest
    if len(differences)<2 or not all(map(math.isfinite,differences)):
        raise ValueError("At least two finite differences are needed")
    n=len(differences)
    mu=statistics.mean(differences)
    sd=statistics.stdev(differences)
    half=t.ppf(.975,n-1)*sd/math.sqrt(n)
    pos=sum(x>0 for x in differences)
    neg=sum(x<0 for x in differences)
    p=binomtest(pos,pos+neg,.5).pvalue if pos+neg else 1.
    return dict(mean=mu,sd=sd,interval=[mu-half,mu+half],positive=pos,negative=neg,p=p)

def frontier(rows):
    """Indices of non-dominated (FPR, positive IoU) pairs. Keep ties."""
    return [i for i,(x,y) in enumerate(rows) if not any(a<=x and b>=y and (a<x or b>y) for a,b in rows)]

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('counts',type=Path,help="JSON array of per-image confusion counts")
    args=parser.parse_args()
    print(json.dumps(summarize(json.loads(args.counts.read_text(encoding="utf8"))),indent=2))
