"""CPU metric reduction and paired statistics."""
import argparse, json, statistics, math
from pathlib import Path

def holm(rows):
 if any(not 0 <= row["p"] <= 1 for row in rows): raise ValueError("Invalid probability")
 v=0
 for i,row in enumerate(sorted(rows,key=lambda r:r['p'])):
  row['holm']=v=min(1,max(v,(len(rows)-i)*row['p']))
def summarize(rows):
    """Reduce native-size integer counts, rejecting malformed or contradictory input."""
    j, b, rb, p, q = [], [], [], [], []
    f = pix = den = 0
    eps = 1e-7
    refs = []
    for i, x in enumerate(rows):
        hw = x.get("native_hw") if isinstance(x, dict) else None
        if not isinstance(hw, (tuple,list)) or len(hw)!=2 or any(type(v)!=int or v<=0 for v in hw):
            raise ValueError(f"Invalid height or width at row {i}")
        counts = [x.get(key) for key in ("tp","fp","fn","tn")]
        if any(type(v)!=int or v<0 for v in counts) or sum(counts)!=math.prod(hw):
            raise ValueError(f"Invalid confusion counts at row {i}")
        tp,fp,fn,tn = counts
        gt, size = tp+fn, sum(counts)
        if x.get("gt_fg_px",gt)!=gt or x.get("pred_fg_px",tp+fp)!=tp+fp:
            raise ValueError(f"Inconsistent foreground totals at row {i}")
        iou = (tp+eps)/(tp+fp+fn+eps)
        bg = (tn+eps)/(tn+fp+fn+eps)
        j.append(iou)
        b.append((iou+bg)/2)
        refs.append(eps/(gt+eps))
        rb.append((refs[-1]+(size-gt+eps)/(size+eps))/2)
        if gt:
            p.append(iou)
            q.append(b[-1])
        else:
            f+=int(fp>0)
            pix+=fp
            den+=size
    n,k = len(j),len(p)
    if not 0<k<n:
        raise ValueError("Provide both positive and empty images")
    d=dict(global_iou=100*sum(j)/n,fb=100*sum(b)/n,nz=100*sum(p)/k,nzfb=100*sum(q)/k,
           fpr=100*f/(n-k),pixel=100*pix/den,false_images=f)
    d.update(gain=d["global_iou"]-100*sum(refs)/n,gainfb=d["fb"]-100*sum(rb)/n)
    d.update(win=int(min(d["gain"],d["gainfb"])>1e-6),utility=(k*d["nz"]-(n-k)*d["fpr"])/n)
    return d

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
