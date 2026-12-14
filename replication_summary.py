from replicate import folder,arms,seeds,criterion
import json
from statistics import median,mean
from math import comb

def summary():
    rows = []
    for seed in seeds:
        row = {}
        for arm in arms:
            r = json.loads((folder/f'{arm}-{seed}.json').read_text())
            assert r['seed']==seed and r['arm']==arm and len(r['curve'])==17
            assert r['criterion']==criterion(r['curve'])
            row[arm] = r['criterion']
        rows.append(row)
    html = '<h3>Follow-up with ten fresh seeds</h3><p>We selected the synthetic comparison after the first three runs. These new runs use seeds 101–110, the same supervised task and the same threshold. Each cell counts examples to criterion. A dash indicates no sustained crossing.</p>'
    html += '<div><table><tr><th>Seed</th><th>English only</th><th>Agreement</th><th>Scrambled suffixes</th></tr>'
    for seed,row in zip(seeds,rows):
        html += f'<tr><td>{seed}</td>'+''.join(f'<td>{row[k] or "—"}</td>' for k in arms)+'</tr>'
    html += '</table></div>'
    for ref,label in [('broken','scrambled suffixes'),('scratch','English only')]:
        d = [(r[ref] or 13600)-(r['rich'] or 13600) for r in rows]
        w,l = sum(v>0 for v in d),sum(v<0 for v in d)
        n = w+l
        p = min(1,2*sum(comb(n,k) for k in range(min(w,l)+1))/2**n)
        text = f'Against {label}, agreement reached criterion earlier in {w} runs, tied in {10-n} and reached it later in {l}. The two-sided sign test excluding ties gives p = {p:.3f}.'
        print(text)
        html += '<p>'+text+'</p>'
    return html+'<p>The two comparisons are exploratory. The same nouns and template recur across seeds. This checks sensitivity to initialization and sampling within the task.</p>'
if __name__=='__main__':
    summary()
