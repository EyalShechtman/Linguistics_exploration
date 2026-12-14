"""Build a self-contained HTML report for the recorded runs."""
from pathlib import Path
from statistics import mean
from analyze import read,area
import sys

root = Path('results')
audit = read(root/'audit.json')
names = dict(scratch='English only',he='Hebrew',tr='Turkish',fr='French',he_shuffle='Shuffled Hebrew',
             flat='Flat suffixes',rich='Agreement',broken='Scrambled suffixes',
             boundary='Lengths',stress='Stress',pos='POS',clear='Full text')
for arm in ('stress','pos','boundary'):
    names[arm+'_shuffle'] = names[arm]+' shuffled'
titles = {1:'Does Hebrew give English a head start?',2:'Does agreement transfer?',5:'How much signal is enough?'}
intro = {
1:'Hebrew first versus a fresh model tests the value of extra exposure. Scrambling space-separated words within each Hebrew sentence preserves its byte counts and length. This control retains spelling and within-word morphology.',
2:'The natural corpora differ in script, source and word length. The synthetic comparison isolates a narrower mechanism. In ten-symbol sentences, two four-valued markers recur after intervening material. Scrambling each repeated slot across sentences keeps the slot frequencies but breaks agreement. The flat version uses one invariant marker everywhere.',
5:'Separate encodings of the same English source pool retain sentence lengths in tokens, a sequence of syllable stress classes, or part-of-speech tags (POS). Length controls shuffle the whole stream. Stress and POS controls shuffle nonboundary symbols across the corpus while keeping each sentence length. Full text supplies a reference. These are separate signals, not a scale of auditory degradation.'}
colors = ['#243851','#007462','#a74a1a','#6251ac','#a52760','#536c16','#136dab','#795340']
interpretation = {
    1:"Hebrew saved 0.138 bits per symbol across the curve compared with starting fresh. Shuffled Hebrew saved a further 0.009 relative to ordered Hebrew. In this setting, ordered Hebrew provided no clear extra benefit. The controlled follow-up beat the fresh baseline in just one seed.",
    2:"Turkish yielded the lowest test prediction cost. French had the highest held-out agreement score among the three natural sources. Their rankings differ across measures. Synthetic agreement and scrambled markers were separated by only 0.07 points on the grammar curve, and their paired differences changed sign. In the controlled task, agreement tied the fresh baseline in all three initial runs.",
    5:"Preserving sentence lengths beat the shuffled length control on the grammar curve in all three runs. The average score remained below 50%, and both conditions needed the same examples in the supervised task. Stress and grammatical categories showed no stable advantage across measures. These findings cannot establish whether infants exposed to more speech start talking earlier."
}
def plot(data):
    all_y = [y for seq in data.values() for y in seq]
    lo,hi = min(all_y)-.01,max(all_y)+.01
    svg = '<svg viewBox="0 0 620 206" role="img" aria-label="Development bits per symbol over five English exposures">'
    for j in range(5):
        y = 15+40*j
        svg += f'<path d="M52 {y}H594" stroke="#dde3e2"/><text x="4" y="{y+4}">{hi-(hi-lo)*j/4:.2f}</text>'
        svg += f'<text text-anchor="middle" x="{52+135*j}" y="199">{round(61.44*(j+1))}k</text>'
    legend = ''
    for (name,seq),color in zip(data.items(),colors):
        points = ' '.join(f'{52+135*i},{15+160*(hi-y)/(hi-lo)}' for i,y in enumerate(seq))
        svg += f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2.4"><title>{name}</title></polyline>'
        legend += f'<span style="color:{color}">● {name} </span> '
    return svg+'</svg><small>'+legend+'</small>'

def section(i):
    folder = root/f'study{i}'
    cfg = read(folder/'config.json')
    seeds = cfg['args']['seeds']
    rows,contrasts,data = '','',{}
    for arm in cfg['arms']:
        paths = [f'{arm}-{s}.json' for s in seeds]
        curves = [read(folder/f)['curve'] for f in paths]
        data[names[arm]] = [mean(p['bits'] for p in pts) for pts in list(zip(*curves))[1:]]
        hold = [read(folder/'holdout'/f) for f in paths]
        times = [read(folder/'agreement'/f)['criterion'] for f in paths]
        vals = [names[arm],f"{100*mean(area(c,'grammar') for c in curves):.2f}%",
                f"{100*mean(r['grammar'] for r in hold):.2f}%",f"{mean(r['bits'] for r in hold):.3f}",
                ' / '.join(str(t or '—') for t in times)]
        rows += '<tr>'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>'
        print(i,*vals)
    for c in read(folder/'contrasts.json'):
        g,b = c['area_grammar'],c['area_bits']
        label = names[c['first']]+' vs '+names[c['reference']]
        diffs = ' / '.join(f'{x:+.2f}' for x in g['paired'])
        contrasts += f"""<tr><td>{label}</td><td>{g['mean']:+.2f}</td><td>{diffs}</td><td>{b['mean']:+.3f}</td></tr>"""
        print(label,round(g['mean'],3),diffs,round(b['mean'],3))
    return f"""<section id="s{i}"><b>STUDY {i}</b><h2>{titles[i]}</h2><p>{intro[i]}</p><aside>{interpretation[i]}</aside>
    <h3>Prediction cost by English symbols seen</h3>{plot(data)}
    <p>Lower curves indicate better prediction. Each chart has its own vertical scale.</p>
    <div><table><thead><tr><th>Exposure</th><th>Grammar<br>curve</th><th>Grammar<br>held out</th><th>Test<br>bits ↓</th><th>Controlled task<br>examples to criterion</th></tr></thead>{rows}</table></div>
    <h3>Paired differences across the learning curve</h3>
    <div><table><thead><tr><th>Comparison</th><th>Mean pp</th><th>Grammar pp by seed</th><th>Bits saved</th></tr></thead>{contrasts}</table></div>
    <p>Positive differences favor the first exposure. A percentage point (pp) is one point of accuracy. Seed order is 11, 22, 33.</p></section>"""

if __name__=='__main__':
    from replication_summary import summary
    sections = section(1)+section(2)+'<section>'+summary()+'</section>'+section(5)
    template = Path('template.html').read_text()
    Path(sys.argv[1]).write_text(template.replace('<!--RESULTS-->',sections))
