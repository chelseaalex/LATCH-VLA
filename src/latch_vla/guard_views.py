"""Second-pass event evidence. Public pixels/predictions only; never labels."""

from repair_decode import prob, event_time


def pad_scores(inputs,records):
    out=[]
    for v in inputs['views']:
        if v['kind']!='pad' or v['crop_pixels']!=32 or v.get('static_negative'):continue
        rr={r['id']:r for r in records[v['view']]['records']}
        pp=[prob(rr[v['view']+'_'+q]) for q in ['transition','rest']]
        out.append(dict(v,score=min(p[0] for p in pp),yes=all(p[1]==0 for p in pp),
                        time=event_time(rr[v['view']+'_time'])+v['start']/20))
    return out

