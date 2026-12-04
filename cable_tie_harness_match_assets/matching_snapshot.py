"""Tie-to-harness assignment using rectangles, direction, and bounded continuation.

No sample IDs, filenames, or reference labels enter the algorithm.
Coordinates are always in source-image pixels.
"""
import math
import numpy as np

CONFIG={'direction_ratio':1.35,'direct_support':.20,'candidate_margin':.12,
        'extension_fraction':.35,'virtual_cross_width':1.25,
        'virtual_long_gap_fraction':.50,'virtual_slope_tolerance':.15}

def wh(b):return max(0.,b[2]-b[0]),max(0.,b[3]-b[1])
def center(b):return [(b[0]+b[2])/2,(b[1]+b[3])/2]
def area(b):w,h=wh(b);return w*h
def overlap(a,b):return [max(0,min(a[2],b[2])-max(a[0],b[0])),max(0,min(a[3],b[3])-max(a[1],b[1]))]
def orientation(b):w,h=wh(b);return 'H' if w>=h else 'V'
def tie_direction(b):
    w,h=wh(b);r=CONFIG['direction_ratio']
    if h>=r*w:return 'H' # tall tie band generally crosses a horizontal run
    if w>=r*h:return 'V'
    return None

def support(t,h):
    tw,th=wh(t);hw,hh=wh(h);ix,iy=overlap(t,h)
    return ix*iy/max(1.,min(tw,hw)*min(th,hh))

def wire_anchor(t,direction,color=None,origin=(0,0),harness=None):
    """Wire support next to the tie gives a normal coordinate, reducing tail bias.

    The along-run coordinate remains the tie-box short-axis midpoint.
    If no two-sided color support is visible, retain an explicit box-center fallback.
    """
    p=center(t);axis=0 if direction=='H' else 1
    if color is None:return p,'box_center'
    ox,oy=origin;tw,th=wh(t);b=[t[0]-ox,t[1]-oy,t[2]-ox,t[3]-oy]
    H,W=color.shape;pad=max(5,round((tw if axis==0 else th)*.4))
    x0,y0=max(0,math.floor(b[0])),max(0,math.floor(b[1]));x1,y1=min(W,math.ceil(b[2])),min(H,math.ceil(b[3]))
    if axis==0:
        left=color[y0:y1,max(0,x0-pad):x0];right=color[y0:y1,x1:min(W,x1+pad)]
        if left.shape[1]==0 or right.shape[1]==0:return p,'box_center'
        votes=np.minimum(left.mean(1),right.mean(1));coords=np.arange(y0,y1)+oy
    else:
        top=color[max(0,y0-pad):y0,x0:x1];bottom=color[y1:min(H,y1+pad),x0:x1]
        if top.shape[0]==0 or bottom.shape[0]==0:return p,'box_center'
        votes=np.minimum(top.mean(0),bottom.mean(0));coords=np.arange(x0,x1)+ox
    if harness is not None:
        n=1-axis;votes=votes*((coords>=harness[n])&(coords<=harness[n+2]))
    keep=votes>=.15
    if keep.sum()<2 or votes[keep].sum()<.5:return p,'box_center'
    weights=votes[keep];cs=coords[keep];normal=float(cs[min(len(cs)-1,np.searchsorted(np.cumsum(weights),weights.sum()/2))])
    p[1-axis]=normal
    return p,'two_sided_color_support'

def assign(row,mode='extension',color=None,origin=(0,0)):
    hs=row['harnesses'];out=[]
    for t in row['ties']:
        b=t['box'];hint=tie_direction(b);cands=[]
        for h in hs:
            hb=h['box'];direction=orientation(hb);ix,iy=overlap(b,hb)
            if mode=='overlap':score=ix*iy/max(1,area(b))
            else:
                if hint and hint!=direction:continue
                score=support(b,hb)
            if score>=CONFIG['direct_support']:cands.append({'id':h['id'],'score':score,'direction':direction,'stage':'overlap'})
        cands.sort(key=lambda x:x['score'],reverse=True)
        chosen=None;ambiguous=False
        if cands:
            ambiguous=len(cands)>1 and cands[0]['score']-cands[1]['score']<CONFIG['candidate_margin']
            if mode=='overlap' or not ambiguous:chosen=cands[0]
        # Only search bounded extensions for previously unassigned, oriented ties.
        if chosen is None and not ambiguous and mode=='extension' and hint:
            ext=[];axis=0 if hint=='H' else 1;n=1-axis
            for h in hs:
                hb=h['box']
                if orientation(hb)!=hint:continue
                length=hb[axis+2]-hb[axis];thickness=hb[n+2]-hb[n]
                gap=max(hb[axis]-b[axis+2],b[axis]-hb[axis+2],0.)
                # Extending along the run only; do not expand in the normal direction.
                normal=max(0,min(b[n+2],hb[n+2])-max(b[n],hb[n]))/max(1,min(b[n+2]-b[n],thickness))
                if gap>0 and gap<=CONFIG['extension_fraction']*length and normal>=.35:
                    ext.append({'id':h['id'],'score':normal-.5*gap/length,'direction':hint,'stage':'extension','gap_px':gap})
            ext.sort(key=lambda x:x['score'],reverse=True)
            if ext and (len(ext)==1 or ext[0]['score']-ext[1]['score']>=CONFIG['candidate_margin']):chosen=ext[0]
            cands+=ext
        if chosen:
            har=next(h for h in hs if h['id']==chosen['id']);direction=chosen['direction']
            anchor,anchor_source=wire_anchor(b,direction,color,origin,har['box'] if chosen['stage']=='overlap' else None)
            item={'id':t['id'],'box':b,'width':wh(b)[0],'height':wh(b)[1],'direction_hint':hint,
                  'harness':chosen['id'],'group':chosen['id'],'direction':direction,
                  'stage':chosen['stage'],'score':chosen['score'],'anchor':anchor,'anchor_source':anchor_source,'candidates':cands}
        else:
            item={'id':t['id'],'box':b,'width':wh(b)[0],'height':wh(b)[1],'direction_hint':hint,
                  'harness':None,'group':None,'direction':hint,'stage':'ambiguous' if ambiguous else 'unmatched',
                  'score':None,'anchor':center(b),'anchor_source':'box_center','candidates':cands}
            if mode!='overlap' and hint and not ambiguous:
                item['anchor'],item['anchor_source']=wire_anchor(b,hint,color,origin)
        out.append(item)
    # No detection-box match: maintain separate inferred runs, never pool all ties
    # merely because their orientations are the same.
    inferred=[]
    if mode!='overlap':
        for t in out:
            if t['harness'] or not t['direction'] or t['stage']=='ambiguous':continue
            axis=0 if t['direction']=='H' else 1;n=1-axis;options=[]
            for g in inferred:
                if g['direction']!=t['direction']:continue
                members=g['members'];normal=[q['anchor'][n] for q in members];short=[min(q['width'],q['height']) for q in members]+[min(t['width'],t['height'])]
                limit=max(12,CONFIG['virtual_cross_width']*float(np.median(short)))
                # Every pair must be compatible, allowing a modest image-plane tilt.
                span=max(max(0,abs(q['anchor'][n]-t['anchor'][n])-CONFIG['virtual_slope_tolerance']*abs(q['anchor'][axis]-t['anchor'][axis])) for q in members)
                long_gap=min(abs(q['anchor'][axis]-t['anchor'][axis]) for q in members)
                if span<=limit and long_gap<=CONFIG['virtual_long_gap_fraction']*row['size'][axis]:options.append((span,g))
            if options:group=min(options,key=lambda x:x[0])[1]
            else:
                group={'id':'G'+str(len(inferred)+1),'direction':t['direction'],'members':[]};inferred.append(group)
            group['members'].append(t);t['group']=group['id'];t['stage']='inferred_run'
        # Near-square boxes need an inferred run supported by >=2 other ties.
        # Choose the smallest position residual if several provisional runs fit.
        # Supplemental membership never authorizes spacing measurements.
        if mode=='extension':
            for t in out:
                if t['group'] or t['direction_hint'] or t['stage']=='ambiguous':continue
                candidates=[]
                for g in inferred:
                    if len(g['members'])<2:continue
                    axis=0 if g['direction']=='H' else 1;n=1-axis
                    p,src=wire_anchor(t['box'],g['direction'],color,origin)
                    members=g['members'];normal_errors=[max(0,abs(q['anchor'][n]-p[n])-CONFIG['virtual_slope_tolerance']*abs(q['anchor'][axis]-p[axis])) for q in members]
                    limit=max(12,CONFIG['virtual_cross_width']*float(np.median([min(q['width'],q['height']) for q in members]+[min(t['width'],t['height'])])))
                    gap=min(abs(q['anchor'][axis]-p[axis]) for q in members)
                    if max(normal_errors)<=limit and gap<=CONFIG['virtual_long_gap_fraction']*row['size'][axis]:candidates.append((max(normal_errors),g,p,src))
                if candidates:
                    _,g,p,src=min(candidates,key=lambda c:c[0]);t.update(group=g['id'],direction=g['direction'],stage='inferred_run',anchor=p,anchor_source=src,direction_source='neighbor_run_consensus');g['members'].append(t)
    groups=[];intervals=[]
    for gid in dict.fromkeys(t['group'] for t in out if t['group']):
        members=[t for t in out if t['group']==gid];direction=members[0]['direction'];axis=0 if direction=='H' else 1
        members.sort(key=lambda t:t['anchor'][axis]);grp={'id':gid,'direction':direction,'inferred':gid.startswith('G'),'members':[t['id'] for t in members]}
        groups.append(grp)
        # Only detected harnesses (including accepted extensions) have spacing.
        if grp['inferred']:continue
        for a,b in zip(members,members[1:]):
            # Source-pixel projection, deliberately independent of tail normal length.
            delta=abs(b['anchor'][axis]-a['anchor'][axis])
            intervals.append({'group':gid,'from':a['id'],'to':b['id'],'direction':direction,'distance_px':delta,
                              'euclidean_anchor_px':math.dist(a['anchor'],b['anchor']),
                              'raw_box_center_px':math.dist(center(a['box']),center(b['box'])),
                              'inferred':grp['inferred']})
    return {'mode':mode,'ties':out,'groups':groups,'intervals':intervals}
