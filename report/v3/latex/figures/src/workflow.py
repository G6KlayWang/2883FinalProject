"""Editable method diagram; geometry, labels and arrow semantics are explicit.

Implementation anchors: scripts/encoders/model.py, scripts/df/model.py,
scripts/ranking/sampling.py, scripts/lewm/model.py, scripts/lewm/rollout.py,
scripts/planning/sampler.py and planner.py. Investigation/hardware labels:
SCIENTIFIC_SOURCES.md (investigative sequence and hardware provenance).
Top dotted arrows mean investigative progression, not causal proof or data flow.
"""
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figure_style import plt, OUT, COLORS, save

fig, ax = plt.subplots(figsize=(178/25.4, 46/25.4))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax.set_xlim(0, 178); ax.set_ylim(0, 46); ax.axis('off')

def text(x,y,s, size=7.6, **kwargs):
    return ax.text(x,y,s,ha='center',va='center',fontsize=size,linespacing=1.16,**kwargs)

def box(x,y,w,h,s, *, color='#454545', fill='white', size=7.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=0.7',
                              facecolor=fill,edgecolor=color,linewidth=.8))
    text(x+w/2,y+h/2,s,size=size,color=color)

def arrow(a,b, *, color='#454545', style='-', curve=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,
        linewidth=.8,color=color,linestyle=style,
        connectionstyle=f'arc3,rad={curve}',shrinkA=0,shrinkB=0))

# Investigation strip: dotted arrows mean "prompted", not causal proof.
box(1,36,51,8.5,'Encoder checks\nand ablations',size=7.6,fill='#F7F7F7')
box(63,36,53,8.5,'DF diagnostics\nand longer training',size=7.6,fill='#F7F7F7')
box(127,36,50,8.5,'LeWorldModel-style\npredictor',size=7.6,fill='#F7F7F7')
arrow((52.5,40.2),(62.5,40.2),style=':')
arrow((116.5,40.2),(126.5,40.2),style=':')
text(57.5,43.3,'prompted',size=5.8)
text(121.5,43.3,'prompted',size=5.8)

# Frozen encoders feed two predictors; both feed the same evaluation.
box(1,17.5,37,13,'Six frozen encoders\nA, B, C, D†, E, F',size=7.6)
box(50,24.5,52,7.5,'Diffusion Forcing (sampled)',color=COLORS['df'],size=7.6)
box(50,13.5,52,7.5,'LeWorldModel-style (deterministic)',color=COLORS['lewm'],size=7.6)
arrow((38.5,27.5),(49.5,28.2),color=COLORS['df'])
arrow((38.5,21),(49.5,17.2),color=COLORS['lewm'])
box(116,16.5,61,13.5,'Known-action prediction\nFixed-pool ranking',size=7.6)
arrow((102.5,28.2),(115.5,25.5),color=COLORS['df'])
arrow((102.5,17.2),(115.5,20.5),color=COLORS['lewm'])
text(109,29.6,'predicted z',size=6.1)
text(109,15.2,'predicted z',size=6.1)

# Closed-loop execution returns the new observation to the encoder.
box(1,2.5,176,7,'Closed-loop planning: DF guided diffusion or LeWM CEM → execute the first 5-action block → replan, 10 blocks',size=7.4)
arrow((4,9.8),(4,17))
save(fig,'workflow')
