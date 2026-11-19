"""Trial-aligned population blocks with ranked unit rows and their verified mean."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .preparation import REGIONAL_WINDOW_S, PreparedChoices

KEYS = ["target", "region", "class_id", "group_size"]


def attach_units(prepared: PreparedChoices, fields: dict) -> dict:
    """Return saved replay fields plus unit_z[selection row, displayed choice, 100 ms bin] in training SD."""
    window = prepared.windows[REGIONAL_WINDOW_S, 100]
    activity = fields["activity"]
    selection = fields["selection"].reset_index(drop=True)
    rows = np.sort(activity.row_position.unique())
    positions = pd.Index(window.row_positions).get_indexer(rows)
    if (positions < 0).any():
        raise ValueError("Reviewed choices missing from prepared window")
    bins = 10 if fields["episodes"].motif.iloc[0] == "four_outcome" else 20
    units = np.empty((len(selection), len(rows), bins))
    for region, members in selection.groupby("region"):
        ids = pd.Index(prepared.unit_ids[region]).get_indexer(members.unit_id)
        if (ids < 0).any():
            raise ValueError("Reviewed unit missing from prepared window")
        hz = window.counts[region][positions, -bins:][:, :, ids] / .1
        units[members.index] = ((hz - members.mean_hz.to_numpy()) / members.scale_hz.to_numpy()).transpose(2, 0, 1)
    for key, members in selection.groupby(KEYS):
        saved = activity.set_index(KEYS).loc[[key]].sort_values(["row_position", "bin_left_elapsed_s"])
        if not np.allclose(units[members.index].mean(axis=0).ravel(), saved.mean_z, atol=1e-10):
            raise ValueError("Displayed unit rows disagree with reviewed population mean")
    return dict(fields, selection=selection, unit_z=units, heatmap_rows=rows)


def render_heatmaps(fields: dict, session: str, theme: str) -> tuple[dict, dict]:
    """Build PNG and hoverable heatmap figures from one saved motif, with shared limits in training SD."""
    rows = fields["heatmap_rows"]
    trials = fields["trials"].set_index("row_position").loc[rows]
    side = {0: "R", 1: "L"}
    labels = [f"{int(t.trial_id)}<br>Ctx {side.get(t.context,'?')} · {side.get(t.choice,'?')}{'+' if t.outcome in (0,1) else '−' if t.outcome in (2,3) else '?'}"
              for t in trials.itertuples()]
    # A fixed robust display limit keeps sparse bursts from washing out the means.
    limit = max(1., float(np.ceil(np.percentile(abs(fields["unit_z"]), 98)))) if fields["unit_z"].size else 1.
    static, controls = {}, {}
    for (target, size), samples in fields["activity"].groupby(["target", "group_size"]):
        key = f"heatmap_{fields['episodes'].motif.iloc[0]}_{target}_top{size}"
        static[key], controls[key] = _panel(fields, samples, target, size, session, labels, limit, theme)
    return static, controls


def _panel(fields, samples, target, size, session, labels, limit, theme):
    """Return static and interactive figures for one target and group size; columns index trial bins."""
    classes = [(1, "Left"), (0, "Right")] if target != "outcome" else list(enumerate(
        ("Left rewarded", "Right rewarded", "Left unrewarded", "Right unrewarded")))
    bins = fields["unit_z"].shape[-1]
    centers = np.arange(len(labels))*bins + (bins/2 if bins == 20 else 0)
    width = len(labels)*bins
    blocks = []
    selection = fields["selection"]
    for region in ("PFC", "HPC"):
        probs = fields["tracks"].query("region == @region and target == @target").groupby("row_position").mean(numeric_only=True)
        blocks.append((f"{region} · decoder probability", None, probs, []))
        for code, name in classes:
            subset = samples.query("region == @region and class_id == @code").sort_values(["row_position","bin_left_elapsed_s"])
            members = selection.query("target == @target and region == @region and class_id == @code and group_size == @size").sort_values("rank")
            z = fields["unit_z"][members.index].reshape(len(members), width)
            # Two contiguous cells give the single mean stripe twice the height.
            matrix = np.vstack((z, subset.mean_z.to_numpy(), subset.mean_z.to_numpy()))
            blocks.append((f"{region} · {name}-{target} favoring", matrix, None, list(members.unit_id)))
    heights = [3 if m is None else len(m) for _,m,_,_ in blocks]
    title = f"{session}   |   {target.capitalize()} replay   |   Top {size} per population"
    fig, axes = plt.subplots(len(blocks), 1, figsize=(15, 3.5+sum(heights)*.20),
                             gridspec_kw={"height_ratios": heights})
    fig.subplots_adjust(left=.12,right=.91,top=.90,bottom=.08,hspace=.72)
    fig.suptitle(title, fontsize=16, y=.99)
    web = make_subplots(rows=len(blocks), cols=1, shared_xaxes=True, row_heights=heights,
                        subplot_titles=[b[0] for b in blocks], vertical_spacing=.045)
    for i,(ax,(name,matrix,probs,ids)) in enumerate(zip(axes,blocks)):
        row = i+1
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold", pad=3)
        if matrix is None:
            for code in (range(4) if bins==10 else [0]):
                y = probs[f"p_{code}"].reindex(fields["heatmap_rows"])
                label = classes[code][1] if bins==10 else "P(right)"
                ax.plot(centers,y,"o",ms=4,label=label)
                web.add_trace(go.Scatter(x=centers,y=y,mode="markers",name=label,showlegend=i==0),row=row,col=1)
            ax.set_ylim(-.08,1.08)
            ax.set_yticks([0,1])
            ax.set_ylabel("P(right)" if bins==20 else "P")
            web.update_yaxes(range=[-.08,1.08],row=row,col=1)
        else:
            image=ax.imshow(matrix,aspect="auto",interpolation="nearest",cmap="RdBu_r",vmin=-limit,vmax=limit,
                            extent=[0,width,len(matrix),0])
            ticks = [j+.5 for j in range(len(ids))]+[len(ids)+1]
            ticktext = [*ids,"MEAN"]
            ax.set_yticks(ticks,ticktext,fontsize=8)
            ax.axhline(len(ids),color=".25",lw=1)
            web.add_trace(go.Heatmap(z=matrix,x=np.arange(width)+.5,y=np.arange(len(matrix))+.5,
                                     coloraxis="coloraxis",hovertemplate="Training SD %{z:.2f}<extra></extra>",
                                     name=name),row=row,col=1)
            web.update_yaxes(range=[len(matrix),0],tickvals=ticks,ticktext=ticktext,row=row,col=1)
            web.add_hline(y=len(ids),line_width=1,row=row,col=1)
        ax.set_xlim(0,width)
        ax.set_xticks([])
        for x in np.arange(bins,width,bins):
            ax.axvline(x,color=".35",lw=.8)
            web.add_vline(x=x,line_color="gray",line_width=1,row=row,col=1)
        for x in centers:
            ax.axvline(x,color=".5",lw=.6,ls=":")
            web.add_vline(x=x,line_color="gray",line_width=.7,line_dash="dot",row=row,col=1)
    header = np.arange(len(labels))*bins+bins/2
    axes[0].set_xticks(header,[v.replace("<br>","\n") for v in labels],fontsize=8)
    axes[0].xaxis.tick_top()
    axes[0].set_title(blocks[0][0],loc="left",pad=32,fontsize=11)
    web.update_xaxes(showticklabels=False,range=[0,width])
    web.update_xaxes(side="top",tickvals=header,ticktext=labels,showticklabels=True,row=1,col=1)
    caption = ("Each trial spans −1 to +1 s; dotted line marks choice." if bins==20 else "Each trial spans 0 to +1 s after choice.")
    caption += f" Bins are 100 ms. Header shows context, chosen side and reward (+/−). Color saturates at ±{limit:g} training SD."
    fig.text(.12,.02,caption,fontsize=10)
    fig.colorbar(image,cax=fig.add_axes([.935,.34,.012,.29]),label="Activity (training SD)",extend="both")
    web.update_layout(title=title,template="plotly_dark" if theme=="dark" else "plotly_white",
                      height=int(430+sum(heights)*21),margin=dict(t=155,b=90,l=115,r=80),
                      coloraxis=dict(colorscale="RdBu_r",cmin=-limit,cmax=limit,colorbar=dict(title="SD",len=.32)),
                      legend=dict(orientation="h",y=1.10))
    web.layout.annotations[0].update(yshift=42)
    web.add_annotation(text=caption,x=.5,y=-.045,xref="paper",yref="paper",showarrow=False)
    return fig,web
