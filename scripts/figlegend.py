"""Shared helper: put a legend just below everything the figure already draws, centred, without overlapping axis labels."""
def bottom_legend(fig, axs, handles=None, labels=None, ncol=2, fontsize=7, gap=0.025):
    axs = axs if isinstance(axs, (list, tuple)) else [axs]
    for a in axs:
        lg = a.get_legend()
        if lg is not None: lg.remove()
    if handles is None:
        handles, labels = axs[0].get_legend_handles_labels()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    y0 = min(a.get_tightbbox(r).transformed(inv).y0 for a in axs)
    return fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y0 - gap), ncol=ncol,
                      fontsize=fontsize, frameon=False, handletextpad=0.35, columnspacing=1.6)
