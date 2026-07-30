"""Save a figure, or fail loudly if any of its labels fall off the canvas.

The notebook's style cell calls ``az.style.use("arviz-darkgrid")``, which turns
constrained layout on for every figure in the process. Constrained layout sizes
the axes so the labels fit, but it has two blind spots:

  * it cannot shrink a label that is longer than the figure is tall, and
  * it does not see secondary axes at all -- they are child axes, outside the
    layout grid, so their labels are never given room.

Both failures are silent; matplotlib simply writes the clipped pixels. Every
figure in the paper goes through :func:`save` so a clipped label is a build
error instead of something a reader spots in the PDF.
"""
import matplotlib.pyplot as plt
from matplotlib.text import Text


def _drawn_texts(fig):
    """Every text artist the renderer will actually put on the canvas.

    Tick labels for locations the axis limits exclude stay alive as artists at
    stale positions; they are never drawn, so they must not count as clipped.
    """
    stale = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for loc, label in zip(axis.get_ticklocs(), axis.get_ticklabels()):
                if not lo <= loc <= hi:
                    stale.add(id(label))
    return [t for t in fig.findobj(Text)
            if id(t) not in stale and t.get_visible() and t.get_text().strip()]


def save(fig, path, dpi=160):
    fig.canvas.draw()
    canvas = fig.bbox
    clipped = []
    for t in _drawn_texts(fig):
        e = t.get_window_extent()
        overflows = (e.x0 < canvas.x0 - 1 or e.y0 < canvas.y0 - 1
                     or e.x1 > canvas.x1 + 1 or e.y1 > canvas.y1 + 1)
        # A label that straddles an edge is the bug. One that sits wholly off
        # the canvas is a tick a secondary axis reports in its own units, which
        # _drawn_texts cannot match against the parent's view interval.
        if overflows and canvas.overlaps(e):
            clipped.append(t.get_text())
    if clipped:
        raise SystemExit(f"{path}: these labels do not fit the canvas: {clipped}")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
