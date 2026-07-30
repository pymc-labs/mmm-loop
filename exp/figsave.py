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


def save(fig, path, dpi=160):
    fig.canvas.draw()
    canvas = fig.bbox
    clipped = []
    for t in fig.findobj(Text):
        if not t.get_text().strip() or not t.get_visible():
            continue
        e = t.get_window_extent()
        outside = (e.x0 < canvas.x0 - 1 or e.y0 < canvas.y0 - 1
                   or e.x1 > canvas.x1 + 1 or e.y1 > canvas.y1 + 1)
        # A label that straddles the edge is the bug we are hunting. One that
        # sits wholly outside is a tick label for a location the axis limits
        # exclude: matplotlib keeps the artist around but never draws it.
        if outside and canvas.overlaps(e):
            clipped.append(t.get_text())
    if clipped:
        raise SystemExit(f"{path}: these labels do not fit the canvas: {clipped}")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
