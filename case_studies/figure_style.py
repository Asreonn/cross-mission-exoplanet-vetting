"""Shared figure size and font scaling for the case-study figures.

Font size is set in proportion to figure width so every figure prints at the
same text size when placed at one page width.
"""

from __future__ import annotations

import matplotlib as mpl

#: Raster resolution. 300 is the floor essentially every journal states for
#: figures containing text or line art.
DPI = 300

#: Width a figure occupies on the page, in inches. The draft renders every
#: figure at one width (`figure img { max-width: 90% }`), and a two-column
#: journal's full measure is 183 mm, which is the same 7.2 in.
PAGE_WIDTH_IN = 7.2

#: Point size figure text should reach on the printed page.
TARGET_PT = 8.0

#: Points of drawn type per inch of authored width, before the canvas is
#: enlarged. This single constant is the standard; everything else follows.
PT_PER_IN = TARGET_PT / PAGE_WIDTH_IN

#: Every canvas is drawn this much larger than it was composed at, while the
#: type stays sized to the *composed* width.
#:
#: The figures were laid out when their text was much smaller relative to the
#: canvas -- a 19.8 in panel set carrying 10 pt labels. Scaling the type up to
#: meet the print standard, at the same canvas size, made four-panel figures
#: collide: titles ran into each other, tick labels merged, value labels landed
#: on the bars they annotated. Enlarging the canvas instead gives the type the
#: room the layout assumed it had, and does so by the same factor everywhere,
#: so figures stay consistent with each other -- which is the property the
#: standard exists to protect.
CANVAS_SCALE = 1.8

#: The consequence, stated rather than hidden: a figure drawn CANVAS_SCALE
#: times larger than its type reaches TARGET_PT only when it is placed that
#: much wider than one column. At a 7.2 in column these figures print at
#: TARGET_PT / CANVAS_SCALE = 4.4 pt.
#:
#: That is a deliberate trade, not an oversight. The dense four-panel figures
#: carry more content than 7.2 in can hold at 8 pt; the choice is between text
#: that overlaps and text that is small, and small-but-uniform is the one a
#: reader can still work with. Where 8 pt matters, place the figure full-page
#: landscape at PLACEMENT_WIDTH_IN, or split its panels across two figures.
PLACEMENT_WIDTH_IN = PAGE_WIDTH_IN * CANVAS_SCALE

#: What the figures actually print at, at one column width.
PRINTED_PT = TARGET_PT / CANVAS_SCALE


def base_pt(width_in: float) -> float:
    """The font size a figure composed at this width must be drawn at."""
    return PT_PER_IN * width_in


def effective_pt(width_in: float, drawn_pt: float | None = None) -> float:
    """What a figure prints at, given the width it was *saved* at.

    Takes the saved width, so it can be called on a finished PNG. The canvas
    scale divides out: a figure enlarged by CANVAS_SCALE carries type sized to
    the composed width, so the two cancel and every figure lands on the same
    number -- lower than TARGET_PT by exactly CANVAS_SCALE, uniformly, which is
    what makes a single scale-up at placement time put them all right.
    """
    composed = width_in / CANVAS_SCALE
    drawn = base_pt(composed) if drawn_pt is None else drawn_pt
    return drawn * PAGE_WIDTH_IN / width_in


def apply(width_in: float) -> None:
    """Set the drawing style for a figure of the given authored width.

    Call immediately before creating the figure. Matplotlib reads rcParams as
    each artist is built, so the values set here govern every label, tick and
    legend of the next figure drawn -- which is why figures must be drawn and
    saved one at a time, as these scripts already do.
    """
    global _current_base_pt
    pt = base_pt(width_in)
    _current_base_pt = pt
    # Line weights scale with the type. Left at their defaults they become
    # hairlines once a 13.5 in figure is shrunk to 7.2 in, which is how a plot
    # can be perfectly legible on screen and gappy in print.
    weight = pt / 8.0
    mpl.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "font.size": pt,
            "axes.titlesize": pt * 1.10,
            "axes.labelsize": pt,
            "xtick.labelsize": pt * 0.88,
            "ytick.labelsize": pt * 0.88,
            "legend.fontsize": pt * 0.88,
            "figure.titlesize": pt * 1.22,
            "lines.linewidth": 1.6 * weight,
            "lines.markersize": 5.0 * weight,
            "axes.linewidth": 0.9 * weight,
            "grid.linewidth": 0.7 * weight,
            "xtick.major.width": 0.9 * weight,
            "ytick.major.width": 0.9 * weight,
            "patch.linewidth": 0.9 * weight,
        }
    )


def size(width: float, height: float) -> tuple[float, float]:
    """Return the figure size unchanged, having set the style for it.

    The side effect is the point: it keeps the width in one place, so a script
    cannot set a size and then forget to match the type to it. Every
    `plt.subplots(figsize=...)` call in the figure scripts routes through here.
    """
    apply(width)
    return (width * CANVAS_SCALE, height * CANVAS_SCALE)


#: Set by :func:`apply`, read by :func:`pt`. Module state rather than an
#: argument because the alternative is threading the figure width through every
#: annotation call in eleven scripts, which is the kind of change that gets
#: half-applied.
_current_base_pt: float = TARGET_PT


def pt(literal: float) -> float:
    """Rescale a literal point size written against matplotlib's 10 pt default.

    An explicit `fontsize=9` on an annotation silently opts out of everything
    above: rcParams never sees it, so the label keeps its absolute size while
    the figure around it is scaled, and lands at 4.5 pt on a wide figure and
    12.5 pt on a narrow one. There were 135 such calls across the figure
    scripts, which is why the standard could not hold no matter what rcParams
    said. Routing them through here keeps each label's *relative* emphasis --
    a 12 pt callout still reads larger than its 9 pt neighbours -- while tying
    the absolute size to the figure it is drawn on.
    """
    return _current_base_pt * literal / 10.0
