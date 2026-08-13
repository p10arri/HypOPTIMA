"""
visualize_geometries.py
========================
Visualizes a small hierarchical (tree-structured) set of embeddings under
three different representation geometries: Euclidean, Spherical, and
Hyperbolic (Poincare ball) -- mirroring the `Projector` module described in
this thesis.

The tree used here mirrors the 9C disease taxonomy (AMD spectrum vs.
non-AMD diseases, with CNV further split into three subtypes). Each node is
first assigned a raw 2D coordinate via a simple radial tree layout (root at
the origin, depth -> radius, siblings spread evenly in angle). These raw
coordinates play the role of Euclidean "backbone features" in the real
pipeline. The same raw coordinates are then passed through three
projections:

    - EuclideanProjector  : identity map (no change)
    - SphericalProjector  : L2 normalization onto the unit circle S^1
    - HyperbolicProjector : Euclidean norm clipping + exponential map at the
                            origin of the Poincare ball (curvature c)

For each geometry, tree edges are drawn along the *actual geodesics* of that
geometry: straight lines in the Euclidean plane, arcs along the unit circle
for the spherical case, and circular arcs orthogonal to the boundary circle
(true Poincare-disk geodesics) for the hyperbolic case.

Usage:
    python visualize_geometries.py --output tree_geometries.png
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

SCRIPT_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# 1. Tree definition (mirrors the 9C disease taxonomy)
# --------------------------------------------------------------------------
TREE = {
    "Retinal Condition": ["Healthy", "Retinal Pathology"],
    "Retinal Pathology": ["AMD", "Non-AMD"],
    "AMD": ["iAMD", "GA", "CNV"],
    "CNV": ["CNV1", "CNV2", "CNV3"],
    "Non-AMD": ["DME", "RVO", "Stargardt"],
}


def find_root(tree):
    """Auto-detects the tree's root: the one node that is a key in `tree`
    (i.e. has children) but never appears in any other node's children
    list. Raises a clear error instead of silently defaulting to a magic
    string like "root", which only worked by coincidence when the tree
    happened to use that literal name for its root node."""
    all_children = {c for children in tree.values() for c in children}
    candidates = [k for k in tree if k not in all_children]
    if len(candidates) != 1:
        raise ValueError(
            f"Could not uniquely determine the tree's root. Found "
            f"{len(candidates)} candidate root(s): {candidates}. A valid "
            f"tree must have exactly one node that is a key in TREE but "
            f"never appears in any other node's children list."
        )
    return candidates[0]


def get_children(tree, node):
    return tree.get(node, [])


def get_depth(tree, root):
    depth = {root: 0}
    stack = [root]
    while stack:
        n = stack.pop()
        for c in get_children(tree, n):
            depth[c] = depth[n] + 1
            stack.append(c)
    return depth


def get_parent_map(tree):
    parent = {}
    for p, children in tree.items():
        for c in children:
            parent[c] = p
    return parent


def count_leaves(tree, node):
    """Number of leaves in the subtree rooted at `node` (a leaf's own
    count is 1)."""
    children = get_children(tree, node)
    if not children:
        return 1
    return sum(count_leaves(tree, c) for c in children)


def assign_wedge_angles(tree, root):
    """Assigns every node (leaf OR internal) a collision-free angle via
    recursive wedge allocation, with slice width proportional to subtree
    size, rather than a flat pre-order traversal or equal-width slices.

    Each node's range [start, end) is divided into (leaf_count + 1) equal
    "units": one unit reserved for the node itself (placed at that unit's
    midpoint), and the remaining `leaf_count` units handed to its children,
    split among them in proportion to each child's OWN leaf count. This
    has three properties that matter here:

      1. Collision-free by construction: a node's own reserved unit never
         overlaps any descendant's territory, since descendants are
         confined entirely to the "remaining" units of the split.
      2. Proportional use of space: a subtree with many leaves gets
         proportionally more of the circle than a single-leaf branch, so a
         lone leaf sibling (e.g. "Healthy") no longer wastes as much
         circle as a sibling with a dozen descendants (e.g. "Retinal
         Pathology") -- both instead get space proportional to what they
         actually contain.
      3. Tree-distance-proportional spacing between EQUALLY SIZED
         siblings is preserved: if two children have the same leaf count,
         they still get equal-width slices, exactly as before.
    """
    angle = {}
    leaves_cache = {}

    def leaves_of(node):
        if node not in leaves_cache:
            leaves_cache[node] = count_leaves(tree, node)
        return leaves_cache[node]

    def recurse(node, start, end):
        children = get_children(tree, node)
        child_leaf_counts = [leaves_of(c) for c in children]
        total_units = 1 + sum(child_leaf_counts)  # +1 unit reserved for self
        unit_width = (end - start) / total_units

        # Reserve the first unit for this node itself.
        angle[node] = start + unit_width / 2

        # Divide the remaining units among children, proportional to each
        # child's own leaf count.
        cursor = start + unit_width
        for c, lc in zip(children, child_leaf_counts):
            width = lc * unit_width
            recurse(c, cursor, cursor + width)
            cursor += width

    recurse(root, 0.0, 2 * np.pi)
    return angle


# --------------------------------------------------------------------------
# 2. Radial tree layout -> raw 2D "backbone" coordinates
# --------------------------------------------------------------------------
def radial_layout(tree, root, radial_step=0.8):
    """Assigns every node an (x, y): a collision-free, tree-distance-
    proportional angle from `assign_wedge_angles`, and radius =
    depth * radial_step."""
    depth = get_depth(tree, root)
    angle = assign_wedge_angles(tree, root)

    coords = {}
    for node, d in depth.items():
        r = d * radial_step
        theta = angle[node]
        coords[node] = np.array([r * np.cos(theta), r * np.sin(theta)])
    return coords


# --------------------------------------------------------------------------
# 3. Projections (mirroring EuclideanProjector / SphericalProjector /
#    HyperbolicProjector from the thesis codebase)
# --------------------------------------------------------------------------
def project_euclidean(coords):
    return {k: v.copy() for k, v in coords.items()}


def project_spherical(coords, eps=1e-8):
    out = {}
    for k, v in coords.items():
        norm = np.linalg.norm(v)
        if norm < eps:
            # The root sits at the raw origin; give it an arbitrary point
            # on the circle so it can still be plotted/connected.
            out[k] = np.array([1.0, 0.0])
        else:
            out[k] = v / norm
    return out


def project_hyperbolic(coords, c=1.0, clip_r=2.3, eps=1e-5):
    out = {}
    sqrt_c = np.sqrt(c)
    for k, v in coords.items():
        norm = np.linalg.norm(v)
        if norm < eps:
            out[k] = np.zeros_like(v)
            continue
        # Euclidean clipping, as in HyperbolicProjector.forward
        factor = min(1.0, clip_r / norm)
        v_clipped = v * factor
        v_norm = np.linalg.norm(v_clipped)
        # Exponential map at the origin (Poincare ball, curvature c)
        scale = np.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
        x_hyp = v_clipped * scale
        # Re-projection for numerical safety (project_to_ball)
        max_norm = (1.0 - eps) / sqrt_c
        hyp_norm = np.linalg.norm(x_hyp)
        if hyp_norm > max_norm:
            x_hyp = x_hyp * (max_norm / hyp_norm)
        out[k] = x_hyp
    return out


# --------------------------------------------------------------------------
# 4. Geodesic edges for each geometry
# --------------------------------------------------------------------------
def euclidean_edge(p, q, num=2):
    return np.linspace(p, q, num)


def circle_edge(p, q, num=60):
    """Shorter arc between two points on the unit circle (S^1 geodesic)."""
    a1 = np.arctan2(p[1], p[0])
    a2 = np.arctan2(q[1], q[0])
    da = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
    thetas = a1 + np.linspace(0, da, num)
    return np.stack([np.cos(thetas), np.sin(thetas)], axis=1)


def _circumcircle(p1, p2, p3):
    """Centre and radius of the circle through three 2D points."""
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None, None
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) +
          (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) +
          (cx**2 + cy**2) * (bx - ax)) / d
    center = np.array([ux, uy])
    radius = np.linalg.norm(p1 - center)
    return center, radius


def poincare_geodesic(p, q, num=60):
    """True hyperbolic geodesic between p and q in the Poincare disk: a
    circular arc orthogonal to the unit circle (or a straight diameter if
    p, q, and the origin are collinear)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    cross = p[0] * q[1] - p[1] * q[0]
    if (abs(cross) < 1e-9 or np.linalg.norm(p) < 1e-9
            or np.linalg.norm(q) < 1e-9):
        return np.linspace(p, q, num)

    p_inv = p / np.dot(p, p)  # inversion through the unit circle
    center, radius = _circumcircle(p, q, p_inv)
    if center is None:
        return np.linspace(p, q, num)

    a1 = np.arctan2(p[1] - center[1], p[0] - center[0])
    a2 = np.arctan2(q[1] - center[1], q[0] - center[0])
    da = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
    thetas = a1 + np.linspace(0, da, num)
    return np.stack([center[0] + radius * np.cos(thetas),
                      center[1] + radius * np.sin(thetas)], axis=1)


# --------------------------------------------------------------------------
# 5. Plotting
# --------------------------------------------------------------------------
def plot_geometry(ax, tree, coords, edge_fn, title, boundary=None, depth=None):
    parent = get_parent_map(tree)
    for node, p_node in parent.items():
        edge_pts = edge_fn(coords[p_node], coords[node])
        ax.plot(edge_pts[:, 0], edge_pts[:, 1], color="#999999", lw=1.2, zorder=1)

    depths = depth if depth is not None else get_depth(tree, root=find_root(tree))
    max_depth = max(depths.values())
    cmap = plt.cm.viridis
    for node, xy in coords.items():
        color = cmap(depths[node] / max(max_depth, 1))
        ax.scatter(*xy, s=110, color=color, edgecolor="black",
                   linewidth=0.6, zorder=3)
        ax.annotate(node, xy, textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7)

    if boundary is not None:
        ax.add_patch(Circle((0, 0), boundary, fill=False,
                            color="black", linewidth=1.2, zorder=2))

    ax.set_title(title, fontweight="bold")
    ax.set_aspect("equal")
    ax.axis("off")


def main(output_path: str = None, radial_step: float = 0.8, curvature: float = 1.0):
    if output_path is None:
        output_path = str(SCRIPT_DIR / "tree_geometries.png")
    root = find_root(TREE)
    depth = get_depth(TREE, root=root)

    raw = radial_layout(TREE, root=root, radial_step=radial_step)
    euc = project_euclidean(raw)
    sph = project_spherical(raw)
    hyp = project_hyperbolic(raw, c=curvature)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    plot_geometry(axes[0], TREE, euc, euclidean_edge,
                  "Euclidean Space $\mathbb{E}^2$", depth=depth)
    plot_geometry(axes[1], TREE, sph, circle_edge,
                  "Spherical Space $\mathbb{S}^2$",
                  boundary=1.0, depth=depth)
    plot_geometry(axes[2], TREE, hyp, poincare_geodesic,
                  "Hyperbolic Space (Poincaré ball model) $\mathbb{D}_c^2$",
                  boundary=1.0 / np.sqrt(curvature), depth=depth)

    fig.suptitle("Tree Embeddings Under Three Projections",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str,
                        default=str(SCRIPT_DIR / "tree_geometries.png"),
                        help="Output image path (default: next to this script).")
    parser.add_argument("--radial-step", type=float, default=0.8,
                        help="Euclidean radial step per tree depth level.")
    parser.add_argument("--curvature", type=float, default=1.0,
                        help="Poincare ball curvature c.")
    args = parser.parse_args()
    main(args.output, args.radial_step, args.curvature)