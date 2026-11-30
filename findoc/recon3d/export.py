"""Save and visualise 3D results: PLY point clouds and meshes, a preview image.

PLY ("polygon file format") is a simple text format for points and meshes that MeshLab,
Blender, CloudCompare and online viewers open directly.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# Output paths.
from pathlib import Path

# OpenCV: drawing and image writing.
import cv2

# NumPy: point arrays, SVD, saving maps.
import numpy as np

# The 3D result (points, mesh, flat page, maps).
from findoc.recon3d.pipeline import Flattening


def write_ply_points(path: Path, xyz: np.ndarray, bgr: np.ndarray) -> Path:
    # Create the folder if needed.
    path.parent.mkdir(parents=True, exist_ok=True)
    # PLY header: number of points, x/y/z as floats, colour as bytes.
    lines = [
        "ply", "format ascii 1.0", f"element vertex {len(xyz)}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue", "end_header",
    ]  # fmt: skip
    # One line per point: position, then colour as R G B (OpenCV stores B G R).
    lines += [
        f"{x:.5f} {y:.5f} {z:.5f} {c[2]} {c[1]} {c[0]}"
        for (x, y, z), c in zip(xyz, bgr, strict=True)
    ]
    # Write the file.
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    # Path written.
    return path


def write_ply_mesh(path: Path, xyz: np.ndarray, tris: np.ndarray) -> Path:
    # Create the folder if needed.
    path.parent.mkdir(parents=True, exist_ok=True)
    # PLY header for a mesh: vertices and triangle faces.
    lines = [
        "ply", "format ascii 1.0", f"element vertex {len(xyz)}",
        "property float x", "property float y", "property float z",
        f"element face {len(tris)}", "property list uchar int vertex_indices", "end_header",
    ]  # fmt: skip
    # Vertex lines.
    lines += [f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in xyz]
    # Face lines: "3" vertices followed by their indices.
    lines += [f"3 {a} {b} {c}" for a, b, c in tris]
    # Write the file.
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    # Path written.
    return path


def preview(result: Flattening, size: tuple[int, int] = (1400, 520)) -> np.ndarray:
    """Left: oblique view of the reconstructed page (wireframe coloured by height above the
    page plane, plus the page's 3D points). Right: the flattened page."""
    # Canvas size.
    w, h = size
    # White canvas.
    canvas = np.full((h, w, 3), 255, np.uint8)
    # Left half: 3D view; right half: flat page.
    half = w // 2
    # Draw the 3D page if a mesh exists.
    if result.mesh_xyz is not None and result.mesh_tris is not None:
        # Mesh vertices.
        xyz = result.mesh_xyz
        # Their centre.
        c = xyz.mean(axis=0)
        # Principal axes of the vertices: the first two lie along the page, the third is its normal.
        _, _, vt = np.linalg.svd(xyz - c, full_matrices=False)
        loc = (xyz - c) @ vt.T  # a, b along the page, n = height
        # Make heights point consistently up.
        if np.median(loc[:, 2]) > 0:
            loc[:, 2] *= -1
        # View the page tilted by 55 degrees.
        tilt = np.deg2rad(55)
        y = loc[:, 1] * np.cos(tilt) - loc[:, 2] * np.sin(tilt) * 3.0  # exaggerate relief x3
        # Screen x: along the page.
        x = loc[:, 0]
        # Scale to fit the left half.
        s = 0.9 * min(half / (np.ptp(x) + 1e-9), h / (np.ptp(y) + 1e-9))
        # Screen coordinates with a 5% margin.
        px = np.column_stack([(x - x.min()) * s + 0.05 * half, (y - y.min()) * s + 0.05 * h])
        # Height of each vertex.
        z = loc[:, 2]
        # Height normalised to 0..1.
        zn = (z - z.min()) / (np.ptp(z) + 1e-9)
        # Colour each vertex by height (TURBO map: blue low, red high).
        cols = cv2.applyColorMap((zn * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[
            :, 0
        ]
        # Wireframe: draw two edges of every triangle.
        for a, b, cc in result.mesh_tris:
            for i, j in ((a, b), (b, cc)):
                # Edge colour from its first vertex.
                col = tuple(int(v) for v in cols[i])
                # Draw the edge.
                cv2.line(
                    canvas, tuple(px[i].astype(int)), tuple(px[j].astype(int)), col, 1, cv2.LINE_AA
                )
        # Caption for the 3D view.
        cv2.putText(
            canvas,
            "3D page (height x3, colour = height)",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
        )
    # Right half: the flattened page.
    if result.flat is not None:
        # The flat page image.
        f = result.flat
        # Scale to fit the right half.
        s = min((w - half - 20) / f.shape[1], (h - 40) / f.shape[0])
        # Resized page.
        small = cv2.resize(
            f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA
        )
        # Top margin.
        y0 = 30
        # Paste it into the canvas.
        canvas[y0 : y0 + small.shape[0], half + 10 : half + 10 + small.shape[1]] = small
        # Caption for the flat page.
        cv2.putText(
            canvas,
            "flattened from 3D (ARAP)",
            (half + 10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
        )
    # The preview picture.
    return canvas


def save_recon(result: Flattening, out_dir: Path, stem: str) -> list[Path]:
    """Point cloud, page mesh, correspondence map and preview (whatever is available)."""
    # Files written.
    written: list[Path] = []
    # The structure-from-motion reconstruction, if any.
    rec = result.rec
    # Save the coloured point cloud.
    if rec is not None and rec.points:
        # Point ids and positions.
        ids, pts = rec.point_array()
        # Write points with their colours.
        written.append(write_ply_points(out_dir / f"{stem}_points.ply", pts, rec.colors(ids)))
    # Save the mesh and the preview when flattening succeeded.
    if result.ok and result.mesh_xyz is not None and result.mesh_tris is not None:
        # The page mesh.
        written.append(
            write_ply_mesh(out_dir / f"{stem}_mesh.ply", result.mesh_xyz, result.mesh_tris)
        )
        # The preview image.
        out = out_dir / f"{stem}_recon3d.jpg"
        cv2.imwrite(str(out), preview(result))
        written.append(out)
    # Save the flat-to-photo pixel maps (compressed NumPy file).
    if result.map_x is not None and result.map_y is not None:
        out = out_dir / f"{stem}_flatmap.npz"
        np.savez_compressed(out, map_x=result.map_x, map_y=result.map_y)
        written.append(out)
    # All paths written.
    return written
