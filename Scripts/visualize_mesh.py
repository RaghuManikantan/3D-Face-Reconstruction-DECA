
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def render_assignment_views(obj_path, out_prefix):
    mesh = trimesh.load(obj_path, process=False)

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    # Convert DECA/FLAME coordinates for Matplotlib
    vertices = np.column_stack([
        vertices[:, 0],
        vertices[:, 2],
        vertices[:, 1]
    ])

    vertices = vertices - vertices.mean(axis=0)

    views = {
        "front": 0,
        "three_quarter": 45
    }

    for name, angle_deg in views.items():
        angle = np.radians(angle_deg)

        rotation = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle),  np.cos(angle), 0],
            [0,              0,             1]
        ])

        rotated = vertices @ rotation.T

        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection="3d")

        surface = Poly3DCollection(
            rotated[faces],
            linewidths=0.02,
            alpha=1.0
        )
        ax.add_collection3d(surface)

        center = rotated.mean(axis=0)
        radius = np.ptp(rotated, axis=0).max() / 2

        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)

        ax.view_init(elev=0, azim=-90)
        ax.set_axis_off()
        plt.tight_layout()

        output_file = f"{out_prefix}_{name}.png"

        plt.savefig(
            output_file,
            dpi=250,
            bbox_inches="tight",
            pad_inches=0.05
        )

        plt.close()
        print(f"Saved: {output_file}")


if __name__ == "__main__":
    print("DECA mesh visualization utility")
