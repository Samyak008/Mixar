import trimesh

# Load and show
mesh = trimesh.load("models/branch.obj", process=False)
mesh.show()