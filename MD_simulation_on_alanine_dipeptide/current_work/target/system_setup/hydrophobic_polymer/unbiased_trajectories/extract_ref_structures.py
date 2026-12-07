import MDAnalysis as mda

# load the trajectory and topology files
u = mda.Universe('output_nomass.pdb')

# select frames 0 and 10 from the trajectory
frames = [0, 10]

# write out each frame to a separate PDB file
for i, ts in enumerate(u.trajectory[frames]):
    filename = f"frame{i}.pdb"
    with mda.Writer(filename, u.atoms.n_atoms) as pdb:
        pdb.write(u.atoms)

