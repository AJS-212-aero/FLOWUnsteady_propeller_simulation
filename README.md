# Aircraft Propeller Simulation

This repository contains the scripts, geometry files, simulation data, and results used for a Bachelor’s Thesis

## Software

- Julia
- FLOWUnsteady
- FLOWVLM
- FLOWVPM
- XFOIL
- ParaView
- Python

## Simulated Flight Regimes

- Climb
- Cruise

## Folder layout

- `cruise_regime.jl`, `climb_regime.jl` - current working versions of the simulation scripts
- `clarky_database/` - shared propeller geometry and airfoil data
- `H5_reader/` - Python readers for particle field files
- `thesis_results/` - frozen thesis scripts, results and plots (the git tag `thesis-final` marks the original state)
- `results/` - new runs, one subfolder per `run_name`; raw `.h5`, `.xmf` and `.vtk` files are not committed

## Author

Alen Jakupek Strbad

## License

This project is licensed under the terms specified in the [LICENSE](LICENSE) file.
