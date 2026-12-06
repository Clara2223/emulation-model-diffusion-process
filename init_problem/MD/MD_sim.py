import argparse
from datetime import datetime
from pathlib import Path
import numba as nb
from numba import jit

import matplotlib.pyplot as plt
import numpy as np

from .TST_rate import well_amplitude_for_rate
from .plot import plot_simulation
from .potentials import compute_potential

SAVE_EVERY = 10


def scientific_count(value):
    digits = str(int(value))
    significant = digits[1:].rstrip("0")
    return f"{digits[0]}{'.' + significant if significant else ''}e{len(digits) - 1}"


def main():
    parser = argparse.ArgumentParser(description="Generate Langevin MD training data")
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=2,
                        help="Save x,y (2D) or x,y plus normalized time (3D)")
    parser.add_argument(
        "--potential",
        choices=("double-well", "chain"),
        default="double-well",
    )
    parser.add_argument("--n-trajectories", type=int, default=1, help="Number of independent MD trajectories to simulate")
    parser.add_argument("--n-steps", type=int, default=100_000_000)
    parser.add_argument("--burn-in", type=int, default=50_000)
    parser.add_argument("--init_pos", type=int, default=-1.0)
    parser.add_argument(
        "--well-width", type=float, default=0.5,
        help="Gaussian well width in x and y (default: 0.5).",
    )
    parser.add_argument(
        "--well-separation", type=float, default=2.0,
        help="Double-well center-to-center distance (default: 2.0).",
    )
    parser.add_argument(
        "--n-cells", type=int, default=8,
        help="Number of repeated cells in the periodic chain (two wells per cell; default: 8).",
    )
    amplitude_options = parser.add_mutually_exclusive_group()
    amplitude_options.add_argument(
        "--well-amplitude", type=float,
        help="Fixed depth of each Gaussian well; defaults to 3 when no target is supplied.",
    )
    amplitude_options.add_argument(
        "--target-transitions-half", type=float,
        help="Expected TST transitions in the first half of saved MD; estimates the well amplitude.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "train_data")
    parser.add_argument("--plot-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if args.n_steps <= args.burn_in:
        parser.error("--n-steps must be greater than --burn-in")
    if args.n_trajectories < 1:
        parser.error("--n-trajectories must be positive")
    if args.n_cells < 1:
        parser.error("--n-cells must be positive")
    if not np.isfinite(args.well_width) or args.well_width <= 0:
        parser.error("--well-width must be finite and positive")
    if not np.isfinite(args.well_separation) or args.well_separation <= 0:
        parser.error("--well-separation must be finite and positive")
    if args.well_amplitude is not None and args.well_amplitude <= 0:
        parser.error("--well-amplitude must be positive")
    if args.target_transitions_half is not None and args.target_transitions_half <= 0:
        parser.error("--target-transitions-half must be positive")
    is_chain = args.potential == "chain"
    if is_chain and args.well_separation != 2.0:
        parser.error("--well-separation applies only to double-well; use --n-cells for chain")
    
    
    
    # Reduced-unit Langevin parameters; ål the double well retains its confining spring
    np.random.seed(3)
    dt, mass, gamma, kBT = 0.005, 1.0, 1.0, 0.4
    n_steps, burn_in = args.n_steps, args.burn_in
    sigma_x = sigma_y = args.well_width
    k_confine = k_y_confinement = 0.2
    well_amplitude = 3.0 if args.well_amplitude is None else args.well_amplitude
    if args.target_transitions_half is not None:
        half_production_time = 0.5 * (n_steps - burn_in) * dt
        target_transition_rate = args.target_transitions_half / half_production_time
        tst_parameters = {
            "kBT": kBT,
            "mass": mass,
            "well_width": sigma_x,
            "confinement": k_confine,
            "well_separation": args.well_separation,
        }
        well_amplitude = well_amplitude_for_rate(
            target_transition_rate, **tst_parameters,
        )
    A1 = A2 = well_amplitude

    box_length = 16.0
    n_cells = args.n_cells
    cell_spacing = box_length / n_cells
    chain_well_separation = cell_spacing / 2
    cell_centers = cell_spacing * np.arange(n_cells)
    well_x_centers = (
        cell_centers[:, None]
        + [-chain_well_separation / 2, chain_well_separation / 2]
    ).ravel()
    well_amplitudes = np.tile([A1, A2], n_cells)
    double_well_centers = np.array([
        [-args.well_separation / 2, 0.0],
        [args.well_separation / 2, 0.0],
    ])

    @jit(nopython=True)
    def potential(x, y):
        x, y = np.asarray(x), np.asarray(y)
        
        if is_chain:
            dx = (x[..., None] - well_x_centers + box_length / 2) % box_length - box_length / 2
            dy = y[..., None]
            wells = well_amplitudes * np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
            return -np.sum(wells, axis=-1) + 0.5 * k_y_confinement * y**2
        
        dx, dy = x[..., None] - double_well_centers[:, 0], y[..., None] - double_well_centers[:, 1]
        wells = A1 * np.exp(-0.5 * (dx**2 + dy**2) / sigma_x**2)
        return -np.sum(wells, axis=-1) + 0.5 * k_confine * (x**2 + y**2)

    @jit(nopython=True)
    def forces(x, y):
        
        if is_chain:
            dx = (x - well_x_centers + box_length / 2) % box_length - box_length / 2
            dy = y
            wells = well_amplitudes * np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
            return -np.sum(wells * dx / sigma_x**2), -np.sum(wells * dy / sigma_y**2) - k_y_confinement * y
        
        dx, dy = x - double_well_centers[:, 0], y - double_well_centers[:, 1]
        wells = A1 * np.exp(-0.5 * (dx**2 + dy**2) / sigma_x**2)
        return (-np.sum(wells * dx / sigma_x**2) - k_confine * x,
                -np.sum(wells * dy / sigma_y**2) - k_confine * y)

    # Underdamped Langevin dynamics; only the chain wraps periodically in x.
    start_x = -chain_well_separation / 2 if is_chain else args.init_pos
    position = np.array([start_x, 0.0])
    velocity = np.zeros(2)
    noise_scale = np.sqrt(2 * gamma * kBT * dt) / mass
    
    n_trajectories = args.n_trajectories
    n_saved = (n_steps - burn_in + SAVE_EVERY - 1) // SAVE_EVERY
    
    all_positions = np.empty((n_trajectories, n_saved, 2), dtype=np.float32)
    all_velocities = np.empty((n_trajectories,n_saved, 2), dtype=np.float32)
    all_energies = np.empty((n_trajectories, n_saved), dtype=np.float32)
    initial_positions = np.empty((n_trajectories, 2), dtype=np.float32)
    
    for traj in range(n_trajectories):
        # Init x position
        position = np.array([start_x, 0.0])
        velocity = np.zeros(2)
        
        # random perturbation for different init cond. per trajectory
        #position += np.random.normal(0, 1, size=2)
        initial_positions[traj] = position.copy()  # Save true init pos. of this trajectory

        traj_positions = np.empty((n_saved, 2), dtype=np.float32)
        traj_velocities = np.empty((n_saved, 2), dtype=np.float32)
        traj_energies = np.empty(n_saved, dtype=np.float32)

        for step in range(n_steps):
            force = np.asarray(forces(position[0], position[1]))
            velocity += (force - gamma * velocity) * (dt / mass) + noise_scale * np.random.normal(size=2)
            position += velocity * dt

            if args.potential == "chain":
                position[0] %= box_length

            if step >= burn_in and (step - burn_in) % SAVE_EVERY == 0:
                output_index = (step - burn_in) // SAVE_EVERY
                traj_positions[output_index] = position
                traj_velocities[output_index] = velocity
                traj_energies[output_index] = potential(position[0], position[1])

        all_positions[traj] = traj_positions
        all_velocities[traj] = traj_velocities
        all_energies[traj] = traj_energies
    
    md_time = np.arange(burn_in, n_steps, SAVE_EVERY) * dt
    

    positions = all_positions
    if args.dimension == 3:
        normalized_time = np.broadcast_to(
            np.linspace(0, 1, n_saved, dtype=np.float32)[None, :],
            (n_trajectories, n_saved),
        )
        positions = np.concatenate((positions, normalized_time[..., None]), axis=2)

    date = datetime.now().strftime("%Y%m%d_%H%M")
    potential_name = args.potential.replace("-", "_")
    amplitude_label = f"{well_amplitude:.2f}".rstrip("0").rstrip(".").replace(".", "p")
    width_label = f"{args.well_width:.2f}".rstrip("0").rstrip(".").replace(".", "p")
    separation_label = (
        f"_wellD{args.well_separation:.2f}".rstrip("0").rstrip(".").replace(".", "p")
        if not is_chain else ""
    )
    parameter_name = f"_{n_cells}cells" if is_chain else ""

    data_path = args.output_dir / (
        f"{args.dimension}D_{potential_name}{parameter_name}{separation_label}_"
        f"wellW{width_label}_"
        f"wellA{amplitude_label}_"
        f"{scientific_count(n_steps)}steps_"
        f"{scientific_count(burn_in)}burn_{date}.npz"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = args.plot_dir / f"viz_{data_path.stem}.png"
    
    np.savez_compressed(
        data_path,
        positions=positions,                 # shape: (n_trajectories, n_saved, 2 or 3)
        initial_positions=initial_positions, # Shape: (n_trajectories, 2)
        md_time=md_time,
        dt=dt,
        velocities=all_velocities,
        energy=all_energies,
        save_stride=SAVE_EVERY,
        potential_type="double-well" if not is_chain else "chain",
        well_amplitude=A1,
        well_width=args.well_width,
        well_separation=args.well_separation,
        n_cells=n_cells,
        box_length=box_length,
    )
    


    plot_simulation(data_path, plot_path)

if __name__ == "__main__":
    main()