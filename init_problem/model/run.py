import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import (
    evenly_spaced_indices,
    get_chain_geometry,
    get_potential_settings,
    holdout_count,
    load_equilibrium_bundle,
    sample_selection_indices,
    training_validation_indices,
)
from .checkpoint import (
    checkpoint_option,
    checkpoint_settings,
    load_training_checkpoint,
    resolve_checkpoint_data,
)

from .model_2D import (
    DEVICE,
    model_VERSION,
    DiffusionModel,
    FlowModel,
)

from .predict import (
    RESULTS_VIEWS,
    calculate_wasserstein_comparison,
    calculate_potential_energy_wasserstein,
    calculate_einstein_diffusion,
    calculate_kramers_rate,
    histogram_distances,
    log_prediction,
    plot_training_loss,
    plot_results,
    sample_flow,
    sample_score,
)

from .train import train_flow, train_score
#1e8steps_5e4burn is standard, so in case written otherwise=this is the case when not mentioned.


#DEFAULT_DATA = Path(__file__).resolve().parents[1] / "train_data" / "2D_double_well_data_100000000steps_50000burn.npz"
#DEFAULT_DATA = Path(__file__).resolve().parents[1] / "train_data" / "3D_double_well_data_100000000steps_50000burn.npz"
#DEFAULT_DATA = Path(__file__).resolve().parents[1] / "train_data" / "2D_periodic_double_well_chain_1e8steps_5e4burn_20261009_0930.npz",
#DEFAULT_DATA = Path(__file__).resolve().parents[1] / "train_data" / "2D_double_well_chain_1e8steps_5e4burn_20261009_0930.npz",
    
### DOUBLE WELL
#DEFAULT_DATA = Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "2D_double_well_1e8steps_5e4burn_20261009_1429.npz"
#DEFAULT_DATA = Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "3D_double_well_1e8steps_5e4burn_20261021_2056.npz"

fine_tuning_trans10_pos1= Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "3D_double_well_adjusted_1e8steps_5e4burn_20261119_1017_1trans.npz"
    #fine_tuning_trans11_pos1= Path(__file__).resolve().parents[1] /"MD"/ "train_data" / ".npz"
fine_tuning_trans4_pos1= Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "3D_double_well_adjusted_1e8steps_5e4burn_20261119_1040_4trans.npz"
    #fine_tuning_amp3_pos1= Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "3D_double_well_1e8steps_5e4burn_20261021_2056.npz"
#DEFAULT_DATA = Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "3D_double_well_1e8steps_0e0burn_20261101_2142.npz"

#DEFAULT_DATA = Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "3D_double_well_20261119_1350.npz"
# the data used for the initial checkpoint i.e. not the transferability system
DEFAULT_DATA = "/work3/s214471/thesis/MD_data/3D_double_well_20261119_1350_trans3219.npz"


#### chain of wells
#DEFAULT_DATA = Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "3D_chain_1e8steps_5e4burn_20261021_2133.npz"
#DEFAULT_DATA = Path(__file__).resolve().parents[1] /"MD"/ "train_data" / "2D_chain_1e8steps_5e4burn_20261019_2112.npz"


#"double_well_data_100000000steps_50000burn_20260918_115938.npz"

def run_training_and_eval(
    argv=None,
    *,
    loaded_bundle=None,
    preloaded_checkpoint=None,
    pretrained_settings=None,
    data_metadata=None,
    on_epoch_end=None,
    wasserstein_test_data=None,
):
    #inputs 
    parser = argparse.ArgumentParser(description="Train a 2D position diffusion or flow model.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--evenly-spaced", action="store_true",
        help="Select evenly spaced samples from the trajectory (default: random)",
    )
    parser.add_argument(
        "--period", type=float,
        help="Override the chain period (defaults to the data archive's box_length)",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--generated-samples", type=int, default=1_000)
    parser.add_argument("--model", choices=("diffusion", "flow"))
    parser.add_argument(
        "--trajectory", type=int, help="1-based trajectory to train on (default: 1)",
    )
    parser.add_argument("--n-levels", type=int)
    parser.add_argument(
        "--steps-per-level", type=int,
        help="Score-based Langevin correction updates at each noise level (diffusion)",
    )
    parser.add_argument(
        "--ode-steps", type=int,
        help="Numerical integration steps over the flow model's transport interval",
    )
    parser.add_argument("--diffusion-frames", type=int)
    parser.add_argument(
        "--wasserstein-method",
        choices=("exact", "sinkhorn", "sliced"),
        default="sliced",
    )
    parser.add_argument(
        "--results-view",
        choices=RESULTS_VIEWS,
        default="summary",
        help="Choose the default 2x2 results figure, a legacy layout, or one full-size panel.",
    )
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument("--resume-checkpoint", type=Path)
    checkpoint_group.add_argument(
        "--finetune-checkpoint",
        type=Path,
        help="Initialize from checkpoint weights with a fresh optimizer.",
    )
    parser.add_argument(
        "--save-checkpoint",
        action="store_true",
        help="Save model and optimizer state after training",
    )
    parser.add_argument("--finetuning", action="store_true")
    parser.add_argument(
        "--freeze-hidden-layers",
        type=int,
        help="Freeze the first 0, 1, or 2 hidden Linear layers; the output layer remains trainable.",
    )
    parser.add_argument("--holdout-fraction", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-tag")
    parser.add_argument(
        "--sweep-run",
        action="store_true",
        help="Skip plots and diagnostics for sweep orchestration.",
    )
    parser.add_argument(
        "--save-generated-samples",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "predictions",
    )
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    if args.sweep_run and (
        not args.run_tag
        or args.run_tag in {".", ".."}
        or Path(args.run_tag).name != args.run_tag
    ):
        parser.error("--sweep-run requires a simple --run-tag filename")
    resume_checkpoint = None
    finetune_checkpoint = preloaded_checkpoint
    settings = {}
    if args.resume_checkpoint is not None:
        resume_checkpoint = load_training_checkpoint(args.resume_checkpoint)
        settings = checkpoint_settings(args.resume_checkpoint, resume_checkpoint)
        if args.data is None:
            args.data = resolve_checkpoint_data(
                args.resume_checkpoint, settings, Path(__file__).resolve().parents[1],
            )
    elif args.finetune_checkpoint is not None:
        if finetune_checkpoint is None:
            finetune_checkpoint = load_training_checkpoint(args.finetune_checkpoint)
        finetune_settings = pretrained_settings or checkpoint_settings(
            args.finetune_checkpoint, finetune_checkpoint,
        )
        saved_model = finetune_settings.get("model")
        if args.model is not None and saved_model is not None and args.model != saved_model:
            parser.error("--model must match the fine-tuning checkpoint")
        args.model = args.model or saved_model
        if args.data is None:
            args.data = resolve_checkpoint_data(
                args.finetune_checkpoint,
                finetune_settings,
                Path(__file__).resolve().parents[1],
            )
    args.data = args.data or DEFAULT_DATA
    if data_metadata is None:
        potential_type, barrier_amplitude, barrier_width, well_amplitude = (
            get_potential_settings(args.data)
        )
        archive_period, n_cells = get_chain_geometry(args.data)
    else:
        (
            potential_type, barrier_amplitude, barrier_width, well_amplitude,
            archive_period, n_cells,
        ) = data_metadata
    args.model = checkpoint_option(parser, args.model, settings, "model", "diffusion")
    args.trajectory = checkpoint_option(
        parser, args.trajectory, settings, "trajectory", 1,
    )
    default_period = archive_period if potential_type == "chain" else 32.0
    args.period = checkpoint_option(
        parser, args.period, settings, "period", default_period,
    )
    args.max_samples = checkpoint_option(
        parser, args.max_samples, settings, "max_samples", 100_000, "samples",
    )
    args.n_levels = checkpoint_option(
        parser, args.n_levels, settings, "n_levels", 12, "noise_levels",
    )
    args.steps_per_level = checkpoint_option(
        parser, args.steps_per_level, settings, "steps_per_level", 50,
    )
    args.ode_steps = checkpoint_option(parser, args.ode_steps, settings, "ode_steps", 50)
    args.diffusion_frames = checkpoint_option(
        parser, args.diffusion_frames, settings, "diffusion_frames", 500_000,
    )
    args.freeze_hidden_layers = checkpoint_option(
        parser, args.freeze_hidden_layers, settings, "frozen_hidden_layers", 0,
    )
    if args.holdout_fraction is None:
        args.holdout_fraction = settings.get("holdout_fraction")
    if min(args.epochs, args.n_levels, args.steps_per_level, args.ode_steps) < 1:
        parser.error("--epochs, --n-levels, --steps-per-level, and --ode-steps must be positive")
    if args.generated_samples < 1:
        parser.error("--generated-samples must be at least 1")
    if args.period <= 0:
        parser.error("--period must be positive")
    if args.trajectory < 1:
        parser.error("--trajectory must be at least 1")
    if args.freeze_hidden_layers not in (0, 1, 2):
        parser.error("--freeze-hidden-layers must be 0, 1, or 2")
    if args.holdout_fraction is not None and not 0 < args.holdout_fraction < 1:
        parser.error("--holdout-fraction must be between 0 and 1")
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    args.finetuning = args.finetuning or finetune_checkpoint is not None

    #data handling: load data train and compute mean/std for normalization
    if loaded_bundle is None:
        train_data, true_samples, positions, times = load_equilibrium_bundle(
            args.data,
            args.max_samples,
            args.diffusion_frames,
            trajectory=args.trajectory,
            evenly_spaced=args.evenly_spaced,
        )
    else:
        train_data, true_samples, positions, times = loaded_bundle
    plot_md_time = None
    if not args.sweep_run:
        with np.load(args.data) as data_archive:
            plot_md_time = np.asarray(data_archive["md_time"], dtype=np.float64)
    if train_data.ndim != 2 or train_data.shape[1] < 2:
        parser.error("The data archive must contain positions with x and y columns")
    train_data = train_data[:, :2]
    true_samples = true_samples[:, :2]
    if positions is not None:
        positions = positions[:, :2]
    full_samples = true_samples.astype(np.float32, copy=False)
    selected_count = min(args.max_samples, len(full_samples))
    selected_indices = sample_selection_indices(
        len(full_samples), selected_count, args.evenly_spaced,
    )
    train_data = torch.from_numpy(full_samples[selected_indices].copy())
    if potential_type == "chain":
        train_data[:, 0] = torch.remainder(train_data[:, 0], args.period) / args.period
        true_samples[:, 0] %= args.period
    validation_fraction = args.holdout_fraction if args.holdout_fraction is not None else 0.1
    validation_size = holdout_count(len(train_data), validation_fraction)
    training_indices, validation_indices = training_validation_indices(
        len(train_data), validation_size,
        shuffle=True,
        seed=args.seed if args.seed is not None else 2026,
    )
    training_data = train_data[torch.from_numpy(training_indices)]
    validation_data = train_data[torch.from_numpy(validation_indices)]

    if len(train_data) < 2 or len(training_data) < 2:
        parser.error("--max-samples must select at least 2 samples for training and validation")
    mean = training_data.mean(dim=0).to(DEVICE)
    std = training_data.std(dim=0).clamp_min(1e-6).to(DEVICE)
    train_loader = DataLoader(TensorDataset(training_data), batch_size=1000, shuffle=True)
    validation_loader = DataLoader(
        TensorDataset(validation_data), batch_size=1000, shuffle=False )

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    sampler_name = (
        f"{args.ode_steps}ODESteps"
        if args.model == "flow"
        else f"{args.n_levels}NoiseLevels_{args.steps_per_level}StepsPerNoiseLevel"
    )
    total_epochs = args.epochs + len(
        resume_checkpoint.get("training_history", []) if resume_checkpoint else []
    )

    '''
    run_name = (
        f"{args.data.stem}_{args.model}_{total_epochs}epochs_"
        f"traj{args.trajectory}_{len(train_data)}samples_{sampler_name}_{run_timestamp}"
    )
    '''

    run_base = Path("2D") / potential_type / args.model
    if args.finetuning:
        run_base /= Path("finetuning") / args.data.stem
    run_name = (
        Path(args.run_tag)
        if args.sweep_run
        else run_base / (
            args.run_tag
            or f"{total_epochs}epochs_{len(training_data)}samples_"
            f"freeze{args.freeze_hidden_layers}_"
            f"seed{args.seed if args.seed is not None else 'random'}_{run_timestamp}"
        )
    )

    prediction_dir = args.prediction_dir.expanduser().resolve()
    run_dir = (prediction_dir / run_name).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = (
        prediction_dir / f"{run_name}_checkpoint.pt" if args.save_checkpoint else None
    )
    prediction_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_metadata = {
        "model": args.model,
        "data": str(args.data),
        "trajectory": args.trajectory,
        "epochs": total_epochs,
        "max_samples": len(train_data),
        "generated_samples": args.generated_samples,
        "potential_type": potential_type,
        "period": args.period,
        "n_cells": n_cells,
        "mean": mean.detach().cpu(),
        "std": std.detach().cpu(),
        "noise_levels": args.n_levels,
        "steps_per_level": args.steps_per_level,
        "ode_steps": args.ode_steps,
        "diffusion_frames": args.diffusion_frames,
        "frozen_hidden_layers": args.freeze_hidden_layers,
        "holdout_fraction": args.holdout_fraction,
        "seed": args.seed,
        "base_checkpoint": (
            str(args.finetune_checkpoint.resolve())
            if args.finetune_checkpoint is not None else None
        ),
    }

    #choose model type and train, generate samples
    if args.model == "flow":
        model = FlowModel().to(DEVICE)
        if finetune_checkpoint is not None:
            model.load_state_dict(finetune_checkpoint["model_state_dict"])
        model, loss_history, validation_loss_history = train_flow(
            model, train_loader, mean, std,
            epochs=args.epochs,
            validation_loader=validation_loader,
            checkpoint_path=checkpoint_path,
            checkpoint_metadata=checkpoint_metadata,
            resume_checkpoint=resume_checkpoint,
            frozen_hidden_layers=args.freeze_hidden_layers,
            on_epoch_end=on_epoch_end,
        )
        generated = sample_flow(model, mean, std, args.generated_samples, args.ode_steps)
        sampling_config = f"ode_steps={args.ode_steps}"
    else:
        model = DiffusionModel().to(DEVICE)
        if finetune_checkpoint is not None:
            model.load_state_dict(finetune_checkpoint["model_state_dict"])
        model, loss_history, validation_loss_history = train_score(
            model, train_loader, mean, std,
            epochs=args.epochs,
            validation_loader=validation_loader,
            checkpoint_path=checkpoint_path,
            checkpoint_metadata=checkpoint_metadata,
            resume_checkpoint=resume_checkpoint,
            frozen_hidden_layers=args.freeze_hidden_layers,
            on_epoch_end=on_epoch_end,
        )
        generated = sample_score(
            model, mean, std, args.generated_samples, args.n_levels, args.steps_per_level,
        )
        sampling_config = (
            f"noise_levels={args.n_levels};steps_per_level={args.steps_per_level}"
        )
    model_version = f"{model_VERSION}_{args.model}"
    if potential_type == "chain":
        model_version += "_fractional_x_v1"
        sampling_config += f";fractional_x_period={args.period:g}"
        generated[:, 0] = (generated[:, 0] % 1.0) * args.period
    

    #results: save plot, 'stats' and log file
    if args.sweep_run:
        einstein = kramers_rate = barrier_height = None
        marginal_distance = joint_distance = None
    else:
        einstein = calculate_einstein_diffusion(positions, times)
        kramers_rate, barrier_height = calculate_kramers_rate(
            potential_type=potential_type,
            barrier_amplitude=barrier_amplitude,
            barrier_width=barrier_width,
            well_amplitude=well_amplitude,
            period=args.period,
            n_cells=n_cells,
        )
        marginal_distance, joint_distance = histogram_distances(true_samples, generated)
    if not args.sweep_run:
        (prediction_dir / f"2D/{potential_type}").mkdir(parents=True, exist_ok=True)
    output = prediction_dir / f"{run_name}_samples.png"
    loss_output = prediction_dir / f"{run_name}_loss.png"
    potential_energy_reference = validation_data
    wasserstein_reference = validation_data
    if wasserstein_test_data is not None:
        potential_energy_reference = np.asarray(wasserstein_test_data, dtype=np.float32)
        if (
            potential_energy_reference.ndim != 2
            or potential_energy_reference.shape[1] < 2
            or not len(potential_energy_reference)
            or not np.isfinite(potential_energy_reference[:, :2]).all()
        ):
            raise ValueError("Wasserstein test data must contain finite 2D positions")
        potential_energy_reference = potential_energy_reference[:, :2].copy()
        wasserstein_reference = potential_energy_reference.copy()
        if potential_type == "chain":
            wrapped_x = np.remainder(potential_energy_reference[:, 0], args.period)
            potential_energy_reference[:, 0] = wrapped_x
            wasserstein_reference[:, 0] = wrapped_x / args.period
    (
        wasserstein_distance_value,
        wasserstein_validation,
        wasserstein_generated,
    ) = calculate_wasserstein_comparison(
        wasserstein_reference,
        generated,
        x_period=args.period if potential_type == "chain" else None,
        method=args.wasserstein_method,
    )
    potential_energy_wasserstein_distance = calculate_potential_energy_wasserstein(
        potential_energy_reference,
        generated,
        potential_type,
        barrier_amplitude=barrier_amplitude,
        barrier_width=barrier_width,
        well_amplitude=well_amplitude,
        period=args.period,
        n_cells=n_cells,
    )
    if args.save_generated_samples:
        np.savez_compressed(
            prediction_dir / f"{run_name}_generated.npz",
            generated=generated,
            wasserstein_validation=wasserstein_validation,
            wasserstein_generated=wasserstein_generated,
            wasserstein_distance_value=wasserstein_distance_value,
            wasserstein_method=args.wasserstein_method,
            potential_energy_wasserstein_distance=potential_energy_wasserstein_distance,
        )
    elif not args.sweep_run:
        np.savez_compressed(
            prediction_dir / f"{run_name}_generated.npz", generated=generated,
        )
    if not args.sweep_run:
        plot_results(
            true_samples,
            generated,
            output,
            model_type=args.model,
            potential_type=potential_type,
            barrier_amplitude=barrier_amplitude,
            barrier_width=barrier_width,
            well_amplitude=well_amplitude,
            show=args.show,
            period=args.period,
            n_cells=n_cells,
            model=model,
            mean=mean,
            std=std,
            md_time=plot_md_time,
            results_view=args.results_view,
            validation_samples=validation_data,
            wasserstein_validation=wasserstein_validation,
            wasserstein_generated=wasserstein_generated,
            wasserstein_distance_value=wasserstein_distance_value,
            wasserstein_method=args.wasserstein_method,
            potential_energy_wasserstein_distance=potential_energy_wasserstein_distance,
        )
        plot_training_loss(
            loss_history, loss_output,
            validation_losses=validation_loss_history, show=args.show,
        )
        log_path = log_prediction(
            output,
            model_version=model_version,
            einstein_diffusion=einstein,
            barrier_height=barrier_height,
            kramers_rate=kramers_rate,
            sampling_config=sampling_config,
            histogram_marginal_hellinger=marginal_distance,
            histogram_joint_hellinger=joint_distance,
            wasserstein_distance_value=wasserstein_distance_value,
            wasserstein_method=args.wasserstein_method,
            potential_energy_wasserstein_distance=potential_energy_wasserstein_distance,
        )
    print(f"Device: {DEVICE}")
    if not args.sweep_run:
        print(f"Einstein diffusion coefficient: {einstein:.5f}")
        print(f"Kramers barrier height: {barrier_height:.5f}")
        print(f"Kramers transition rate: {kramers_rate:.5f}")
        print(f"Mean marginal histogram Hellinger distance: {marginal_distance:.5f}")
        print(f"Joint histogram Hellinger distance: {joint_distance:.5f}")
    print(
        f"Wasserstein-2 distance ({args.wasserstein_method}): "
        f"{wasserstein_distance_value:.5f}"
    )
    print(
        "Validation potential-energy Wasserstein-2 distance: "
        f"{potential_energy_wasserstein_distance:.5f}"
    )
    if not args.sweep_run:
        print(f"Visualization saved as '{output.resolve()}'")
        print(f"Training loss curve saved as '{loss_output.resolve()}'")
        if args.results_view not in {"summary", "wasserstein"}:
            print(
                "Wasserstein distance was evaluated but not plotted; "
                "use --results-view wasserstein to save it as a standalone figure."
            )
        print(f"Prediction log saved as '{log_path.resolve()}'")
    if checkpoint_path is not None:
        print(f"Training checkpoint saved as '{checkpoint_path.resolve()}'")
    return {
        "wasserstein_method": args.wasserstein_method,
        "wasserstein_distance": wasserstein_distance_value,
        "potential_energy_wasserstein_distance": potential_energy_wasserstein_distance,
        "checkpoint": str(checkpoint_path.resolve()) if checkpoint_path is not None else "",
    }


def main(argv=None):
    return run_training_and_eval(argv)


if __name__ == "__main__":
    main()
