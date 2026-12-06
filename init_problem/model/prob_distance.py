import numpy as np
import torch


def wasserstein_2_1d(reference, generated):
    """Calculate exact W2 between two equally weighted 1D empirical samples."""
    reference = np.asarray(reference, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    if (
        reference.ndim != 1
        or generated.ndim != 1
        or not len(reference)
        or not len(generated)
        or not np.isfinite(reference).all()
        or not np.isfinite(generated).all()
    ):
        raise ValueError("1D Wasserstein-2 requires non-empty finite sample arrays")

    reference = np.sort(reference)
    generated = np.sort(generated)
    reference_index = generated_index = 0
    left = squared_distance = 0.0
    reference_count = len(reference)
    generated_count = len(generated)
    while reference_index < reference_count and generated_index < generated_count:
        reference_end = (reference_index + 1) * generated_count
        generated_end = (generated_index + 1) * reference_count
        if reference_end <= generated_end:
            right = (reference_index + 1) / reference_count
        else:
            right = (generated_index + 1) / generated_count
        squared_distance += (
            (right - left)
            * (reference[reference_index] - generated[generated_index]) ** 2
        )
        left = right
        if reference_end <= generated_end:
            reference_index += 1
        if generated_end <= reference_end:
            generated_index += 1
    return float(np.sqrt(max(squared_distance, 0.0)))


def prepare_wasserstein_samples(validation_data, generated, x_period=None):
    """Return validation and generated positions as 2D NumPy point clouds."""
    if torch.is_tensor(validation_data):
        validation_data = validation_data.detach().cpu().numpy()
    else:
        validation_data = np.asarray(validation_data, dtype=np.float64)
    if torch.is_tensor(generated):
        generated = generated.detach().cpu().numpy()
    else:
        generated = np.asarray(generated, dtype=np.float64)
    if (
        validation_data.ndim != 2
        or generated.ndim != 2
        or validation_data.shape[1] < 2
        or generated.shape[1] < 2
        or not len(validation_data)
        or not len(generated)
    ):
        raise ValueError("Wasserstein comparison requires non-empty 2D position samples")
    data_val = validation_data[:, :2].copy()
    data_predict = generated[:, :2].copy()
    if not np.isfinite(data_val).all() or not np.isfinite(data_predict).all():
        raise ValueError("Wasserstein comparison samples must be finite")
    if x_period is not None:
        if x_period <= 0:
            raise ValueError("x_period must be positive")
        data_val[:, 0] *= x_period
    return data_val, data_predict


def wasserstein_distance(
    data_val,
    data_predict,
    method="sliced",
    n_projections=200,
    seed=7,
    reg=1e-2,
):
    """Calculate W2 for point clouds prepared by prepare_wasserstein_samples."""
    n_val, n_predict = len(data_val), len(data_predict)
    if method in {"exact", "sinkhorn"}:
        cost = (
            np.square(data_val).sum(axis=1)[:, None]
            + np.square(data_predict).sum(axis=1)[None, :]
            - 2 * data_val @ data_predict.T
        ).clip(min=0)

    if method == "exact":
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix

        n_variables = n_val * n_predict
        rows = np.concatenate((
            np.repeat(np.arange(n_val), n_predict),
            n_val + np.tile(np.arange(n_predict), n_val),
        ))
        columns = np.tile(np.arange(n_variables), 2)
        constraints = coo_matrix(
            (np.ones(len(rows)), (rows, columns)),
            shape=(n_val + n_predict, n_variables),
        ).tocsr()[:-1]
        weights = np.concatenate((
            np.full(n_val, 1 / n_val),
            np.full(n_predict, 1 / n_predict),
        ))[:-1]
        result = linprog(
            cost.ravel(),
            A_eq=constraints,
            b_eq=weights,
            bounds=(0, None),
            method="highs",
        )
        if not result.success:
            raise RuntimeError(f"Exact Wasserstein calculation failed: {result.message}")
        return float(np.sqrt(max(result.fun, 0)))

    if method == "sinkhorn":
        if reg <= 0:
            raise ValueError("reg must be positive")
        scale = float(cost.max())
        if scale == 0:
            return 0.0
        normalized_cost = cost / scale
        kernel = np.exp(-normalized_cost / reg)
        if np.any(kernel.sum(axis=1) == 0) or np.any(kernel.sum(axis=0) == 0):
            raise ValueError("Sinkhorn regularization is too small for this cost matrix")
        weights_val = np.full(n_val, 1 / n_val)
        weights_predict = np.full(n_predict, 1 / n_predict)
        right_scale = np.ones(n_predict)
        for _ in range(1_000):
            left_scale = weights_val / (kernel @ right_scale)
            right_scale = weights_predict / (kernel.T @ left_scale)
        transport = left_scale[:, None] * kernel * right_scale[None, :]
        return float(np.sqrt(max(np.sum(transport * cost), 0)))

    if method == "sliced":
        if n_projections < 1:
            raise ValueError("n_projections must be positive")
        directions = np.random.default_rng(seed).normal(
            size=(n_projections, data_val.shape[1]),
        )
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        projected_val = np.sort(data_val @ directions.T, axis=0)
        projected_predict = np.sort(data_predict @ directions.T, axis=0)
        quantile_count = max(n_val, n_predict)
        quantiles = (np.arange(quantile_count) + 0.5) / quantile_count
        quantile_val = np.quantile(projected_val, quantiles, axis=0)
        quantile_predict = np.quantile(projected_predict, quantiles, axis=0)
        return float(np.sqrt(np.mean(np.square(quantile_val - quantile_predict))))

    raise ValueError(f"Unsupported Wasserstein method: {method}")
