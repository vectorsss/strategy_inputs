import numpy as np
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.cluster import MiniBatchKMeans
import warnings
import os
import tempfile
import h5py
from tqdm import tqdm
from ..base import AbstractSampler, IndexSampler


class ChunkedDiversitySampler(AbstractSampler):
    """Memory-efficient diversity-based sampling for huge datasets using chunked processing."""

    def __init__(
        self,
        num_samples,
        metric="euclidean",
        initial_samples=1000,
        chunk_size=10000,
        use_clustering=True,
        n_clusters=None,
        temp_dir=None,
        use_disk_cache=True,
    ):
        """
        Args:
            num_samples: Number of samples to select
            metric: Distance metric to use
            initial_samples: Number of initial random samples
            chunk_size: Size of chunks for processing large datasets
            use_clustering: Use clustering-based approach for very large datasets
            n_clusters: Number of clusters (if None, auto-determined)
            temp_dir: Directory for temporary files (if None, uses system temp)
            use_disk_cache: Whether to use disk for intermediate results
        """
        super().__init__()
        self.metric = metric
        self.initial_samples = min(initial_samples, num_samples)
        self.chunk_size = chunk_size
        self.use_clustering = use_clustering
        self.num_samples = num_samples
        self.n_clusters = n_clusters
        self.temp_dir = temp_dir or tempfile.gettempdir()
        self.use_disk_cache = use_disk_cache
        self.index_sampler = IndexSampler()

    def __call__(self, x, y, weight, *args, **kwargs):
        """Sample diverse points from feature space with memory-efficient processing."""
        if x.shape[0] != y.shape[0] or x.shape[0] != weight.shape[0]:
            raise ValueError("Shapes of x, y, and weight must match")

        if "seed" in kwargs and kwargs["seed"] is not None:
            np.random.seed(kwargs["seed"])
        self.seed = kwargs.get("seed", None)

        # Convert to numpy array if pandas DataFrame
        if hasattr(x, "values"):
            x_array = x.values
        else:
            x_array = x

        n_samples = len(x_array)
        sample_size = self.num_samples

        # Handle edge cases
        if sample_size >= n_samples:
            warnings.warn(
                f"Sample size {sample_size} >= dataset size {n_samples}. Using all available samples."
            )
            return self.index_sampler(x, y, weight, index=np.arange(n_samples))

        # For very large datasets, use clustering-based approach
        if n_samples > 100000 and self.use_clustering:
            print(
                f"Dataset has {n_samples} samples. Using memory-efficient clustering-based sampling."
            )
            indices = self._chunked_cluster_sample(x_array, sample_size)
        else:
            # Use chunked diversity sampling
            print(f"Dataset has {n_samples} samples. Using chunked diversity sampling.")
            indices = self._chunked_diversity_sample(x_array, sample_size)

        return self.index_sampler(x, y, weight, index=indices)

    def _chunked_cluster_sample(self, x_array, sample_size):
        """Memory-efficient clustering-based sampling using MiniBatchKMeans."""
        n_samples = len(x_array)

        # Determine number of clusters
        if self.n_clusters is None:
            self.n_clusters = min(int(np.sqrt(sample_size) * 2), sample_size // 10)

        print(f"Using {self.n_clusters} clusters for diversity sampling...")

        # Initialize MiniBatchKMeans with small batch size
        kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            random_state=self.seed,
            batch_size=min(1000, self.chunk_size),
            n_init=3,
            max_iter=100,
        )

        # Fit in chunks to save memory
        n_chunks = (n_samples + self.chunk_size - 1) // self.chunk_size
        for i in tqdm(
            range(0, n_samples, self.chunk_size),
            desc="Fitting clusters",
            total=n_chunks,
        ):
            chunk = x_array[i : i + self.chunk_size]
            kmeans.partial_fit(chunk)

        # Now predict cluster labels in chunks and select diverse samples
        samples_per_cluster = max(1, sample_size // self.n_clusters)
        cluster_sample_counts = np.zeros(self.n_clusters, dtype=int)
        selected_indices = []

        # If using disk cache, create temporary file for distances
        if self.use_disk_cache and n_samples > 1000000:
            temp_file = os.path.join(
                self.temp_dir, f"diversity_sampler_{os.getpid()}.h5"
            )
            with h5py.File(temp_file, "w") as f:
                distances_dataset = f.create_dataset(
                    "distances", shape=(n_samples,), dtype="float32"
                )
                labels_dataset = f.create_dataset(
                    "labels", shape=(n_samples,), dtype="int32"
                )

                # Process in chunks
                for i in tqdm(
                    range(0, n_samples, self.chunk_size),
                    desc="Computing distances",
                    total=n_chunks,
                ):
                    chunk = x_array[i : i + self.chunk_size]
                    chunk_labels = kmeans.predict(chunk)
                    labels_dataset[i : i + len(chunk)] = chunk_labels

                    # Calculate distances to cluster centers
                    chunk_distances = np.min(
                        pairwise_distances(chunk, kmeans.cluster_centers_), axis=1
                    )
                    distances_dataset[i : i + len(chunk)] = chunk_distances

            # Select samples from each cluster
            with h5py.File(temp_file, "r") as f:
                for cluster_id in tqdm(
                    range(self.n_clusters),
                    desc="Selecting diverse samples from clusters",
                    total=self.n_clusters,
                ):
                    cluster_mask = f["labels"][:] == cluster_id
                    cluster_indices = np.where(cluster_mask)[0]

                    if len(cluster_indices) == 0:
                        continue

                    n_to_sample = min(samples_per_cluster, len(cluster_indices))
                    cluster_distances = f["distances"][cluster_indices]

                    # Sample with probability inversely proportional to distance
                    if len(cluster_indices) > n_to_sample * 2:
                        # Use reservoir sampling for very large clusters
                        sampled = self._reservoir_sample(
                            cluster_indices,
                            n_to_sample,
                            weights=1.0 / (cluster_distances + 1e-6),
                        )
                    else:
                        # Sort and sample evenly
                        sorted_idx = np.argsort(cluster_distances)
                        step = max(1, len(sorted_idx) // n_to_sample)
                        sampled = cluster_indices[sorted_idx[::step][:n_to_sample]]

                    selected_indices.extend(sampled)

                    if len(selected_indices) >= sample_size:
                        break

            # Clean up temp file
            os.remove(temp_file)
        else:
            # In-memory processing for smaller datasets
            cluster_labels = kmeans.predict(x_array)

            for cluster_id in range(self.n_clusters):
                cluster_indices = np.where(cluster_labels == cluster_id)[0]

                if len(cluster_indices) == 0:
                    continue

                n_to_sample = min(samples_per_cluster, len(cluster_indices))

                # Get distances to cluster center
                cluster_data = x_array[cluster_indices]
                distances = np.linalg.norm(
                    cluster_data - kmeans.cluster_centers_[cluster_id], axis=1
                )

                # Sample diverse points within cluster
                sorted_idx = np.argsort(distances)
                step = max(1, len(sorted_idx) // n_to_sample)
                sampled = cluster_indices[sorted_idx[::step][:n_to_sample]]

                selected_indices.extend(sampled)

                if len(selected_indices) >= sample_size:
                    break

        selected_indices = np.array(selected_indices[:sample_size])
        print(f"Selected {len(selected_indices)} diverse samples using clustering")
        return selected_indices

    def _chunked_diversity_sample(self, x_array, sample_size):
        """Memory-efficient diversity sampling processing data in chunks."""
        n_samples = len(x_array)

        # Start with random initial samples
        np.random.seed(self.seed)
        selected_indices = set(
            np.random.choice(
                n_samples, size=min(self.initial_samples, sample_size), replace=False
            )
        )

        # If we already have enough samples, return
        if len(selected_indices) >= sample_size:
            return np.array(list(selected_indices)[:sample_size])

        # For huge datasets, use a more memory-efficient approach
        if n_samples > 1000000:
            return self._ultra_efficient_diversity_sample(
                x_array, sample_size, selected_indices
            )

        # Standard chunked diversity sampling
        print(f"Using chunked diversity sampling...")
        remaining_to_select = sample_size - len(selected_indices)

        # Create pool of candidate indices
        all_indices = set(range(n_samples))
        available_indices = all_indices - selected_indices

        # Create progress bar for the main sampling loop
        pbar = tqdm(
            total=sample_size, desc="Diversity sampling", initial=len(selected_indices)
        )

        while len(selected_indices) < sample_size and len(available_indices) > 0:

            # Sample candidates for this iteration
            n_candidates = min(
                self.chunk_size, len(available_indices), remaining_to_select * 10
            )
            candidate_indices = np.random.choice(
                list(available_indices), size=n_candidates, replace=False
            )

            # Compute diversity scores for candidates
            candidate_features = x_array[candidate_indices]
            selected_features = x_array[list(selected_indices)]

            # Process distances in smaller batches if needed
            if len(selected_indices) * len(candidate_indices) > 10000000:
                # Large matrix - process in batches
                min_distances = np.full(len(candidate_indices), np.inf)
                for i in range(0, len(selected_features), 1000):
                    batch_selected = selected_features[i : i + 1000]
                    batch_distances = pairwise_distances(
                        candidate_features, batch_selected, metric=self.metric
                    )
                    min_distances = np.minimum(
                        min_distances, np.min(batch_distances, axis=1)
                    )
            else:
                # Small enough to process at once
                distances = pairwise_distances(
                    candidate_features, selected_features, metric=self.metric
                )
                min_distances = np.min(distances, axis=1)

            # Select the most diverse candidates
            n_to_select = min(remaining_to_select, len(candidate_indices))
            if n_to_select > 0:
                top_indices = np.argpartition(min_distances, -n_to_select)[
                    -n_to_select:
                ]
                new_selections = candidate_indices[top_indices]
                selected_indices.update(new_selections)
                available_indices -= set(new_selections)

                # Update progress bar
                pbar.update(len(new_selections))

            remaining_to_select = sample_size - len(selected_indices)

        pbar.close()
        return np.array(list(selected_indices)[:sample_size])

    def _ultra_efficient_diversity_sample(self, x_array, sample_size, initial_selected):
        """Ultra memory-efficient sampling for datasets with millions of samples."""
        n_samples = len(x_array)
        selected_indices = set(initial_selected)

        print(f"Using ultra-efficient sampling for {n_samples} samples...")

        # Use a grid-based approach for initial selection
        n_features = x_array.shape[1]

        # Normalize features for grid computation
        feature_min = np.min(x_array, axis=0)
        feature_max = np.max(x_array, axis=0)
        feature_range = feature_max - feature_min + 1e-6

        # Create a coarse grid
        grid_size = int(np.power(sample_size, 1.0 / min(n_features, 3)))

        # Process data in chunks and assign to grid cells
        grid_samples = {}
        n_chunks = (n_samples + self.chunk_size - 1) // self.chunk_size

        for i in tqdm(
            range(0, n_samples, self.chunk_size),
            desc="Processing grid cells",
            total=n_chunks,
        ):
            chunk_indices = range(i, min(i + self.chunk_size, n_samples))
            chunk = x_array[chunk_indices]

            # Normalize chunk
            normalized_chunk = (chunk - feature_min) / feature_range

            # Assign to grid cells (using only first few dimensions for efficiency)
            grid_dims = min(n_features, 3)
            grid_indices = (normalized_chunk[:, :grid_dims] * grid_size).astype(int)
            grid_indices = np.clip(grid_indices, 0, grid_size - 1)

            # Convert to single grid index
            grid_keys = grid_indices[:, 0]
            for d in range(1, grid_dims):
                grid_keys = grid_keys * grid_size + grid_indices[:, d]

            # Store samples in grid cells
            for j, grid_key in enumerate(grid_keys):
                actual_idx = chunk_indices[j]
                if actual_idx not in selected_indices:
                    if grid_key not in grid_samples:
                        grid_samples[grid_key] = []
                    grid_samples[grid_key].append(actual_idx)

        # Sample from each grid cell
        samples_per_cell = max(
            1, (sample_size - len(selected_indices)) // len(grid_samples)
        )

        for cell_indices in grid_samples.values():
            if len(selected_indices) >= sample_size:
                break

            n_to_sample = min(
                samples_per_cell, len(cell_indices), sample_size - len(selected_indices)
            )
            if n_to_sample > 0:
                sampled = np.random.choice(
                    cell_indices, size=n_to_sample, replace=False
                )
                selected_indices.update(sampled)

        # If we still need more samples, add random ones
        if len(selected_indices) < sample_size:
            remaining = sample_size - len(selected_indices)
            available = list(set(range(n_samples)) - selected_indices)
            if len(available) > 0:
                additional = np.random.choice(
                    available, size=min(remaining, len(available)), replace=False
                )
                selected_indices.update(additional)

        print(
            f"Selected {len(selected_indices)} diverse samples using grid-based approach"
        )
        return np.array(list(selected_indices)[:sample_size])

    def _reservoir_sample(self, indices, k, weights=None):
        """Weighted reservoir sampling for selecting k items from indices."""
        if weights is None:
            return np.random.choice(indices, size=k, replace=False)

        # Weighted reservoir sampling
        weights = np.array(weights)
        weights = weights / np.sum(weights)

        return np.random.choice(indices, size=k, replace=False, p=weights)
