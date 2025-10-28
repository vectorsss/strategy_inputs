import numpy as np
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.cluster import MiniBatchKMeans
import warnings
from tqdm import tqdm
from ..base import AbstractSampler, IndexSampler
from .diversity_sampler_chunked import ChunkedDiversitySampler


class DiversitySampler(AbstractSampler):
    """Diversity-based sampling using feature space distances."""

    def __init__(
        self,
        num_samples,
        metric="euclidean",
        initial_samples=1000,
        max_candidates=10000,
        use_clustering=True,
    ):
        """
        Args:
            num_samples: Number of samples to select
            metric: Distance metric to use
            initial_samples: Number of initial random samples
            max_candidates: Maximum number of candidates to consider (for large datasets)
            use_clustering: Use clustering-based approach for very large datasets
        """
        super().__init__()
        self.metric = metric
        self.initial_samples = initial_samples
        self.max_candidates = max_candidates
        self.use_clustering = use_clustering
        self.num_samples = num_samples
        self.index_sampler = IndexSampler()

    def __call__(self, x, y, weight, *args, **kwargs):
        """Sample diverse points from feature space."""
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

        # For huge datasets (>1M samples), automatically use chunked sampler
        if n_samples > 1000000:
            print(
                f"Dataset has {n_samples} samples. Switching to memory-efficient chunked sampler."
            )
            chunked_sampler = ChunkedDiversitySampler(
                num_samples=self.num_samples,
                metric=self.metric,
                initial_samples=self.initial_samples,
                chunk_size=10000,
                use_clustering=self.use_clustering,
                use_disk_cache=True,
            )
            return chunked_sampler(x, y, weight, *args, **kwargs)

        # For very large datasets, use clustering-based approach if enabled
        if n_samples > 50000 and self.use_clustering:
            warnings.warn(
                f"Dataset has {n_samples} samples. Using clustering-based sampling for efficiency."
            )
            indices = self._cluster_based_sample(x_array, sample_size)
        else:
            # Use diversity sampling (with batch processing for large datasets)
            if not self.use_clustering and n_samples > 5000:
                print(
                    f"Dataset has {n_samples} samples. Using batch-based diversity sampling (no clustering)."
                )
            indices = self._diversity_sample(x_array, sample_size)

        return self.index_sampler(x, y, weight, index=indices)

    def _cluster_based_sample(self, x_array, sample_size):
        """Use clustering to efficiently sample diverse points."""
        # Determine number of clusters (roughly sqrt of sample size)
        n_clusters = int(np.sqrt(sample_size))

        print(f"Using {n_clusters} clusters for diversity sampling...")

        # Use MiniBatchKMeans for efficiency
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters, random_state=self.seed, batch_size=1000
        )
        cluster_labels = kmeans.fit_predict(x_array)

        # Sample proportionally from each cluster
        samples_per_cluster = max(1, sample_size // n_clusters)
        remaining_samples = sample_size - (samples_per_cluster * n_clusters)

        selected_indices = []

        # Sample from each cluster
        for cluster_id in range(n_clusters):
            cluster_indices = np.where(cluster_labels == cluster_id)[0]

            if len(cluster_indices) == 0:
                continue

            # Determine how many samples to take from this cluster
            n_to_sample = min(samples_per_cluster, len(cluster_indices))

            # Add extra samples to early clusters if needed
            if cluster_id < remaining_samples:
                n_to_sample = min(n_to_sample + 1, len(cluster_indices))

            # Get points closest to cluster center
            cluster_data = x_array[cluster_indices]
            distances_to_center = np.linalg.norm(
                cluster_data - kmeans.cluster_centers_[cluster_id], axis=1
            )

            # Sort by distance and sample evenly
            sorted_indices = np.argsort(distances_to_center)
            step = max(1, len(sorted_indices) // n_to_sample)
            sampled = sorted_indices[::step][:n_to_sample]

            selected_indices.extend(cluster_indices[sampled])

            if len(selected_indices) >= sample_size:
                break

        # Ensure we have exactly sample_size samples
        selected_indices = selected_indices[:sample_size]

        print(f"Selected {len(selected_indices)} diverse samples")
        return np.array(selected_indices)

    def _diversity_sample(self, x_array, sample_size):
        """Core diversity sampling algorithm using batch processing for large datasets."""
        n_samples = len(x_array)

        # If sample size exceeds available samples, handle appropriately
        if sample_size >= n_samples:
            warnings.warn(
                f"Sample size {sample_size} >= dataset size {n_samples}. Using all available samples."
            )
            return np.arange(n_samples)

        # Start with random initial samples
        np.random.seed(self.seed)
        selected_indices = list(
            np.random.choice(
                n_samples, size=min(self.initial_samples, sample_size), replace=False
            )
        )

        # Use a batch-based approach
        print(f"Using batch-based diversity sampling for {n_samples} samples...")

        # Process the rest in batches to avoid memory issues
        remaining_to_select = sample_size - len(selected_indices)
        batch_size = 5000  # Size of each batch to process

        # Process in batches until we have selected enough samples
        max_iterations = 100  # Add maximum iterations to prevent infinite loops
        iteration = 0

        # Create progress bar for batch diversity sampling
        pbar = tqdm(
            total=sample_size,
            desc="Selecting diverse samples",
            initial=len(selected_indices),
        )

        while len(selected_indices) < sample_size and iteration < max_iterations:
            # Randomly select candidates for this batch
            # Exclude already selected indices
            all_indices = set(range(n_samples))
            available_indices = list(all_indices - set(selected_indices))

            # Check if we have any available indices left
            if len(available_indices) == 0:
                warnings.warn(
                    f"No more available indices. Selected {len(selected_indices)} out of {sample_size} requested samples."
                )
                pbar.close()
                break

            # If we have very few indices left, just use all of them
            if len(available_indices) <= batch_size * 2:
                batch_indices = available_indices
            else:
                # Otherwise sample a batch
                batch_indices = np.random.choice(
                    available_indices,
                    size=min(batch_size, len(available_indices)),
                    replace=False,
                )

            # Calculate distances from current selection to this batch
            batch_features = x_array[batch_indices]
            distances = pairwise_distances(
                x_array[selected_indices], batch_features, metric=self.metric
            )

            # Find minimum distance to any selected sample
            min_distances = np.min(distances, axis=0)

            # Take the most diverse points from this batch
            to_select = min(remaining_to_select, len(batch_indices))
            if to_select <= 0:
                pbar.close()
                break

            # Handle edge case where all distances might be the same
            if np.all(min_distances == min_distances[0]):
                # If all distances are equal, just take random samples
                selected_batch_indices = np.random.choice(
                    len(batch_indices), size=to_select, replace=False
                )
            else:
                top_indices = np.argpartition(min_distances, -to_select)[-to_select:]
                selected_batch_indices = top_indices

            # Update selected indices and progress bar
            new_selections = [batch_indices[i] for i in selected_batch_indices]
            selected_indices.extend(new_selections)
            pbar.update(len(new_selections))

            remaining_to_select = sample_size - len(selected_indices)
            iteration += 1

        pbar.close()

        if iteration >= max_iterations:
            warnings.warn(
                f"Maximum iterations reached. Selected {len(selected_indices)} out of {sample_size} requested samples."
            )

        return np.array(selected_indices[:sample_size])
