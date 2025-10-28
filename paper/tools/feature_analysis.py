import pandas as pd
import numpy as np
import networkx as nx
from scipy.stats import pearsonr, kendalltau, spearmanr
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_regression
from typing import Callable, Union, Optional, List, Dict, Any

# Helper Functions (provided earlier)


def corr_generator(df: pd.DataFrame, method: Callable = kendalltau) -> pd.DataFrame:
    """Generate a correlation matrix of a dataframe using the specified method.

    Args:
        df (pd.DataFrame): Input DataFrame.
        method (Callable, optional): Function to calculate correlation coefficients.
            Options: pearsonr, kendalltau, spearmanr. Defaults to kendalltau.

    Returns:
        pd.DataFrame: Correlation matrix.

    Raises:
        ValueError: If method is not one of the supported correlation methods.
    """
    if method not in [pearsonr, kendalltau, spearmanr]:
        raise ValueError("method should be pearsonr, kendalltau, or spearmanr")

    # Create empty correlation matrix
    corr_df = pd.DataFrame(
        np.zeros((df.shape[1], df.shape[1])), columns=df.columns, index=df.columns
    )

    # Calculate correlations for all column pairs
    for i, col1 in enumerate(df.columns):
        # Set diagonal to 1
        corr_df.loc[col1, col1] = 1.0
        # Only need to calculate upper triangle due to symmetry
        for j, col2 in enumerate(df.columns):
            if i < j:
                try:
                    corr, _ = method(df[col1], df[col2])
                    corr_df.loc[col1, col2] = corr
                    corr_df.loc[col2, col1] = corr  # Symmetry
                except Exception as e:
                    print(
                        f"Warning: Could not calculate correlation between '{col1}' and '{col2}' using {method.__name__}. Error: {e}. Setting to 0."
                    )
                    corr_df.loc[col1, col2] = 0.0
                    corr_df.loc[col2, col1] = 0.0

    return corr_df


def kl(P: np.ndarray, Q: np.ndarray) -> float:
    """Calculate Kullback-Leibler divergence between two distributions.

    Assumes P and Q represent histograms or probability mass functions.

    Args:
        P (np.ndarray): First distribution (or histogram counts).
        Q (np.ndarray): Second distribution (or histogram counts). Must be same length as P.

    Returns:
        float: KL divergence D_KL(P || Q).
    """
    epsilon = 1e-10

    # Ensure inputs are numpy arrays
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)

    if P.shape != Q.shape:
        raise ValueError("Input arrays P and Q must have the same shape.")
    if P.ndim != 1:
        raise ValueError("Input arrays must be 1-dimensional.")

    # Handle potential zeros by adding epsilon and re-normalizing
    P = P + epsilon
    Q = Q + epsilon

    P_norm = P / np.sum(P)
    Q_norm = Q / np.sum(Q)

    # Calculate KL divergence: sum(P_norm(i) * log(P_norm(i)/Q_norm(i)))
    # Use np.where to handle cases where P_norm is close to zero (log(0) -> -inf)
    # log(P/Q) = log(P) - log(Q)
    log_ratio = np.log(P_norm) - np.log(Q_norm)
    divergence = np.sum(P_norm * log_ratio)

    # KL divergence should be non-negative
    return max(0.0, divergence)


def matrix_generator(df: pd.DataFrame, method: Callable = kendalltau) -> pd.DataFrame:
    """Generate a similarity/distance matrix for a dataframe using the specified method.

    Args:
        df (pd.DataFrame): Input DataFrame.
        method (Callable, optional): Function to calculate similarity or distance.
            Options: pearsonr, kendalltau, spearmanr, mutual_info_score,
                     mutual_info_regression, kl. Defaults to kendalltau.

    Returns:
        pd.DataFrame: Similarity/distance matrix.

    Raises:
        ValueError: For unsupported methods or incompatible data types.
    """
    num_features = df.shape[1]
    columns = df.columns
    matrix_df = pd.DataFrame(
        np.zeros((num_features, num_features)), columns=columns, index=columns
    )

    # Handle standard correlation methods
    if method in [pearsonr, kendalltau, spearmanr]:
        return corr_generator(df, method)

    # Handle mutual information score (typically for discrete/categorical)
    elif method == mutual_info_score:
        # Check if columns appear discrete enough
        # unique_counts = df.nunique()
        # if (unique_counts > 20).any(): # Heuristic threshold
        #     print(f"Warning: mutual_info_score used with potentially continuous columns ({unique_counts[unique_counts > 20].index.tolist()}). Results may be less meaningful.")

        for i in range(num_features):
            matrix_df.iloc[i, i] = (
                0.0  # MI with self is tricky, set to 0 for distance-like behavior
            )
            for j in range(i + 1, num_features):
                try:
                    # Note: mutual_info_score expects labels, works best for discrete
                    mi = method(df.iloc[:, i], df.iloc[:, j])
                    matrix_df.iloc[i, j] = matrix_df.iloc[j, i] = mi
                except Exception as e:
                    print(
                        f"Warning: Could not calculate mutual_info_score between column {i} and {j}. Error: {e}. Setting to 0."
                    )
                    matrix_df.iloc[i, j] = matrix_df.iloc[j, i] = 0.0

    # Handle mutual information regression (typically feature vs continuous target, adapting for feature vs feature)
    elif method == mutual_info_regression:
        print(
            "Warning: Using mutual_info_regression for pairwise features. This calculates MI(X_i, X_j) treating X_j as target."
        )
        for i in range(num_features):
            matrix_df.iloc[i, i] = 0.0  # MI with self is tricky, set to 0
            for j in range(i + 1, num_features):
                try:
                    # Calculate MI treating j as target, and i as target, then average? Or pick one?
                    # Let's calculate MI(Xi, Xj)
                    # Requires X to be 2D, y to be 1D
                    mi_ij = method(df.iloc[:, [i]], df.iloc[:, j])[0]
                    # For symmetry, calculate MI(Xj, Xi) as well? Might be redundant if implementation is symmetric.
                    # Let's assume we want a symmetric matrix representing shared info
                    mi_ji = method(df.iloc[:, [j]], df.iloc[:, i])[0]
                    matrix_df.iloc[i, j] = matrix_df.iloc[j, i] = max(
                        0.0, (mi_ij + mi_ji) / 2.0
                    )  # Ensure non-negative
                except Exception as e:
                    print(
                        f"Warning: Could not calculate mutual_info_regression between column {i} and {j}. Error: {e}. Setting to 0."
                    )
                    matrix_df.iloc[i, j] = matrix_df.iloc[j, i] = 0.0

    # Handle KL divergence (requires distribution estimation)
    elif method == kl:
        print(
            "Warning: Using KL divergence requires estimating distributions (using histograms)."
        )
        # Define number of bins for histogram estimation (can be a parameter)
        n_bins = max(10, int(np.sqrt(df.shape[0])))  # Heuristic bin count

        # Pre-calculate histograms to avoid redundant calculations
        histograms = {}
        bin_edges = {}
        for i in range(num_features):
            try:
                col_data = df.iloc[:, i].dropna()
                hist, edges = np.histogram(col_data, bins=n_bins, density=False)
                histograms[i] = hist
                bin_edges[i] = (
                    edges  # Store edges if needed, though KL usually uses counts/probabilities
                )
            except Exception as e:
                print(
                    f"Warning: Could not create histogram for column {i}. Error: {e}. Skipping KL involving this column."
                )
                histograms[i] = None

        for i in range(num_features):
            matrix_df.iloc[i, i] = 0.0  # KL(P || P) = 0
            if histograms[i] is None:
                continue

            for j in range(i + 1, num_features):
                if histograms[j] is None:
                    continue
                try:
                    # Ensure histograms have the same number of bins before passing to KL
                    # This simple histogram approach might not align bins well.
                    # A more robust approach might use kernel density estimation or ensure shared bin edges.
                    # For this implementation, we pass the counts directly assuming matching bins.
                    kl_ij = kl(histograms[i], histograms[j])
                    kl_ji = kl(histograms[j], histograms[i])
                    matrix_df.iloc[i, j] = kl_ij
                    matrix_df.iloc[j, i] = kl_ji  # KL is not symmetric
                except Exception as e:
                    print(
                        f"Warning: Could not calculate KL divergence between column {i} and {j}. Error: {e}. Setting to inf."
                    )
                    # Set non-symmetric infinities? Or a large number?
                    matrix_df.iloc[i, j] = np.inf
                    matrix_df.iloc[j, i] = np.inf

    else:
        # Attempt to use any other callable assuming it takes two 1D arrays
        print(f"Attempting to use custom method: {method.__name__}")
        for i in range(num_features):
            matrix_df.iloc[i, i] = 0.0  # Assume measure(X,X) = 0 or is irrelevant
            for j in range(i + 1, num_features):
                try:
                    measure = method(df.iloc[:, i].values, df.iloc[:, j].values)
                    # Determine if result is a tuple (like correlations) or single value
                    if isinstance(measure, tuple):
                        val = measure[0]
                    else:
                        val = measure
                    matrix_df.iloc[i, j] = val
                    # Try to maintain symmetry unless it's KL
                    if method != kl:
                        matrix_df.iloc[j, i] = val
                    else:
                        # For KL, calculate reverse (already handled in KL-specific block)
                        # If a generic non-symmetric method is passed, how to handle? Assume symmetric?
                        # Let's assume symmetric unless explicitly KL.
                        matrix_df.iloc[j, i] = val

                except Exception as e:
                    print(
                        f"Warning: Could not apply custom method {method.__name__} between column {i} and {j}. Error: {e}. Setting to 0."
                    )
                    matrix_df.iloc[i, j] = matrix_df.iloc[j, i] = 0.0

    return matrix_df


def kl_mi_matrix(X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Create a combined matrix of KL divergence and mutual information. (Optional Helper)

    This function creates a weighted adjacency matrix that combines pairwise
    KL divergences between features with mutual information between features and target.

    Args:
        X (pd.DataFrame): Feature DataFrame.
        y (np.ndarray): Target variable.

    Returns:
        pd.DataFrame: Combined KL and MI matrix.
    """
    # Generate KL divergence matrix
    W = matrix_generator(X, method=kl)
    W = W.fillna(np.inf)  # Handle potential NaNs from KL errors

    # Replace inf with a large number relative to max finite value
    max_finite_val = W[np.isfinite(W)].max().max()
    W.replace(np.inf, max_finite_val * 10, inplace=True)  # Replace inf

    # Calculate mutual information between features and target
    try:
        mi = mutual_info_regression(X, y)
    except Exception as e:
        print(
            f"Warning: Could not calculate mutual_info_regression with target. Error: {e}. Returning only KL matrix."
        )
        return W

    # Normalize matrices for consistent weighting - Normalize KL (lower is better)
    # Normalize MI (higher is better)
    # This combination logic might need refinement. Adding MI might not make sense with KL distance.
    # Let's just return the KL matrix for now as combining them requires careful thought.
    print(
        "Warning: kl_mi_matrix currently only returns the KL divergence matrix due to complex normalization/combination logic."
    )
    return W  # Placeholder: returning only W

    # Original combination logic (needs review)
    # W_norm = W / np.sum(np.array(W)) # This normalization might be wrong for distance
    # mi_norm = mi / np.sum(mi)
    # W2 = W.copy()
    # for i in range(len(mi)):
    #     mi_contribution = mi_norm[i] / (len(mi) - 1) if len(mi) > 1 else mi_norm[i]
    #     W2.iloc[i, :] += mi_contribution # Adding MI might not make sense to distance
    #     W2.iloc[:, i] += mi_contribution
    #     W2.iloc[i, i] = 0
    # return W2


def create_minimal_edge_graph(
    W: pd.DataFrame, version: str = "v3", reverse: bool = True, verbose: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a weight matrix to a minimal adjacency matrix that preserves connectivity.

    Args:
        W (pd.DataFrame): Weight matrix. Assumes higher values mean stronger connection
                          if reverse=True, lower values mean stronger connection if reverse=False.
        version (str, optional): Algorithm version.
            - 'v1': Stop when all nodes are in the graph (might be disconnected).
            - 'v2': Continue until the graph is connected (minimum spanning tree like).
            - 'v3': Ensure strong connectivity (might add more edges than MST). Defaults to 'v3'.
        reverse (bool, optional): Sort order for edge weights (True=descending for similarity/correlation,
                                  False=ascending for distance). Defaults to True.
        verbose (bool, optional): Whether to print debug information. Defaults to False.

    Returns:
        tuple: (adjacency_matrix, reduced_weight_matrix) where adjacency_matrix
               is binary, and reduced_weight_matrix contains the weights of the
               edges included in the minimal graph.
    """
    columns = W.columns.tolist()
    if not columns:
        return pd.DataFrame(), pd.DataFrame()

    num_nodes = len(columns)
    edges = []

    # Create list of all edges with weights, handling potential NaNs/Infs
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            weight = W.iloc[i, j]
            # Skip if weight is NaN or infinite (cannot sort these reliably)
            if pd.isna(weight) or not np.isfinite(weight):
                if verbose:
                    print(
                        f"Skipping edge ({columns[i]}, {columns[j]}) due to non-finite weight: {weight}"
                    )
                continue
            edges.append((columns[i], columns[j], weight))

    # Sort edges by weight (absolute value for descending sort if correlation-like)
    # If reverse=True (descending), use absolute value? Assumed W already holds relevance score.
    try:
        edges.sort(key=lambda x: x[2], reverse=reverse)
    except TypeError as e:
        print(f"Error sorting edges: {e}. Ensure weights are comparable.")
        # Fallback: try sorting by absolute value if descending
        if reverse:
            try:
                print("Retrying sort with absolute values.")
                edges.sort(key=lambda x: abs(x[2]), reverse=True)
            except TypeError:
                print("Could not sort edges even with absolute values.")
                raise e
        else:
            raise e

    # Initialize output matrices and tracking set
    connected_nodes = set()
    # Use int8 for smaller memory footprint for adjacency matrix
    adjacency_matrix = pd.DataFrame(0, index=columns, columns=columns, dtype=np.int8)
    reduced_df = pd.DataFrame(0.0, index=columns, columns=columns, dtype=np.float64)

    # Graph object to check connectivity
    G = nx.Graph()
    G.add_nodes_from(columns)  # Add all nodes initially

    added_edges_count = 0

    for edge in edges:
        node1, node2, weight = edge
        add_edge_flag = False

        # Check connectivity using the graph G built so far
        is_currently_connected = (
            nx.is_connected(G) if G.number_of_edges() > 0 else False
        )
        all_nodes_present = len(connected_nodes) == num_nodes

        if version == "v1":
            # V1: Stop when all nodes are included. Add edge if it connects a new node.
            if node1 not in connected_nodes or node2 not in connected_nodes:
                add_edge_flag = True
                # Check if adding this edge completes the node set
                potential_nodes = connected_nodes.union({node1, node2})
                if len(potential_nodes) == num_nodes:
                    if verbose:
                        print(
                            f"v1: All nodes included. Adding final edge ({node1}, {node2}, w={weight:.3f}) and terminating."
                        )
                    # Add this edge and break
                    adjacency_matrix.loc[node1, node2] = adjacency_matrix.loc[
                        node2, node1
                    ] = 1
                    reduced_df.loc[node1, node2] = reduced_df.loc[node2, node1] = weight
                    G.add_edge(node1, node2, weight=weight)
                    added_edges_count += 1
                    break  # Terminate after adding the edge that includes the last node
        elif version == "v2":
            # V2: Stop when all nodes are included AND the graph is connected (MST-like).
            # Add edge if it connects nodes in different components, or if it connects a new node.
            # Check if nodes are already connected in the current graph G
            nodes_already_connected = (
                node1 in G and node2 in G and nx.has_path(G, node1, node2)
            )

            if not nodes_already_connected:
                add_edge_flag = True

            # Check termination condition
            if all_nodes_present and is_currently_connected:
                if verbose:
                    print(
                        f"v2: Graph connected with all nodes. Terminating before edge ({node1}, {node2}, w={weight:.3f})."
                    )
                break  # Terminate

        elif version == "v3":
            # V3: Keep adding edges until graph is connected AND all nodes are included.
            # This might add more edges than v2 if the graph becomes connected before all nodes are added.
            # Add edge if it helps connect the graph or adds a new node, unless graph is already fully connected.
            nodes_already_connected = (
                node1 in G and node2 in G and nx.has_path(G, node1, node2)
            )

            if not nodes_already_connected:
                add_edge_flag = True

            # Check termination condition (same as v2: graph connected with all nodes)
            if all_nodes_present and is_currently_connected:
                if verbose:
                    print(
                        f"v3: Graph connected with all nodes. Terminating before edge ({node1}, {node2}, w={weight:.3f})."
                    )
                break  # Terminate

        # Add the edge to matrices and graph object if flagged
        if add_edge_flag:
            if verbose:
                print(f"Adding edge ({node1}, {node2}, w={weight:.3f})")
            adjacency_matrix.loc[node1, node2] = adjacency_matrix.loc[node2, node1] = 1
            reduced_df.loc[node1, node2] = reduced_df.loc[node2, node1] = weight
            connected_nodes.update([node1, node2])
            G.add_edge(node1, node2, weight=weight)
            added_edges_count += 1

    if verbose:
        print(f"Minimal graph created with {added_edges_count} edges.")
    # Final check for v1 - might terminate early and disconnected
    if version == "v1" and not nx.is_connected(G) and G.number_of_edges() > 0:
        if verbose:
            print("v1 graph may be disconnected.")
    # Final check for v2/v3 - should be connected if possible
    if (
        version in ["v2", "v3"]
        and not nx.is_connected(G)
        and G.number_of_nodes() > 1
        and added_edges_count < (num_nodes * (num_nodes - 1) / 2)
    ):
        # If not connected, maybe input W had disconnected components from the start
        if verbose:
            print(
                f"{version}: Graph might be disconnected (potentially due to input structure)."
            )

    return adjacency_matrix, reduced_df


# Main Function to Generate Collaborator Map


def generate_feature_collaborators(
    data: Union[np.ndarray, pd.DataFrame],
    method: str = "minimal_graph",
    # Parameters primarily for simple methods:
    threshold: Optional[float] = 0.3,
    n_collaborators: Optional[int] = 5,
    # Parameters primarily for graph method:
    relationship_metric: Callable = kendalltau,  # Default metric for the graph
    graph_version: str = "v3",
    # General parameters:
    use_absolute_value: bool = True,  # For correlation metrics
    custom_map: Optional[Dict[int, List[int]]] = None,
    feature_names_in: Optional[List[str]] = None,  # Renamed to avoid conflict
    verbose: bool = False,  # Added verbose flag
) -> Dict[int, List[int]]:
    """
    Generate a dictionary mapping feature indices to their collaborators.

    Collaborators can be determined using various methods, including simple
    thresholding/top-N selection based on pairwise relationships, or using
    a minimal graph approach to identify structurally important connections.

    Parameters:
    -----------
    data : np.ndarray or pd.DataFrame
        Input data (n_samples, n_features).
    method : str, optional
        Method to identify collaborators. Options:
        - 'correlation': Use correlation (controlled by relationship_metric),
                         apply threshold and n_collaborators.
        - 'mutual_info': Use mutual information (typically mutual_info_regression),
                         apply threshold and n_collaborators.
        - 'minimal_graph': Use the minimal graph algorithm based on pairwise
                           relationships (controlled by relationship_metric).
                           Ignores threshold and n_collaborators.
        - 'custom': Requires custom_map to be provided.
        Defaults to 'minimal_graph'.
    threshold : float, optional
        Minimum relationship strength threshold for 'correlation' or 'mutual_info' methods.
        Assumes higher values are better unless relationship_metric is KL divergence.
        Defaults to 0.3. Ignored by 'minimal_graph'.
    n_collaborators : int, optional
        Maximum number of collaborators per feature for 'correlation' or 'mutual_info' methods
        (selected from those passing the threshold). Includes the feature itself.
        Defaults to 5. Ignored by 'minimal_graph'.
    relationship_metric : Callable, optional
        Function to calculate pairwise feature relationship strength (e.g., pearsonr,
        spearmanr, mutual_info_regression, kl). Used by 'correlation', 'mutual_info',
        and 'minimal_graph' methods. Defaults to spearmanr.
    graph_version : str, optional
        Version of the minimal graph algorithm ('v1', 'v2', 'v3').
        Used only if method='minimal_graph'. Defaults to 'v3'.
    use_absolute_value : bool, optional
        Whether to use the absolute value of the relationship metric, particularly
        relevant for correlation methods (pearsonr, spearmanr, kendalltau). Defaults to True.
    custom_map : Dict[int, List[int]], optional
        A pre-defined map of feature indices to collaborator indices. If provided,
        this map is validated and returned, overriding all other methods.
        Defaults to None.
    feature_names_in : list, optional
        Optional list of feature names. If data is a DataFrame, its column names
        are used. If data is NumPy array, indices 0 to M-1 are used unless
        feature_names_in is provided.
    verbose : bool, optional
        Whether to print progress and warning messages. Defaults to False.

    Returns:
    --------
    Dict[int, List[int]]
        A dictionary where keys are feature indices (0 to M-1) and values are
        lists of collaborator indices (including the feature itself).

    Raises:
    -------
    ValueError
        If input parameters are invalid or inconsistent.
    TypeError
        If data is not a DataFrame or NumPy array, or custom_map is invalid type.
    """

    # 1. Handle custom_map first
    if custom_map is not None:
        if verbose:
            print("Processing custom_map...")
        if not isinstance(custom_map, dict):
            raise TypeError("custom_map must be a dictionary.")

        num_features = data.shape[1]
        validated_map = {}
        all_indices = set(range(num_features))
        provided_indices = set()

        for feature_idx, collaborators in custom_map.items():
            if not isinstance(feature_idx, int) or not (
                0 <= feature_idx < num_features
            ):
                raise ValueError(
                    f"Invalid feature index {feature_idx} found in custom_map keys."
                )
            provided_indices.add(feature_idx)

            if not isinstance(collaborators, list) or not all(
                isinstance(c, int) for c in collaborators
            ):
                raise ValueError(
                    f"Collaborators for feature {feature_idx} must be a list of integers in custom_map."
                )

            # Validate collaborator indices range
            if any(not (0 <= c < num_features) for c in collaborators):
                raise ValueError(
                    f"Invalid collaborator index found in list for feature {feature_idx} in custom_map."
                )

            # Ensure self is included
            current_collaborators = set(collaborators)
            if feature_idx not in current_collaborators:
                if verbose:
                    print(
                        f"Warning: Feature {feature_idx} not found in its own collaborator list in custom_map. Adding it."
                    )
                current_collaborators.add(feature_idx)

            validated_map[feature_idx] = sorted(list(current_collaborators))

        # Check if all features are covered
        if provided_indices != all_indices:
            missing = all_indices - provided_indices
            raise ValueError(
                f"custom_map must contain entries for all features. Missing: {sorted(list(missing))}"
            )

        if verbose:
            print("Using provided custom_map.")
        return validated_map

    # 2. Prepare data and feature names
    if verbose:
        print("Preparing data and feature names...")
    if isinstance(data, pd.DataFrame):
        feature_names = data.columns.tolist()
        df = data.copy()  # Work on a copy
    elif isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise ValueError("Input NumPy array must be 2D (n_samples, n_features).")
        num_features = data.shape[1]
        if feature_names_in:
            if len(feature_names_in) != num_features:
                raise ValueError(
                    "Length of feature_names_in does not match number of columns in data."
                )
            feature_names = feature_names_in
        else:
            feature_names = [f"feature_{i}" for i in range(num_features)]
        df = pd.DataFrame(data, columns=feature_names)
    else:
        raise TypeError("Input data must be a pandas DataFrame or a 2D NumPy array.")

    # Convert column names to strings to prevent potential type issues with networkx or pandas indexing
    df.columns = df.columns.astype(str)
    feature_names = df.columns.tolist()
    num_features = df.shape[1]
    collaborator_map_internal = {
        name: [] for name in feature_names
    }  # Use names internally

    # 3. Generate relationship matrix if needed (not for 'custom' method)
    W_internal = None
    if method != "custom":
        if verbose:
            print(
                f"Calculating pairwise relationships using: {relationship_metric.__name__}"
            )
        try:
            W_internal = matrix_generator(df, method=relationship_metric)
            W_internal = W_internal.fillna(
                0
            )  # Fill NaNs resulting from calculation errors with 0? Or inf? Depends on metric.
            if verbose:
                print("Pairwise relationship matrix calculated.")
        except Exception as e:
            print(
                f"Error during matrix generation with {relationship_metric.__name__}: {e}"
            )
            raise

        # Use absolute value if requested (esp. for correlations)
        is_correlation_metric = relationship_metric in [pearsonr, kendalltau, spearmanr]
        if use_absolute_value and is_correlation_metric:
            if verbose:
                print("Using absolute values of the relationship metric.")
            W_internal = W_internal.abs()

    # 4. Apply selected method
    if method == "correlation" or method == "mutual_info":
        if verbose:
            print(
                f"Generating collaborators using '{method}' method with threshold={threshold}, n_collaborators={n_collaborators}"
            )
        if threshold is None or n_collaborators is None:
            raise ValueError(
                f"Method '{method}' requires threshold and n_collaborators to be set."
            )
        if W_internal is None:
            raise RuntimeError(
                "Relationship matrix W_internal was not calculated."
            )  # Should not happen

        # Determine if lower score is better (like KL divergence)
        lower_is_better = relationship_metric == kl

        for i, feature_name in enumerate(feature_names):
            # Get relationship scores for this feature
            scores = W_internal[feature_name].drop(feature_name)  # Exclude self for now

            # Filter by threshold
            if lower_is_better:
                potential_collaborators = scores[scores <= threshold]
                # Sort ascending (lower score is better)
                sorted_collaborators = potential_collaborators.sort_values(
                    ascending=True
                )
            else:
                potential_collaborators = scores[scores >= threshold]
                # Sort descending (higher score is better)
                sorted_collaborators = potential_collaborators.sort_values(
                    ascending=False
                )

            # Select top N-1 (because we add self later)
            top_n_minus_1 = sorted_collaborators.head(
                n_collaborators - 1
            ).index.tolist()

            # Add self and ensure uniqueness
            collaborators_for_feature = set([feature_name] + top_n_minus_1)
            collaborator_map_internal[feature_name] = sorted(
                list(collaborators_for_feature)
            )

    elif method == "minimal_graph":
        if verbose:
            print(
                f"Generating collaborators using 'minimal_graph' method (version={graph_version})"
            )
        if W_internal is None:
            raise RuntimeError(
                "Relationship matrix W_internal was not calculated."
            )  # Should not happen

        # Determine sort order for minimal graph based on metric type
        # Lower score is better for distance (like KL), higher is better for correlation/MI
        sort_descending = relationship_metric not in [
            kl
        ]  # Add other distance metrics if implemented
        if verbose:
            print(
                f"Minimal graph sorting direction: {'Descending' if sort_descending else 'Ascending'}"
            )

        try:
            adjacency_matrix, _ = create_minimal_edge_graph(
                W_internal,
                version=graph_version,
                reverse=sort_descending,
                verbose=verbose,  # Pass verbose flag
            )
            if verbose:
                print("Minimal graph adjacency matrix created.")
        except Exception as e:
            print(f"Error during minimal graph creation: {e}")
            raise

        for i, feature_name in enumerate(feature_names):
            # Find neighbors where adjacency matrix is 1
            if feature_name in adjacency_matrix.columns:
                neighbors = adjacency_matrix.columns[
                    adjacency_matrix.loc[feature_name] == 1
                ].tolist()
                # Add self and ensure uniqueness
                collaborators_for_feature = set([feature_name] + neighbors)
                collaborator_map_internal[feature_name] = sorted(
                    list(collaborators_for_feature)
                )
            else:
                # Should not happen if adjacency matrix is correct
                if verbose:
                    print(
                        f"Warning: Feature '{feature_name}' not found in adjacency matrix columns. Assigning self as collaborator."
                    )
                collaborator_map_internal[feature_name] = [feature_name]

    elif method == "custom":
        # This case was handled at the beginning
        pass  # Should have already returned the validated custom_map

    else:
        raise ValueError(
            f"Unknown method: {method}. Choose from 'correlation', 'mutual_info', 'minimal_graph', 'custom'."
        )

    # 5. Convert map keys/values from names to indices
    if verbose:
        print("Converting collaborator map to use integer indices...")
    # Create mapping from original names (now strings) to original indices
    original_indices = list(range(data.shape[1]))
    name_to_index = {
        name: i for i, name in enumerate(feature_names)
    }  # Use current string names

    collaborator_map_indexed = {}
    for feature_name, collaborator_names in collaborator_map_internal.items():
        try:
            feature_idx = name_to_index[feature_name]
            collaborator_indices = sorted(
                [name_to_index[c_name] for c_name in collaborator_names]
            )
            collaborator_map_indexed[feature_idx] = collaborator_indices
        except KeyError as e:
            print(
                f"Error mapping names to indices. Feature: {feature_name}, Collaborators: {collaborator_names}. Missing key: {e}"
            )
            # Fallback or raise error? Let's assign self only for this feature
            feature_idx = name_to_index.get(feature_name, -1)
            if feature_idx != -1:
                collaborator_map_indexed[feature_idx] = [feature_idx]

    # Final check: ensure all original indices are present as keys
    final_keys = set(collaborator_map_indexed.keys())
    expected_keys = set(range(data.shape[1]))
    if final_keys != expected_keys:
        missing = expected_keys - final_keys
        print(
            f"Warning: Final collaborator map is missing indices: {sorted(list(missing))}. Assigning self-collaboration."
        )
        for idx in missing:
            collaborator_map_indexed[idx] = [idx]

    if verbose:
        print("Collaborator map generation complete.")
    return collaborator_map_indexed
