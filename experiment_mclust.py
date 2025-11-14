import kagglehub
from kagglehub import KaggleDatasetAdapter
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import warnings
import random
import rpy2
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
import sys
from datetime import datetime
# --- Core imports ---
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from pandas import crosstab

# Optional cluster-vs-label metrics (will only run if y_test exists)
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
# Association rule mining
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
warnings.filterwarnings("ignore")

# ============================================================================
# DUAL OUTPUT: Console + File
# ============================================================================
class TeeOutput:
    """
    Class to write output to both console and file simultaneously.
    File is rewritten on each run.
    """
    def __init__(self, filepath):
        self.filepath = filepath
        self.file = open(filepath, 'w', encoding='utf-8')
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        
    def write(self, text):
        # Write to console
        self.stdout.write(text)
        self.stdout.flush()
        # Write to file
        self.file.write(text)
        self.file.flush()
        
    def flush(self):
        self.stdout.flush()
        self.file.flush()
        
    def close(self):
        if self.file:
            self.file.close()
            
    def __enter__(self):
        sys.stdout = self
        sys.stderr = self
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self.stdout
        sys.stderr = self.stderr
        self.close()

# Setup dual output (console + file)
OUTPUT_FILE = "experiment_mclust_output_full_dataset.txt"
tee = TeeOutput(OUTPUT_FILE)
sys.stdout = tee
sys.stderr = tee

# Print header with timestamp
print("="*80)
print(f"Mclust Experiment Run - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
print()


# Set the path to the file you'd like to load
file_path = "Unicauca-dataset-April-June-2019-Network-flows.csv"

# Load the latest version
try:
    df = kagglehub.load_dataset(
      KaggleDatasetAdapter.PANDAS,
      "jsrojas/labeled-network-traffic-flows-114-applications",
      file_path,
      # Provide any additional arguments like 
      # sql_query or pandas_kwargs. See the 
      # documenation for more information:
      # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
    )
except Exception as e:
    print(f"Error loading dataset from Kaggle: {e}")
    print(f"\nTrying to load local file: {file_path}")
    import os
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        print(f"✅ Loaded local file: {file_path}")
    else:
        print(f"❌ File not found locally either. Please check:")
        print(f"   1. The filename is correct: {file_path}")
        print(f"   2. The dataset exists on Kaggle: jsrojas/labeled-network-traffic-flows-114-applications")
        print(f"   3. The file exists in the dataset")
        raise

print("First 5 records:", df.head())

# ============================================================================
# DATA PREPROCESSING AND CLEANING
# ============================================================================
print("\n" + "="*80)
print("DATA FILTERING AND CLEANING")
print("="*80)

initial_shape = df.shape
print(f"1. Initial data shape: {initial_shape}")

# 1. Filter by desired protocol numbers (TCP=6, ICMP=1, UDP=17)
if 'proto' in df.columns:
    df_clean = df[df['proto'].isin([6, 1, 17])].copy()
    print(f"2. Filtered for TCP (6), ICMP (1), UDP (17): {df_clean.shape}")
else:
    print("2. ⚠️  'proto' column not found - skipping protocol filter")
    df_clean = df.copy()

# 2. Remove rows where application_protocol or web_service is "Unknown"
if 'application_protocol' in df_clean.columns:
    initial_app_proto_count = len(df_clean)
    df_clean = df_clean[df_clean['application_protocol'] != "Unknown"]
    removed_app_proto = initial_app_proto_count - len(df_clean)
    if removed_app_proto > 0:
        print(f"3. Removed {removed_app_proto} rows with 'Unknown' application_protocol: {df_clean.shape}")
    else:
        print(f"3. No 'Unknown' application_protocol rows to remove: {df_clean.shape}")
else:
    print("3. ⚠️  'application_protocol' column not found - skipping Unknown filter")

if 'web_service' in df_clean.columns:
    initial_web_service_count = len(df_clean)
    df_clean = df_clean[df_clean['web_service'] != "Unknown"]
    removed_web_service = initial_web_service_count - len(df_clean)
    if removed_web_service > 0:
        print(f"4. Removed {removed_web_service} rows with 'Unknown' web_service: {df_clean.shape}")
    else:
        print(f"4. No 'Unknown' web_service rows to remove: {df_clean.shape}")
else:
    print("4. ⚠️  'web_service' column not found - skipping Unknown filter")

# 3. Drop application_protocol classes with fewer than 2 samples
if 'application_protocol' in df_clean.columns:
    protocol_counts = df_clean['application_protocol'].value_counts()
    protocols_to_keep = protocol_counts[protocol_counts >= 2].index
    protocols_to_drop = protocol_counts[protocol_counts < 2].index
    
    if len(protocols_to_drop) > 0:
        print(f"5. Dropping {len(protocols_to_drop)} application_protocol class(es) with < 2 samples:")
        for proto in protocols_to_drop:
            print(f"   - {proto}: {protocol_counts[proto]} sample(s)")
        df_clean = df_clean[df_clean['application_protocol'].isin(protocols_to_keep)]
        print(f"   After dropping: {df_clean.shape}")
    else:
        print(f"5. All application_protocol classes have >= 2 samples: {df_clean.shape}")
else:
    print("5. ⚠️  'application_protocol' column not found - skipping protocol count filter")

# Final verification
print(f"\n✅ Cleaned data shape: {df_clean.shape}")
if 'proto' in df_clean.columns:
    final_protocols = df_clean['proto'].unique()
    print(f"Unique proto values remaining: {sorted(final_protocols)}")
if 'application_protocol' in df_clean.columns:
    final_app_protocols = df_clean['application_protocol'].nunique()
    print(f"Unique application_protocol classes: {final_app_protocols}")

# Update df to use cleaned version
df = df_clean.copy()

# ============================================================================
# PREPARE FEATURES AND TARGET
# ============================================================================
X = df.drop(columns=['application_protocol'])
y = df['application_protocol']

# Final safety check: Drop all application_protocols with less than 2 samples
# (This should already be done in preprocessing, but kept as a safety check)
class_counts = y.value_counts()
classes_to_keep = class_counts[class_counts >= 2].index
classes_to_drop = class_counts[class_counts < 2].index

if len(classes_to_drop) > 0:
    print(f"\n⚠️  Final safety check: Dropping {len(classes_to_drop)} class(es) with < 2 samples:")
    for cls in classes_to_drop:
        print(f"   - {cls}: {class_counts[cls]} sample(s)")
    
    # Filter dataframe to keep only classes with >= 2 samples
    mask = y.isin(classes_to_keep)
    df = df[mask].reset_index(drop=True)
    X = df.drop(columns=['application_protocol'])
    y = df['application_protocol']
    
    print(f"✅ Final filtered data: {len(df)} rows, {len(classes_to_keep)} classes")
else:
    print(f"\n✅ All classes have >= 2 samples: {len(df)} rows, {len(classes_to_keep)} classes")

# Split into 80% training and 20% testing (now stratification is always possible)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("✅ Data successfully split:")
print("Training set:", X_train.shape)
print("Test set:", X_test.shape)
print("Number of classes:", y.nunique())
print("Sample application classes:", y.unique()[:10])

# ======================================
# Mclust on YOUR X_test (auto model & G via BIC)
# - No KMeans
# - Shows full BIC plot across models (chosen & not chosen)
# - Keeps outputs in memory (no file writes)
# ======================================

# --- Sanity check: need split done already ---
assert 'X_train' in globals() and 'X_test' in globals(), "Please run train_test_split first so X_train/X_test exist."

# --- Config ---
USE_PCA = True
N_PCA = 10                     # Reduced from 10 for memory optimization (clamped to <= n_features)
VARIANCE_THRESHOLD = 1e-5     # remove near-constant features on TRAIN
RANDOM_STATE = 42

# Memory optimization settings
SKIP_BIC_MATRIX = True       # Set to True to skip BIC matrix extraction
MCLUST_MODEL = "VEV"          # Fixed model name
MCLUST_G = 9                  # Fixed number of clusters
FALLBACK_SAMPLE_SIZE = 100000  # Sample size for model discovery fallback (if fixed model fails)

# -------------------------------
# 1) Select NUMERIC features only (train/test aligned)
# -------------------------------
X_train_num = X_train.select_dtypes(include=[np.number]).copy()
cols_num = X_train_num.columns.tolist()
X_test_num  = X_test[cols_num].copy()

print(f"Numeric features -> Train: {X_train_num.shape}, Test: {X_test_num.shape}")

# -------------------------------
# 2) Variance filter (fit on TRAIN)
# -------------------------------
vt = VarianceThreshold(threshold=VARIANCE_THRESHOLD).fit(X_train_num)
keep_mask = vt.get_support()
cols_kept = [c for c, k in zip(cols_num, keep_mask) if k]

X_train_v = X_train_num.loc[:, cols_kept]
X_test_v  = X_test_num.loc[:, cols_kept]
print(f"After variance filter -> Train: {X_train_v.shape}, Test: {X_test_v.shape}")

# -------------------------------
# 3) Impute & Scale (fit on TRAIN only)
# -------------------------------
imputer = SimpleImputer(strategy="median").fit(X_train_v)
X_train_imp = imputer.transform(X_train_v)
X_test_imp  = imputer.transform(X_test_v)

scaler = StandardScaler().fit(X_train_imp)
X_train_scaled = scaler.transform(X_train_imp)
X_test_scaled  = scaler.transform(X_test_imp)
print(f"✅ Scaled (no leakage) -> Test: {X_test_scaled.shape}")

# -------------------------------
# 4) Optional PCA (fit on TRAIN only)
# -------------------------------
X_for_mclust = X_test_scaled
if USE_PCA:
    n_features = X_train_scaled.shape[1]
    n_components = max(2, min(N_PCA, n_features))
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE).fit(X_train_scaled)
    X_for_mclust = pca.transform(X_test_scaled)
    print(f"PCA -> components: {n_components}, Test shape: {X_for_mclust.shape}")

# -------------------------------
# 5) Prepare training and test data for clustering (INDUCTIVE APPROACH)
# -------------------------------
# Apply PCA to training data as well (using the same PCA fitted on training)
if USE_PCA:
    X_train_for_mclust = pca.transform(X_train_scaled)
else:
    X_train_for_mclust = X_train_scaled

# Prepare test data for prediction (using same PCA fitted on training)
if USE_PCA:
    X_test_for_mclust = pca.transform(X_test_scaled)
else:
    X_test_for_mclust = X_test_scaled

# -------------------------------
# 6) Install/load mclust & cluster ONLY training data
# -------------------------------
ro.r('if (!requireNamespace("mclust", quietly=TRUE)) install.packages("mclust", repos="https://cloud.r-project.org")')
ro.r('library(mclust)')
ro.r(f'set.seed({RANDOM_STATE})')

# Convert training data to R format
X_train_df = pd.DataFrame(X_train_for_mclust, index=X_train.index)
with localconverter(ro.default_converter + pandas2ri.converter):
    ro.globalenv['X_train_r'] = X_train_df
ro.r('X_train_r <- as.matrix(X_train_r)')

print("\n🚀 Running Mclust on TRAINING data only (inductive approach)...")
print(f"  Using fixed model: {MCLUST_MODEL}, G={MCLUST_G} (memory optimized)")

# Try fixed model first, fallback to sample-based model discovery if it fails
use_fixed_model = True
discovered_model_name = None
discovered_G = None

try:
    ro.r(f'mclust_results <- tryCatch(Mclust(X_train_r, modelNames="{MCLUST_MODEL}", G={MCLUST_G}), error=function(e) NULL)')
    # Check if mclust_results is NULL (Mclust failed)
    ro.r('is_null_result <- is.null(mclust_results)')
    is_null_result = bool(ro.r('is_null_result')[0])
    if is_null_result:
        raise ValueError("Mclust returned NULL - model or parameters may be invalid")
    print(f"  ✅ Successfully fitted {MCLUST_MODEL} model with G={MCLUST_G}")
except Exception as e:
    print(f"❌ Error running Mclust with fixed model: {e}")
    print(f"⚠️  Attempting model discovery on sample of training data...")
    use_fixed_model = False
    
    # Sample training data for model discovery
    n_samples = min(FALLBACK_SAMPLE_SIZE, len(X_train_for_mclust))
    print(f"  Sampling {n_samples} rows from {len(X_train_for_mclust)} training samples for model discovery...")
    sample_indices = np.random.choice(len(X_train_for_mclust), n_samples, replace=False)
    X_train_sample = X_train_for_mclust[sample_indices]
    
    # Convert sample to R format
    X_train_sample_df = pd.DataFrame(X_train_sample)
    with localconverter(ro.default_converter + pandas2ri.converter):
        ro.globalenv['X_train_sample_r'] = X_train_sample_df
    ro.r('X_train_sample_r <- as.matrix(X_train_sample_r)')
    
    # Run auto-search on sample to find best model
    print(f"  Running auto-search on sample to discover best model...")
    ro.r('mclust_sample_results <- Mclust(X_train_sample_r)')
    
    # Verify sample results are valid
    ro.r('is_null_sample <- is.null(mclust_sample_results)')
    is_null_sample = bool(ro.r('is_null_sample')[0])
    if is_null_sample:
        raise RuntimeError("Mclust failed on sample. Data may be unsuitable for clustering.")
    
    # Extract discovered model and G from sample with validation
    ro.r('discovered_model <- mclust_sample_results$modelName')
    ro.r('discovered_G <- mclust_sample_results$G')
    ro.r('is_null_model <- is.null(discovered_model)')
    ro.r('is_null_G <- is.null(discovered_G)')
    
    is_null_model = bool(ro.r('is_null_model')[0])
    is_null_G = bool(ro.r('is_null_G')[0])
    
    if is_null_model or is_null_G:
        raise RuntimeError("Could not extract model or G from sample results. Mclust may have failed.")
    
    discovered_model_name = str(ro.r('discovered_model')[0])
    discovered_G = int(ro.r('discovered_G')[0])
    
    # Validate discovered model name (should be valid Mclust model like "VEV", "EEE", etc.)
    valid_models = ['EII', 'VII', 'EEI', 'VEI', 'EVI', 'VVI', 'EEE', 'VEE', 'EVE', 'VVE', 'EEV', 'VEV', 'EVV', 'VVV']
    if discovered_model_name not in valid_models and discovered_model_name != 'XXX':
        print(f"⚠️  Warning: Discovered model '{discovered_model_name}' may not be valid")
    
    # Check if only 1 cluster was found
    if discovered_G == 1:
        print(f"⚠️  WARNING: Mclust found only 1 cluster (G=1). This suggests:")
        print(f"     - Data may be too homogeneous after preprocessing")
        print(f"     - Consider using K-Means instead (experiment_k_means.py)")
        print(f"     - Or try different preprocessing (enable PCA, adjust variance threshold)")
    
    print(f"  ✅ Discovered model: {discovered_model_name}, G={discovered_G} from sample")
    
    # If G=1, warn but continue
    if discovered_G == 1:
        print(f"  ⚠️  Proceeding with G=1 (single cluster) - classification will be limited")
    
    print(f"  Applying discovered model to full training dataset...")
    
    # Apply discovered model to full training data
    ro.r(f'mclust_results <- Mclust(X_train_r, modelNames="{discovered_model_name}", G={discovered_G})')
    
    # Clean up temporary R variables
    ro.r('rm(is_null_sample, is_null_model, is_null_G)')
    
    # Clean up sample data
    ro.r('rm(X_train_sample_r, mclust_sample_results, discovered_model, discovered_G, is_null_result)')
    del X_train_sample_df
    ro.r('gc()')
    
    # Verify full dataset fit worked
    ro.r('is_null_result <- is.null(mclust_results)')
    is_null_result = bool(ro.r('is_null_result')[0])
    if is_null_result:
        raise RuntimeError("Mclust failed on full dataset with discovered model. Check your data.")

# --- Summary info
# When using fixed model and G, some fields may be NULL, so use fixed values
# If fallback was used, use discovered model from sample
if use_fixed_model:
    model_name = MCLUST_MODEL
    G = MCLUST_G
    model_source = "(fixed)"
else:
    # Use discovered model from sample (already extracted above)
    model_name = discovered_model_name
    G = discovered_G
    model_source = f"(discovered from {FALLBACK_SAMPLE_SIZE} sample)"

# Try to get BIC value (may be scalar or NULL when using fixed model)
try:
    bic_r = ro.r('mclust_results$BIC')
    if str(bic_r.rclass[0]) == 'NULL':
        bic_scalar = None
    else:
        bic_value = bic_r[0]
        # Handle both scalar and array returns
        if hasattr(bic_value, '__len__') and not isinstance(bic_value, str):
            bic_scalar = float(bic_value[0]) if len(bic_value) > 0 else None
        else:
            bic_scalar = float(bic_value)
except:
    bic_scalar = None

print("\n--- Mclust Summary (Training Data) ---")
print(f"Model: {model_name} {model_source}")
print(f"Number of Clusters (G): {G} {model_source}")
if bic_scalar is not None:
    print(f"BIC: {round(bic_scalar, 2)}")
else:
    print("BIC: Not available (using fixed model)")

# (Optional) also extract the BIC matrix into Python for inspection
# Note: When using fixed model, BIC is a scalar, not a matrix
if not SKIP_BIC_MATRIX:
    try:
        bic_r = ro.r('mclust_results$BIC')
        if str(bic_r.rclass[0]) == 'matrix':
            # BIC is a matrix (from auto-search)
            bic_mat = np.array(bic_r)
            model_names = list(ro.r('colnames(mclust_results$BIC)'))
            g_vals = list(map(int, list(ro.r('as.numeric(rownames(mclust_results$BIC))'))))
            bic_df = pd.DataFrame(bic_mat, index=g_vals, columns=model_names)
            print("\nBIC matrix (rows=G, cols=models) — NA means model not available at that G:")
            print(bic_df.head(15))
        else:
            # BIC is a scalar (from fixed model)
            print("\n⚠️  BIC is a scalar value (not a matrix) when using fixed model")
            if bic_scalar is not None:
                print(f"BIC value: {bic_scalar:.2f}")
    except Exception as e:
        print(f"\n⚠️  Could not extract BIC matrix: {e}")
        print("This is normal when using a fixed model and G")
else:
    print("\n⚠️  BIC matrix extraction skipped for memory optimization")
    if bic_scalar is not None:
        print(f"BIC value: {bic_scalar:.2f}")

# -------------------------------
# 7) Get cluster assignments for training data
# -------------------------------
# Extract classification - handle potential NULL or different formats
# When using fixed model, classification might need to be obtained via predict()
try:
    # First verify mclust_results is not NULL
    ro.r('is_null_result <- is.null(mclust_results)')
    is_null_result = bool(ro.r('is_null_result')[0])
    if is_null_result:
        raise ValueError("mclust_results is NULL - Mclust failed")
    
    # Check if classification exists and is not NULL
    ro.r('classification_check <- is.null(mclust_results$classification)')
    is_null = bool(ro.r('classification_check')[0])
    
    if is_null:
        raise ValueError("Classification is NULL, using predict() instead")
    
    # Try to extract classification directly
    classification_r = ro.r('mclust_results$classification')
    train_clusters = np.array(classification_r).astype(int)
    ro.r('rm(classification_check, is_null_result)')
except Exception as e:
    print(f"⚠️  Classification not available directly: {e}")
    print("Using predict() to get cluster assignments...")
    # Verify mclust_results exists before using predict
    ro.r('is_null_result <- is.null(mclust_results)')
    is_null_result = bool(ro.r('is_null_result')[0])
    if is_null_result:
        raise RuntimeError("Cannot proceed: mclust_results is NULL. Mclust failed to fit the model.")
    # Alternative: use predict to get classifications (X_train_r still exists at this point)
    ro.r('train_clusters_r <- predict(mclust_results, X_train_r)$classification')
    train_clusters = np.array(ro.r('train_clusters_r')).astype(int)
    ro.r('rm(train_clusters_r, classification_check, is_null_result)')

# Memory cleanup: Delete intermediate variables (after getting classifications)
del X_train_df
ro.r('rm(X_train_r)')
ro.r('gc()')

# Create training dataframe with clusters
train_with_clusters = pd.DataFrame({
    'index': X_train.index,
    'Mclust_Cluster': train_clusters,
    'true_label': y_train.values
})

# -------------------------------
# 8) Assign test data to nearest clusters using predict()
# -------------------------------
print("\n🔮 Assigning test data to nearest clusters...")
X_test_df = pd.DataFrame(X_test_for_mclust, index=X_test.index)
with localconverter(ro.default_converter + pandas2ri.converter):
    ro.globalenv['X_test_r'] = X_test_df
ro.r('X_test_r <- as.matrix(X_test_r)')
ro.r('test_clusters <- predict(mclust_results, X_test_r)$classification')
test_clusters = np.array(ro.r('test_clusters')).astype(int)

# Memory cleanup: Delete intermediate variables
del X_test_df
ro.r('rm(X_test_r, test_clusters)')
ro.r('gc()')

# Create test dataframe with clusters
test_with_clusters = pd.DataFrame({
    'index': X_test.index,
    'Mclust_Cluster': test_clusters,
    'true_label': y_test.values
})

print(f"✅ Assigned {len(test_clusters)} test samples to {len(np.unique(test_clusters))} clusters")

# -------------------------------
# 8a) Transductive Classification: Assign labels based on training data
# -------------------------------
print("\n" + "="*80)
print("TRANSDUCTIVE CLASSIFICATION")
print("="*80)

# For each cluster, find the most common label in the training data
cluster_labels = {}
cluster_label_counts = {}

for cluster_id in sorted(train_with_clusters['Mclust_Cluster'].unique()):
    cluster_train_data = train_with_clusters[train_with_clusters['Mclust_Cluster'] == cluster_id]
    label_counts = cluster_train_data['true_label'].value_counts()
    
    if len(label_counts) > 0:
        # Get the most common label
        most_common_label = label_counts.index[0]
        most_common_count = label_counts.iloc[0]
        
        # Check for ties
        ties = label_counts[label_counts == most_common_count]
        if len(ties) > 1:
            # Randomly choose from ties
            most_common_label = random.choice(ties.index.tolist())
            print(f"  Cluster {cluster_id}: TIE detected - randomly chose '{most_common_label}' from {len(ties)} tied labels")
        else:
            print(f"  Cluster {cluster_id}: Assigned '{most_common_label}' ({most_common_count}/{len(cluster_train_data)} training samples)")
        
        cluster_labels[cluster_id] = most_common_label
        cluster_label_counts[cluster_id] = label_counts.to_dict()
    else:
        # No training data in this cluster - assign randomly from all classes
        all_classes = y_train.unique()
        random_label = random.choice(all_classes)
        cluster_labels[cluster_id] = random_label
        cluster_label_counts[cluster_id] = {}
        print(f"  Cluster {cluster_id}: No training labels - randomly assigned '{random_label}'")

# Show label distribution analysis
print("\n" + "-"*80)
print("LABEL DISTRIBUTION ANALYSIS (Training Data)")
print("-"*80)
train_label_dist = train_with_clusters['true_label'].value_counts()
print("Overall label distribution in training data:")
for label, count in train_label_dist.items():
    pct = 100.0 * count / len(train_with_clusters)
    print(f"  {label}: {count} ({pct:.2f}%)")

# Show which clusters got which labels
print("\nCluster-to-Label Assignment Summary:")
cluster_label_summary = pd.DataFrame({
    'cluster_id': list(cluster_labels.keys()),
    'assigned_label': list(cluster_labels.values())
})
label_counts_in_clusters = cluster_label_summary['assigned_label'].value_counts()
print("\nLabels assigned to clusters:")
for label, count in label_counts_in_clusters.items():
    print(f"  {label}: {count} cluster(s)")

# Apply transductive labels to both training and test data
train_with_clusters['transductive_label'] = train_with_clusters['Mclust_Cluster'].map(cluster_labels)
test_with_clusters['transductive_label'] = test_with_clusters['Mclust_Cluster'].map(cluster_labels)

# Also add to original dataframes for easier access
train_with_clusters_full = X_train.copy()
train_with_clusters_full['Mclust_Cluster'] = train_with_clusters['Mclust_Cluster'].values
train_with_clusters_full['transductive_label'] = train_with_clusters['transductive_label'].values
train_with_clusters_full['true_label'] = y_train.values

test_with_clusters_full = X_test.copy()
test_with_clusters_full['Mclust_Cluster'] = test_with_clusters['Mclust_Cluster'].values
test_with_clusters_full['transductive_label'] = test_with_clusters['transductive_label'].values
test_with_clusters_full['true_label'] = y_test.values

# Dict of per-cluster DataFrames (in memory)
cluster_dfs = {
    cid: test_with_clusters_full[test_with_clusters_full['Mclust_Cluster'] == cid].copy()
    for cid in sorted(test_with_clusters_full['Mclust_Cluster'].unique())
}

# Quick stats
print("\n" + "="*80)
print("CLUSTER STATISTICS (TEST SET)")
print("="*80)
counts = test_with_clusters_full['Mclust_Cluster'].value_counts().sort_index()
for cid, cnt in counts.items():
    pct = 100.0 * cnt / len(test_with_clusters_full)
    assigned_label = cluster_labels.get(cid, 'Unknown')
    print(f"  Cluster {int(cid):02d}: {cnt} rows ({pct:.1f}%) -> Label: '{assigned_label}'")

print(f"\nTotal rows in X_test: {len(test_with_clusters_full)}")
print(f"Total clusters created: {len(cluster_dfs)}")

# -------------------------------
# 9) Evaluate Transductive Classification Performance
# -------------------------------
if 'y_test' in globals():
    print("\n" + "="*80)
    print("TRANSDUCTIVE CLASSIFICATION EVALUATION")
    print("="*80)
    
    try:
        print("\n=== Cluster vs. True Label (TEST) ===")
        print(pd.crosstab(test_with_clusters_full['true_label'], test_with_clusters_full['Mclust_Cluster']).head(30))
    except Exception as e:
        print(f"(Could not compute crosstab: {e})")
    
    try:
        print("\n=== Transductive Label vs. True Label (TEST) ===")
        transductive_crosstab = pd.crosstab(test_with_clusters_full['true_label'], 
                                           test_with_clusters_full['transductive_label'],
                                           margins=True)
        print(transductive_crosstab)
        
        # Calculate accuracy
        correct = (test_with_clusters_full['transductive_label'] == test_with_clusters_full['true_label']).sum()
        total = len(test_with_clusters_full)
        accuracy = correct / total
        
        print(f"\n✅ Transductive Classification Accuracy: {accuracy:.4f} ({correct}/{total})")
        
        # Per-class accuracy
        print("\nPer-class Accuracy:")
        for label in sorted(test_with_clusters_full['true_label'].unique()):
            label_mask = test_with_clusters_full['true_label'] == label
            if label_mask.sum() > 0:
                label_correct = (test_with_clusters_full.loc[label_mask, 'transductive_label'] == 
                               test_with_clusters_full.loc[label_mask, 'true_label']).sum()
                label_total = label_mask.sum()
                label_acc = label_correct / label_total
                print(f"  {label}: {label_acc:.4f} ({label_correct}/{label_total})")
        
    except Exception as e:
        print(f"(Could not compute transductive classification metrics: {e})")
    
    try:
        ari = adjusted_rand_score(test_with_clusters_full['true_label'], test_with_clusters_full['Mclust_Cluster'])
        nmi = normalized_mutual_info_score(test_with_clusters_full['true_label'], test_with_clusters_full['Mclust_Cluster'])
        print(f"\nClustering Quality Metrics:")
        print(f"  Adjusted Rand Index (ARI): {ari:.4f}")
        print(f"  Normalized Mutual Info (NMI): {nmi:.4f}")
    except Exception as e:
        print(f"(Could not compute ARI/NMI: {e})")

# -------------------------------
# 10) Association Rule Classification
# -------------------------------
print("\n" + "="*80)
print("ASSOCIATION RULE CLASSIFICATION")
print("="*80)

def prepare_transaction_data_for_apriori(df_data, label_col='transductive_label'):
    """
    Convert network flow data to transaction format for Apriori algorithm.
    Extracts ports, protocols, and flow characteristics, then discretizes them.
    """
    transactions = []
    
    # Identify feature columns (ports, protocols, flow characteristics)
    # Common network flow features
    port_cols = [col for col in df_data.columns if 'port' in col.lower() or 'Port' in col]
    protocol_cols = [col for col in df_data.columns if 'protocol' in col.lower() or 'Protocol' in col]
    byte_cols = [col for col in df_data.columns if 'byte' in col.lower() or 'Byte' in col]
    packet_cols = [col for col in df_data.columns if 'packet' in col.lower() or 'Packet' in col]
    duration_cols = [col for col in df_data.columns if 'duration' in col.lower() or 'Duration' in col]
    
    # Select numeric columns for discretization
    numeric_cols = df_data.select_dtypes(include=[np.number]).columns.tolist()
    
    # Calculate medians for discretization (only on available columns)
    medians = {}
    for col in numeric_cols:
        if col in df_data.columns and col != label_col:
            try:
                medians[col] = df_data[col].median()
            except:
                pass
    
    for idx, row in df_data.iterrows():
        transaction = []
        
        # Add label as an item
        if label_col in df_data.columns:
            label = str(row[label_col]).strip()
            if pd.notna(label) and label != '' and label != 'nan':
                transaction.append(f"label_{label}")
        
        # Add protocol information
        for col in protocol_cols:
            if col in df_data.columns:
                value = str(row[col]).strip()
                if pd.notna(value) and value != '' and value != 'nan':
                    transaction.append(f"protocol_{value}")
        
        # Add port information (discretize into ranges)
        for col in port_cols:
            if col in df_data.columns:
                try:
                    port_val = float(row[col])
                    if pd.notna(port_val):
                        # Common port ranges
                        if port_val < 1024:
                            transaction.append(f"{col}_well_known")
                        elif port_val < 49152:
                            transaction.append(f"{col}_registered")
                        else:
                            transaction.append(f"{col}_dynamic")
                except:
                    pass
        
        # Discretize numeric features (bytes, packets, duration)
        for col in numeric_cols:
            if col in df_data.columns and col in medians and col != label_col:
                try:
                    value = float(row[col])
                    if pd.notna(value):
                        median_val = medians[col]
                        if value > median_val:
                            transaction.append(f"{col}_high")
                        else:
                            transaction.append(f"{col}_low")
                except:
                    pass
        
        transactions.append(transaction)
    
    # Convert to binary matrix
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_transactions = pd.DataFrame(te_ary, columns=te.columns_)
    
    return df_transactions, transactions

# ============================================================================
# ASSOCIATION RULE CLASSIFICATION - CONFIGURATION
# ============================================================================
# All thresholds in one place for easy iteration and experimentation
ASSOCIATION_RULE_CONFIG = {
    # Rule Generation Parameters
    'min_support': 0.1,           # Minimum support for frequent itemsets
    'min_confidence': 0.6,          # Minimum confidence for rule generation
    'min_lift': 1.0,               # Minimum lift to keep rules (filters weak associations)
    
    # Rule Application Parameters
    'min_confidence_threshold': 0.85,  # Minimum confidence to match a rule to a flow
    'min_lift_threshold': 1.5,          # Minimum lift to match a rule to a flow
    'override_confidence': 0.80,        # Minimum confidence to override transductive label
    'override_lift': 1.5,               # Minimum lift to override transductive label
    
    # Advanced Options
    'max_rule_length': 3,          # Maximum number of items in a rule (antecedents + consequent)
    'min_cluster_samples': 10,      # Minimum samples required to generate rules for a cluster
}

# Extract for easier access
min_support = ASSOCIATION_RULE_CONFIG['min_support']
min_confidence = ASSOCIATION_RULE_CONFIG['min_confidence']
min_lift = ASSOCIATION_RULE_CONFIG['min_lift']
min_confidence_threshold = ASSOCIATION_RULE_CONFIG['min_confidence_threshold']
min_lift_threshold = ASSOCIATION_RULE_CONFIG['min_lift_threshold']
override_confidence = ASSOCIATION_RULE_CONFIG['override_confidence']
override_lift = ASSOCIATION_RULE_CONFIG['override_lift']
max_rule_length = ASSOCIATION_RULE_CONFIG['max_rule_length']
min_cluster_samples = ASSOCIATION_RULE_CONFIG['min_cluster_samples']

# Prepare data for per-cluster association rule mining
print("\n[10.1] Preparing data for per-cluster association rule mining...")
print(f"  Configuration: min_support={min_support}, min_confidence={min_confidence}, min_lift={min_lift}")
print(f"  Application thresholds: confidence>={min_confidence_threshold}, lift>={min_lift_threshold}")
print(f"  Override thresholds: confidence>={override_confidence}, lift>={override_lift}")

# Combine training data with cluster assignments and TRUE labels (not transductive)
train_with_clusters_data = X_train.copy()
train_with_clusters_data['Mclust_Cluster'] = train_with_clusters['Mclust_Cluster'].values
train_with_clusters_data['true_label'] = train_with_clusters['true_label'].values

# For rule application, we'll use test data separately
test_with_transductive = test_with_clusters_full.copy()

# Dictionary to store rules per cluster
cluster_rules_dict = {}
cluster_transactions_dict = {}

print("\n[10.2] Generating association rules per cluster (using TRUE labels)...")

# Get all unique clusters
all_clusters = sorted(train_with_clusters['Mclust_Cluster'].unique())

for cluster_id in all_clusters:
    print(f"\n  Processing Cluster {cluster_id}...")
    
    # Get training data for this cluster only
    cluster_train_data = train_with_clusters_data[train_with_clusters_data['Mclust_Cluster'] == cluster_id].copy()
    
    if len(cluster_train_data) < min_cluster_samples:
        print(f"    ⚠️  Skipping cluster {cluster_id}: too few samples ({len(cluster_train_data)} < {min_cluster_samples})")
        cluster_rules_dict[cluster_id] = pd.DataFrame()
        cluster_transactions_dict[cluster_id] = pd.DataFrame()
        continue
    
    # Show label distribution in this cluster
    label_dist = cluster_train_data['true_label'].value_counts()
    print(f"    Samples: {len(cluster_train_data)}, Classes: {len(label_dist)}")
    print(f"    Label distribution: {dict(label_dist.head(5))}")
    
    # Prepare transaction data for this cluster using TRUE labels
    try:
        df_transactions_cluster, transactions_cluster = prepare_transaction_data_for_apriori(
            cluster_train_data, 
            label_col='true_label'  # Use TRUE labels, not transductive!
        )
        
        if len(df_transactions_cluster) == 0:
            print(f"    ⚠️  No transactions generated for cluster {cluster_id}")
            cluster_rules_dict[cluster_id] = pd.DataFrame()
            cluster_transactions_dict[cluster_id] = pd.DataFrame()
            continue
        
        print(f"    Prepared {len(df_transactions_cluster)} transactions with {len(df_transactions_cluster.columns)} items")
        
        # Adjust min_support for smaller clusters (lower threshold for fewer samples)
        cluster_min_support = max(0.05, min_support * (1000 / max(len(df_transactions_cluster), 1000)))
        
        # Generate frequent itemsets for this cluster
        try:
            frequent_itemsets = apriori(
                df_transactions_cluster,
                min_support=cluster_min_support,
                use_colnames=True,
                verbose=0,
                max_len=max_rule_length  # Limit to rules with max N items
            )
            
            if len(frequent_itemsets) == 0:
                print(f"    ⚠️  No frequent itemsets found for cluster {cluster_id}")
                cluster_rules_dict[cluster_id] = pd.DataFrame()
                cluster_transactions_dict[cluster_id] = df_transactions_cluster
                continue
            
            # Generate association rules
            rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
            
            if len(rules) == 0:
                print(f"    ⚠️  No association rules found for cluster {cluster_id}")
                cluster_rules_dict[cluster_id] = pd.DataFrame()
                cluster_transactions_dict[cluster_id] = df_transactions_cluster
                continue
            
            # Filter rules where consequent contains a label
            label_rules = rules[rules['consequents'].astype(str).str.contains('label_', na=False)]
            
            # Filter rules with lift >= min_lift
            label_rules_high_lift = label_rules[label_rules['lift'] >= min_lift]
            
            if len(label_rules_high_lift) == 0:
                print(f"    ⚠️  No rules with lift >= {min_lift} for cluster {cluster_id}. Using all label rules.")
                cluster_rules = label_rules.copy()
            else:
                cluster_rules = label_rules_high_lift.copy()
            
            # Sort by confidence
            cluster_rules = cluster_rules.sort_values('confidence', ascending=False)
            
            cluster_rules_dict[cluster_id] = cluster_rules
            cluster_transactions_dict[cluster_id] = df_transactions_cluster
            
            print(f"    ✅ Generated {len(cluster_rules)} rules for cluster {cluster_id}")
            
            # Show top rules for this cluster
            if len(cluster_rules) > 0:
                print(f"    Top 3 rules:")
                for idx, rule in cluster_rules.head(3).iterrows():
                    antecedents = ', '.join([str(a) for a in list(rule['antecedents'])[:2]])
                    if len(rule['antecedents']) > 2:
                        antecedents += f" ... (+{len(rule['antecedents'])-2} more)"
                    consequents = ', '.join([str(c) for c in list(rule['consequents'])])
                    print(f"      {antecedents} -> {consequents} (conf={rule['confidence']:.3f}, lift={rule['lift']:.3f})")
        
        except Exception as e:
            print(f"    ❌ Error generating rules for cluster {cluster_id}: {e}")
            cluster_rules_dict[cluster_id] = pd.DataFrame()
            cluster_transactions_dict[cluster_id] = df_transactions_cluster
    
    except Exception as e:
        print(f"    ❌ Error preparing transactions for cluster {cluster_id}: {e}")
        cluster_rules_dict[cluster_id] = pd.DataFrame()
        cluster_transactions_dict[cluster_id] = pd.DataFrame()

# Summary of rules generated
print("\n" + "-"*80)
print("PER-CLUSTER RULE GENERATION SUMMARY")
print("-"*80)
total_rules = 0
for cluster_id in sorted(cluster_rules_dict.keys()):
    n_rules = len(cluster_rules_dict[cluster_id])
    total_rules += n_rules
    if n_rules > 0:
        # Count rules per class
        class_counts = {}
        for idx, rule in cluster_rules_dict[cluster_id].iterrows():
            consequents = list(rule['consequents'])
            for consequent in consequents:
                if 'label_' in str(consequent):
                    label = str(consequent).replace('label_', '')
                    class_counts[label] = class_counts.get(label, 0) + 1
        print(f"  Cluster {cluster_id}: {n_rules} rules ({', '.join([f'{k}:{v}' for k, v in sorted(class_counts.items())])})")
    else:
        print(f"  Cluster {cluster_id}: 0 rules")

print(f"\n  Total rules generated: {total_rules} across {len([c for c in cluster_rules_dict.values() if len(c) > 0])} clusters")

# -------------------------------
# Identify Minority Labels
# -------------------------------
print("\n" + "-"*80)
print("MINORITY LABEL IDENTIFICATION")
print("-"*80)

# A label is a minority if it is NOT the dominant class in ANY cluster
all_labels_in_rules = set()
for cluster_id, rules_df in cluster_rules_dict.items():
    if len(rules_df) > 0:
        for idx, rule in rules_df.iterrows():
            consequents = list(rule['consequents'])
            for consequent in consequents:
                if 'label_' in str(consequent):
                    label = str(consequent).replace('label_', '')
                    all_labels_in_rules.add(label)

# Get all dominant labels (labels that are dominant in at least one cluster)
dominant_labels = set(cluster_labels.values())

# Minority labels are those that appear in rules but are never dominant
minority_labels = all_labels_in_rules - dominant_labels

print(f"All labels in rules: {sorted(all_labels_in_rules)}")
print(f"Dominant labels (in at least one cluster): {sorted(dominant_labels)}")
print(f"Minority labels (not dominant in any cluster): {sorted(minority_labels)}")

# -------------------------------
# Filter Out Dominant Rules Per Cluster
# -------------------------------
print("\n" + "-"*80)
print("FILTERING OUT DOMINANT RULES PER CLUSTER")
print("-"*80)

# For each cluster, drop rules for the dominant class in that cluster
# Keep only minority/non-dominant rules
for cluster_id in sorted(cluster_rules_dict.keys()):
    if len(cluster_rules_dict[cluster_id]) == 0:
        continue
    
    # Get the dominant class for this cluster
    dominant_class = cluster_labels.get(cluster_id, None)
    
    if dominant_class is None:
        print(f"  Cluster {cluster_id}: No dominant class assigned - keeping all rules")
        continue
    
    # Filter out rules where the consequent label matches the dominant class
    initial_count = len(cluster_rules_dict[cluster_id])
    
    # Keep only rules where the consequent label is NOT the dominant class
    filtered_rules_mask = []
    for idx, rule in cluster_rules_dict[cluster_id].iterrows():
        consequents = list(rule['consequents'])
        rule_label = None
        for consequent in consequents:
            if 'label_' in str(consequent):
                rule_label = str(consequent).replace('label_', '')
                break
        
        # Keep rule if it's NOT for the dominant class
        if rule_label is not None and rule_label != dominant_class:
            filtered_rules_mask.append(True)
        else:
            filtered_rules_mask.append(False)
    
    # Update cluster_rules_dict with filtered rules
    if sum(filtered_rules_mask) > 0:
        cluster_rules_dict[cluster_id] = cluster_rules_dict[cluster_id][filtered_rules_mask].copy()
        n_dropped = initial_count - len(cluster_rules_dict[cluster_id])
        n_kept = len(cluster_rules_dict[cluster_id])
        print(f"  Cluster {cluster_id}: Dropped {n_dropped} {dominant_class} rules, kept {n_kept} minority rules")
    else:
        cluster_rules_dict[cluster_id] = pd.DataFrame()
        print(f"  Cluster {cluster_id}: Dropped all {initial_count} {dominant_class} rules (no minority rules remaining)")

# Print updated summary
print("\n" + "-"*80)
print("UPDATED PER-CLUSTER RULE SUMMARY (After Filtering)")
print("-"*80)
total_rules_after = 0
for cluster_id in sorted(cluster_rules_dict.keys()):
    n_rules = len(cluster_rules_dict[cluster_id])
    total_rules_after += n_rules
    if n_rules > 0:
        # Count rules per class
        class_counts = {}
        for idx, rule in cluster_rules_dict[cluster_id].iterrows():
            consequents = list(rule['consequents'])
            for consequent in consequents:
                if 'label_' in str(consequent):
                    label = str(consequent).replace('label_', '')
                    class_counts[label] = class_counts.get(label, 0) + 1
        print(f"  Cluster {cluster_id}: {n_rules} rules ({', '.join([f'{k}:{v}' for k, v in sorted(class_counts.items())])})")
    else:
        print(f"  Cluster {cluster_id}: 0 rules")

print(f"\n  Total rules after filtering: {total_rules_after} (dropped {total_rules - total_rules_after} dominant rules)")

# Apply rules for reclassification
print("\n[10.3] Applying association rules for reclassification...")

def apply_rules_for_reclassification_per_cluster(data, cluster_rules_dict, cluster_transactions_dict, 
                                                  min_confidence_threshold=None, min_lift_threshold=None,
                                                  override_confidence=None, override_lift=None):
    """
    Match flows to cluster-specific association rules and reclassify.
    Uses rules from the cluster that each flow belongs to.
    Works for both training and test data.
    
    Parameters use global ASSOCIATION_RULE_CONFIG if not provided.
    """
    # Use global config if parameters not provided
    if min_confidence_threshold is None:
        min_confidence_threshold = ASSOCIATION_RULE_CONFIG['min_confidence_threshold']
    if min_lift_threshold is None:
        min_lift_threshold = ASSOCIATION_RULE_CONFIG['min_lift_threshold']
    if override_confidence is None:
        override_confidence = ASSOCIATION_RULE_CONFIG['override_confidence']
    if override_lift is None:
        override_lift = ASSOCIATION_RULE_CONFIG['override_lift']
    reclassified_indices = []
    association_rule_labels = []
    
    # Reset index for easier processing
    data_ordered = data.reset_index(drop=True)
    
    for i in range(len(data_ordered)):
        cluster_id = data_ordered.loc[i, 'Mclust_Cluster']
        transductive_label = data_ordered.loc[i, 'transductive_label']
        
        # Get rules for this cluster
        if cluster_id not in cluster_rules_dict or len(cluster_rules_dict[cluster_id]) == 0:
            # No rules for this cluster, keep transductive label
            association_rule_labels.append(transductive_label)
            continue
        
        cluster_rules = cluster_rules_dict[cluster_id]
        cluster_transactions = cluster_transactions_dict.get(cluster_id, pd.DataFrame())
        
        # Prepare this single flow as a transaction
        flow_data = data_ordered.iloc[[i]].copy()
        flow_transactions, _ = prepare_transaction_data_for_apriori(flow_data, label_col='transductive_label')
        
        # Align columns with cluster training transactions
        if len(cluster_transactions) > 0:
            # Add missing columns with False
            for col in cluster_transactions.columns:
                if col not in flow_transactions.columns:
                    flow_transactions[col] = False
            
            # Remove columns not in cluster transactions
            for col in flow_transactions.columns:
                if col not in cluster_transactions.columns:
                    flow_transactions = flow_transactions.drop(columns=[col])
            
            # Reorder to match
            flow_transactions = flow_transactions[cluster_transactions.columns]
        else:
            # If no cluster transactions available, skip rule matching
            association_rule_labels.append(transductive_label)
            continue
        
        # Find matching rules (where all antecedents are present in the flow)
        matching_rules = []
        flow_items = set([col for col in flow_transactions.columns if flow_transactions[col].iloc[0] == True])
        
        for rule_idx, rule in cluster_rules.iterrows():
            antecedents = set(rule['antecedents'])
            
            # Check if all antecedents are in flow AND rule meets thresholds
            if antecedents.issubset(flow_items) and rule['confidence'] >= min_confidence_threshold and rule['lift'] >= min_lift_threshold:
                # Extract label from consequent
                consequents = list(rule['consequents'])
                for consequent in consequents:
                    if 'label_' in str(consequent):
                        label = str(consequent).replace('label_', '')
                        matching_rules.append((rule['confidence'], rule['lift'], label))
                        break
        
        if matching_rules:
            # Use rule with highest confidence (and high lift)
            best_rule = max(matching_rules, key=lambda x: (x[0], x[1]))  # Sort by confidence, then lift
            
            # Only reclassify if rule label is DIFFERENT from transductive label
            # AND rule meets override thresholds
            if best_rule[2] != transductive_label and best_rule[0] >= override_confidence and best_rule[1] >= override_lift:
                # Reclassify if we're correcting a potential error
                association_rule_labels.append(best_rule[2])
                reclassified_indices.append(data.index[i] if i < len(data.index) else i)
            else:
                # Keep transductive label (either rule agrees or not confident enough to override)
                association_rule_labels.append(transductive_label)
        else:
            # Keep original transductive label
            association_rule_labels.append(transductive_label)
    
    # Add association rule labels to result
    result_data = data.copy()
    result_data['association_rule_label'] = association_rule_labels
    
    return result_data, reclassified_indices

# Apply per-cluster rules for reclassification to BOTH training and test data
print("\n[10.3] Applying per-cluster association rules for reclassification...")

if len([r for r in cluster_rules_dict.values() if len(r) > 0]) > 0:
    # Apply rules to TRAINING data
    print("  Applying rules to TRAINING data...")
    train_with_rules, train_reclassified = apply_rules_for_reclassification_per_cluster(
        train_with_clusters_full, 
        cluster_rules_dict,
        cluster_transactions_dict
        # Uses thresholds from ASSOCIATION_RULE_CONFIG automatically
    )
    print(f"    Reclassified {len(train_reclassified)} training flows ({100*len(train_reclassified)/len(train_with_clusters_full):.2f}%)")
    
    # Apply rules to TEST data
    print("  Applying rules to TEST data...")
    test_with_rules, test_reclassified = apply_rules_for_reclassification_per_cluster(
        test_with_clusters_full, 
        cluster_rules_dict,
        cluster_transactions_dict
        # Uses thresholds from ASSOCIATION_RULE_CONFIG automatically
    )
    print(f"    Reclassified {len(test_reclassified)} test flows ({100*len(test_reclassified)/len(test_with_clusters_full):.2f}%)")
    print(f"  (Strategy: Override transductive labels when rule confidence >= {override_confidence} and lift >= {override_lift})")
else:
    train_with_rules = train_with_clusters_full.copy()
    train_with_rules['association_rule_label'] = train_with_clusters_full['transductive_label']
    test_with_rules = test_with_clusters_full.copy()
    test_with_rules['association_rule_label'] = test_with_clusters_full['transductive_label']
    print("  No rules available for reclassification. Using transductive labels.")

# Extract IP/Port patterns for future predictions
print("\n[10.4] Extracting IP/Port patterns from per-cluster association rules...")

def extract_ip_port_patterns_per_cluster(cluster_rules_dict):
    """
    Extract IP/port patterns per application protocol from per-cluster association rules.
    Combines patterns from all clusters.
    """
    patterns = {}
    
    # Combine rules from all clusters
    for cluster_id, rules_df in cluster_rules_dict.items():
        if len(rules_df) == 0:
            continue
        
        for rule_idx, rule in rules_df.iterrows():
            # Extract label from consequent
            consequents = list(rule['consequents'])
            label = None
            for consequent in consequents:
                if 'label_' in str(consequent):
                    label = str(consequent).replace('label_', '')
                    break
            
            if label is None:
                continue
            
            if label not in patterns:
                patterns[label] = {
                    'port_ranges': [],
                    'protocols': [],
                    'flow_characteristics': [],
                    'rules': [],
                    'clusters': set()
                }
            
            patterns[label]['clusters'].add(cluster_id)
            
            # Extract patterns from antecedents
            antecedents = list(rule['antecedents'])
            for antecedent in antecedents:
                ant_str = str(antecedent)
                if 'port' in ant_str.lower():
                    patterns[label]['port_ranges'].append(ant_str)
                elif 'protocol' in ant_str.lower():
                    patterns[label]['protocols'].append(ant_str)
                else:
                    patterns[label]['flow_characteristics'].append(ant_str)
            
            patterns[label]['rules'].append({
                'cluster': cluster_id,
                'antecedents': antecedents,
                'confidence': rule['confidence'],
                'support': rule['support'],
                'lift': rule['lift']
            })
    
    # Deduplicate and summarize
    for label in patterns:
        patterns[label]['port_ranges'] = list(set(patterns[label]['port_ranges']))
        patterns[label]['protocols'] = list(set(patterns[label]['protocols']))
        patterns[label]['flow_characteristics'] = list(set(patterns[label]['flow_characteristics']))
        patterns[label]['clusters'] = sorted(list(patterns[label]['clusters']))
        # Sort rules by confidence
        patterns[label]['rules'] = sorted(patterns[label]['rules'], key=lambda x: x['confidence'], reverse=True)
    
    return patterns

ip_port_patterns = extract_ip_port_patterns_per_cluster(cluster_rules_dict)

if ip_port_patterns:
    print(f"  Extracted patterns for {len(ip_port_patterns)} application protocols:")
    for label, pattern in ip_port_patterns.items():
        print(f"\n  {label}:")
        if pattern['port_ranges']:
            print(f"    Port ranges: {pattern['port_ranges'][:5]}")  # Show first 5
        if pattern['protocols']:
            print(f"    Protocols: {pattern['protocols']}")
        if pattern['flow_characteristics']:
            print(f"    Flow characteristics: {pattern['flow_characteristics'][:5]}")  # Show first 5
        print(f"    Total rules: {len(pattern['rules'])}")
else:
    print("  No patterns extracted (no rules available)")

# -------------------------------
# 11) Classification Metrics Calculation
# -------------------------------
print("\n" + "="*80)
print("CLASSIFICATION METRICS")
print("="*80)

def calculate_classification_metrics(y_true, y_pred, class_label):
    """
    Calculate TP, FP, FN, TN, Precision, Recall, and Accuracy for a specific class (one-vs-rest).
    """
    # Convert to binary classification (class_label vs all others)
    y_true_binary = (y_true == class_label).astype(int)
    y_pred_binary = (y_pred == class_label).astype(int)
    
    # Calculate confusion matrix components
    TP = ((y_true_binary == 1) & (y_pred_binary == 1)).sum()
    FP = ((y_true_binary == 0) & (y_pred_binary == 1)).sum()
    FN = ((y_true_binary == 1) & (y_pred_binary == 0)).sum()
    TN = ((y_true_binary == 0) & (y_pred_binary == 0)).sum()
    
    # Calculate metrics
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    accuracy = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    
    return {
        'TP': TP,
        'FP': FP,
        'FN': FN,
        'TN': TN,
        'Precision': precision,
        'Recall': recall,
        'Accuracy': accuracy
    }

# Calculate metrics for both TRAINING and TEST sets
print("\n" + "="*80)
print("CLASSIFICATION METRICS - TRAINING SET")
print("="*80)

if 'true_label' in train_with_rules.columns:
    # ========== TRAINING SET METRICS ==========
    print("\n[11.1] Calculating per-class metrics for TRAINING set...")
    
    # Get all classes from training data
    train_all_classes = sorted(train_with_rules['true_label'].unique())
    
    # Per-class metrics for transductive classification (TRAINING)
    train_transductive_metrics = []
    for class_label in train_all_classes:
        metrics = calculate_classification_metrics(
            train_with_rules['true_label'],
            train_with_rules['transductive_label'],
            class_label
        )
        metrics['Class'] = class_label
        metrics['Method'] = 'Transductive'
        metrics['Dataset'] = 'Training'
        train_transductive_metrics.append(metrics)
    
    train_transductive_metrics_df = pd.DataFrame(train_transductive_metrics)
    
    # Per-class metrics for association rule classification (TRAINING)
    train_association_metrics = []
    for class_label in train_all_classes:
        metrics = calculate_classification_metrics(
            train_with_rules['true_label'],
            train_with_rules['association_rule_label'],
            class_label
        )
        metrics['Class'] = class_label
        metrics['Method'] = 'Association Rule'
        metrics['Dataset'] = 'Training'
        train_association_metrics.append(metrics)
    
    train_association_metrics_df = pd.DataFrame(train_association_metrics)
    
    # Overall accuracy for training
    train_transductive_overall_accuracy = (train_with_rules['transductive_label'] == train_with_rules['true_label']).sum() / len(train_with_rules)
    train_association_overall_accuracy = (train_with_rules['association_rule_label'] == train_with_rules['true_label']).sum() / len(train_with_rules)
    
    # Combine training metrics
    train_all_metrics_df = pd.concat([train_transductive_metrics_df, train_association_metrics_df], ignore_index=True)
    
    # Display training results
    print("\n" + "-"*80)
    print("PER-CLASS METRICS (TRAINING)")
    print("-"*80)
    
    display_cols = ['Method', 'Class', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall', 'Accuracy']
    train_metrics_display = train_all_metrics_df[display_cols].copy()
    train_metrics_display['Precision'] = train_metrics_display['Precision'].apply(lambda x: f"{x:.4f}")
    train_metrics_display['Recall'] = train_metrics_display['Recall'].apply(lambda x: f"{x:.4f}")
    train_metrics_display['Accuracy'] = train_metrics_display['Accuracy'].apply(lambda x: f"{x:.4f}")
    
    print(train_metrics_display.to_string(index=False))
    
    print("\n" + "-"*80)
    print("OVERALL METRICS (TRAINING)")
    print("-"*80)
    print(f"Transductive Classification Overall Accuracy: {train_transductive_overall_accuracy:.4f}")
    print(f"Association Rule Classification Overall Accuracy: {train_association_overall_accuracy:.4f}")
    print(f"Improvement: {train_association_overall_accuracy - train_transductive_overall_accuracy:+.4f}")
    
    # Calculate overall accuracy using the formula: sum(TP) / sum(TP + FP)
    train_transductive_total_tp = train_transductive_metrics_df['TP'].sum()
    train_transductive_total_fp = train_transductive_metrics_df['FP'].sum()
    train_transductive_formula_accuracy = train_transductive_total_tp / (train_transductive_total_tp + train_transductive_total_fp) if (train_transductive_total_tp + train_transductive_total_fp) > 0 else 0.0
    
    train_association_total_tp = train_association_metrics_df['TP'].sum()
    train_association_total_fp = train_association_metrics_df['FP'].sum()
    train_association_formula_accuracy = train_association_total_tp / (train_association_total_tp + train_association_total_fp) if (train_association_total_tp + train_association_total_fp) > 0 else 0.0
    
    print(f"\nOverall Accuracy (Formula: sum(TP)/sum(TP+FP)):")
    print(f"  Transductive: {train_transductive_formula_accuracy:.4f}")
    print(f"  Association Rule: {train_association_formula_accuracy:.4f}")
    
    # Training confusion matrices
    print("\n" + "-"*80)
    print("CONFUSION MATRICES (TRAINING)")
    print("-"*80)
    
    print("\nTransductive Classification:")
    print(pd.crosstab(train_with_rules['true_label'], train_with_rules['transductive_label'], margins=True))
    
    print("\nAssociation Rule Classification:")
    print(pd.crosstab(train_with_rules['true_label'], train_with_rules['association_rule_label'], margins=True))
else:
    print("  ⚠️  Cannot calculate training metrics: true labels not available")

# ========== TEST SET METRICS ==========
print("\n" + "="*80)
print("CLASSIFICATION METRICS - TEST SET")
print("="*80)

if 'y_test' in globals() and 'true_label' in test_with_rules.columns:
    print("\n[11.2] Calculating per-class metrics for TEST set...")
    
    # Get all classes from test data
    test_all_classes = sorted(test_with_rules['true_label'].unique())
    
    # Per-class metrics for transductive classification (TEST)
    test_transductive_metrics = []
    for class_label in test_all_classes:
        metrics = calculate_classification_metrics(
            test_with_rules['true_label'],
            test_with_rules['transductive_label'],
            class_label
        )
        metrics['Class'] = class_label
        metrics['Method'] = 'Transductive'
        metrics['Dataset'] = 'Test'
        test_transductive_metrics.append(metrics)
    
    test_transductive_metrics_df = pd.DataFrame(test_transductive_metrics)
    
    # Per-class metrics for association rule classification (TEST)
    test_association_metrics = []
    for class_label in test_all_classes:
        metrics = calculate_classification_metrics(
            test_with_rules['true_label'],
            test_with_rules['association_rule_label'],
            class_label
        )
        metrics['Class'] = class_label
        metrics['Method'] = 'Association Rule'
        metrics['Dataset'] = 'Test'
        test_association_metrics.append(metrics)
    
    test_association_metrics_df = pd.DataFrame(test_association_metrics)
    
    # Overall accuracy for test
    test_transductive_overall_accuracy = (test_with_rules['transductive_label'] == test_with_rules['true_label']).sum() / len(test_with_rules)
    test_association_overall_accuracy = (test_with_rules['association_rule_label'] == test_with_rules['true_label']).sum() / len(test_with_rules)
    
    # Combine test metrics
    test_all_metrics_df = pd.concat([test_transductive_metrics_df, test_association_metrics_df], ignore_index=True)
    
    # Display test results
    print("\n" + "-"*80)
    print("PER-CLASS METRICS (TEST)")
    print("-"*80)
    
    display_cols = ['Method', 'Class', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall', 'Accuracy']
    test_metrics_display = test_all_metrics_df[display_cols].copy()
    test_metrics_display['Precision'] = test_metrics_display['Precision'].apply(lambda x: f"{x:.4f}")
    test_metrics_display['Recall'] = test_metrics_display['Recall'].apply(lambda x: f"{x:.4f}")
    test_metrics_display['Accuracy'] = test_metrics_display['Accuracy'].apply(lambda x: f"{x:.4f}")
    
    print(test_metrics_display.to_string(index=False))
    
    print("\n" + "-"*80)
    print("OVERALL METRICS (TEST)")
    print("-"*80)
    print(f"Transductive Classification Overall Accuracy: {test_transductive_overall_accuracy:.4f}")
    print(f"Association Rule Classification Overall Accuracy: {test_association_overall_accuracy:.4f}")
    print(f"Improvement: {test_association_overall_accuracy - test_transductive_overall_accuracy:+.4f}")
    
    # Calculate overall accuracy using the formula: sum(TP) / sum(TP + FP)
    test_transductive_total_tp = test_transductive_metrics_df['TP'].sum()
    test_transductive_total_fp = test_transductive_metrics_df['FP'].sum()
    test_transductive_formula_accuracy = test_transductive_total_tp / (test_transductive_total_tp + test_transductive_total_fp) if (test_transductive_total_tp + test_transductive_total_fp) > 0 else 0.0
    
    test_association_total_tp = test_association_metrics_df['TP'].sum()
    test_association_total_fp = test_association_metrics_df['FP'].sum()
    test_association_formula_accuracy = test_association_total_tp / (test_association_total_tp + test_association_total_fp) if (test_association_total_tp + test_association_total_fp) > 0 else 0.0
    
    print(f"\nOverall Accuracy (Formula: sum(TP)/sum(TP+FP)):")
    print(f"  Transductive: {test_transductive_formula_accuracy:.4f}")
    print(f"  Association Rule: {test_association_formula_accuracy:.4f}")
    
    # Test confusion matrices
    print("\n" + "-"*80)
    print("CONFUSION MATRICES (TEST)")
    print("-"*80)
    
    print("\nTransductive Classification:")
    print(pd.crosstab(test_with_rules['true_label'], test_with_rules['transductive_label'], margins=True))
    
    print("\nAssociation Rule Classification:")
    print(pd.crosstab(test_with_rules['true_label'], test_with_rules['association_rule_label'], margins=True))
    
else:
    print("  ⚠️  Cannot calculate test metrics: true labels not available")

# -------------------------------
# In-memory outputs you can use later:
#   - test_with_clusters_full : full TEST with 'Mclust_Cluster', 'transductive_label', and 'true_label'
#   - test_with_rules         : full TEST with 'association_rule_label' (refined classification)
#   - cluster_dfs            : dict[int -> DataFrame] for each discovered cluster
#   - cluster_labels         : dict[int -> str] mapping cluster ID to assigned label
#   - cluster_label_counts   : dict[int -> dict] label counts per cluster from training data
#   - cluster_rules_dict     : dict mapping cluster_id -> DataFrame with association rules for that cluster
#   - cluster_transactions_dict : dict mapping cluster_id -> DataFrame with transaction data for that cluster
#   - ip_port_patterns       : dict mapping application protocols to IP/port patterns
#   - all_metrics_df         : DataFrame with per-class and overall classification metrics
#   - bic_df                 : BIC matrix (rows=G, cols=models), useful for inspection
# -------------------------------

# Close output file and restore stdout
print("\n" + "="*80)
print(f"Experiment completed - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Output saved to: {OUTPUT_FILE}")
print("="*80)
tee.close()
sys.stdout = tee.stdout
sys.stderr = tee.stderr