"""
Rating-Band Model Validation Flask Application

This Flask app provides a web interface for quantitative model validation of rating-band portfolios.
Users can input rating bands with borrower counts and defaults, and the app computes validation
metrics including KS statistic, Gini ratio, RO test (Spearman correlation), and KL distance.

Key Features:
- Web-based input table for rating bands data
- Real-time calculation of validation metrics
- Interactive graphs (KS, CAP, AUC ROC)
- CSV export of results
- Modern, responsive UI

Usage:
    python app.py
    Then open http://localhost:5000 in your browser

Requirements:
    pip install flask pandas numpy scipy
"""

# Import necessary libraries for web server and data processing
from flask import Flask, render_template, request, jsonify, send_file  # Flask: web framework, request: handle user input, jsonify: send data back to browser
import pandas as pd  # pandas: data manipulation library (like Excel but for code)
import numpy as np   # numpy: mathematical calculations and array operations
from scipy.stats import spearmanr  # scipy: advanced statistics functions
import io  # io: handle file operations in memory
import csv  # csv: read and write CSV files

# Create Flask web application instance
app = Flask(__name__)  # __name__ tells Flask where to find files (current directory)

def safe_divide(numerator, denominator):
    """
    Safe division function that prevents crashes when dividing by zero
    numerator: top number in division (what we're dividing)
    denominator: bottom number in division (what we're dividing by)
    Returns: result of division, or 0 if denominator is 0
    """
    if denominator == 0:  # Check if bottom number is zero (would cause error)
        return 0  # Return 0 instead of crashing
    return numerator / denominator  # Normal division if denominator is not zero

def compute_spearman_rank_correlation(x, y):
    """
    Calculate Spearman rank correlation - measures how well two lists move together
    x, y: two lists of numbers to compare
    Returns: correlation number between -1 and 1 (1 = perfect positive, -1 = perfect negative, 0 = no relationship)
    """
    try:
        correlation, _ = spearmanr(x, y)  # Use scipy function to calculate correlation
        return correlation if not np.isnan(correlation) else 0  # Return 0 if result is invalid (NaN)
    except:
        return 0  # Return 0 if calculation fails

def compute_gini_from_grouped_data(bands_df):
    """
    Compute Gini coefficient from grouped data using Mann-Whitney AUC approximation.
    
    Formula: AUC ≈ sum_g(nonDefaults_g * (cumDefaultsBefore_g + 0.5 * defaults_g)) / (nD * nN)
    Gini = 2 * AUC - 1
    
    Args:
        bands_df: DataFrame with columns 'defaults' and 'non_defaults'
    
    Returns:
        float: Gini coefficient between -1 and 1
    """
    total_defaults = bands_df['defaults'].sum()
    total_non_defaults = bands_df['non_defaults'].sum()
    
    if total_defaults == 0 or total_non_defaults == 0:
        return 0
    
    cum_defaults_before = 0
    numerator = 0
    
    for _, row in bands_df.iterrows():
        non_defaults = row['non_defaults']
        defaults = row['defaults']
        numerator += non_defaults * (cum_defaults_before + 0.5 * defaults)
        cum_defaults_before += defaults
    
    auc = safe_divide(numerator, total_defaults * total_non_defaults)
    gini = 2 * auc - 1
    
    return gini if np.isfinite(gini) else 0

def compute_kl_divergence(p, q):
    """
    Compute Kullback-Leibler divergence between two probability distributions.
    
    KL = sum_i(p_i * log(p_i / q_i))
    Handles zero probabilities: 0 * log(0/q) = 0, skip terms where q_i = 0
    
    Args:
        p, q: arrays representing probability distributions
    
    Returns:
        float: KL divergence (non-negative)
    """
    kl = 0
    for i in range(len(p)):
        pi = p[i]
        qi = q[i]
        
        if pi <= 0:  # 0 * log(0/qi) = 0
            continue
        if qi <= 0:  # Skip terms with qi = 0 to avoid infinity
            continue
            
        kl += pi * np.log(pi / qi)
    
    return kl if np.isfinite(kl) else 0

def calculate_validation_metrics(input_data):
    """
    Calculate all validation metrics for the given rating bands data.
    
    Args:
        input_data: List of dicts with 'grade', 'borrowers', 'defaults' keys
    
    Returns:
        dict: Contains 'results' (list of computed rows) and 'summary' (metrics)
    """
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(input_data)
    
    # Clean and validate data
    df['borrowers'] = df['borrowers'].fillna(0).astype(int)
    df['defaults'] = df['defaults'].fillna(0).astype(int)
    df['borrowers'] = np.maximum(0, df['borrowers'])
    df['defaults'] = np.maximum(0, np.minimum(df['defaults'], df['borrowers']))
    df['non_defaults'] = np.maximum(0, df['borrowers'] - df['defaults'])
    
    # Calculate totals
    total_borrowers = df['borrowers'].sum()
    total_defaults = df['defaults'].sum()
    total_non_defaults = df['non_defaults'].sum()
    
    # Calculate observed default rate and percentage columns
    df['odr'] = df.apply(lambda row: safe_divide(row['defaults'], row['borrowers']), axis=1)
    df['pct_default'] = df['defaults'] / total_defaults if total_defaults > 0 else 0
    df['pct_non_default'] = df['non_defaults'] / total_non_defaults if total_non_defaults > 0 else 0
    df['pct_total'] = df['borrowers'] / total_borrowers if total_borrowers > 0 else 0
    
    # Calculate cumulative percentages
    df['cum_pct_total'] = df['pct_total'].cumsum()
    df['cum_pct_non_default'] = df['pct_non_default'].cumsum()
    df['cum_pct_default'] = df['pct_default'].cumsum()
    
    # Calculate KS contribution for each band
    df['ks_band'] = np.abs(df['cum_pct_non_default'] - df['cum_pct_default'])
    
    # Calculate summary metrics
    ks_statistic = df['ks_band'].max()
    gini_ratio = compute_gini_from_grouped_data(df)
    
    # RO Test: Spearman correlation between band index and observed default rate
    band_indices = np.arange(len(df))
    ro_spearman = compute_spearman_rank_correlation(band_indices, df['odr'].values)
    
    # KL Distance: divergence between default distribution and borrower distribution
    kl_distance = compute_kl_divergence(df['pct_default'].values, df['pct_total'].values)
    
    # Prepare results
    results = []
    for _, row in df.iterrows():
        results.append({
            'grade': row['grade'],
            'borrowers': int(row['borrowers']),
            'defaults': int(row['defaults']),
            'non_defaults': int(row['non_defaults']),
            'odr': float(row['odr']),
            'pct_default': float(row['pct_default']),
            'pct_non_default': float(row['pct_non_default']),
            'pct_total': float(row['pct_total']),
            'cum_pct_total': float(row['cum_pct_total']),
            'cum_pct_non_default': float(row['cum_pct_non_default']),
            'cum_pct_default': float(row['cum_pct_default']),
            'ks_band': float(row['ks_band'])
        })
    
    summary = {
        'total_borrowers': int(total_borrowers),
        'total_defaults': int(total_defaults),
        'total_non_defaults': int(total_non_defaults),
        'ks': float(ks_statistic),
        'gini': float(gini_ratio),
        'auc': float((gini_ratio + 1.0) / 2.0),
        'ro_spearman': float(ro_spearman),
        'kl': float(kl_distance)
    }
    
    # Additional metrics for benchmarks
    # Information Value (IV) of rating grade as a predictor
    # IV = sum_i ( (dist_good_i - dist_bad_i) * ln(dist_good_i / dist_bad_i) )
    def compute_iv(pct_non_default_series, pct_default_series):
        iv_value = 0.0
        for good, bad in zip(pct_non_default_series, pct_default_series):
            if good <= 0 or bad <= 0:
                continue
            iv_value += (good - bad) * np.log(good / bad)
        if not np.isfinite(iv_value):
            return 0.0
        return float(iv_value)

    iv_value = compute_iv(df['pct_non_default'].values, df['pct_default'].values)

    # Herfindahl-Hirschman Index (HHI) of granularity over borrower shares
    # HHI = sum_i (pct_total_i^2). Lower implies better spread across bands
    hhi_value = float(np.sum(np.square(df['pct_total'].values))) if total_borrowers > 0 else 0.0

    # Rank order breaks: count instances where ODR increases with band index (should be non-increasing)
    odr_vals = df['odr'].tolist()
    rank_breaks = 0
    for i in range(len(odr_vals) - 1):
        if odr_vals[i] < odr_vals[i + 1]:
            rank_breaks += 1

    # Benchmarks and pass/fail evaluation (per thresholds provided)
    benchmarks = [
        {
            'category': 'Discriminatory test',
            'metric': 'Gini Ratio',
            'value': summary['gini'],
            'display': f"{summary['gini']:.4f}",
            'threshold': '> 40%',
            'pass': summary['gini'] > 0.40
        },
        {
            'category': 'Discriminatory test',
            'metric': 'KS (Kolmogorov-Smirnov)',
            'value': summary['ks'],
            'display': f"{summary['ks']:.4f}",
            'threshold': '> 30%',
            'pass': summary['ks'] > 0.30
        },
        {
            'category': 'Discriminatory test',
            'metric': 'AUC (Area Under Curve)',
            'value': summary['auc'],
            'display': f"{summary['auc']:.4f}",
            'threshold': '> 70%',
            'pass': summary['auc'] > 0.70
        },
        {
            'category': 'Stability test',
            'metric': 'PSI (Population Stability Index)',
            'value': None,
            'display': 'N/A',
            'threshold': '<= 10%',
            'pass': None,
            'note': 'Requires baseline vs current population distribution'
        },
        {
            'category': 'Stability test',
            'metric': 'CSI (Character Stability Index)',
            'value': None,
            'display': 'N/A',
            'threshold': '<= 10%',
            'pass': None,
            'note': 'Requires attribute-level stability input across periods'
        },
        {
            'category': 'Stability test',
            'metric': 'MSI (Migration Stability Index)',
            'value': None,
            'display': 'N/A',
            'threshold': '<= 10%',
            'pass': None,
            'note': 'Requires transition matrix across periods'
        },
        {
            'category': 'Granularity test',
            'metric': 'HHI (Herfindahl-Hirschman Index)',
            'value': hhi_value,
            'display': f"{hhi_value:.4f}",
            'threshold': '<= 10%',
            'pass': hhi_value <= 0.10
        },
        {
            'category': 'Variable predictive power',
            'metric': 'IV (Information Value)',
            'value': iv_value,
            'display': f"{iv_value:.4f}",
            'threshold': '> 30% and < 50%',
            'pass': (iv_value > 0.30 and iv_value < 0.50)
        },
        {
            'category': 'Calibration test',
            'metric': 'Rank order test',
            'value': rank_breaks,
            'display': str(rank_breaks),
            'threshold': 'No rank order breaks',
            'pass': rank_breaks == 0
        },
    ]

    # Attach additional metrics to summary
    summary.update({
        'iv': iv_value,
        'hhi': hhi_value,
        'rank_order_breaks': rank_breaks
    })

    # Prepare data for graphs
    graph_data = {
        'ks_data': {
            'bands': df['grade'].tolist(),  # List of band names for x-axis
            'cum_pct_non_default': df['cum_pct_non_default'].tolist(),  # Cumulative % of non-defaults
            'cum_pct_default': df['cum_pct_default'].tolist(),  # Cumulative % of defaults
            'ks_band': df['ks_band'].tolist()  # KS contribution for each band
        },
        'cap_data': {
            'bands': df['grade'].tolist(),  # List of band names for x-axis
            'cum_pct_total': df['cum_pct_total'].tolist(),  # Cumulative % of total borrowers
            'cum_pct_default': df['cum_pct_default'].tolist()  # Cumulative % of defaults
        },
        'roc_data': {
            'bands': df['grade'].tolist(),  # List of band names for x-axis
            'odr': df['odr'].tolist(),  # Observed default rates
            'borrowers': df['borrowers'].tolist()  # Number of borrowers per band
        }
    }
    
    return {
        'results': results,
        'summary': summary,
        'graph_data': graph_data,
        'benchmarks': benchmarks
    }

@app.route('/')
def index():
    """Serve the main page from templates/index.html"""
    return render_template('index.html')

@app.route('/calculate', methods=['POST'])
def calculate():
    """Calculate validation metrics for the provided data"""
    try:
        input_data = request.get_json()
        
        if not input_data or len(input_data) == 0:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate input data
        for row in input_data:
            if 'grade' not in row or 'borrowers' not in row or 'defaults' not in row:
                return jsonify({'error': 'Each row must have grade, borrowers, and defaults'}), 400
        
        # Calculate metrics
        result = calculate_validation_metrics(input_data)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Calculation error: {str(e)}'}), 500

@app.route('/export', methods=['POST'])
def export_csv():
    """Export results as CSV file"""
    try:
        input_data = request.get_json()
        
        if not input_data or len(input_data) == 0:
            return jsonify({'error': 'No data provided'}), 400
        
        # Calculate metrics
        result = calculate_validation_metrics(input_data)
        
        # Create CSV content
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write header
        header = [
            'Rating Grade', 'No of Borrowers', 'No of Default', 'No of Non Default',
            'Observed Default Rate', '% Default', '% Non Default', '% Total',
            'Cum % Tot', 'Cum % Non Default', 'Cum % Default', 'KS (band)'
        ]
        writer.writerow(header)
        
        # Write data rows
        for row in result['results']:
            writer.writerow([
                row['grade'],
                row['borrowers'],
                row['defaults'],
                row['non_defaults'],
                f"{row['odr']:.6f}",
                f"{row['pct_default']:.6f}",
                f"{row['pct_non_default']:.6f}",
                f"{row['pct_total']:.6f}",
                f"{row['cum_pct_total']:.6f}",
                f"{row['cum_pct_non_default']:.6f}",
                f"{row['cum_pct_default']:.6f}",
                f"{row['ks_band']:.6f}"
            ])
        
        # Create file response
        output.seek(0)
        csv_content = output.getvalue()
        output.close()
        
        return send_file(
            io.BytesIO(csv_content.encode('utf-8')),
            mimetype='text/csv',
            as_attachment=True,
            download_name='validation_results.csv'
        )
        
    except Exception as e:
        return jsonify({'error': f'Export error: {str(e)}'}), 500

if __name__ == '__main__':
    print("Starting Rating-Band Model Validation App...")
    print("Open your browser and go to: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    app.run(debug=True, host='0.0.0.0', port=5000)
