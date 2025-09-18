# Rating-Band Model Validation Web Application

A simple, modern web application for quantitative model validation of rating-band portfolios in credit risk management.

## Features

- **Interactive Input Table**: Enter rating bands with borrower counts and defaults
- **Real-time Calculations**: Compute validation metrics instantly
- **Comprehensive Results**: View detailed validation table with all computed columns
- **CSV Import/Export**: Load data from CSV files and export results
- **Modern UI**: Clean, responsive design that works on desktop and mobile

## Validation Metrics

The application calculates the following key metrics:

- **KS Statistic**: Measures separability between defaults and non-defaults across rating bands
- **Gini Ratio**: Discrimination metric derived from AUC (Mann-Whitney approximation)
- **RO Test**: Spearman rank correlation between band index and observed default rate
- **KL Distance**: Kullback-Leibler divergence between default and borrower distributions

## Quick Start

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Installation

1. **Clone or download** the application files to your local machine

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python app.py
   ```

4. **Open your browser** and go to: `http://localhost:5000`

### Usage

1. **Enter Data**: Use the input table to enter your rating bands data:
   - Rating Grade (e.g., "UCO - 10")
   - Number of Borrowers
   - Number of Defaults

2. **Load Example**: Click "Load Example" to see sample data

3. **Calculate**: Click "Calculate Results" to compute validation metrics

4. **Export**: Use "Export Results CSV" to download the complete results table

5. **Import**: Use "Import CSV" to load data from a CSV file

## File Structure

```
├── app.py              # Flask backend server
├── index.html          # Main HTML page
├── style.css           # CSS styling
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Input Format

The application expects data in this format:

| Rating Grade | No of Borrowers | No of Default |
|--------------|-----------------|---------------|
| UCO - 10     | 5               | 3             |
| UCO - 9      | 8               | 1             |
| UCO - 8      | 12              | 1             |

## Output Columns

The results table includes:

- **Basic Data**: Rating Grade, Borrowers, Defaults, Non-Defaults
- **Rates**: Observed Default Rate
- **Percentages**: % Default, % Non Default, % Total
- **Cumulative**: Cum % Tot, Cum % Non Default, Cum % Default
- **KS**: Band-level KS contribution

## Technical Details

- **Backend**: Flask (Python) with pandas, numpy, scipy for calculations
- **Frontend**: Pure HTML, CSS, and JavaScript (no frameworks)
- **Responsive**: Works on desktop, tablet, and mobile devices
- **Zero Dependencies**: No external JavaScript libraries required

## Error Handling

The application handles common edge cases:
- Division by zero (returns 0)
- Invalid input data (shows error messages)
- Empty datasets (prompts for data)
- CSV import errors (displays error details)

## Browser Compatibility

- Chrome 60+
- Firefox 55+
- Safari 12+
- Edge 79+

## Stopping the Application

Press `Ctrl+C` in the terminal to stop the Flask server.

## Support

For issues or questions, check that:
1. All dependencies are installed correctly
2. Python version is 3.7 or higher
3. Port 5000 is not being used by another application
4. Input data follows the expected format

