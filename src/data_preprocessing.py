"""
Data Preprocessing Module for Cash Flow Forecasting
Handles data loading, cleaning, and validation
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class CashFlowDataProcessor:
    """Process and clean cash flow data"""

    def __init__(self, file_path=None, dataframe=None):
        """
        Initialize with either file path or dataframe

        Args:
            file_path (str): Path to data file
            dataframe (pd.DataFrame): Pre-loaded dataframe
        """
        self.file_path = file_path
        self.raw_data = dataframe
        self.processed_data = None

        if file_path:
            self.load_data()

    def load_data(self, sep='\t'):
        """Load data from file"""
        try:
            if self.file_path.endswith('.csv'):
                self.raw_data = pd.read_csv(self.file_path)
            elif self.file_path.endswith('.txt'):
                self.raw_data = pd.read_csv(self.file_path, sep=sep)
            elif self.file_path.endswith(('.xlsx', '.xls')):
                self.raw_data = pd.read_excel(self.file_path)
            else:
                raise ValueError(f"Unsupported file format: {self.file_path}")

            print(f"✅ Data loaded successfully: {len(self.raw_data)} records")
            return self.raw_data

        except Exception as e:
            print(f"❌ Error loading data: {str(e)}")
            raise

    def validate_columns(self):
        """Validate required columns exist"""
        required_columns = [
            'Date',
            'ticker',
            'net cash flow-net cash flow',
            'operating cash flow-net operating cash flow',
            'investment cash flow-net investment cash flow',
            'Cash flow from financing-net cash flow'
        ]

        missing_columns = [col for col in required_columns
                           if col not in self.raw_data.columns]

        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        return True

    def clean_data(self):
        """Clean and preprocess the data"""
        df = self.raw_data.copy()

        # Clean column names
        df.columns = df.columns.str.strip()

        # Convert date column
        df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')

        # Drop rows with invalid dates
        df = df.dropna(subset=['Date'])

        # Convert numeric columns
        numeric_columns = [
            'net cash flow-net cash flow',
            'net cash flow growth',
            'operating cash flow-net operating cash flow',
            'operating cash flow-cash flow ratio',
            'investment cash flow-net investment cash flow',
            'investment cash flow-cash flow ratio',
            'Cash flow from financing-net cash flow',
            'Cash flow from financing-cash flow ratio'
        ]

        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Fill missing values
        cash_flow_cols = [col for col in df.columns if 'cash flow' in col.lower()]
        df[cash_flow_cols] = df[cash_flow_cols].fillna(0)

        # Sort by ticker and date
        df = df.sort_values(['ticker', 'Date']).reset_index(drop=True)

        # Remove duplicates
        df = df.drop_duplicates(subset=['ticker', 'Date'], keep='last')

        self.processed_data = df
        print(f"✅ Data cleaned: {len(df)} records retained")

        return df

    def get_company_data(self, ticker):
        """Get data for a specific company"""
        if self.processed_data is None:
            raise ValueError("Data not processed yet. Call clean_data() first.")

        company_df = self.processed_data[
            self.processed_data['ticker'] == ticker
            ].copy()

        return company_df.sort_values('Date').reset_index(drop=True)

    def get_data_summary(self):
        """Generate summary statistics"""
        if self.processed_data is None:
            raise ValueError("Data not processed yet. Call clean_data() first.")

        df = self.processed_data

        summary = {
            'total_records': len(df),
            'num_companies': df['ticker'].nunique(),
            'companies': df['ticker'].unique().tolist(),
            'date_range': (df['Date'].min(), df['Date'].max()),
            'missing_values': df.isnull().sum().sum(),
            'completeness': 1 - (df.isnull().sum().sum() / (len(df) * len(df.columns)))
        }

        # Per-company statistics
        company_stats = df.groupby('ticker').agg({
            'Date': ['min', 'max', 'count'],
            'net cash flow-net cash flow': ['mean', 'std', 'min', 'max']
        }).round(2)

        summary['company_stats'] = company_stats

        return summary

    def detect_outliers(self, column='net cash flow-net cash flow', method='iqr'):
        """Detect outliers in the data"""
        if self.processed_data is None:
            raise ValueError("Data not processed yet. Call clean_data() first.")

        df = self.processed_data
        outliers = pd.DataFrame()

        for ticker in df['ticker'].unique():
            company_data = df[df['ticker'] == ticker][column]

            if method == 'iqr':
                Q1 = company_data.quantile(0.25)
                Q3 = company_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                company_outliers = df[
                    (df['ticker'] == ticker) &
                    ((df[column] < lower_bound) | (df[column] > upper_bound))
                    ]

            elif method == 'zscore':
                mean = company_data.mean()
                std = company_data.std()
                z_scores = np.abs((company_data - mean) / std)

                company_outliers = df[
                    (df['ticker'] == ticker) &
                    (z_scores > 3)
                    ]

            outliers = pd.concat([outliers, company_outliers])

        return outliers

    def export_processed_data(self, output_path):
        """Export processed data to file"""
        if self.processed_data is None:
            raise ValueError("Data not processed yet. Call clean_data() first.")

        if output_path.endswith('.csv'):
            self.processed_data.to_csv(output_path, index=False)
        elif output_path.endswith(('.xlsx', '.xls')):
            self.processed_data.to_excel(output_path, index=False)
        else:
            raise ValueError("Unsupported output format. Use .csv or .xlsx")

        print(f"✅ Data exported to: {output_path}")

    def process_pipeline(self):
        """Run complete preprocessing pipeline"""
        print("Starting data preprocessing pipeline...")

        # Validate columns
        self.validate_columns()
        print("✅ Column validation passed")

        # Clean data
        self.clean_data()

        # Get summary
        summary = self.get_data_summary()
        print(f"\n📊 Data Summary:")
        print(f"  - Total Records: {summary['total_records']}")
        print(f"  - Companies: {summary['num_companies']}")
        print(f"  - Date Range: {summary['date_range'][0]} to {summary['date_range'][1]}")
        print(f"  - Completeness: {summary['completeness']:.2%}")

        # Detect outliers
        outliers = self.detect_outliers()
        if len(outliers) > 0:
            print(f"\n⚠️  Detected {len(outliers)} potential outliers")

        print("\n✅ Preprocessing pipeline completed!")

        return self.processed_data


def load_and_preprocess(file_path):
    """
    Convenience function to load and preprocess data in one step

    Args:
        file_path (str): Path to data file

    Returns:
        pd.DataFrame: Processed data
    """
    processor = CashFlowDataProcessor(file_path)
    return processor.process_pipeline()


if __name__ == "__main__":
    # Example usage
    processor = CashFlowDataProcessor('data/raw/cash_flow.csv')
    processed_data = processor.process_pipeline()

    # Export processed data
    processor.export_processed_data('data/processed/clean_data.csv')

    # Get company-specific data
    company_data = processor.get_company_data('sh688235')
    print(f"\nCompany sh688235: {len(company_data)} records")