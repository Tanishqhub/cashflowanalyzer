import streamlit as st
import pandas as pd
import numpy as np


def validate_data(df):
    """Validate uploaded data format and content"""
    errors = []
    warnings = []

    # Check required columns
    required_columns = [
        'Date',
        'ticker',
        'net cash flow-net cash flow',
        'operating cash flow-net operating cash flow',
        'investment cash flow-net investment cash flow',
        'Cash flow from financing-net cash flow'
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}")

    # Check data types
    if 'Date' in df.columns:
        try:
            pd.to_datetime(df['Date'])
        except:
            errors.append("Date column cannot be converted to datetime format")

    # Check for numeric columns
    numeric_columns = [col for col in required_columns if col not in ['Date', 'ticker']]
    for col in numeric_columns:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    pd.to_numeric(df[col])
                except:
                    errors.append(f"Column '{col}' should contain numeric values")

    # Check for minimum data points
    if len(df) < 3:
        warnings.append("Dataset has fewer than 3 records. More data recommended for accurate forecasting.")

    # Check for missing values
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
    high_missing = missing_pct[missing_pct > 20]
    if len(high_missing) > 0:
        warnings.append(f"High missing values detected: {dict(high_missing)}")

    # Check for duplicate dates per ticker
    if 'Date' in df.columns and 'ticker' in df.columns:
        duplicates = df.groupby(['ticker', 'Date']).size()
        duplicates = duplicates[duplicates > 1]
        if len(duplicates) > 0:
            warnings.append(f"Found {len(duplicates)} duplicate date-ticker combinations")

    return errors, warnings


def clean_data(df):
    """Clean and preprocess the uploaded data"""
    df = df.copy()

    # Clean column names
    df.columns = df.columns.str.strip()

    # Convert date
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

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

    # Fill missing values with 0 for cash flow columns
    cash_flow_cols = [col for col in df.columns if 'cash flow' in col.lower()]
    df[cash_flow_cols] = df[cash_flow_cols].fillna(0)

    # Sort by ticker and date
    if 'ticker' in df.columns and 'Date' in df.columns:
        df = df.sort_values(['ticker', 'Date'])

    # Remove duplicates
    df = df.drop_duplicates(subset=['ticker', 'Date'], keep='last')

    return df


def get_data_summary(df):
    """Generate summary statistics for the uploaded data"""
    summary = {
        'total_records': len(df),
        'date_range': f"{df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}",
        'num_companies': df['ticker'].nunique(),
        'companies': df['ticker'].unique().tolist(),
        'missing_values': df.isnull().sum().sum(),
        'data_completeness': f"{((1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100):.1f}%"
    }

    return summary


def render_data_upload():
    """Render the data upload component"""
    st.header("📁 Data Upload & Validation")

    st.markdown("""
    Upload your cash flow data file to begin analysis. Supported formats:
    - **CSV** (.csv)
    - **Tab-delimited text** (.txt)
    - **Excel** (.xlsx, .xls)
    """)

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['csv', 'txt', 'xlsx', 'xls'],
        help="Upload your cash flow data file"
    )

    if uploaded_file is not None:
        try:
            # Read file based on extension
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.txt'):
                df = pd.read_csv(uploaded_file, sep='\t')
            else:
                df = pd.read_excel(uploaded_file)

            st.success(f"✅ File '{uploaded_file.name}' uploaded successfully!")

            # Validate data
            with st.spinner("Validating data..."):
                errors, warnings = validate_data(df)

            # Display validation results
            if errors:
                st.error("❌ **Validation Errors:**")
                for error in errors:
                    st.error(f"- {error}")
                st.stop()

            if warnings:
                st.warning("⚠️ **Validation Warnings:**")
                for warning in warnings:
                    st.warning(f"- {warning}")
            else:
                st.success("✅ Data validation passed!")

            # Clean data
            with st.spinner("Cleaning data..."):
                df_cleaned = clean_data(df)

            # Display summary
            st.markdown("---")
            st.subheader("📊 Data Summary")

            summary = get_data_summary(df_cleaned)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Total Records", summary['total_records'])
                st.metric("Number of Companies", summary['num_companies'])

            with col2:
                st.metric("Date Range", "")
                st.text(summary['date_range'])
                st.metric("Missing Values", summary['missing_values'])

            with col3:
                st.metric("Data Completeness", summary['data_completeness'])

            # Display sample data
            st.markdown("---")
            st.subheader("👀 Data Preview")

            st.dataframe(df_cleaned.head(10), use_container_width=True)

            # Display column info
            with st.expander("📋 Column Information"):
                col_info = pd.DataFrame({
                    'Column': df_cleaned.columns,
                    'Data Type': df_cleaned.dtypes.astype(str),
                    'Non-Null Count': df_cleaned.count(),
                    'Missing Count': df_cleaned.isnull().sum()
                })
                st.dataframe(col_info, use_container_width=True, hide_index=True)

            # Company selector
            st.markdown("---")
            st.subheader("🏢 Select Company for Analysis")

            selected_companies = st.multiselect(
                "Choose one or more companies",
                summary['companies'],
                default=summary['companies'][:1] if len(summary['companies']) > 0 else []
            )

            if selected_companies:
                filtered_df = df_cleaned[df_cleaned['ticker'].isin(selected_companies)]

                if st.button("✅ Confirm and Proceed to Analysis", type="primary"):
                    st.session_state.data = filtered_df
                    st.session_state.selected_companies = selected_companies
                    st.success(f"✅ Data loaded! {len(filtered_df)} records for {len(selected_companies)} company(ies).")
                    st.info("👉 Navigate to other tabs to start your analysis.")

            return df_cleaned

        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
            st.info("Please ensure your file format matches the expected structure.")
            return None

    else:
        # Show sample data format
        st.markdown("---")
        st.subheader("📋 Expected Data Format")

        st.markdown("""
        Your data file should contain the following columns:
        """)

        sample_data = pd.DataFrame({
            'Date': ['14-05-2022', '13-05-2022', '12-05-2022'],
            'ticker': ['sh688235', 'sh688981', 'sh603185'],
            'net cash flow-net cash flow': [-330656000, -15868735000, 960061213.5],
            'operating cash flow-net operating cash flow': [-1961086000, 10413790000, 652560233.4],
            'investment cash flow-net investment cash flow': [1790489000, -27093630000, -2122044067],
            'Cash flow from financing-net cash flow': [-156293000, 887187000, 2429548288]
        })

        st.dataframe(sample_data, use_container_width=True, hide_index=True)

        st.markdown("""
        **Column Descriptions:**
        - **Date**: Transaction date (DD-MM-YYYY format)
        - **ticker**: Company identifier/stock ticker
        - **net cash flow-net cash flow**: Total net change in cash position
        - **operating cash flow-net operating cash flow**: Cash from operations
        - **investment cash flow-net investment cash flow**: Cash from investments
        - **Cash flow from financing-net cash flow**: Cash from financing activities
        """)

        # Download sample template
        st.markdown("---")
        st.subheader("📥 Download Sample Template")

        template_csv = sample_data.to_csv(index=False)
        st.download_button(
            "Download CSV Template",
            template_csv,
            "cash_flow_template.csv",
            "text/csv",
            help="Download a sample template to see the expected format"
        )

        return None