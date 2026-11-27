
import streamlit as st
import pandas as pd

from sentiment_engine import (
    analyze_reviews,
    analyze_single_review
)


st.set_page_config(
    page_title="Product Review & Sentiment Analyzer",
    page_icon="🛒",
    layout="wide"
)


st.title("🛒 Product Review & Sentiment Analyzer")

st.caption(
    "Analyze customer reviews, product aspects, "
    "sentiment and suspicious review patterns."
)


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("Analysis Options")

analysis_mode = st.sidebar.radio(
    "Choose Analysis Mode",
    [
        "Bulk Review Analysis",
        "Individual Review Analysis"
    ]
)


# --------------------------------------------------
# BULK ANALYSIS
# --------------------------------------------------

if analysis_mode == "Bulk Review Analysis":

    st.header("Bulk Review Analysis")

    st.write(
        "Paste reviews below, one review per line, "
        "or upload a CSV file."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        key="bulk_csv"
    )

    csv_reviews = []

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            # Normalize column names
            df.columns = (
                df.columns.astype(str)
                .str.strip()
                .str.lower()
            )

            # Recognize common review column names
            possible_review_columns = [
                "review",
                "text",
                "reviews",
                "review_text"
            ]

            review_column = next(
                (
                    column
                    for column in possible_review_columns
                    if column in df.columns
                ),
                None
            )

            if review_column is None:

                st.error(
                    "CSV must contain a column named "
                    "'review', 'text', 'reviews' "
                    "or 'review_text'."
                )

            else:

                df.rename(
                    columns={
                        review_column: "review"
                    },
                    inplace=True
                )

                df["review"] = (
                    df["review"]
                    .fillna("")
                    .astype(str)
                )

                df = df[
                    df["review"].str.strip() != ""
                ]

                csv_reviews = df["review"].tolist()

                st.success(
                    f"{len(csv_reviews)} valid reviews loaded."
                )

                st.subheader("CSV Preview")

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                f"Unable to read CSV: {error}"
            )


    pasted_reviews = st.text_area(
        "Enter reviews (one per line)",
        height=180,
        placeholder=(
            "The battery life is excellent.\n"
            "The camera quality is poor.\n"
            "The product is worth the price."
        )
    )


    # --------------------------------------------------
    # Analyze button
    # --------------------------------------------------

    if st.button(
        "Analyze Reviews",
        type="primary",
        use_container_width=True
    ):

        reviews_to_analyze = []

        # Uploaded CSV reviews
        reviews_to_analyze.extend(csv_reviews)

        # Pasted reviews
        if pasted_reviews.strip():

            reviews_to_analyze.extend(
                [
                    review.strip()
                    for review in pasted_reviews.splitlines()
                    if review.strip()
                ]
            )

        # Remove duplicates while preserving order
        reviews_to_analyze = list(
            dict.fromkeys(reviews_to_analyze)
        )

        if not reviews_to_analyze:

            st.warning(
                "Please enter or upload valid reviews."
            )

        elif len(reviews_to_analyze) > 500:

            st.warning(
                "Maximum 500 reviews per analysis. "
                "Please reduce the number of reviews."
            )

        else:

            with st.spinner(
                "Analyzing reviews. Please wait..."
            ):

                try:

                    results = analyze_reviews(
                        reviews_to_analyze
                    )

                    st.session_state.analysis_results = results

                    st.success(
                        "Review analysis completed successfully!"
                    )

                except Exception as error:

                    st.error(
                        f"Analysis failed: {error}"
                    )


    # --------------------------------------------------
    # DISPLAY BULK RESULTS
    # --------------------------------------------------

    results = st.session_state.analysis_results

    if results is not None and not results.empty:

        st.divider()

        st.header("Overall Sentiment Summary")

        total_reviews = len(results)

        positive_count = (
            results["sentiment"] == "Positive"
        ).sum()

        negative_count = (
            results["sentiment"] == "Negative"
        ).sum()

        neutral_count = (
            results["sentiment"] == "Neutral"
        ).sum()

        positive_percentage = (
            positive_count / total_reviews * 100
        )

        negative_percentage = (
            negative_count / total_reviews * 100
        )

        neutral_percentage = (
            neutral_count / total_reviews * 100
        )


        # --------------------------------------------------
        # Metric cards
        # --------------------------------------------------

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Reviews",
            total_reviews
        )

        col2.metric(
            "Positive",
            f"{positive_count} ({positive_percentage:.1f}%)"
        )

        col3.metric(
            "Negative",
            f"{negative_count} ({negative_percentage:.1f}%)"
        )

        col4.metric(
            "Neutral",
            f"{neutral_count} ({neutral_percentage:.1f}%)"
        )


        # --------------------------------------------------
        # Sentiment chart
        # --------------------------------------------------

        st.subheader("Sentiment Distribution")

        sentiment_chart = pd.DataFrame({

            "Sentiment": [
                "Positive",
                "Negative",
                "Neutral"
            ],

            "Count": [
                positive_count,
                negative_count,
                neutral_count
            ]

        }).set_index("Sentiment")

        st.bar_chart(sentiment_chart)


        # --------------------------------------------------
        # Aspect analysis
        # --------------------------------------------------

        st.subheader("Aspect-Based Sentiment Analysis")

        aspect_rows = []

        for _, row in results.iterrows():

            for aspect, sentiment in row["aspects"].items():

                aspect_rows.append({

                    "Aspect": aspect,

                    "Sentiment": sentiment

                })

        if aspect_rows:

            aspect_df = pd.DataFrame(
                aspect_rows
            )

            aspect_summary = pd.crosstab(
                aspect_df["Aspect"],
                aspect_df["Sentiment"]
            )

            for sentiment in [
                "Positive",
                "Negative",
                "Neutral"
            ]:

                if sentiment not in aspect_summary.columns:

                    aspect_summary[sentiment] = 0

            aspect_summary = aspect_summary[
                [
                    "Positive",
                    "Negative",
                    "Neutral"
                ]
            ]

            st.dataframe(
                aspect_summary,
                use_container_width=True
            )

            st.bar_chart(
                aspect_summary
            )

        else:

            st.info(
                "No product aspects were identified."
            )


        # --------------------------------------------------
        # Authenticity summary
        # --------------------------------------------------

        st.subheader("Review Authenticity Summary")

        suspicious_count = (
            results["authenticity"] == "Suspicious"
        ).sum()

        likely_genuine_count = (
            results["authenticity"] == "Likely Genuine"
        ).sum()

        auth_col1, auth_col2 = st.columns(2)

        auth_col1.metric(
            "Likely Genuine",
            likely_genuine_count
        )

        auth_col2.metric(
            "Suspicious",
            suspicious_count
        )


        # --------------------------------------------------
        # Filters
        # --------------------------------------------------

        st.divider()

        st.header("Detailed Review Analysis")

        sentiment_filter = st.selectbox(
            "Filter by Sentiment",
            [
                "All",
                "Positive",
                "Negative",
                "Neutral"
            ]
        )

        authenticity_filter = st.selectbox(
            "Filter by Authenticity",
            [
                "All",
                "Likely Genuine",
                "Suspicious"
            ]
        )

        filtered_results = results.copy()

        if sentiment_filter != "All":

            filtered_results = filtered_results[
                filtered_results["sentiment"]
                == sentiment_filter
            ]

        if authenticity_filter != "All":

            filtered_results = filtered_results[
                filtered_results["authenticity"]
                == authenticity_filter
            ]


        # --------------------------------------------------
        # Table
        # --------------------------------------------------

        display_df = filtered_results.copy()

        display_df["aspects"] = (
            display_df["aspects"].apply(
                lambda x: ", ".join(
                    f"{aspect}: {sentiment}"
                    for aspect, sentiment in x.items()
                )
            )
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )


        # --------------------------------------------------
        # Individual details
        # --------------------------------------------------

        st.subheader("View Individual Review Details")

        if not filtered_results.empty:

            selected_index = st.selectbox(
                "Select review",
                filtered_results.index.tolist(),
                format_func=lambda index: (
                    f"Review {index + 1}: "
                    f"{filtered_results.loc[index, 'review'][:90]}"
                )
            )

            selected_review = results.loc[
                selected_index
            ]

            st.markdown("### Selected Review")

            st.write(
                selected_review["review"]
            )

            detail_col1, detail_col2, detail_col3 = st.columns(3)

            detail_col1.metric(
                "Sentiment",
                selected_review["sentiment"]
            )

            detail_col2.metric(
                "Confidence",
                f"{selected_review['confidence']:.2f}%"
            )

            detail_col3.metric(
                "Authenticity",
                selected_review["authenticity"]
            )

            st.markdown("### Aspect Details")

            if selected_review["aspects"]:

                for aspect, sentiment in (
                    selected_review["aspects"].items()
                ):

                    st.write(
                        f"**{aspect}:** {sentiment}"
                    )

            else:

                st.info(
                    "No aspects identified in this review."
                )

            st.markdown(
                "### Suspicious Pattern Information"
            )

            st.write(
                selected_review["suspicious_reasons"]
            )


        # --------------------------------------------------
        # CSV export
        # --------------------------------------------------

        st.subheader("Download Results")

        export_df = results.copy()

        export_df["aspects"] = (
            export_df["aspects"].apply(
                lambda x: "; ".join(
                    f"{aspect}: {sentiment}"
                    for aspect, sentiment in x.items()
                )
            )
        )

        csv_data = export_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Analysis CSV",
            data=csv_data,
            file_name="sentiment_analysis_results.csv",
            mime="text/csv"
        )


# --------------------------------------------------
# INDIVIDUAL REVIEW ANALYSIS
# --------------------------------------------------

elif analysis_mode == "Individual Review Analysis":

    st.header("Individual Review Analysis")

    st.write(
        "Analyze one customer review at a time."
    )

    individual_review = st.text_area(
        "Enter a customer review",
        height=180,
        placeholder=(
            "The camera is excellent, "
            "but the battery drains quickly."
        )
    )

    if st.button(
        "Analyze Individual Review",
        type="primary",
        use_container_width=True
    ):

        if not individual_review.strip():

            st.warning(
                "Please enter a review."
            )

        else:

            with st.spinner(
                "Analyzing review..."
            ):

                try:

                    result = analyze_single_review(
                        individual_review
                    )

                    if result:

                        st.session_state.individual_result = result

                    else:

                        st.warning(
                            "No valid review was found."
                        )

                except Exception as error:

                    st.error(
                        f"Analysis failed: {error}"
                    )


    # Display individual result
    if "individual_result" in st.session_state:

        result = st.session_state.individual_result

        st.divider()

        st.subheader("Review Result")

        st.write(
            result["review"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Sentiment",
            result["sentiment"]
        )

        col2.metric(
            "Confidence",
            f"{result['confidence']:.2f}%"
        )

        col3.metric(
            "Authenticity",
            result["authenticity"]
        )

        st.subheader("Aspect Analysis")

        if result["aspects"]:

            for aspect, sentiment in (
                result["aspects"].items()
            ):

                st.write(
                    f"**{aspect}:** {sentiment}"
                )

        else:

            st.info(
                "No aspects identified."
            )

        st.subheader("Authenticity Screening")

        st.write(
            result["suspicious_reasons"]
        )
